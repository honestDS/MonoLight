import assert from 'node:assert/strict'
import test from 'node:test'
import { nextTick } from 'vue'
import {
  createHarness,
  fillForm,
  flushVue,
  previewResponse,
  snapshot,
} from './scheduledTasksHarness.js'

const mockTimeouts = t => t.mock.timers.enable({ apis: ['setTimeout'] })

const createTestHarness = (t, options = {}) => {
  const harness = createHarness(options)
  const unmount = harness.unmount
  let mounted = true
  harness.unmount = () => {
    if (!mounted) return
    mounted = false
    unmount()
  }
  t.after(harness.unmount)
  return harness
}

const openCron = async (page, cronExpression = '15 6 * * *', timezone = 'UTC') => {
  page.showDialog('create')
  fillForm(page.form, {
    schedule_mode: 'cron',
    cron_expression: cronExpression,
    timezone,
  })
  await nextTick()
}

test('only cron schedules auto-preview; six other valid rules save directly', async t => {
  mockTimeouts(t)
  const schedules = [
    {
      mode: 'interval',
      fields: { interval_seconds: 300 },
      payload: { interval_seconds: 300, run_once: false },
    },
    {
      mode: 'once',
      fields: { interval_seconds: 900 },
      payload: { interval_seconds: 900, run_once: true },
    },
    {
      mode: 'daily',
      fields: { time_of_day: '06:15', timezone: 'UTC' },
      payload: { cron_expression: '15 6 * * *', timezone: 'UTC', run_once: false },
    },
    {
      mode: 'weekly',
      fields: { time_of_day: '06:15', weekdays: [2, 4], timezone: 'UTC' },
      payload: { cron_expression: '15 6 * * 2,4', timezone: 'UTC', run_once: false },
    },
    {
      mode: 'monthly',
      fields: { time_of_day: '06:15', month_date: '2000-01-31', timezone: 'UTC' },
      payload: { cron_expression: '15 6 31 * *', timezone: 'UTC', run_once: false },
    },
    {
      mode: 'yearly',
      fields: { time_of_day: '06:15', year_date: '2000-12-25', timezone: 'UTC' },
      payload: { cron_expression: '15 6 25 12 *', timezone: 'UTC', run_once: false },
    },
  ]

  for (const schedule of schedules) {
    const harness = createTestHarness(t)
    const { apiState, page } = harness
    page.showDialog('create')
    fillForm(page.form, { schedule_mode: schedule.mode, ...schedule.fields })
    await nextTick()
    t.mock.timers.tick(450)
    await flushVue()

    assert.equal(apiState.previewRequests.length, 0)
    assert.equal(page.previewExpanded.value, false)
    assert.equal(page.canSaveSchedule.value, true)
    await page.submitForm()

    assert.equal(apiState.createRequests.length, 1)
    assert.deepEqual(snapshot(apiState.createRequests[0].payload), {
      name: 'Scheduled review',
      session_id: 'session-1',
      message: 'Review the latest changes',
      ...schedule.payload,
    })
    assert.equal(apiState.updateRequests.length, 0)
    assert.equal(page.dialogVisible.value, false)
  }
})

test('cron expression and timezone changes restart the 400ms debounce', async t => {
  mockTimeouts(t)
  const harness = createTestHarness(t, {
    previewHandler: request => request.deferred.promise,
  })
  const { apiState, page } = harness
  await openCron(page, '0 7 * * *', 'UTC')

  t.mock.timers.tick(200)
  page.form.cron_expression = '15 6 * * *'
  await nextTick()
  t.mock.timers.tick(100)
  page.form.cron_expression = '45 9 * * *'
  await nextTick()
  page.form.timezone = 'Europe/Paris'
  await nextTick()
  t.mock.timers.tick(399)
  await flushVue()

  assert.equal(apiState.previewRequests.length, 0)
  assert.equal(page.previewLoading.value, false)
  assert.equal(page.canSaveSchedule.value, false)
  t.mock.timers.tick(1)
  await flushVue()

  assert.equal(apiState.previewRequests.length, 1)
  assert.deepEqual(snapshot(apiState.previewRequests[0].payload), {
    cron_expression: '45 9 * * *',
    timezone: 'Europe/Paris',
    run_once: false,
  })
  assert.equal(page.previewLoading.value, true)
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.canSaveSchedule.value, false)

  apiState.previewRequests[0].deferred.resolve(previewResponse(['2026-10-20T09:00:00.000Z']))
  await flushVue()
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.previewMatches.value, true)
  assert.equal(page.canSaveSchedule.value, true)
  await page.submitForm()

  assert.equal(apiState.createRequests.length, 1)
  assert.deepEqual(snapshot(apiState.createRequests[0].payload), {
    name: 'Scheduled review',
    session_id: 'session-1',
    message: 'Review the latest changes',
    cron_expression: '45 9 * * *',
    timezone: 'Europe/Paris',
    run_once: false,
  })
})

test('an unvisualized cron is auto-previewed on edit and unrelated fields keep the cached result', async t => {
  mockTimeouts(t)
  const harness = createTestHarness(t)
  const { apiState, page } = harness
  page.showDialog('edit', {
    id: 41,
    uid: 'owner-1',
    name: 'Existing task',
    session_id: 'session-old',
    message: 'Old message',
    status: 'disabled',
    cron_expression: '15 6 * * 2#3',
    timezone: 'UTC',
  })
  await nextTick()
  t.mock.timers.tick(400)
  await flushVue()

  assert.equal(page.form.schedule_mode, 'cron')
  assert.equal(apiState.previewRequests.length, 1)
  assert.deepEqual(snapshot(apiState.previewRequests[0].payload), {
    cron_expression: '15 6 * * 2#3',
    timezone: 'UTC',
    run_once: false,
  })
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.previewMatches.value, true)
  assert.equal(page.canSaveSchedule.value, true)

  const cachedTimes = snapshot(page.previewTimes.value)
  const cachedKey = page.scheduleKey.value
  page.form.name = 'Renamed task'
  page.form.message = 'New message'
  page.form.session_id = 'session-new'
  await nextTick()
  t.mock.timers.tick(500)
  await flushVue()
  assert.equal(apiState.previewRequests.length, 1)
  assert.equal(page.scheduleKey.value, cachedKey)
  assert.deepEqual(snapshot(page.previewTimes.value), cachedTimes)
  assert.equal(page.previewMatches.value, true)

  await page.togglePreview()
  await page.togglePreview()
  assert.equal(page.previewExpanded.value, false)
  assert.equal(apiState.previewRequests.length, 1)
  await page.submitForm()

  assert.equal(apiState.updateRequests.length, 1)
  assert.deepEqual(snapshot(apiState.updateRequests[0]), {
    id: 41,
    payload: {
      name: 'Renamed task',
      session_id: 'session-new',
      message: 'New message',
      cron_expression: '15 6 * * 2#3',
      timezone: 'UTC',
      run_once: false,
      status: 'disabled',
    },
  })
})

test('invalid cron and timezone combinations refresh collapsed validation errors without API calls', async t => {
  mockTimeouts(t)
  const harness = createTestHarness(t)
  const { apiState, page } = harness
  await openCron(page, '15 6 * *', 'Invalid/Timezone')
  t.mock.timers.tick(400)
  await flushVue()

  assert.equal(page.scheduleKey.value, '')
  assert.equal(page.scheduleValidationError.value, 'scheduledTasks.invalid_cron')
  assert.equal(page.cronFieldError.value, 'scheduledTasks.invalid_cron')
  assert.equal(page.scheduleValidationField.value, '')
  assert.equal(page.previewError.value, '')
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.canSaveSchedule.value, false)
  assert.equal(apiState.previewRequests.length, 0)

  page.form.cron_expression = '15 6 * * 2'
  await nextTick()
  assert.equal(page.scheduleKey.value, '')
  assert.equal(page.scheduleValidationError.value, '')
  t.mock.timers.tick(400)
  await flushVue()

  assert.equal(page.scheduleKey.value, '')
  assert.equal(page.scheduleValidationError.value, 'scheduledTasks.invalid_timezone')
  assert.equal(page.cronFieldError.value, '')
  assert.equal(page.scheduleValidationField.value, 'timezone')
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.canSaveSchedule.value, false)
  assert.equal(apiState.previewRequests.length, 0)
  await page.submitForm()
  assert.equal(page.scheduleValidationError.value, 'scheduledTasks.invalid_timezone')
  assert.equal(page.cronFieldError.value, '')
  assert.equal(page.scheduleValidationField.value, 'timezone')
  assert.equal(apiState.createRequests.length, 0)
  assert.equal(apiState.updateRequests.length, 0)

  page.form.timezone = 'UTC'
  await nextTick()
  assert.equal(page.scheduleValidationError.value, '')
  assert.equal(page.cronFieldError.value, '')
  assert.equal(page.scheduleValidationField.value, '')
  t.mock.timers.tick(400)
  await flushVue()
  assert.equal(apiState.previewRequests.length, 1)
  assert.equal(page.previewError.value, '')
  assert.equal(page.cronFieldError.value, '')
  assert.equal(page.scheduleValidationError.value, '')
  assert.equal(page.scheduleValidationField.value, '')
  assert.equal(page.previewMatches.value, true)
  assert.equal(page.canSaveSchedule.value, true)
})

test('backend cron rejection stays visible while collapsed and correction restores saving', async t => {
  mockTimeouts(t)
  const handlers = new Map([
    ['61 6 * * *', () => Promise.reject(new Error('cron semantics rejected'))],
    ['15 6 * * 2', () => previewResponse(['2026-10-24T09:00:00.000Z'])],
  ])
  const harness = createTestHarness(t, {
    previewHandler: request => handlers.get(request.payload.cron_expression)(),
  })
  const { apiState, page } = harness
  await openCron(page, '61 6 * * *')
  t.mock.timers.tick(400)
  await flushVue()

  assert.equal(apiState.previewRequests.length, 1)
  assert.equal(page.previewError.value, 'cron semantics rejected')
  assert.equal(page.cronFieldError.value, 'cron semantics rejected')
  assert.equal(page.scheduleValidationField.value, '')
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.previewLoading.value, false)
  assert.equal(page.canSaveSchedule.value, false)
  await page.submitForm()
  assert.equal(apiState.createRequests.length, 0)
  assert.equal(page.scheduleValidationError.value, 'cron semantics rejected')
  assert.equal(page.cronFieldError.value, 'cron semantics rejected')

  page.form.cron_expression = '15 6 * * 2'
  await nextTick()
  t.mock.timers.tick(400)
  await flushVue()
  assert.equal(apiState.previewRequests.length, 2)
  assert.equal(page.previewError.value, '')
  assert.equal(page.cronFieldError.value, '')
  assert.equal(page.scheduleValidationField.value, '')
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.previewMatches.value, true)
  assert.equal(page.canSaveSchedule.value, true)
  await page.submitForm()

  assert.equal(apiState.createRequests.length, 1)
  assert.deepEqual(snapshot(apiState.createRequests[0].payload), {
    name: 'Scheduled review',
    session_id: 'session-1',
    message: 'Review the latest changes',
    cron_expression: '15 6 * * 2',
    timezone: 'UTC',
    run_once: false,
  })
})

test('stale preview failures and successes cannot replace a newer cron result', async t => {
  mockTimeouts(t)
  const harness = createTestHarness(t, {
    previewHandler: request => request.deferred.promise,
  })
  const { apiState, page } = harness
  await openCron(page, '0 6 * * *', 'UTC')
  t.mock.timers.tick(400)
  await flushVue()
  const firstRequest = apiState.previewRequests[0]
  assert.equal(page.previewLoading.value, true)

  page.form.cron_expression = '0 7 * * *'
  await nextTick()
  assert.equal(page.previewLoading.value, false)
  assert.deepEqual(snapshot(page.previewTimes.value), [])
  assert.equal(page.canSaveSchedule.value, false)
  t.mock.timers.tick(400)
  await flushVue()
  const secondRequest = apiState.previewRequests[1]

  page.form.cron_expression = '0 8 * * *'
  page.form.timezone = 'Europe/Paris'
  await nextTick()
  assert.equal(page.previewLoading.value, false)
  assert.deepEqual(snapshot(page.previewTimes.value), [])
  t.mock.timers.tick(400)
  await flushVue()
  const latestRequest = apiState.previewRequests[2]
  assert.deepEqual(snapshot(latestRequest.payload), {
    cron_expression: '0 8 * * *',
    timezone: 'Europe/Paris',
    run_once: false,
  })
  assert.equal(page.previewLoading.value, true)

  secondRequest.deferred.reject(new Error('stale failure'))
  await flushVue()
  assert.equal(page.previewLoading.value, true)
  assert.equal(page.previewError.value, '')
  assert.deepEqual(snapshot(page.previewTimes.value), [])
  assert.equal(page.canSaveSchedule.value, false)

  latestRequest.deferred.resolve(previewResponse(['2026-10-28T09:00:00.000Z']))
  await flushVue()
  assert.equal(page.previewLoading.value, false)
  assert.deepEqual(snapshot(page.previewTimes.value), ['2026-10-28T09:00:00.000Z'])
  assert.equal(page.previewMatches.value, true)
  assert.equal(page.previewError.value, '')
  assert.equal(page.canSaveSchedule.value, true)

  firstRequest.deferred.resolve(previewResponse(['2026-10-20T09:00:00.000Z']))
  await flushVue()
  assert.equal(page.previewLoading.value, false)
  assert.deepEqual(snapshot(page.previewTimes.value), ['2026-10-28T09:00:00.000Z'])
  assert.equal(page.previewError.value, '')
  assert.equal(page.canSaveSchedule.value, true)
  await page.submitForm()

  assert.equal(apiState.createRequests.length, 1)
  assert.deepEqual(snapshot(apiState.createRequests[0].payload), {
    name: 'Scheduled review',
    session_id: 'session-1',
    message: 'Review the latest changes',
    cron_expression: '0 8 * * *',
    timezone: 'Europe/Paris',
    run_once: false,
  })
})

test('calendar and cron modes rebuild save eligibility even when their payload is identical', async t => {
  mockTimeouts(t)
  const harness = createTestHarness(t, {
    previewHandler: request => request.deferred.promise,
  })
  const { apiState, page } = harness
  page.showDialog('create')
  fillForm(page.form, {
    schedule_mode: 'daily',
    time_of_day: '06:15',
    timezone: 'UTC',
    cron_expression: '15 6 * * *',
  })
  await nextTick()
  const calendarKey = page.scheduleKey.value
  assert.equal(page.canSaveSchedule.value, true)
  assert.equal(apiState.previewRequests.length, 0)

  page.form.schedule_mode = 'cron'
  await nextTick()
  assert.equal(page.scheduleKey.value, calendarKey)
  assert.equal(page.canSaveSchedule.value, false)
  t.mock.timers.tick(400)
  await flushVue()
  assert.equal(apiState.previewRequests.length, 1)
  assert.deepEqual(snapshot(apiState.previewRequests[0].payload), {
    cron_expression: '15 6 * * *',
    timezone: 'UTC',
    run_once: false,
  })
  assert.equal(page.previewLoading.value, true)

  page.form.schedule_mode = 'daily'
  await nextTick()
  assert.equal(page.scheduleKey.value, calendarKey)
  assert.equal(page.previewLoading.value, false)
  assert.equal(page.previewMatches.value, false)
  assert.equal(page.canSaveSchedule.value, true)
  apiState.previewRequests[0].deferred.resolve(previewResponse(['2026-10-29T09:00:00.000Z']))
  await flushVue()
  assert.deepEqual(snapshot(page.previewTimes.value), [])
  assert.equal(page.previewError.value, '')
  assert.equal(page.canSaveSchedule.value, true)
  await page.submitForm()

  assert.equal(apiState.createRequests.length, 1)
  assert.deepEqual(snapshot(apiState.createRequests[0].payload), {
    name: 'Scheduled review',
    session_id: 'session-1',
    message: 'Review the latest changes',
    cron_expression: '15 6 * * *',
    timezone: 'UTC',
    run_once: false,
  })
})

test('closing, leaving cron, and unmounting cancel pending debounce timers', async t => {
  mockTimeouts(t)

  const closing = createTestHarness(t)
  await openCron(closing.page)
  closing.page.closeDialog()
  t.mock.timers.tick(500)
  await flushVue()
  assert.equal(closing.apiState.previewRequests.length, 0)

  const switching = createTestHarness(t)
  await openCron(switching.page)
  switching.page.form.schedule_mode = 'daily'
  await nextTick()
  t.mock.timers.tick(500)
  await flushVue()
  assert.equal(switching.apiState.previewRequests.length, 0)
  assert.equal(switching.page.canSaveSchedule.value, true)

  const unmounting = createTestHarness(t)
  await openCron(unmounting.page)
  unmounting.unmount()
  t.mock.timers.tick(500)
  await flushVue()
  assert.equal(unmounting.apiState.previewRequests.length, 0)
})

test('reopening the same cron and unmounting ignore old in-flight preview responses', async t => {
  mockTimeouts(t)
  const reopening = createTestHarness(t, {
    previewHandler: request => request.deferred.promise,
  })
  await openCron(reopening.page, '15 6 * * *')
  t.mock.timers.tick(400)
  await flushVue()
  const oldRequest = reopening.apiState.previewRequests[0]
  reopening.page.closeDialog()
  await openCron(reopening.page, '15 6 * * *')
  t.mock.timers.tick(400)
  await flushVue()
  const newRequest = reopening.apiState.previewRequests[1]

  oldRequest.deferred.resolve(previewResponse(['2026-10-20T09:00:00.000Z']))
  await flushVue()
  assert.equal(reopening.page.previewLoading.value, true)
  assert.deepEqual(snapshot(reopening.page.previewTimes.value), [])
  assert.equal(reopening.page.previewError.value, '')
  assert.equal(reopening.page.canSaveSchedule.value, false)

  newRequest.deferred.resolve(previewResponse(['2026-10-23T09:00:00.000Z']))
  await flushVue()
  assert.deepEqual(snapshot(reopening.page.previewTimes.value), ['2026-10-23T09:00:00.000Z'])
  assert.equal(reopening.page.previewMatches.value, true)

  const outcomes = [
    { settle: request => request.deferred.resolve(previewResponse(['2026-10-25T09:00:00.000Z'])) },
    { settle: request => request.deferred.reject(new Error('failure after unmount')) },
  ]
  for (const outcome of outcomes) {
    const harness = createTestHarness(t, {
      previewHandler: request => request.deferred.promise,
    })
    await openCron(harness.page)
    t.mock.timers.tick(400)
    await flushVue()
    const request = harness.apiState.previewRequests[0]
    harness.unmount()
    outcome.settle(request)
    await flushVue()

    assert.equal(harness.page.previewLoading.value, false)
    assert.equal(harness.page.previewError.value, '')
    assert.deepEqual(snapshot(harness.page.previewTimes.value), [])
    assert.equal(harness.page.previewMatches.value, false)
    assert.equal(harness.page.canSaveSchedule.value, false)
  }
})

test('manual cron preview clears debounce, reuses cached results, and can retry after failure', async t => {
  mockTimeouts(t)
  let previewCallCount = 0
  const harness = createTestHarness(t, {
    previewHandler: request => {
      previewCallCount += 1
      if (previewCallCount <= 2) return request.deferred.promise
      return previewResponse(['2026-10-26T09:00:00.000Z'])
    },
  })
  const { apiState, page } = harness
  await openCron(page)
  t.mock.timers.tick(200)
  const firstPreview = page.togglePreview()
  assert.equal(apiState.previewRequests.length, 1)
  assert.equal(page.previewLoading.value, true)
  assert.equal(page.previewExpanded.value, true)
  await page.togglePreview()
  assert.equal(apiState.previewRequests.length, 1)

  apiState.previewRequests[0].deferred.resolve(previewResponse(['2026-10-20T09:00:00.000Z']))
  await firstPreview
  await flushVue()
  assert.equal(page.previewMatches.value, true)
  t.mock.timers.tick(500)
  await flushVue()
  await page.togglePreview()
  await page.togglePreview()
  assert.equal(page.previewExpanded.value, true)
  assert.equal(apiState.previewRequests.length, 1)

  page.form.cron_expression = '30 7 * * *'
  await nextTick()
  t.mock.timers.tick(200)
  const failedPreview = page.togglePreview()
  assert.equal(apiState.previewRequests.length, 2)
  const failure = new Error('manual cron preview failed')
  apiState.previewRequests[1].deferred.reject(failure)
  await failedPreview
  await flushVue()
  assert.equal(page.previewError.value, failure.message)
  assert.equal(page.previewLoading.value, false)
  assert.equal(page.previewExpanded.value, true)
  assert.equal(page.canSaveSchedule.value, false)

  const retry = page.togglePreview()
  assert.equal(apiState.previewRequests.length, 3)
  await retry
  await flushVue()
  t.mock.timers.tick(500)
  await flushVue()
  assert.equal(apiState.previewRequests.length, 3)
  assert.equal(page.previewError.value, '')
  assert.equal(page.previewMatches.value, true)
  assert.equal(page.canSaveSchedule.value, true)
})

test('non-cron manual previews do not block saving and stale results after close are ignored', async t => {
  const harness = createTestHarness(t, {
    previewHandler: request => request.deferred.promise,
  })
  const { apiState, page } = harness
  page.showDialog('create')
  fillForm(page.form, { schedule_mode: 'interval', interval_seconds: 300 })
  await nextTick()
  const pendingPreview = page.togglePreview()
  assert.equal(apiState.previewRequests.length, 1)
  assert.equal(page.previewLoading.value, true)
  assert.equal(page.canSaveSchedule.value, true)
  await page.togglePreview()
  assert.equal(apiState.previewRequests.length, 1)
  await page.submitForm()
  assert.equal(apiState.createRequests.length, 1)

  apiState.previewRequests[0].deferred.resolve(previewResponse(['2026-10-20T09:00:00.000Z']))
  await pendingPreview
  await flushVue()
  assert.equal(page.previewLoading.value, false)
  assert.deepEqual(snapshot(page.previewTimes.value), [])
  assert.equal(page.previewMatches.value, false)
  assert.equal(page.previewError.value, '')

  page.showDialog('create')
  fillForm(page.form, { schedule_mode: 'interval', interval_seconds: 600 })
  await nextTick()
  const failedPreview = page.togglePreview()
  const failure = new Error('non-cron preview failed')
  apiState.previewRequests[1].deferred.reject(failure)
  await failedPreview
  await flushVue()
  assert.equal(page.previewError.value, failure.message)
  assert.equal(page.cronFieldError.value, '')
  assert.equal(page.canSaveSchedule.value, true)
  await page.submitForm()
  assert.equal(apiState.createRequests.length, 2)

  page.showDialog('create')
  fillForm(page.form, { schedule_mode: 'interval', interval_seconds: 900 })
  await nextTick()
  const lateFailure = page.togglePreview()
  await page.submitForm()
  apiState.previewRequests[2].deferred.reject(new Error('late non-cron failure'))
  await lateFailure
  await flushVue()
  assert.equal(apiState.createRequests.length, 3)
  assert.equal(page.previewLoading.value, false)
  assert.equal(page.previewError.value, '')
  assert.deepEqual(snapshot(page.previewTimes.value), [])
})

test('empty and missing cron run-time responses keep collapsed previews visibly invalid', async t => {
  mockTimeouts(t)
  const responses = new Map([
    ['15 6 * * *', previewResponse([])],
    ['30 6 * * *', { data: { data: {} } }],
  ])
  const harness = createTestHarness(t, {
    previewHandler: request => responses.get(request.payload.cron_expression),
  })
  const { apiState, page } = harness
  await openCron(page, '15 6 * * *')
  t.mock.timers.tick(400)
  await flushVue()

  assert.equal(apiState.previewRequests.length, 1)
  assert.equal(page.previewError.value, 'scheduledTasks.preview_failed')
  assert.equal(page.cronFieldError.value, 'scheduledTasks.preview_failed')
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.canSaveSchedule.value, false)
  await page.submitForm()
  assert.equal(apiState.createRequests.length, 0)
  assert.equal(page.scheduleValidationError.value, 'scheduledTasks.preview_failed')

  page.form.cron_expression = '30 6 * * *'
  await nextTick()
  t.mock.timers.tick(400)
  await flushVue()
  assert.equal(apiState.previewRequests.length, 2)
  assert.equal(page.previewError.value, 'scheduledTasks.preview_failed')
  assert.equal(page.cronFieldError.value, 'scheduledTasks.preview_failed')
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.canSaveSchedule.value, false)
  await page.submitForm()
  assert.equal(apiState.createRequests.length, 0)
  assert.equal(apiState.updateRequests.length, 0)
  assert.equal(page.scheduleValidationError.value, 'scheduledTasks.preview_failed')
})

test('invalid calendar rules clear old results without triggering automatic requests', async t => {
  const harness = createTestHarness(t)
  const { apiState, page } = harness
  page.showDialog('create')
  fillForm(page.form, { schedule_mode: 'interval', interval_seconds: 300 })
  await nextTick()
  await page.togglePreview()
  assert.equal(apiState.previewRequests.length, 1)
  assert.equal(page.previewMatches.value, true)

  page.form.schedule_mode = 'daily'
  page.form.time_of_day = '25:00'
  await nextTick()
  assert.deepEqual(snapshot(page.previewTimes.value), [])
  assert.equal(page.previewMatches.value, false)
  assert.equal(apiState.previewRequests.length, 1)
  await page.togglePreview()

  assert.equal(apiState.previewRequests.length, 1)
  assert.equal(page.scheduleValidationError.value, 'scheduledTasks.invalid_time')
  assert.equal(page.previewExpanded.value, false)
  assert.equal(page.canSaveSchedule.value, false)
  await page.submitForm()
  assert.equal(apiState.createRequests.length, 0)

  page.form.time_of_day = '09:30'
  page.form.timezone = 'Invalid/Timezone'
  await nextTick()
  await page.submitForm()
  assert.equal(page.scheduleValidationError.value, 'scheduledTasks.invalid_timezone')
  assert.equal(page.scheduleValidationField.value, 'timezone')
  assert.equal(page.cronFieldError.value, '')
  assert.equal(apiState.previewRequests.length, 1)
  assert.equal(apiState.createRequests.length, 0)
  assert.equal(apiState.updateRequests.length, 0)
})

test('create and edit cron submits wait for automatic preview while pending and in flight', async t => {
  mockTimeouts(t)
  const scenarios = [
    {
      open: page => openCron(page, '20 4 * * 1', 'Asia/Tokyo'),
      requestList: 'createRequests',
      previewPayload: {
        cron_expression: '20 4 * * 1',
        timezone: 'Asia/Tokyo',
        run_once: false,
      },
      expectedRequest: {
        payload: {
          name: 'Scheduled review',
          session_id: 'session-1',
          message: 'Review the latest changes',
          cron_expression: '20 4 * * 1',
          timezone: 'Asia/Tokyo',
          run_once: false,
        },
      },
    },
    {
      open: async page => {
        page.showDialog('edit', {
          id: 74,
          uid: 'owner-1',
          name: 'Existing cron',
          session_id: 'session-edit',
          message: 'Keep the edit',
          status: 'disabled',
          cron_expression: '25 8 * * 3#2',
          timezone: 'Europe/Paris',
        })
        await nextTick()
      },
      requestList: 'updateRequests',
      previewPayload: {
        cron_expression: '25 8 * * 3#2',
        timezone: 'Europe/Paris',
        run_once: false,
      },
      expectedRequest: {
        id: 74,
        payload: {
          name: 'Existing cron',
          session_id: 'session-edit',
          message: 'Keep the edit',
          cron_expression: '25 8 * * 3#2',
          timezone: 'Europe/Paris',
          run_once: false,
          status: 'disabled',
        },
      },
    },
  ]

  for (const scenario of scenarios) {
    const harness = createTestHarness(t, {
      previewHandler: request => request.deferred.promise,
    })
    const { apiState, page } = harness
    await scenario.open(page)
    assert.equal(page.form.schedule_mode, 'cron')
    t.mock.timers.tick(399)
    await flushVue()
    assert.equal(apiState.previewRequests.length, 0)
    assert.equal(page.canSaveSchedule.value, false)
    await page.submitForm()
    assert.equal(apiState.createRequests.length, 0)
    assert.equal(apiState.updateRequests.length, 0)

    t.mock.timers.tick(1)
    await flushVue()
    assert.equal(apiState.previewRequests.length, 1)
    assert.deepEqual(snapshot(apiState.previewRequests[0].payload), scenario.previewPayload)
    assert.equal(page.previewLoading.value, true)
    await page.submitForm()
    assert.equal(apiState.createRequests.length, 0)
    assert.equal(apiState.updateRequests.length, 0)

    apiState.previewRequests[0].deferred.resolve(previewResponse(['2026-10-30T09:00:00.000Z']))
    await flushVue()
    assert.equal(page.previewExpanded.value, false)
    assert.equal(page.previewMatches.value, true)
    assert.equal(page.canSaveSchedule.value, true)
    await page.submitForm()

    assert.equal(apiState[scenario.requestList].length, 1)
    assert.deepEqual(snapshot(apiState[scenario.requestList][0]), scenario.expectedRequest)
  }
})
