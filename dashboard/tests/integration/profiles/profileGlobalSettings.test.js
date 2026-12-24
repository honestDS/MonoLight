import assert from 'node:assert/strict'
import test from 'node:test'
import {
  createHarness,
  dataResponse,
  flush,
  normalize,
} from './profilePermissionsHarness.js'

test('unknown and ordinary users never request or mutate global settings', async t => {
  for (const scenario of [
    { name: 'unknown', options: {} },
    { name: 'ordinary', options: { superuser: false, currentUid: 'user-a' } },
  ]) {
    const harness = await createHarness(t, scenario.options)
    const settingsBefore = normalize(harness.module.systemSettings)
    const dialogBefore = harness.module.settingsDialogVisible.value
    const submittingBefore = harness.module.settingsSubmitting.value

    assert.equal(harness.module.systemSettings.log_redaction_enabled, false, scenario.name)
    assert.equal(harness.module.systemSettings.show_error_details, true, scenario.name)
    for (const callback of harness.mountedCallbacks) callback()
    await flush()
    harness.module.handleRefresh()
    await flush()
    assert.equal(await harness.module.loadSystemSettings(), false, scenario.name)
    await harness.module.showSystemSettingsDialog()
    await harness.module.saveSystemSettings()
    await flush()

    assert.equal(harness.api.systemSettings.length, 0, scenario.name)
    assert.equal(harness.api.systemSettingsUpdates.length, 0, scenario.name)
    assert.deepEqual(normalize(harness.module.systemSettings), settingsBefore, scenario.name)
    assert.equal(harness.module.settingsDialogVisible.value, dialogBefore, scenario.name)
    assert.equal(harness.module.settingsSubmitting.value, submittingBefore, scenario.name)
    assert.deepEqual(harness.messages.filter(message => message.type === 'error'), [], scenario.name)
  }
})

test('superuser can load, open, and save global settings', async t => {
  const loadedSettings = {
    log_locale: 'en',
    log_retention_days: 30,
    log_max_entries: 50000,
    temp_dir_max_size_mb: 4096,
    llm_request_max_size_mb: 128,
    audit_retention_days: 180,
    audit_report_email: 'ops@example.com',
    agent_work_max_concurrency: 12,
    subagent_retention_limit: 200,
    log_redaction_enabled: true,
    show_error_details: true,
    custom_error_message: 'Configured custom error',
  }
  const harness = await createHarness(t, {
    superuser: true,
    systemSettingsRequest: () => Promise.resolve(dataResponse(loadedSettings)),
    systemSettingsUpdate: payload => dataResponse({
      ...payload,
      audit_report_email: 'saved@example.com',
    }),
  })

  assert.equal(harness.module.systemSettings.log_redaction_enabled, false)
  assert.equal(harness.module.systemSettings.show_error_details, true)
  assert.equal(harness.module.systemSettings.custom_error_message, '')
  assert.equal(harness.module.systemSettings.log_retention_days, 7)
  assert.equal(harness.module.systemSettings.log_max_entries, 100000)
  assert.equal(harness.module.systemSettings.subagent_retention_limit, 100)
  assert.equal(await harness.module.loadSystemSettings(), true)
  assert.equal(harness.api.systemSettings.length, 1)
  assert.deepEqual(normalize(harness.module.systemSettings), loadedSettings)
  assert.equal(harness.module.systemSettings.log_retention_days, 30)
  assert.equal(harness.module.systemSettings.log_max_entries, 50000)
  assert.equal(harness.module.systemSettings.agent_work_max_concurrency, 12)
  assert.equal(harness.module.systemSettings.subagent_retention_limit, 200)
  assert.equal(typeof harness.module.systemSettings.log_redaction_enabled, 'boolean')
  assert.equal(harness.module.systemSettings.show_error_details, true)
  assert.equal(harness.module.systemSettings.custom_error_message, 'Configured custom error')

  await harness.module.showSystemSettingsDialog()
  assert.equal(harness.api.systemSettings.length, 2)
  assert.equal(harness.module.settingsDialogVisible.value, true)
  assert.equal(harness.module.systemSettings.log_redaction_enabled, true)
  assert.equal(harness.module.systemSettings.show_error_details, true)
  assert.equal(harness.module.systemSettings.custom_error_message, 'Configured custom error')
  assert.equal(harness.module.systemSettings.log_retention_days, 30)
  assert.equal(harness.module.systemSettings.log_max_entries, 50000)
  assert.equal(harness.module.systemSettings.subagent_retention_limit, 200)

  harness.module.systemSettings.audit_retention_days = 365
  harness.module.systemSettings.log_retention_days = 45
  harness.module.systemSettings.log_max_entries = 250000
  harness.module.systemSettings.llm_request_max_size_mb = 256
  harness.module.systemSettings.agent_work_max_concurrency = 6
  harness.module.systemSettings.subagent_retention_limit = 300
  harness.module.systemSettings.log_redaction_enabled = false
  harness.module.systemSettings.show_error_details = false
  harness.module.systemSettings.custom_error_message = '请稍后重试\n联系管理员'
  const expectedPayload = normalize(harness.module.systemSettings)
  assert.equal(expectedPayload.log_retention_days, 45)
  assert.equal(expectedPayload.log_max_entries, 250000)
  assert.equal(Number.isInteger(expectedPayload.subagent_retention_limit), true)
  assert.equal(expectedPayload.subagent_retention_limit, 300)
  assert.equal(typeof expectedPayload.log_redaction_enabled, 'boolean')
  assert.equal(expectedPayload.log_redaction_enabled, false)
  assert.equal(expectedPayload.show_error_details, false)
  assert.equal(expectedPayload.custom_error_message, '请稍后重试\n联系管理员')
  await harness.module.saveSystemSettings()

  assert.deepEqual(harness.api.systemSettingsUpdates, [expectedPayload])
  assert.equal(harness.api.systemSettingsUpdates[0].log_retention_days, 45)
  assert.equal(harness.api.systemSettingsUpdates[0].log_max_entries, 250000)
  assert.equal(harness.api.systemSettingsUpdates[0].llm_request_max_size_mb, 256)
  assert.equal(harness.api.systemSettingsUpdates[0].agent_work_max_concurrency, 6)
  assert.equal(Number.isInteger(harness.api.systemSettingsUpdates[0].subagent_retention_limit), true)
  assert.equal(harness.api.systemSettingsUpdates[0].subagent_retention_limit, 300)
  assert.equal('session_reply_max_concurrency' in harness.api.systemSettingsUpdates[0], false)
  assert.equal(typeof harness.api.systemSettingsUpdates[0].log_redaction_enabled, 'boolean')
  assert.equal(harness.api.systemSettingsUpdates[0].log_redaction_enabled, false)
  assert.equal(harness.api.systemSettingsUpdates[0].show_error_details, false)
  assert.equal(harness.api.systemSettingsUpdates[0].custom_error_message, '请稍后重试\n联系管理员')
  assert.deepEqual(normalize(harness.module.systemSettings), {
    ...expectedPayload,
    audit_report_email: 'saved@example.com',
  })
  assert.equal(harness.module.systemSettings.log_retention_days, 45)
  assert.equal(harness.module.systemSettings.log_max_entries, 250000)
  assert.equal(harness.module.systemSettings.llm_request_max_size_mb, 256)
  assert.equal(harness.module.systemSettings.agent_work_max_concurrency, 6)
  assert.equal(harness.module.systemSettings.subagent_retention_limit, 300)
  assert.equal(harness.module.systemSettings.log_redaction_enabled, false)
  assert.equal(typeof harness.module.systemSettings.log_redaction_enabled, 'boolean')
  assert.equal(harness.module.systemSettings.show_error_details, false)
  assert.equal(harness.module.systemSettings.custom_error_message, '请稍后重试\n联系管理员')
  assert.equal(harness.module.settingsDialogVisible.value, false)
  assert.equal(harness.module.settingsSubmitting.value, false)

  await harness.module.showSystemSettingsDialog()
  assert.equal(harness.api.systemSettings.length, 3)
  assert.equal(harness.module.systemSettings.log_redaction_enabled, true)
  assert.equal(harness.module.systemSettings.show_error_details, true)
  assert.equal(harness.module.systemSettings.custom_error_message, 'Configured custom error')
  assert.equal(harness.module.systemSettings.log_retention_days, 30)
  assert.equal(harness.module.systemSettings.log_max_entries, 50000)
  assert.equal(harness.module.systemSettings.subagent_retention_limit, 200)
  harness.module.systemSettings.log_redaction_enabled = false
  harness.module.systemSettings.custom_error_message = '请稍后重试'
  await harness.module.saveSystemSettings()

  assert.equal(harness.api.systemSettingsUpdates.length, 2)
  assert.equal(harness.api.systemSettingsUpdates[1].log_retention_days, 30)
  assert.equal(harness.api.systemSettingsUpdates[1].log_max_entries, 50000)
  assert.equal(typeof harness.api.systemSettingsUpdates[1].log_redaction_enabled, 'boolean')
  assert.equal(harness.api.systemSettingsUpdates[1].log_redaction_enabled, false)
  assert.equal(harness.api.systemSettingsUpdates[1].show_error_details, true)
  assert.equal(harness.api.systemSettingsUpdates[1].custom_error_message, '请稍后重试')
  assert.equal(harness.module.systemSettings.log_redaction_enabled, false)
  assert.equal(typeof harness.module.systemSettings.log_redaction_enabled, 'boolean')
  assert.equal(harness.module.systemSettings.show_error_details, true)
  assert.equal(harness.module.systemSettings.custom_error_message, '请稍后重试')
})

test('legacy global settings responses preserve the default request size across reloads and save', async t => {
  const legacySettings = {
    log_locale: 'en',
    temp_dir_max_size_mb: 4096,
    audit_retention_days: 180,
    audit_report_email: 'ops@example.com',
    agent_work_max_concurrency: 12,
  }
  const harness = await createHarness(t, {
    superuser: true,
    systemSettingsRequest: () => Promise.resolve(dataResponse(legacySettings)),
  })

  assert.equal(harness.module.systemSettings.log_redaction_enabled, false)
  assert.equal(await harness.module.loadSystemSettings(), true)
  assert.equal(harness.module.systemSettings.llm_request_max_size_mb, 32)
  assert.equal(harness.module.systemSettings.log_redaction_enabled, false)

  assert.equal(await harness.module.loadSystemSettings(), true)
  assert.equal(harness.module.systemSettings.llm_request_max_size_mb, 32)
  assert.equal(harness.module.systemSettings.log_redaction_enabled, false)

  await harness.module.showSystemSettingsDialog()
  assert.equal(harness.module.systemSettings.llm_request_max_size_mb, 32)
  assert.equal(harness.module.systemSettings.log_redaction_enabled, false)
  harness.module.systemSettings.custom_error_message = 'User supplied custom error'

  await harness.module.saveSystemSettings()

  assert.equal(harness.api.systemSettingsUpdates[0].llm_request_max_size_mb, 32)
  assert.equal(harness.api.systemSettingsUpdates[0].custom_error_message, 'User supplied custom error')
  assert.notEqual(harness.api.systemSettingsUpdates[0].llm_request_max_size_mb, undefined)
  assert.equal(typeof harness.api.systemSettingsUpdates[0].log_redaction_enabled, 'boolean')
  assert.equal(harness.api.systemSettingsUpdates[0].log_redaction_enabled, false)
  assert.equal(harness.module.systemSettings.llm_request_max_size_mb, 32)
  assert.equal(harness.module.systemSettings.log_redaction_enabled, false)
})

test('custom global error message is required only when error details are hidden and saved exactly as entered', async t => {
  for (const customErrorMessage of ['', ' \t\n ', '\u3000']) {
    const harness = await createHarness(t, { superuser: true })
    await harness.module.showSystemSettingsDialog()
    assert.equal(harness.module.settingsDialogVisible.value, true)
    assert.equal(harness.module.systemSettings.custom_error_message, 'Configured custom error')

    harness.module.systemSettings.show_error_details = false
    harness.module.systemSettings.custom_error_message = customErrorMessage
    await harness.module.saveSystemSettings()

    assert.equal(harness.api.systemSettingsUpdates.length, 0)
    assert.equal(harness.module.settingsDialogVisible.value, true)
    assert.equal(harness.module.settingsSubmitting.value, false)
    assert.equal(harness.module.customErrorMessageInvalid.value, true)
    assert.equal(harness.module.systemSettings.custom_error_message, customErrorMessage)
    assert.deepEqual(harness.messages.filter(message => message.type === 'error').map(message => message.args[0]), [
      'profiles.custom_error_message_required',
    ])

    harness.module.systemSettings.show_error_details = true
    assert.equal(harness.module.customErrorMessageInvalid.value, false)
    assert.equal(harness.module.systemSettings.custom_error_message, customErrorMessage)
    assert.equal(harness.api.systemSettingsUpdates.length, 0)
    harness.module.systemSettings.show_error_details = false
    assert.equal(harness.module.customErrorMessageInvalid.value, true)
    assert.equal(harness.module.systemSettings.custom_error_message, customErrorMessage)
    assert.equal(harness.api.systemSettingsUpdates.length, 0)

    const enteredMessage = 'ERR_GENERIC_ERROR\n{value}'
    harness.module.systemSettings.custom_error_message = enteredMessage
    await harness.module.saveSystemSettings()

    assert.equal(harness.api.systemSettingsUpdates.length, 1)
    assert.equal(harness.api.systemSettingsUpdates[0].show_error_details, false)
    assert.equal(harness.api.systemSettingsUpdates[0].custom_error_message, enteredMessage)
    assert.equal(harness.module.systemSettings.custom_error_message, enteredMessage)
    assert.equal(harness.module.customErrorMessageInvalid.value, false)
    assert.equal(harness.module.settingsDialogVisible.value, false)
    assert.equal(harness.module.settingsSubmitting.value, false)
  }
})

test('blank custom global error messages are saved as empty when error details are shown', async t => {
  for (const customErrorMessage of ['', ' \t\n ', '\u3000']) {
    for (const storedMessage of ['', 'Configured custom error']) {
      let savedSettings = {
        show_error_details: false,
        custom_error_message: storedMessage,
      }
      let expectedSubmittedMessage = customErrorMessage
      let expectedShowErrorDetails = true
      const harness = await createHarness(t, {
        superuser: true,
        systemSettingsRequest: () => Promise.resolve(dataResponse(savedSettings)),
        systemSettingsUpdate: payload => {
          assert.equal(Object.hasOwn(payload, 'custom_error_message'), true)
          assert.equal(payload.custom_error_message, expectedSubmittedMessage)
          assert.equal(payload.show_error_details, expectedShowErrorDetails)
          savedSettings = {
            ...payload,
            custom_error_message: payload.custom_error_message.trim(),
          }
          return dataResponse(savedSettings)
        },
      })

      await harness.module.showSystemSettingsDialog()
      assert.equal(harness.api.systemSettings.length, 1)
      assert.equal(harness.module.settingsDialogVisible.value, true)
      assert.equal(harness.module.systemSettings.custom_error_message, storedMessage)
      harness.module.systemSettings.show_error_details = true
      harness.module.systemSettings.custom_error_message = customErrorMessage
      harness.module.systemSettings.llm_request_max_size_mb = 256
      harness.module.systemSettings.log_retention_days = 14
      harness.module.systemSettings.log_max_entries = 200000
      const expectedPayload = normalize(harness.module.systemSettings)
      await harness.module.saveSystemSettings()

      assert.equal(harness.module.customErrorMessageInvalid.value, false)
      assert.equal(harness.api.systemSettingsUpdates.length, 1)
      assert.equal(Object.hasOwn(harness.api.systemSettingsUpdates[0], 'custom_error_message'), true)
      assert.deepEqual(harness.api.systemSettingsUpdates[0], expectedPayload)
      assert.equal(harness.api.systemSettingsUpdates[0].custom_error_message, customErrorMessage)
      assert.equal(harness.api.systemSettingsUpdates[0].show_error_details, true)
      assert.equal(harness.api.systemSettingsUpdates[0].llm_request_max_size_mb, 256)
      assert.equal(harness.api.systemSettingsUpdates[0].log_retention_days, 14)
      assert.equal(harness.api.systemSettingsUpdates[0].log_max_entries, 200000)
      assert.deepEqual(normalize(harness.module.systemSettings), {
        ...expectedPayload,
        custom_error_message: '',
      })
      assert.equal(savedSettings.custom_error_message, '')
      assert.deepEqual(harness.messages.filter(message => message.type === 'error'), [])
      assert.equal(harness.module.settingsDialogVisible.value, false)
      assert.equal(harness.module.settingsSubmitting.value, false)

      await harness.module.showSystemSettingsDialog()
      assert.equal(harness.api.systemSettings.length, 2)
      assert.equal(harness.module.settingsDialogVisible.value, true)
      assert.equal(harness.module.systemSettings.custom_error_message, '')
      assert.equal(harness.module.systemSettings.show_error_details, true)

      expectedSubmittedMessage = ''
      const repeatedPayload = normalize(harness.module.systemSettings)
      await harness.module.saveSystemSettings()

      assert.equal(harness.api.systemSettingsUpdates.length, 2)
      assert.equal(Object.hasOwn(harness.api.systemSettingsUpdates[1], 'custom_error_message'), true)
      assert.deepEqual(harness.api.systemSettingsUpdates[1], repeatedPayload)
      assert.equal(harness.api.systemSettingsUpdates[1].custom_error_message, '')
      assert.equal(harness.api.systemSettingsUpdates[1].show_error_details, true)
      assert.equal(savedSettings.custom_error_message, '')
      assert.equal(harness.module.systemSettings.custom_error_message, '')
      assert.deepEqual(harness.messages.filter(message => message.type === 'error'), [])
      assert.equal(harness.module.settingsDialogVisible.value, false)
      assert.equal(harness.module.settingsSubmitting.value, false)

      await harness.module.showSystemSettingsDialog()
      assert.equal(harness.api.systemSettings.length, 3)
      assert.equal(harness.module.systemSettings.custom_error_message, '')
      assert.equal(harness.module.systemSettings.show_error_details, true)
      harness.module.systemSettings.show_error_details = false
      assert.equal(harness.module.customErrorMessageInvalid.value, true)
      const updateCountBeforeInvalidSave = harness.api.systemSettingsUpdates.length
      await harness.module.saveSystemSettings()

      assert.equal(harness.api.systemSettingsUpdates.length, updateCountBeforeInvalidSave)
      assert.equal(harness.module.settingsDialogVisible.value, true)
      assert.equal(harness.module.settingsSubmitting.value, false)
      assert.equal(harness.module.customErrorMessageInvalid.value, true)
      assert.deepEqual(harness.messages.filter(message => message.type === 'error').map(message => message.args[0]), [
        'profiles.custom_error_message_required',
      ])

      const enteredMessage = ' New custom error\n{value} '
      expectedSubmittedMessage = enteredMessage
      expectedShowErrorDetails = false
      harness.module.systemSettings.custom_error_message = enteredMessage
      assert.equal(harness.module.customErrorMessageInvalid.value, false)
      await harness.module.saveSystemSettings()

      assert.equal(harness.api.systemSettingsUpdates.length, updateCountBeforeInvalidSave + 1)
      assert.equal(Object.hasOwn(harness.api.systemSettingsUpdates[2], 'custom_error_message'), true)
      assert.equal(harness.api.systemSettingsUpdates[2].custom_error_message, enteredMessage)
      assert.equal(harness.api.systemSettingsUpdates[2].show_error_details, false)
      assert.equal(savedSettings.custom_error_message, enteredMessage.trim())
      assert.equal(harness.module.systemSettings.custom_error_message, enteredMessage.trim())
      assert.equal(harness.module.customErrorMessageInvalid.value, false)
      assert.equal(harness.module.settingsDialogVisible.value, false)
      assert.equal(harness.module.settingsSubmitting.value, false)
      assert.deepEqual(harness.messages.filter(message => message.type === 'error').map(message => message.args[0]), [
        'profiles.custom_error_message_required',
      ])
    }
  }
})

test('failed global settings load does not open the dialog', async t => {
  const harness = await createHarness(t, {
    superuser: true,
    systemSettingsRequest: () => Promise.reject(new Error('settings load failed')),
  })
  const settingsBefore = normalize(harness.module.systemSettings)

  await harness.module.showSystemSettingsDialog()

  assert.equal(harness.api.systemSettings.length, 1)
  assert.equal(harness.module.settingsDialogVisible.value, false)
  assert.deepEqual(normalize(harness.module.systemSettings), settingsBefore)
  assert.equal(harness.module.settingsSubmitting.value, false)
  assert.deepEqual(harness.messages.filter(message => message.type === 'error').map(message => message.args[0]), [
    'settings load failed',
  ])
})

test('failed global settings save preserves the request size and dialog state', async t => {
  const harness = await createHarness(t, {
    superuser: true,
    systemSettingsUpdate: () => Promise.reject(new Error('settings save failed')),
  })

  await harness.module.showSystemSettingsDialog()
  harness.module.systemSettings.llm_request_max_size_mb = 256
  harness.module.systemSettings.log_retention_days = 14
  harness.module.systemSettings.log_max_entries = 200000
  harness.module.systemSettings.log_redaction_enabled = true
  harness.module.systemSettings.show_error_details = false
  harness.module.systemSettings.custom_error_message = '请稍后重试\n联系管理员'
  harness.module.systemSettings.subagent_retention_limit = 400
  await harness.module.saveSystemSettings()

  assert.equal(harness.api.systemSettingsUpdates.length, 1)
  assert.equal(Number.isInteger(harness.api.systemSettingsUpdates[0].subagent_retention_limit), true)
  assert.equal(harness.api.systemSettingsUpdates[0].subagent_retention_limit, 400)
  assert.equal(harness.module.systemSettings.llm_request_max_size_mb, 256)
  assert.equal(harness.module.systemSettings.log_retention_days, 14)
  assert.equal(harness.module.systemSettings.log_max_entries, 200000)
  assert.equal(harness.module.systemSettings.log_redaction_enabled, true)
  assert.equal(typeof harness.module.systemSettings.log_redaction_enabled, 'boolean')
  assert.equal(harness.module.systemSettings.show_error_details, false)
  assert.equal(harness.module.systemSettings.custom_error_message, '请稍后重试\n联系管理员')
  assert.equal(harness.module.systemSettings.subagent_retention_limit, 400)
  assert.equal(harness.module.settingsDialogVisible.value, true)
  assert.equal(harness.module.settingsSubmitting.value, false)
  assert.deepEqual(harness.messages.filter(message => message.type === 'error').map(message => message.args[0]), [
    'settings save failed',
  ])
})

test('clearing permissions ignores late global settings responses', async t => {
  let resolveSettingsRequest
  const settingsRequest = new Promise(resolve => {
    resolveSettingsRequest = resolve
  })
  const loadHarness = await createHarness(t, {
    superuser: true,
    systemSettingsRequest: () => settingsRequest,
  })
  const settingsBeforeLoad = normalize(loadHarness.module.systemSettings)
  const opening = loadHarness.module.showSystemSettingsDialog()
  assert.equal(loadHarness.api.systemSettings.length, 1)

  loadHarness.permissionsStore.clear()
  resolveSettingsRequest(dataResponse({
    log_locale: 'late',
    temp_dir_max_size_mb: 8192,
    audit_retention_days: 365,
    audit_report_email: 'late@example.com',
    agent_work_max_concurrency: 32,
  }))
  await opening
  await flush()

  assert.deepEqual(normalize(loadHarness.module.systemSettings), settingsBeforeLoad)
  assert.equal(loadHarness.module.settingsDialogVisible.value, false)
  assert.equal(loadHarness.module.settingsSubmitting.value, false)
  assert.deepEqual(loadHarness.messages, [])

  let resolveSettingsUpdate
  const settingsUpdate = new Promise(resolve => {
    resolveSettingsUpdate = resolve
  })
  const saveHarness = await createHarness(t, {
    superuser: true,
    systemSettingsUpdate: () => settingsUpdate,
  })
  await saveHarness.module.showSystemSettingsDialog()
  saveHarness.module.systemSettings.log_locale = 'pending'
  const settingsBeforeSave = normalize(saveHarness.module.systemSettings)
  const saving = saveHarness.module.saveSystemSettings()
  assert.equal(saveHarness.module.settingsSubmitting.value, true)

  saveHarness.permissionsStore.clear()
  resolveSettingsUpdate(dataResponse({
    ...settingsBeforeSave,
    log_locale: 'late-save',
  }))
  await saving
  await flush()

  assert.deepEqual(saveHarness.api.systemSettingsUpdates, [settingsBeforeSave])
  assert.deepEqual(normalize(saveHarness.module.systemSettings), settingsBeforeSave)
  assert.equal(saveHarness.module.settingsDialogVisible.value, true)
  assert.equal(saveHarness.module.settingsSubmitting.value, false)
  assert.deepEqual(saveHarness.messages, [])
})
