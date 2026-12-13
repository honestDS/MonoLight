import assert from 'node:assert/strict'
import test from 'node:test'

import { createSessionActivityController } from '../../../src/composables/chat/sessionActivity.js'
import { createHarness, createSession } from '../../chatDraftHarness.js'
import { useChatMessagePresentation } from './recoveredPresentationHarness.js'

const SESSION_ID = 'A'
const WORK_ID = 'activity-work'
const REQUEST_ID = 'activity-request'

const phaseTextKeys = {
  thinking: 'chat.thinking_in_progress',
  tools: 'chat.tools_in_progress',
  subagents: 'chat.subagents_in_progress',
  context_summary: 'chat.context_summarizing'
}

const makeReplyActivity = (phase, eventSequenceNo, workId = WORK_ID, workSequenceNo = 1) => ({
  phase,
  work_id: workId,
  work_sequence_no: workSequenceNo,
  event_sequence_no: eventSequenceNo,
  revision: `2026-12-14T03:00:00.${String(eventSequenceNo).padStart(6, '0')}`
})

const createPresentation = chat => useChatMessagePresentation({
  props: {
    get messages() {
      return chat.messages.value
    },
    get currentSessionShowReasoning() {
      return chat.currentSessionShowReasoning.value
    },
    get historyLoading() {
      return chat.historyLoading.value
    },
    get replyRunning() {
      return chat.isReplyRunning.value
    },
    get replyActivity() {
      return chat.replyActivity.value
    },
    get contextSummarizing() {
      return chat.isContextSummarizing.value
    }
  },
  t: key => key
})

const assertNotice = (presentation, phase) => {
  const notice = presentation.activityNotice.value
  if (phase === null) {
    assert.equal(notice, null)
    return
  }
  assert.equal(notice?.type, phase)
  assert.equal(notice?.text, phaseTextKeys[phase])
}

const receiveWs = async (harness, event) => {
  harness.receiveWs(event)
  await harness.flush()
}

const updateApiSessionActivity = (harness, activity, isReplyRunning) => {
  const session = harness.sessions.find(item => item.session_id === SESSION_ID)
  assert.ok(session)
  session.reply_activity = activity
  session.is_reply_running = isReplyRunning
}

const receivePhase = async (harness, presentation, event) => {
  harness.receiveWs(event)
  assertNotice(presentation, event.reply_activity.phase)
  updateApiSessionActivity(harness, event.reply_activity, true)
  await harness.flush()
}

const createReplyActivityEvent = (type, phase, eventSequenceNo) => ({
  type,
  session_id: SESSION_ID,
  request_id: REQUEST_ID,
  request_ids: [REQUEST_ID],
  work_id: WORK_ID,
  work_sequence_no: 1,
  event_sequence_no: eventSequenceNo,
  reply_activity: makeReplyActivity(phase, eventSequenceNo)
})

const createContextSummaryEvent = (type, phase, eventSequenceNo) => ({
  type,
  session_id: SESSION_ID,
  request_id: REQUEST_ID,
  request_ids: [REQUEST_ID],
  work_id: WORK_ID,
  work_sequence_no: 1,
  event_sequence_no: eventSequenceNo,
  reply_activity: makeReplyActivity(phase, eventSequenceNo)
})

const createDeferred = () => {
  let resolve
  const promise = new Promise(resolvePromise => {
    resolve = resolvePromise
  })
  return { promise, resolve }
}

test('WebSocket reply activity drives the notice independently of visible tool and thinking messages', async t => {
  for (const terminalType of ['done', 'cancelled']) {
    await t.test(`${terminalType} ends the notice without reviving old activity`, async nested => {
      const harness = await createHarness(nested, {
        sessions: [createSession(SESSION_ID, {
          source: 'ws',
          show_tool_calls: false
        })],
        initialRoute: { path: '/', query: { session_id: SESSION_ID } }
      })
      await harness.flush()

      const presentation = createPresentation(harness.chat)
      assertNotice(presentation, null)

      await receivePhase(
        harness,
        presentation,
        createReplyActivityEvent('reply_activity', 'thinking', 1)
      )

      await receiveWs(harness, {
        type: 'agent_loop_start',
        session_id: SESSION_ID,
        request_id: REQUEST_ID,
        request_ids: [REQUEST_ID],
        work_id: WORK_ID,
        work_sequence_no: 1,
        response_id: 'activity-response',
        turn: 1,
        event_sequence_no: 2
      })
      assert.equal(harness.chat.messages.value.some(message => message.role === 'thinking'), true)

      await receiveWs(harness, {
        type: 'agent_loop_output',
        session_id: SESSION_ID,
        request_id: REQUEST_ID,
        work_id: WORK_ID,
        work_sequence_no: 1,
        response_id: 'activity-response',
        event_sequence_no: 3
      })
      assert.equal(harness.chat.messages.value.some(message => message.role === 'thinking'), false)
      assertNotice(presentation, 'thinking')

      await receiveWs(harness, {
        type: 'content',
        session_id: SESSION_ID,
        request_id: REQUEST_ID,
        work_id: WORK_ID,
        work_sequence_no: 1,
        response_id: 'activity-response',
        turn: 1,
        content: '正文在隐藏工具详情的会话中不可见',
        event_sequence_no: 4
      })
      assertNotice(presentation, 'thinking')

      await receivePhase(
        harness,
        presentation,
        createReplyActivityEvent('reply_activity', 'tools', 5)
      )

      const activity = makeReplyActivity('subagents', 6)
      await receivePhase(harness, presentation, {
        type: 'work_suspended',
        session_id: SESSION_ID,
        request_id: REQUEST_ID,
        request_ids: [REQUEST_ID],
        work_id: WORK_ID,
        work_sequence_no: 1,
        event_sequence_no: 6,
        reply_activity: activity
      })

      await receivePhase(
        harness,
        presentation,
        createReplyActivityEvent('reply_activity', 'thinking', 7)
      )

      await receivePhase(
        harness,
        presentation,
        createContextSummaryEvent('context_summary_start', 'context_summary', 8)
      )

      await receivePhase(
        harness,
        presentation,
        createContextSummaryEvent('context_summary_end', 'thinking', 9)
      )

      const terminalEvent = {
        type: terminalType,
        session_id: SESSION_ID,
        request_id: REQUEST_ID,
        request_ids: [REQUEST_ID],
        work_id: WORK_ID,
        work_sequence_no: 1,
        event_sequence_no: 10
      }
      if (terminalType === 'done') {
        terminalEvent.response = {
          choices: [{ message: { role: 'assistant', content: '完成' }, finish_reason: 'stop' }],
          work_id: WORK_ID
        }
      }
      harness.receiveWs(terminalEvent)
      assertNotice(presentation, null)
      assert.equal(harness.chat.replyActivity.value?.phase, null)

      const finishedActivity = { ...makeReplyActivity(null, 10), finished: true }
      updateApiSessionActivity(harness, finishedActivity, false)
      await receiveWs(harness, { type: 'resume_complete', session_id: SESSION_ID })
      assert.equal(harness.chat.isReplyRunning.value, false)

      await receiveWs(harness, createReplyActivityEvent('reply_activity', 'tools', 5))
      assertNotice(presentation, null)
      assert.equal(harness.chat.replyActivity.value?.phase, null)
    })
  }
})

test('HTTP and WebSocket sessions restore persisted activity on first entry and return navigation', async t => {
  const phases = ['tools', 'subagents', 'context_summary']
  for (const source of ['http', 'ws']) {
    for (const [phaseIndex, phase] of phases.entries()) {
      await t.test(`${source} restores ${phase}`, async nested => {
        const otherPhase = phases[(phaseIndex + 1) % phases.length]
        const harness = await createHarness(nested, {
          sessions: [
            createSession('A', {
              source,
              is_reply_running: true,
              reply_activity: makeReplyActivity(phase, 20 + phaseIndex, 'work-A')
            }),
            createSession('B', {
              source,
              is_reply_running: true,
              reply_activity: makeReplyActivity(otherPhase, 30 + phaseIndex, 'work-B')
            })
          ],
          initialRoute: { path: '/', query: { session_id: 'A' } }
        })
        await harness.flush()

        const presentation = createPresentation(harness.chat)
        assertNotice(presentation, phase)
        assert.equal(harness.chat.messages.value.some(message => message.role === 'thinking'), false)

        const sessionB = harness.chat.sessions.value.find(session => session.session_id === 'B')
        harness.module.handleSelectSession(sessionB)
        await harness.flush()
        assertNotice(presentation, otherPhase)
        assert.equal(harness.chat.messages.value.some(message => message.role === 'thinking'), false)

        const sessionA = harness.chat.sessions.value.find(session => session.session_id === 'A')
        harness.module.handleSelectSession(sessionA)
        await harness.flush()
        assertNotice(presentation, phase)
        assert.equal(harness.chat.messages.value.some(message => message.role === 'thinking'), false)
      })
    }
  }
})

test('older HTTP activity snapshots preserve a newer live phase and reply-running state', async t => {
  let sessions = [createSession(SESSION_ID, {
    source: 'http',
    is_reply_running: true,
    reply_activity: makeReplyActivity('tools', 42)
  })]
  let sequence = 0
  const controller = createSessionActivityController({
    fetchSessions: async () => sessions,
    fetchActivity: async () => [{
      session_id: SESSION_ID,
      source: 'http',
      is_reply_running: false,
      reply_activity: makeReplyActivity('thinking', 41)
    }],
    nextSequence: () => ++sequence,
    getActivitySequence: () => ++sequence,
    getSessions: () => sessions,
    setSessions: value => {
      sessions = value
    },
    getCurrentSessionId: () => null
  })
  t.after(() => controller.dispose())

  await controller.refreshActivity()

  assert.equal(sessions[0].reply_activity.phase, 'tools')
  assert.equal(sessions[0].reply_activity.event_sequence_no, 42)
  assert.equal(sessions[0].is_reply_running, true)
})

test('a late full HTTP snapshot does not replace a newer live activity phase', async t => {
  const firstSnapshot = createDeferred()
  const secondSnapshot = createDeferred()
  const secondFetchStarted = createDeferred()
  const oldSnapshot = createSession(SESSION_ID, {
    source: 'http',
    is_reply_running: false,
    reply_activity: makeReplyActivity('thinking', 41)
  })
  const latestActivity = {
    session_id: SESSION_ID,
    source: 'http',
    is_reply_running: true,
    reply_activity: makeReplyActivity('tools', 42)
  }
  let sessions = [createSession(SESSION_ID, {
    source: 'http',
    is_reply_running: false,
    reply_activity: makeReplyActivity('thinking', 41)
  })]
  let sequence = 0
  let fetchCount = 0
  const controller = createSessionActivityController({
    fetchSessions: () => {
      fetchCount += 1
      if (fetchCount === 2) secondFetchStarted.resolve()
      return fetchCount === 1 ? firstSnapshot.promise : secondSnapshot.promise
    },
    fetchActivity: async () => [latestActivity],
    nextSequence: () => ++sequence,
    getActivitySequence: () => ++sequence,
    getSessions: () => sessions,
    setSessions: value => {
      sessions = value
    },
    getCurrentSessionId: () => SESSION_ID
  })
  t.after(() => controller.dispose())

  const refresh = controller.refreshSessions()
  await controller.refreshActivity()
  assert.equal(sessions[0].reply_activity.phase, 'tools')

  firstSnapshot.resolve([oldSnapshot])
  await secondFetchStarted.promise
  secondSnapshot.resolve([oldSnapshot])
  await refresh

  assert.equal(sessions[0].reply_activity.phase, 'tools')
  assert.equal(sessions[0].reply_activity.event_sequence_no, 42)
  assert.equal(sessions[0].is_reply_running, true)
})

test('phase null hides the activity notice while reply-running remains true', async t => {
  const harness = await createHarness(t, {
    sessions: [createSession(SESSION_ID, {
      source: 'http',
      is_reply_running: true,
      reply_activity: makeReplyActivity(null, 50)
    })],
    initialRoute: { path: '/', query: { session_id: SESSION_ID } }
  })
  await harness.flush()

  const presentation = createPresentation(harness.chat)
  assert.equal(harness.chat.isReplyRunning.value, true)
  assertNotice(presentation, null)
})

test('same-revision activity from an older work is ignored, while a newer revision restores the waiting work', async t => {
  const currentActivity = makeReplyActivity('tools', 20, 'current-work', 2)
  const harness = await createHarness(t, {
    sessions: [createSession(SESSION_ID, {
      source: 'ws',
      is_reply_running: true,
      reply_activity: currentActivity
    })],
    initialRoute: { path: '/', query: { session_id: SESSION_ID } }
  })
  await harness.flush()

  const presentation = createPresentation(harness.chat)
  assertNotice(presentation, 'tools')
  assert.equal(harness.chat.replyActivity.value?.work_id, 'current-work')

  const createWaitingWorkEvent = (type, phase, eventSequenceNo, revision) => {
    const replyActivity = makeReplyActivity(phase, eventSequenceNo, 'waiting-work', 1)
    if (revision !== undefined) replyActivity.revision = revision
    return {
      type,
      session_id: SESSION_ID,
      request_id: 'waiting-request',
      request_ids: ['waiting-request'],
      work_id: replyActivity.work_id,
      work_sequence_no: replyActivity.work_sequence_no,
      event_sequence_no: replyActivity.event_sequence_no,
      reply_activity: replyActivity
    }
  }

  await receiveWs(harness, createWaitingWorkEvent('reply_activity', 'thinking', 99, currentActivity.revision))

  assertNotice(presentation, 'tools')
  assert.equal(harness.chat.replyActivity.value?.work_id, 'current-work')

  await receiveWs(harness, createWaitingWorkEvent(
    'context_summary_start',
    'context_summary',
    100,
    currentActivity.revision
  ))
  assert.equal(harness.chat.isContextSummarizing.value, false)
  assertNotice(presentation, 'tools')

  const resumedEvent = createWaitingWorkEvent('work_suspended', 'subagents', 101)
  updateApiSessionActivity(harness, resumedEvent.reply_activity, true)
  await receiveWs(harness, resumedEvent)

  assertNotice(presentation, 'subagents')
  assert.equal(harness.chat.replyActivity.value?.work_id, 'waiting-work')
})

test('in-flight empty activity and session snapshots do not replace a live WebSocket phase', async t => {
  const oldActivitySnapshot = createDeferred()
  const oldSessionsSnapshot = createDeferred()
  const emptySession = createSession(SESSION_ID, {
    source: 'ws',
    is_reply_running: false,
    reply_activity: null
  })
  const emptyActivity = {
    is_owned: true,
    is_running: false,
    completed_message_id: null,
    completed_status: null,
    last_read_message_id: null,
    source: 'ws',
    session_id: SESSION_ID,
    is_reply_running: false,
    reply_activity: null
  }
  let activities = []
  let sessionsListResponse = null
  const harness = await createHarness(t, {
    withTasks: true,
    sessions: [emptySession],
    initialRoute: { path: '/', query: { session_id: SESSION_ID } },
    activities: () => activities,
    sessionsList: ({ sessions }) => sessionsListResponse ?? sessions
  })
  await harness.flush()

  const presentation = createPresentation(harness.chat)
  assertNotice(presentation, null)

  activities = oldActivitySnapshot.promise
  sessionsListResponse = oldSessionsSnapshot.promise
  const sessionsRefresh = harness.chat.loadSessions()
  const tasksRefresh = harness.task.refresh()
  activities = []
  sessionsListResponse = null

  const wsEvent = createReplyActivityEvent('reply_activity', 'tools', 1)
  await receiveWs(harness, wsEvent)
  updateApiSessionActivity(harness, wsEvent.reply_activity, true)

  oldActivitySnapshot.resolve([emptyActivity])
  await tasksRefresh
  await harness.flush()

  let currentSession = harness.chat.sessions.value.find(session => session.session_id === SESSION_ID)
  assert.equal(currentSession?.is_reply_running, true)
  assertNotice(presentation, 'tools')

  oldSessionsSnapshot.resolve([emptySession])
  await sessionsRefresh
  await harness.flush()

  currentSession = harness.chat.sessions.value.find(session => session.session_id === SESSION_ID)
  assert.equal(currentSession?.is_reply_running, true)
  assertNotice(presentation, 'tools')

  updateApiSessionActivity(harness, null, false)
  await harness.chat.loadSessions()
  await harness.flush()

  assert.equal(harness.chat.replyActivity.value, null)
  assert.equal(harness.chat.isReplyRunning.value, false)
  assertNotice(presentation, null)
})

test('a confirmed subagent phase is restored by the same-revision session snapshot', async t => {
  const harness = await createHarness(t, {
    sessions: [createSession(SESSION_ID, {
      source: 'ws',
      is_reply_running: true,
      reply_activity: makeReplyActivity(null, 6)
    })],
    initialRoute: { path: '/', query: { session_id: SESSION_ID } }
  })
  await harness.flush()

  const presentation = createPresentation(harness.chat)
  assertNotice(presentation, null)

  harness.receiveWs(createReplyActivityEvent('work_suspended', 'subagents', 6))
  assertNotice(presentation, null)
  await harness.flush()
  assertNotice(presentation, null)

  updateApiSessionActivity(harness, makeReplyActivity('subagents', 6), true)
  await harness.chat.loadSessions()
  await harness.flush()
  assertNotice(presentation, 'subagents')
})

test('sending again from an idle session transitions the notice to the new work phase', async t => {
  for (const [source, streamLlmRequest] of [['http', false], ['ws', true]]) {
    await t.test(`${source} session`, async nested => {
      const harness = await createHarness(nested, {
        sessions: [createSession(SESSION_ID, {
          source,
          stream_llm_request: streamLlmRequest,
          is_reply_running: false,
          reply_activity: makeReplyActivity(null, 5, 'previous-work', 1)
        })],
        initialRoute: { path: '/', query: { session_id: SESSION_ID } },
        httpResponses: ({ pending }) => pending.promise
      })
      await harness.flush()

      const presentation = createPresentation(harness.chat)
      assertNotice(presentation, null)
      assert.equal(harness.chat.currentSessionId.value, SESSION_ID)

      harness.chat.inputMsg.value = 'Continue with new work'
      const sendPromise = harness.chat.send()

      assertNotice(presentation, 'thinking')
      assert.equal(harness.chat.currentSession.value.reply_activity.work_id, 'previous-work')
      assert.equal(harness.chat.currentSession.value.reply_activity.work_sequence_no, 1)

      const nextActivity = makeReplyActivity('tools', 6, 'new-work', 2)
      const apiSession = harness.sessions.find(session => session.session_id === SESSION_ID)
      assert.ok(apiSession)
      apiSession.reply_activity = nextActivity
      apiSession.is_reply_running = true

      if (source === 'http') {
        harness.apiState.completionRequests.at(-1).pending.resolve({
          session_id: SESSION_ID,
          work_id: nextActivity.work_id,
          submission_status: 'accepted'
        })
      }

      if (source === 'ws') {
        const request = harness.wsManager.sent.findLast(item => item.type === 'chat')
        assert.ok(request)
        harness.receiveWs({
          type: 'input_accepted',
          session_id: SESSION_ID,
          request_id: request.request_id,
          work_id: nextActivity.work_id,
          work_sequence_no: nextActivity.work_sequence_no,
          submission_status: 'accepted'
        })
      }

      await sendPromise
      await harness.flush()

      assertNotice(presentation, 'tools')
      assert.equal(harness.chat.currentSession.value.reply_activity.work_id, 'new-work')
      assert.equal(harness.chat.currentSession.value.reply_activity.work_sequence_no, 2)
    })
  }
})
