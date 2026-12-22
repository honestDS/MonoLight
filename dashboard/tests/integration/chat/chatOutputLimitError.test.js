import assert from 'node:assert/strict'
import test from 'node:test'

import { createHarness, createSession } from '../../chatDraftHarness.js'
import { receiveWs, selectSession } from './sessionCompositionHarness.js'

const REASONING = '已有思考'
const PARTIAL_CONTENT = '部分正文'
const REFUSAL_CONTENT = '无法提供该内容。'
const LIMIT_ERROR = '本次回复已达到模型输出上限，内容未完成。请调整模型的最大输出 Token 数或推理强度后重试。'
const REFUSED_ERROR = '模型服务拒绝或过滤了本次回复。请调整提问内容后重试。'
const INCOMPLETE_ERROR = '模型服务返回的回复未完成。请重试。'
const WORK_ID = 7

const FINISH_CASES = [
  { reason: 'length', errorText: LIMIT_ERROR },
  { reason: 'content_filter', errorText: REFUSED_ERROR },
  { reason: 'refusal', errorText: REFUSED_ERROR },
  { reason: 'incomplete', errorText: INCOMPLETE_ERROR }
]

const CONTENT_CASES = [
  { name: 'reasoning only', content: '', streamContent: false },
  { name: 'partial content', content: PARTIAL_CONTENT, streamContent: true },
  { name: 'provider refusal', content: REFUSAL_CONTENT, streamContent: false }
]

const SAFE_CASES = [
  { name: 'reasoning only', snapshot: { content: '', reasoning_content: REASONING }, display: '' },
  { name: 'structured refusal', snapshot: { content: '', refusal: REFUSAL_CONTENT, reasoning_content: REASONING }, display: REFUSAL_CONTENT }
]

const createHistory = (content, errorText) => [
  {
    id: 90,
    role: 'assistant',
    type: 'text',
    content,
    reasoning_content: REASONING,
    created_at: 1700000090
  },
  {
    id: 91,
    role: 'err',
    type: 'text',
    content: errorText,
    created_at: 1700000091
  }
]

const createWritableHarness = (t, sessionsHistory = () => []) => createHarness(t, {
  sessions: [createSession('A', { source: 'ws' }), createSession('B', { source: 'ws' })],
  initialRoute: { path: '/', query: { session_id: 'A' } },
  sessionsHistory
})

const startReply = async harness => {
  await harness.flush()
  const sendPromise = harness.chat.wsSend('请求')
  await harness.flush()
  const request = harness.wsManager.sent.filter(message => message.type === 'chat').at(-1)
  assert.ok(request)
  await receiveWs(harness, {
    type: 'input_accepted',
    session_id: 'A',
    request_id: request.request_id,
    work_id: WORK_ID,
    submission_status: 'accepted'
  })
  await sendPromise

  const stream = {
    session_id: 'A',
    request_id: request.request_id,
    work_id: WORK_ID,
    response_id: 'output-limit-response',
    turn: 1
  }
  await receiveWs(harness, { ...stream, type: 'agent_loop_start', event_sequence_no: 1 })
  return stream
}

const createError = (requestId, errorText) => ({
  type: 'error',
  session_id: 'A',
  request_id: requestId,
  work_id: WORK_ID,
  event_id: 'output-limit-error',
  event_sequence_no: 5,
  message_id: 91,
  message: errorText
})

const createRetraction = (stream, snapshot) => ({
  ...stream,
  type: 'response_retracted',
  event_sequence_no: 4,
  ...snapshot
})

const assertAssistant = (harness, content) => {
  const assistants = harness.chat.messages.value.filter(message => message.role === 'assistant')
  assert.equal(assistants.length, 1)
  assert.equal(String(assistants[0].db_id), '90')
  assert.equal(assistants[0].content, content)
  assert.equal(assistants[0].reasoning_content, REASONING)
}

const assertResult = (harness, content, errorText) => {
  assertAssistant(harness, content)
  const displayed = harness.chat.messages.value.filter(message => message.role !== 'user')
  assert.deepEqual(Array.from(displayed, message => message.role), ['assistant', 'err'])
  assert.equal(String(displayed[1].db_id), '91')
  assert.equal(displayed[1].content, errorText)
}

const errorNotifications = harness => harness.messages.filter(message => message.type === 'error')

for (const { reason, errorText } of FINISH_CASES.filter(item => ['length', 'incomplete'].includes(item.reason))) {
  for (const { name, content, streamContent } of CONTENT_CASES) {
    test(`${reason} preserves ${name} across replay and reload`, async t => {
      let history = []
      const harness = await createWritableHarness(t, ({ sessionId }) => sessionId === 'A' ? history : [])
      const stream = await startReply(harness)

      await receiveWs(harness, { ...stream, type: 'reasoning', content: REASONING, event_sequence_no: 2 })
      if (streamContent) {
        await receiveWs(harness, { ...stream, type: 'content', content, event_sequence_no: 3 })
      }
      await receiveWs(harness, {
        ...stream,
        type: 'turn_end',
        event_sequence_no: 4,
        message_id: 90,
        finish_reason: reason,
        content,
        reasoning_content: REASONING
      })

      assertAssistant(harness, content)
      assert.equal(harness.chat.messages.value.filter(message => message.role === 'err').length, 0)
      assert.equal(harness.chat.messages.value.filter(message => message.role === 'reasoning').length, 0)
      assert.equal(harness.chat.loading.value, true)

      const error = createError(stream.request_id, errorText)
      await receiveWs(harness, error)
      assertResult(harness, content, errorText)
      assert.equal(harness.chat.loading.value, false)
      assert.deepEqual(errorNotifications(harness).map(message => message.value), [errorText])

      history = createHistory(content, errorText)
      await receiveWs(harness, { ...error })
      assertResult(harness, content, errorText)
      await receiveWs(harness, { ...error, type: 'proactive_reply_error', content: errorText })
      assertResult(harness, content, errorText)
      assert.deepEqual(errorNotifications(harness).map(message => message.value), [errorText])
      assert.equal(harness.chat.loading.value, false)

      await selectSession(harness, 'B')
      await selectSession(harness, 'A')
      assertResult(harness, content, errorText)
      assert.deepEqual(errorNotifications(harness).map(message => message.value), [errorText])
      assert.equal(harness.chat.loading.value, false)
    })
  }

  test(`external history restores ${reason} without a live event`, async t => {
    const history = createHistory(PARTIAL_CONTENT, errorText)
    const harness = await createHarness(t, {
      sessions: [createSession('external', { source: 'weixin-openclaw' })],
      initialRoute: { path: '/', query: { session_id: 'external' } },
      sessionsHistory: ({ sessionId }) => sessionId === 'external' ? history : []
    })
    await harness.flush()

    assert.equal(harness.chat.isCurrentSessionReadOnly.value, true)
    assertResult(harness, PARTIAL_CONTENT, errorText)
    assert.equal(errorNotifications(harness).length, 0)
  })

  test(`an entirely empty ${reason} response shows only the backend error`, async t => {
    const harness = await createWritableHarness(t)
    const stream = await startReply(harness)
    await receiveWs(harness, createError(stream.request_id, errorText))

    const displayed = harness.chat.messages.value.filter(message => message.role !== 'user')
    assert.deepEqual(Array.from(displayed, message => message.role), ['err'])
    assert.equal(String(displayed[0].db_id), '91')
    assert.equal(displayed[0].content, errorText)
    assert.equal(harness.chat.loading.value, false)
  })
}

for (const reason of ['content_filter', 'refusal']) {
  for (const { name, snapshot, display } of SAFE_CASES) {
    test(`${reason} retracts streamed content and preserves ${name}`, async t => {
      let history = []
      const harness = await createWritableHarness(t, ({ sessionId }) => sessionId === 'A' ? history : [])
      const stream = await startReply(harness)
      await receiveWs(harness, { ...stream, type: 'reasoning', content: REASONING, event_sequence_no: 2 })
      await receiveWs(harness, { ...stream, type: 'content', content: PARTIAL_CONTENT, event_sequence_no: 3 })
      assert.ok(harness.chat.messages.value.some(message => message.role === 'assistant' && message.content === PARTIAL_CONTENT))

      const safe = { ...snapshot, message_id: 90, finish_reason: reason }
      await receiveWs(harness, createRetraction(stream, safe))
      assertAssistant(harness, display)
      await receiveWs(harness, { ...stream, ...safe, type: 'turn_end', event_sequence_no: 5 })
      assertAssistant(harness, display)

      const error = { ...createError(stream.request_id, REFUSED_ERROR), event_sequence_no: 6 }
      await receiveWs(harness, error)
      assertResult(harness, display, REFUSED_ERROR)
      assert.equal(harness.chat.loading.value, false)
      assert.deepEqual(errorNotifications(harness).map(message => message.value), [REFUSED_ERROR])

      history = createHistory(display, REFUSED_ERROR)
      await receiveWs(harness, { ...error })
      await receiveWs(harness, { ...error, type: 'proactive_reply_error', content: REFUSED_ERROR })
      assertResult(harness, display, REFUSED_ERROR)
      await selectSession(harness, 'B')
      await selectSession(harness, 'A')
      assertResult(harness, display, REFUSED_ERROR)
      assert.deepEqual(errorNotifications(harness).map(message => message.value), [REFUSED_ERROR])
      assert.equal(harness.chat.messages.value.some(message => message.content === PARTIAL_CONTENT), false)
      assert.equal(harness.chat.loading.value, false)
    })

    test(`external history restores only safe ${reason} ${name}`, async t => {
      const history = createHistory(display, REFUSED_ERROR)
      const harness = await createHarness(t, {
        sessions: [createSession('external', { source: 'weixin-openclaw' })],
        initialRoute: { path: '/', query: { session_id: 'external' } },
        sessionsHistory: ({ sessionId }) => sessionId === 'external' ? history : []
      })
      await harness.flush()
      assert.equal(harness.chat.isCurrentSessionReadOnly.value, true)
      assertResult(harness, display, REFUSED_ERROR)
      assert.equal(errorNotifications(harness).length, 0)
    })
  }
}

test('retraction without safe content leaves only the backend error', async t => {
  const harness = await createWritableHarness(t)
  const stream = await startReply(harness)
  await receiveWs(harness, { ...stream, type: 'content', content: PARTIAL_CONTENT, event_sequence_no: 2 })
  assert.ok(harness.chat.messages.value.some(message => message.role === 'assistant' && message.content === PARTIAL_CONTENT))
  const retraction = createRetraction(stream, { content: '', reasoning_content: null })
  await receiveWs(harness, retraction)
  await receiveWs(harness, { ...retraction })
  await receiveWs(harness, { ...stream, type: 'content', content: PARTIAL_CONTENT, event_sequence_no: 5 })
  await receiveWs(harness, { ...createError(stream.request_id, REFUSED_ERROR), event_sequence_no: 6 })

  const displayed = harness.chat.messages.value.filter(message => message.role !== 'user')
  assert.deepEqual(Array.from(displayed, message => message.role), ['err'])
  assert.equal(displayed[0].content, REFUSED_ERROR)
  assert.deepEqual(errorNotifications(harness).map(message => message.value), [REFUSED_ERROR])
})

test('retraction preserves other responses, works and tool messages on replay', async t => {
  const harness = await createWritableHarness(t)
  const stream = await startReply(harness)
  const otherResponse = { ...stream, response_id: 'other-response', turn: 2 }
  const otherWork = { ...stream, work_id: 8, response_id: 'other-work-response' }
  const tool = { ...stream, response_id: 'tool-response', turn: 3 }
  await receiveWs(harness, { ...stream, type: 'reasoning', content: REASONING, event_sequence_no: 2 })
  await receiveWs(harness, { ...stream, type: 'content', content: PARTIAL_CONTENT, event_sequence_no: 3 })
  await receiveWs(harness, { ...otherResponse, type: 'content', content: '其他回复', event_sequence_no: 4 })
  await receiveWs(harness, { ...otherWork, type: 'content', content: '其他任务', event_sequence_no: 1 })
  await receiveWs(harness, { ...tool, type: 'tool_start', tool_call_id: 'call-1', name: 'lookup', arguments: '{}', event_sequence_no: 5 })
  await receiveWs(harness, { ...tool, type: 'tool_end', tool_call_id: 'call-1', result: '工具结果', event_sequence_no: 6 })

  const unrelatedMessages = () => Array.from(harness.chat.messages.value)
    .filter(message => ['other-response', 'other-work-response', 'tool-response'].includes(message.response_id))
    .map(({ role, response_id, work_id, content }) => ({ role, response_id, work_id, content }))
  const before = unrelatedMessages()
  assert.equal(before.length, 4)
  assert.ok(before.some(message => message.role === 'tool'))
  const retraction = { ...createRetraction(stream, { message_id: 90, content: '', reasoning_content: REASONING }), event_sequence_no: 7 }
  await receiveWs(harness, retraction)
  await receiveWs(harness, { ...retraction })
  await receiveWs(harness, { ...stream, type: 'content', content: PARTIAL_CONTENT, event_sequence_no: 8 })
  assert.deepEqual(unrelatedMessages(), before)
  const target = harness.chat.messages.value.filter(message => message.response_id === stream.response_id && message.role === 'assistant')
  assert.equal(target.length, 1)
  assert.equal(target[0].content, '')
  assert.equal(target[0].reasoning_content, REASONING)
})

test('retraction for another session is ignored', async t => {
  const harness = await createWritableHarness(t)
  const stream = await startReply(harness)
  await receiveWs(harness, { ...stream, type: 'content', content: PARTIAL_CONTENT, event_sequence_no: 2 })
  await receiveWs(harness, { ...createRetraction(stream, { content: '', reasoning_content: null }), session_id: 'B' })
  assert.ok(harness.chat.messages.value.some(message => message.role === 'assistant' && message.content === PARTIAL_CONTENT))
})

test('cancelling after reasoning does not show a response error', async t => {
  const harness = await createWritableHarness(t)
  const stream = await startReply(harness)
  await receiveWs(harness, { ...stream, type: 'reasoning', content: REASONING, event_sequence_no: 2 })
  assert.ok(harness.chat.messages.value.some(message => message.reasoning_content === REASONING))
  assert.equal(harness.chat.loading.value, true)

  await receiveWs(harness, {
    type: 'cancelled',
    session_id: 'A',
    request_id: stream.request_id,
    request_ids: [stream.request_id],
    work_id: WORK_ID,
    event_sequence_no: 3
  })

  assert.equal(harness.chat.messages.value.some(message => message.role === 'err'), false)
  assert.equal(harness.chat.messages.value.some(message => (
    typeof message.content === 'string' && FINISH_CASES.some(({ errorText }) => message.content.includes(errorText))
  )), false)
  assert.equal(errorNotifications(harness).length, 0)
  assert.equal(harness.chat.loading.value, false)
})
