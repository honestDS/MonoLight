import assert from 'node:assert/strict'
import test from 'node:test'

import { createDeferred, createHarness, createSession } from '../../chatDraftHarness.js'
import {
  SESSION_A,
  createWsHarness,
  persistedMessage,
  receiveEvent,
  sendInput
} from './messageReconciliationHarness.js'

const createProtocolEvent = ({
  type,
  requestId,
  workId,
  workSequenceNo,
  executionId,
  responseId,
  fragmentId = null,
  eventId,
  eventSequenceNo,
  ...payload
}) => ({
  type,
  session_id: SESSION_A,
  ...(requestId ? { request_id: requestId } : {}),
  work_id: workId,
  work_sequence_no: workSequenceNo,
  execution_id: executionId,
  response_id: responseId,
  fragment_id: fragmentId,
  event_id: eventId,
  event_sequence_no: eventSequenceNo,
  ...payload
})

const createProtocolFactory = ({
  requestId,
  workId,
  workSequenceNo,
  executionId,
  responseId,
  firstEventSequenceNo = 1
}) => {
  let nextEventSequenceNo = firstEventSequenceNo

  const next = (type, overrides = {}) => {
    const {
      requestId: eventRequestId = requestId,
      workId: eventWorkId = workId,
      workSequenceNo: eventWorkSequenceNo = workSequenceNo,
      executionId: eventExecutionId = executionId,
      responseId: eventResponseId = responseId,
      fragmentId: eventFragmentId = null,
      eventId: eventEventId,
      ...payload
    } = overrides
    const eventSequenceNo = nextEventSequenceNo
    nextEventSequenceNo += 1
    return createProtocolEvent({
      type,
      requestId: eventRequestId,
      workId: eventWorkId,
      workSequenceNo: eventWorkSequenceNo,
      executionId: eventExecutionId,
      responseId: eventResponseId,
      fragmentId: eventFragmentId,
      eventId: eventEventId || `${eventWorkId}:${eventExecutionId}:${eventSequenceNo}`,
      eventSequenceNo,
      ...payload
    })
  }

  return { next, requestId }
}

const startStream = async (harness, stream) => {
  await receiveEvent(harness, stream.next('stream_start'))
  await receiveEvent(harness, stream.next('agent_loop_start', {
    request_ids: [stream.requestId],
    turn: 1
  }))
}

const createStream = (requestId, options) => createProtocolFactory({ requestId, ...options })

const assistantMessages = harness => harness.chat.messages.value.filter(message => message.role === 'assistant')

const assertNoErrorToast = harness => {
  assert.equal(harness.messages.some(message => message.type === 'error'), false)
}

test('retracts selected content and reasoning fragments, then converges through save and resume history', async t => {
  const workId = 'fragment-work-main'
  const workSequenceNo = 1
  const executionId = 'fragment-execution-main'
  const responseId = 'fragment-response-main'
  const messageId = 901
  const finalContent = 'keep-a keep-b replacement'
  const finalReasoning = 'think-a think-b replacement-thought'
  const harness = await createWsHarness(t, [
    persistedMessage({
      id: messageId,
      role: 'assistant',
      content: finalContent,
      reasoningContent: finalReasoning
    })
  ])
  await harness.flush()

  const requestId = await sendInput(harness, 'fragment rollback', workId)
  const stream = createStream(requestId, {
    workId,
    workSequenceNo,
    executionId,
    responseId
  })
  await startStream(harness, stream)

  for (const [type, fragmentId, content] of [
    ['content', 'body-keep-a', 'keep-a '],
    ['content', 'body-remove', 'remove-body '],
    ['content', 'body-keep-b', 'keep-b'],
    ['reasoning', 'thought-keep-a', 'think-a '],
    ['reasoning', 'thought-remove', 'remove-thought '],
    ['reasoning', 'thought-keep-b', 'think-b']
  ]) {
    await receiveEvent(harness, stream.next(type, {
      fragmentId,
      content,
      turn: 1
    }))
  }

  let reply = assistantMessages(harness)[0]
  assert.equal(assistantMessages(harness).length, 1)
  assert.equal(reply.content, 'keep-a remove-body keep-b')
  assert.equal(reply.reasoning_content, 'think-a remove-thought think-b')

  await receiveEvent(harness, stream.next('fragments_retracted', {
    fragment_ids: ['body-remove', 'thought-remove']
  }))
  reply = assistantMessages(harness)[0]
  assert.equal(assistantMessages(harness).length, 1)
  assert.equal(reply.content, 'keep-a keep-b')
  assert.equal(reply.reasoning_content, 'think-a think-b')

  await receiveEvent(harness, stream.next('content', {
    fragmentId: 'body-remove',
    content: 'remove-body ',
    turn: 1,
    eventId: 'late-replay-body-remove'
  }))
  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: 'thought-remove',
    content: 'remove-thought ',
    turn: 1,
    eventId: 'late-replay-thought-remove'
  }))
  reply = assistantMessages(harness)[0]
  assert.equal(reply.content, 'keep-a keep-b')
  assert.equal(reply.reasoning_content, 'think-a think-b')

  await receiveEvent(harness, stream.next('content', {
    fragmentId: 'body-replacement',
    content: ' replacement',
    turn: 1
  }))
  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: 'thought-replacement',
    content: ' replacement-thought',
    turn: 1
  }))
  reply = assistantMessages(harness)[0]
  assert.equal(reply.content, finalContent)
  assert.equal(reply.reasoning_content, finalReasoning)

  const turnEnd = stream.next('turn_end', {
    content: finalContent,
    reasoning_content: finalReasoning,
    message_id: messageId,
    message_type: 'text',
    finish_reason: 'stop'
  })
  await receiveEvent(harness, turnEnd)
  reply = assistantMessages(harness)[0]
  assert.equal(reply.content, finalContent)
  assert.equal(reply.reasoning_content, finalReasoning)
  assert.equal(String(reply.db_id), String(messageId))
  assert.equal(harness.chat.messages.value.filter(message => message.role === 'reasoning').length, 0)

  await receiveEvent(harness, stream.next('response_saved', {
    message_id: messageId,
    through_event_sequence_no: turnEnd.event_sequence_no
  }))
  reply = assistantMessages(harness)[0]
  assert.equal(Object.hasOwn(reply, '_stream_pending'), false)

  await receiveEvent(harness, stream.next('content', {
    fragmentId: 'late-body-after-save',
    content: 'late-body',
    turn: 1
  }))
  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: 'late-thought-after-save',
    content: 'late-thought',
    turn: 1
  }))
  reply = assistantMessages(harness)[0]
  assert.equal(reply.content, finalContent)
  assert.equal(reply.reasoning_content, finalReasoning)

  await receiveEvent(harness, stream.next('done', {
    responseId: `session-reply-work:${workId}`,
    request_ids: [requestId],
    response: {
      choices: [{
        message: {
          role: 'assistant',
          content: finalContent,
          reasoning_content: finalReasoning
        },
        finish_reason: 'stop'
      }],
      history: [],
      work_id: workId,
      response_id: responseId,
      message_id: messageId
    }
  }))
  await receiveEvent(harness, stream.next('resume_complete'))

  const finalReplies = assistantMessages(harness)
  assert.equal(finalReplies.length, 1)
  assert.equal(finalReplies[0].content, finalContent)
  assert.equal(finalReplies[0].reasoning_content, finalReasoning)
  assert.equal(String(finalReplies[0].db_id), String(messageId))
  assert.equal(harness.chat.messages.value.filter(message => message.role === 'reasoning').length, 0)
  assert.equal(harness.chat.messages.value.filter(message => message.role === 'thinking').length, 0)
  assertNoErrorToast(harness)
})

test('keeps one reasoning source when reasoning precedes content and a fragment is retracted', async t => {
  const workId = 'fragment-work-reasoning-first'
  const executionId = 'fragment-execution-reasoning-first'
  const responseId = 'fragment-response-reasoning-first'
  const messageId = 902
  const harness = await createWsHarness(t)
  await harness.flush()

  const requestId = await sendInput(harness, 'reasoning first fragment', workId)
  const stream = createStream(requestId, {
    workId,
    workSequenceNo: 1,
    executionId,
    responseId
  })
  await startStream(harness, stream)

  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: 'r1',
    content: '保留思考',
    turn: 1
  }))
  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: 'r2',
    content: '撤回思考',
    turn: 1
  }))
  await receiveEvent(harness, stream.next('content', {
    fragmentId: 'c1',
    content: '正文',
    turn: 1
  }))

  const assertRetractedState = () => {
    const reasoningSources = harness.chat.messages.value.filter(message => (
      typeof message.reasoning_content === 'string' && message.reasoning_content.trim()
    ))
    assert.equal(reasoningSources.length, 1)
    assert.equal(reasoningSources[0].reasoning_content, '保留思考')
    assert.equal(assistantMessages(harness).length, 1)
    assert.equal(assistantMessages(harness)[0].content, '正文')
  }

  await receiveEvent(harness, stream.next('fragments_retracted', {
    fragment_ids: ['r2']
  }))
  assertRetractedState()

  await receiveEvent(harness, stream.next('fragments_retracted', {
    fragment_ids: ['r2']
  }))
  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: 'r2',
    content: '撤回思考',
    turn: 1
  }))
  assertRetractedState()

  const turnEnd = stream.next('turn_end', {
    content: '正文',
    reasoning_content: '保留思考',
    message_id: messageId,
    message_type: 'text',
    finish_reason: 'stop'
  })
  await receiveEvent(harness, turnEnd)

  const replies = assistantMessages(harness)
  assert.equal(replies.length, 1)
  assert.equal(replies[0].content, '正文')
  assert.equal(replies[0].reasoning_content, '保留思考')
  assert.equal(String(replies[0].db_id), String(messageId))
  assert.equal(harness.chat.messages.value.filter(message => message.role === 'reasoning').length, 0)

  await receiveEvent(harness, stream.next('response_saved', {
    message_id: messageId,
    through_event_sequence_no: turnEnd.event_sequence_no
  }))
  assert.equal(Object.hasOwn(assistantMessages(harness)[0], '_stream_pending'), false)
})

test('removes an all-retracted temporary reply and restores non-empty output with new fragment ids', async t => {
  const workId = 'fragment-work-recover'
  const harness = await createWsHarness(t)
  await harness.flush()
  const requestId = await sendInput(harness, 'recover retracted output', workId)
  const stream = createStream(requestId, {
    workId,
    workSequenceNo: 1,
    executionId: 'fragment-execution-recover',
    responseId: 'fragment-response-recover'
  })
  await startStream(harness, stream)

  await receiveEvent(harness, stream.next('content', {
    fragmentId: 'body-only-fragment',
    content: 'temporary body',
    turn: 1
  }))
  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: 'thought-only-fragment',
    content: 'temporary thought',
    turn: 1
  }))
  await receiveEvent(harness, stream.next('fragments_retracted', {
    fragment_ids: ['body-only-fragment', 'thought-only-fragment']
  }))

  assert.equal(assistantMessages(harness).length, 0)
  assert.equal(harness.chat.messages.value.some(message => message.content === 'temporary body'), false)

  await receiveEvent(harness, stream.next('content', {
    fragmentId: 'body-restored',
    content: 'restored body',
    turn: 1
  }))
  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: 'thought-restored',
    content: 'restored thought',
    turn: 1
  }))

  const replies = assistantMessages(harness)
  assert.equal(replies.length, 1)
  assert.equal(replies[0].content, 'restored body')
  assert.equal(replies[0].reasoning_content, 'restored thought')
  assertNoErrorToast(harness)
})

test('history reconciliation removes only ended work after the real history promise resolves', async t => {
  const workA = 'fragment-history-work-a'
  const workB = 'fragment-history-work-b'
  const historyGate = createDeferred()
  const oldPersistedMessage = persistedMessage({
    id: 1001,
    role: 'assistant',
    content: 'old persisted history'
  })
  const latestHistoryPage = [persistedMessage({
    id: 2001,
    role: 'user',
    content: 'newer page message'
  })]
  const harness = await createHarness(t, {
    sessions: [
      createSession(SESSION_A, {
        source: 'ws',
        show_tool_calls: true,
        show_reasoning: true
      }),
      createSession('B', {
        source: 'ws',
        show_tool_calls: true,
        show_reasoning: true
      })
    ],
    initialRoute: { path: '/', query: { session_id: SESSION_A } },
    sessionsHistory: ({ index }) => index === 0
      ? [oldPersistedMessage]
      : historyGate.promise
  })
  await harness.flush()

  const requestA = await sendInput(harness, 'pending A', workA)
  const streamA = createStream(requestA, {
    workId: workA,
    workSequenceNo: 1,
    executionId: 'fragment-history-execution-a',
    responseId: 'fragment-history-response-a'
  })
  await startStream(harness, streamA)
  await receiveEvent(harness, streamA.next('content', {
    fragmentId: 'pending-a-fragment',
    content: 'A pending body',
    turn: 1
  }))

  const requestB = await sendInput(harness, 'pending B', workB)
  const streamB = createStream(requestB, {
    workId: workB,
    workSequenceNo: 2,
    executionId: 'fragment-history-execution-b',
    responseId: 'fragment-history-response-b'
  })
  await startStream(harness, streamB)
  await receiveEvent(harness, streamB.next('content', {
    fragmentId: 'pending-b-fragment',
    content: 'B active body',
    turn: 1
  }))

  const findPending = workId => harness.chat.messages.value.find(message => (
    message.role === 'assistant' && message.work_id === workId
  ))
  assert.equal(findPending(workA).content, 'A pending body')
  assert.equal(findPending(workA)._stream_pending, true)
  assert.equal(findPending(workB).content, 'B active body')
  assert.equal(findPending(workB)._stream_pending, true)

  await receiveEvent(harness, streamA.next('cancelled', {
    request_ids: [requestA]
  }))
  assert.equal(findPending(workA).content, 'A pending body')
  assert.equal(findPending(workA)._stream_pending, true)
  assert.equal(findPending(workB).content, 'B active body')

  await receiveEvent(harness, streamA.next('resume_complete'))
  const historyRequest = harness.apiState.historyRequests.at(-1)
  assert.ok(historyRequest)
  assert.equal(historyRequest.page, 1)
  assert.equal(historyRequest.size, 20)
  assert.equal(findPending(workA).content, 'A pending body')
  assert.equal(findPending(workB).content, 'B active body')

  historyGate.resolve(latestHistoryPage)
  await harness.flush()

  assert.equal(findPending(workA), undefined)
  assert.equal(findPending(workB).content, 'B active body')
  assert.equal(findPending(workB)._stream_pending, true)
  assert.equal(
    harness.chat.messages.value.some(message => String(message.db_id) === String(oldPersistedMessage.id)),
    true
  )
  assert.equal(
    harness.chat.messages.value.some(message => String(message.db_id) === String(latestHistoryPage[0].id)),
    true
  )
  assertNoErrorToast(harness)
})

test('switching stream executions clears old pending output and rejects late old execution events', async t => {
  const workId = 'fragment-execution-switch-work'
  const oldExecutionId = 'fragment-execution-old'
  const newExecutionId = 'fragment-execution-new'
  const oldResponseId = 'fragment-response-old'
  const newResponseId = 'fragment-response-new'
  const harness = await createWsHarness(t)
  await harness.flush()

  const requestId = await sendInput(harness, 'switch execution', workId)
  const stream = createStream(requestId, {
    workId,
    workSequenceNo: 4,
    executionId: oldExecutionId,
    responseId: oldResponseId
  })
  await startStream(harness, stream)
  await receiveEvent(harness, stream.next('content', {
    fragmentId: 'old-fragment',
    content: 'old execution body',
    turn: 1
  }))
  assert.equal(assistantMessages(harness).length, 1)

  await receiveEvent(harness, stream.next('stream_start', {
    executionId: newExecutionId,
    responseId: newResponseId
  }))
  assert.equal(
    harness.chat.messages.value.some(message => message.content === 'old execution body'),
    false
  )

  await receiveEvent(harness, stream.next('agent_loop_start', {
    executionId: newExecutionId,
    responseId: newResponseId,
    request_ids: [requestId],
    turn: 1
  }))
  await receiveEvent(harness, stream.next('content', {
    executionId: newExecutionId,
    responseId: newResponseId,
    fragmentId: 'new-fragment',
    content: 'new execution body',
    turn: 1
  }))
  let reply = assistantMessages(harness)[0]
  assert.equal(assistantMessages(harness).length, 1)
  assert.equal(reply.content, 'new execution body')
  assert.equal(reply.execution_id, newExecutionId)

  await receiveEvent(harness, stream.next('content', {
    executionId: oldExecutionId,
    responseId: oldResponseId,
    fragmentId: 'old-late-fragment',
    content: 'late old body',
    turn: 1
  }))
  await receiveEvent(harness, stream.next('stream_start', {
    executionId: oldExecutionId,
    responseId: oldResponseId
  }))

  reply = assistantMessages(harness)[0]
  assert.equal(assistantMessages(harness).length, 1)
  assert.equal(reply.content, 'new execution body')
  assert.equal(reply.execution_id, newExecutionId)
  assert.equal(harness.chat.messages.value.some(message => message.content === 'late old body'), false)
  assertNoErrorToast(harness)
})

test('keeps 5000 content and reasoning fragments in one reply and ignores duplicate and late fragments', async t => {
  const workId = 'fragment-large-work'
  const executionId = 'fragment-large-execution'
  const responseId = 'fragment-large-response'
  const messageId = 9050
  const body = 'b'.repeat(5000)
  const reasoning = 'r'.repeat(5000)
  const harness = await createWsHarness(t)
  await harness.flush()

  const requestId = await sendInput(harness, 'large fragment stream', workId)
  const stream = createStream(requestId, {
    workId,
    workSequenceNo: 9,
    executionId,
    responseId
  })
  await startStream(harness, stream)

  let firstBodyEvent
  let firstReasoningEvent
  for (let index = 0; index < 5000; index += 1) {
    const event = stream.next('content', {
      fragmentId: `large-body-${index}`,
      content: 'b',
      turn: 1
    })
    if (index === 0) firstBodyEvent = event
    harness.receiveWs(event)
  }
  for (let index = 0; index < 5000; index += 1) {
    const event = stream.next('reasoning', {
      fragmentId: `large-reasoning-${index}`,
      content: 'r',
      turn: 1
    })
    if (index === 0) firstReasoningEvent = event
    harness.receiveWs(event)
  }
  await harness.flush()

  await receiveEvent(harness, firstBodyEvent, true)
  await receiveEvent(harness, stream.next('content', {
    fragmentId: firstBodyEvent.fragment_id,
    content: 'b',
    turn: 1,
    eventId: 'large-body-duplicate-new-event'
  }))
  await receiveEvent(harness, firstReasoningEvent, true)
  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: firstReasoningEvent.fragment_id,
    content: 'r',
    turn: 1,
    eventId: 'large-reasoning-duplicate-new-event'
  }))

  let replies = assistantMessages(harness)
  assert.equal(replies.length, 1)
  assert.equal(replies[0].content, body)
  assert.equal(replies[0].reasoning_content, reasoning)
  assert.equal(harness.chat.messages.value.filter(message => message.role === 'reasoning').length, 0)
  assert.equal(
    harness.chat.messages.value.filter(message => (
      typeof message.reasoning_content === 'string' && message.reasoning_content.length > 0
    )).length,
    1
  )

  const turnEnd = stream.next('turn_end', {
    content: body,
    reasoning_content: reasoning,
    message_id: messageId,
    message_type: 'text',
    finish_reason: 'stop'
  })
  await receiveEvent(harness, turnEnd)
  await receiveEvent(harness, stream.next('response_saved', {
    message_id: messageId,
    through_event_sequence_no: turnEnd.event_sequence_no
  }))
  await receiveEvent(harness, stream.next('content', {
    fragmentId: 'large-late-body',
    content: 'late-body',
    turn: 1
  }))
  await receiveEvent(harness, stream.next('reasoning', {
    fragmentId: 'large-late-reasoning',
    content: 'late-reasoning',
    turn: 1
  }))

  replies = assistantMessages(harness)
  assert.equal(replies.length, 1)
  assert.equal(replies[0].content, body)
  assert.equal(replies[0].reasoning_content, reasoning)
  assert.equal(String(replies[0].db_id), String(messageId))
  assert.equal(harness.chat.messages.value.filter(message => message.role === 'reasoning').length, 0)
  assertNoErrorToast(harness)
})
