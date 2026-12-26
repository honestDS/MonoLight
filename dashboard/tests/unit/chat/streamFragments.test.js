import assert from 'node:assert/strict'
import test from 'node:test'

import { createStreamFragmentTracker } from '../../../src/composables/chat/streamFragments.js'

const streamStart = ({
  workId = 'work-a',
  executionId = 'execution-a',
  workSequenceNo = 1
} = {}) => ({
  type: 'stream_start',
  work_id: workId,
  execution_id: executionId,
  work_sequence_no: workSequenceNo
})

const fragmentEvent = ({
  type = 'content',
  fragmentId,
  content,
  workId = 'work-a',
  executionId = 'execution-a',
  responseId = 'response-a',
  workSequenceNo = 1
}) => ({
  type,
  fragment_id: fragmentId,
  content,
  work_id: workId,
  execution_id: executionId,
  response_id: responseId,
  work_sequence_no: workSequenceNo
})

const retractEvent = ({
  fragmentIds,
  workId = 'work-a',
  executionId = 'execution-a',
  responseId = 'response-a',
  workSequenceNo = 1
}) => ({
  type: 'fragments_retracted',
  fragment_ids: fragmentIds,
  work_id: workId,
  execution_id: executionId,
  response_id: responseId,
  work_sequence_no: workSequenceNo
})

const assistantMessage = ({
  id,
  content,
  workId = 'work-a',
  responseId,
  executionId,
  workSequenceNo,
  reasoningContent,
  dbId,
  pending = false
}) => ({
  id,
  role: 'assistant',
  content,
  ...(reasoningContent === undefined ? {} : { reasoning_content: reasoningContent }),
  ...(workId === undefined ? {} : { work_id: workId }),
  ...(responseId === undefined ? {} : { response_id: responseId }),
  ...(executionId === undefined ? {} : { execution_id: executionId }),
  ...(workSequenceNo === undefined ? {} : { work_sequence_no: workSequenceNo }),
  ...(dbId === undefined ? {} : { db_id: dbId }),
  ...(pending ? { _stream_pending: true } : {})
})

const findMessage = (messages, id) => messages.find(message => message.id === id)

test('retracts selected fragments while keeping the response baseline and persisted messages intact', () => {
  const tracker = createStreamFragmentTracker()
  const liveAssistant = assistantMessage({
    id: 'live-assistant',
    content: 'base ',
    responseId: 'response-a',
    reasoningContent: 'original thought '
  })
  const persistedAssistant = assistantMessage({
    id: 'persisted-assistant',
    content: 'persisted body',
    responseId: 'response-a',
    reasoningContent: 'persisted thought',
    executionId: 'execution-a',
    workSequenceNo: 1,
    dbId: 101
  })
  const persistedBefore = structuredClone(persistedAssistant)
  let messages = [liveAssistant, persistedAssistant]
  messages = tracker.start(messages, streamStart())

  const fragments = [
    fragmentEvent({ fragmentId: 'body-1', content: 'kept body ' }),
    fragmentEvent({ type: 'reasoning', fragmentId: 'thought-1', content: 'removed thought ' }),
    fragmentEvent({ fragmentId: 'body-2', content: 'removed body ' }),
    fragmentEvent({ type: 'reasoning', fragmentId: 'thought-2', content: 'kept thought' }),
    fragmentEvent({ fragmentId: 'body-3', content: 'final body' })
  ]

  for (const fragment of fragments) {
    assert.equal(tracker.track(messages, fragment), true)
  }

  messages = tracker.mark(messages, fragments.at(-1))
  assert.equal(messages.length, 2)
  assert.equal(findMessage(messages, 'live-assistant')._stream_pending, true)
  assert.equal(Object.hasOwn(findMessage(messages, 'persisted-assistant'), '_stream_pending'), false)

  const retracted = tracker.retract(messages, retractEvent({
    fragmentIds: ['body-2', 'thought-1']
  }))

  const live = findMessage(retracted, 'live-assistant')
  assert.equal(retracted.length, 2)
  assert.deepEqual(retracted.map(message => message.id), ['live-assistant', 'persisted-assistant'])
  assert.equal(retracted.filter(message => message.id === 'live-assistant').length, 1)
  assert.equal(live.content, 'base kept body final body')
  assert.equal(live.reasoning_content, 'original thought kept thought')
  assert.deepEqual(findMessage(retracted, 'persisted-assistant'), persistedBefore)
  assert.equal(tracker.track(retracted, fragments[2]), false)
})

test('switching executions removes only old unconfirmed text and rejects late old fragments', () => {
  const tracker = createStreamFragmentTracker()
  let messages = [
    assistantMessage({
      id: 'old-live',
      content: 'old live body',
      responseId: 'response-old',
      reasoningContent: 'old thought'
    }),
    {
      id: 'old-reasoning',
      role: 'reasoning',
      reasoning_content: 'old thought block',
      work_id: 'work-a',
      response_id: 'response-old'
    },
    assistantMessage({
      id: 'old-persisted',
      content: 'old persisted body',
      responseId: 'response-old',
      executionId: 'execution-old',
      workSequenceNo: 1,
      dbId: 202,
      pending: true
    }),
    {
      id: 'old-tool-call',
      role: 'assistant',
      content: JSON.stringify({
        role: 'assistant',
        content: 'tool request',
        tool_calls: [{ id: 'call-old' }]
      }),
      work_id: 'work-a',
      response_id: 'response-tool',
      execution_id: 'execution-old',
      work_sequence_no: 1,
      _stream_pending: true
    },
    assistantMessage({
      id: 'other-work',
      content: 'other work body',
      workId: 'work-b',
      responseId: 'response-other',
      executionId: 'execution-old',
      workSequenceNo: 8,
      pending: true
    })
  ]
  messages = tracker.start(messages, streamStart({ executionId: 'execution-old' }))

  const oldFragment = fragmentEvent({
    fragmentId: 'old-fragment',
    content: ' old fragment',
    executionId: 'execution-old',
    responseId: 'response-old'
  })
  assert.equal(tracker.track(messages, oldFragment), true)
  messages = tracker.mark(messages, oldFragment)

  const switched = tracker.start(messages, streamStart({ executionId: 'execution-new', workSequenceNo: 2 }))
  assert.deepEqual(switched.map(message => message.id), [
    'old-persisted',
    'old-tool-call',
    'other-work'
  ])
  assert.equal(findMessage(switched, 'old-persisted').db_id, 202)
  assert.deepEqual(JSON.parse(findMessage(switched, 'old-tool-call').content).tool_calls, [{ id: 'call-old' }])
  assert.equal(findMessage(switched, 'other-work').work_id, 'work-b')

  const switchedBeforeLateFragment = structuredClone(switched)
  assert.equal(tracker.track(switched, {
    ...oldFragment,
    fragment_id: 'old-late-fragment',
    content: ' late old fragment'
  }), false)
  assert.deepEqual(switched, switchedBeforeLateFragment)
  assert.deepEqual(tracker.retract(switched, retractEvent({
    executionId: 'execution-old',
    responseId: 'response-old',
    fragmentIds: ['old-fragment']
  })), switched)

  let newMessages = [
    ...switched,
    assistantMessage({
      id: 'new-live',
      content: 'new live body',
      responseId: 'response-new'
    })
  ]
  const newFragment = fragmentEvent({
    fragmentId: 'new-fragment',
    content: ' new fragment',
    executionId: 'execution-new',
    responseId: 'response-new',
    workSequenceNo: 2
  })
  assert.equal(tracker.track(newMessages, newFragment), true)
  newMessages = tracker.mark(newMessages, newFragment)
  const rebuilt = tracker.retract(newMessages, retractEvent({
    executionId: 'execution-new',
    responseId: 'response-new',
    fragmentIds: [],
    workSequenceNo: 2
  }))

  assert.equal(findMessage(rebuilt, 'new-live').content, 'new live body new fragment')
  assert.equal(findMessage(rebuilt, 'new-live').execution_id, 'execution-new')
})

test('response_saved clears one response and blocks its late fragments without affecting a sibling response', () => {
  const tracker = createStreamFragmentTracker()
  let messages = [
    assistantMessage({ id: 'assistant-a', content: 'A base ', responseId: 'response-a' }),
    assistantMessage({ id: 'assistant-b', content: 'B base ', responseId: 'response-b' })
  ]
  messages = tracker.start(messages, streamStart())

  const aFirst = fragmentEvent({ fragmentId: 'a-1', content: 'a first ' })
  const aSecond = fragmentEvent({ fragmentId: 'a-2', content: 'a second' })
  const bFirst = fragmentEvent({ fragmentId: 'b-1', content: 'b first', responseId: 'response-b' })
  assert.equal(tracker.track(messages, aFirst), true)
  assert.equal(tracker.track(messages, aSecond), true)
  assert.equal(tracker.track(messages, bFirst), true)

  messages = messages.map(message => {
    if (message.id === 'assistant-a') return { ...message, content: 'A base a first a second' }
    if (message.id === 'assistant-b') return { ...message, content: 'B base b first' }
    return message
  })
  messages = tracker.mark(messages, aSecond)
  messages = tracker.mark(messages, bFirst)

  const saved = tracker.confirm(messages, {
    type: 'response_saved',
    work_id: 'work-a',
    execution_id: 'execution-a',
    response_id: 'response-a',
    work_sequence_no: 1
  })
  assert.equal(Object.hasOwn(findMessage(saved, 'assistant-a'), '_stream_pending'), false)
  assert.equal(findMessage(saved, 'assistant-b')._stream_pending, true)

  const afterSaving = structuredClone(saved)
  const lateA = fragmentEvent({
    fragmentId: 'a-late',
    content: ' late A',
    responseId: 'response-a'
  })
  assert.equal(tracker.track(saved, lateA), false)
  assert.deepEqual(tracker.retract(saved, retractEvent({
    responseId: 'response-a',
    fragmentIds: ['a-1', 'a-2', 'a-late']
  })), afterSaving)

  const bSecond = fragmentEvent({
    fragmentId: 'b-2',
    content: ' b second',
    responseId: 'response-b'
  })
  assert.equal(tracker.track(saved, bSecond), true)
  let siblingMessages = saved.map(message => (
    message.id === 'assistant-b'
      ? { ...message, content: 'B base b first b second' }
      : message
  ))
  siblingMessages = tracker.mark(siblingMessages, bSecond)
  const siblingRetracted = tracker.retract(siblingMessages, retractEvent({
    responseId: 'response-b',
    fragmentIds: ['b-2']
  }))

  assert.equal(findMessage(siblingRetracted, 'assistant-a').content, 'A base a first a second')
  assert.equal(findMessage(siblingRetracted, 'assistant-b').content, 'B base b first')
  assert.equal(findMessage(siblingRetracted, 'assistant-b')._stream_pending, true)
})

test('finish removes only pending messages in its work sequence range and reset admits a new stream', () => {
  const tracker = createStreamFragmentTracker()
  let messages = [
    assistantMessage({ id: 'old-live', content: 'old base', responseId: 'response-old' }),
    assistantMessage({
      id: 'persisted-old',
      content: 'persisted old',
      responseId: 'response-old',
      executionId: 'execution-a',
      workSequenceNo: 1,
      dbId: 303,
      pending: true
    }),
    assistantMessage({ id: 'later-live', content: 'later base', responseId: 'response-later' }),
    assistantMessage({
      id: 'other-work-live',
      content: 'other work',
      workId: 'work-b',
      responseId: 'response-other',
      executionId: 'execution-a',
      workSequenceNo: 1,
      pending: true
    })
  ]
  messages = tracker.start(messages, streamStart())

  const oldFragment = fragmentEvent({
    fragmentId: 'old-fragment',
    content: ' old',
    responseId: 'response-old'
  })
  const laterFragment = fragmentEvent({
    fragmentId: 'later-fragment',
    content: ' later',
    responseId: 'response-later',
    workSequenceNo: 2
  })
  assert.equal(tracker.track(messages, oldFragment), true)
  assert.equal(tracker.track(messages, laterFragment), true)
  messages = tracker.mark(messages, oldFragment)
  messages = tracker.mark(messages, laterFragment)

  const persistedBefore = structuredClone(findMessage(messages, 'persisted-old'))
  const finished = tracker.finish(messages, {
    type: 'done',
    work_id: 'work-a',
    work_sequence_no: 1
  })
  assert.deepEqual(finished.map(message => message.id), [
    'persisted-old',
    'later-live',
    'other-work-live'
  ])
  assert.deepEqual(findMessage(finished, 'persisted-old'), persistedBefore)
  assert.equal(findMessage(finished, 'later-live')._stream_pending, true)
  assert.equal(findMessage(finished, 'other-work-live').content, 'other work')

  tracker.reset()
  const afterReset = [
    ...finished,
    assistantMessage({ id: 'new-live', content: 'new base', responseId: 'response-old' })
  ]
  tracker.start(afterReset, streamStart({ workSequenceNo: 3 }))
  const rebuiltFragment = fragmentEvent({
    fragmentId: 'old-fragment',
    content: ' rebuilt',
    responseId: 'response-old',
    workSequenceNo: 3
  })
  assert.equal(tracker.track(afterReset, rebuiltFragment), true)
  const markedAfterReset = tracker.mark(afterReset, rebuiltFragment)
  const rebuilt = tracker.retract(markedAfterReset, retractEvent({
    responseId: 'response-old',
    fragmentIds: [],
    workSequenceNo: 3
  }))

  assert.equal(findMessage(rebuilt, 'new-live').content, 'new base rebuilt')
  assert.equal(findMessage(rebuilt, 'new-live').execution_id, 'execution-a')
})
