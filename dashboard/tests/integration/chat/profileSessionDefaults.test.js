import assert from 'node:assert/strict'
import test from 'node:test'
import { watch } from 'vue'

import { defaultSessionSettings } from '../../../src/constants/index.js'
import { createDeferred, createHarness, createSession } from '../../chatDraftHarness.js'

const userDefaultSettings = {
  goal_mode: false,
  max_turns: 11,
  stream_llm_request: false,
  enable_markdown: false,
  show_tool_calls: false,
  show_reasoning: false
}

const alternateSettings = {
  goal_mode: true,
  max_turns: 7,
  stream_llm_request: true,
  enable_markdown: true,
  show_tool_calls: true,
  show_reasoning: true
}

const makeProfile = (id, uid, isDefault, session) => ({
  id,
  uid,
  is_default: isDefault,
  configs: { session }
})

const makeProfiles = () => ({
  items: [
    makeProfile(1, 'user-a', true, userDefaultSettings),
    makeProfile(2, 'user-a', false, alternateSettings)
  ],
  currentUid: 'user-a'
})

const readDraftSettings = chat => ({
  goal_mode: chat.currentSessionGoalMode.value,
  max_turns: chat.currentSessionMaxTurns.value,
  stream_llm_request: chat.transportMode.value === 'ws',
  enable_markdown: chat.enableMarkdownDefault.value,
  show_tool_calls: chat.currentSessionShowToolCalls.value,
  show_reasoning: chat.currentSessionShowReasoning.value
})

const readSessionSettings = session => ({
  goal_mode: session.goal_mode,
  max_turns: session.max_turns,
  stream_llm_request: session.source === 'ws',
  enable_markdown: session.enable_markdown,
  show_tool_calls: session.show_tool_calls,
  show_reasoning: session.show_reasoning
})

const makeServerSession = (sessionId, request, source) => createSession(sessionId, {
  source,
  goal_mode: request.goal_mode,
  max_turns: request.max_turns,
  enable_markdown: request.enable_markdown,
  show_tool_calls: request.show_tool_calls,
  show_reasoning: request.show_reasoning
})

const observeFirstSessionSettings = (t, chat, sessionId) => {
  let snapshot
  const stop = watch(() => chat.currentSessionId.value, selectedId => {
    if (selectedId !== sessionId || snapshot !== undefined) return
    const session = chat.sessions.value.find(item => item.session_id === sessionId)
    if (session) snapshot = readSessionSettings(session)
  }, { flush: 'sync' })
  t.after(stop)
  return () => snapshot
}

test('new drafts follow the user default profile and explicit profile selection', async t => {
  const harness = await createHarness(t, { sessions: [], profiles: makeProfiles() })
  await harness.flush()

  assert.deepEqual(readDraftSettings(harness.chat), userDefaultSettings)

  harness.chat.newSessionProfileOverrideId.value = 2
  await harness.flush()
  assert.deepEqual(readDraftSettings(harness.chat), alternateSettings)

  harness.chat.newSessionProfileOverrideId.value = null
  await harness.flush()
  assert.deepEqual(readDraftSettings(harness.chat), userDefaultSettings)
})

test('a different user default profile is never used for the current user', async t => {
  const harness = await createHarness(t, {
    sessions: [],
    profiles: {
      items: [makeProfile(9, 'user-b', true, alternateSettings)],
      currentUid: 'user-a'
    }
  })
  await harness.flush()

  assert.deepEqual(readDraftSettings(harness.chat), defaultSessionSettings())
})

test('createNewSession resets edited drafts and temporary profile selection to the user default', async t => {
  const priorSession = createSession('prior', {
    source: 'ws',
    enable_markdown: true,
    show_tool_calls: true,
    show_reasoning: true,
    goal_mode: true,
    max_turns: 27
  })
  const harness = await createHarness(t, {
    sessions: [priorSession],
    profiles: makeProfiles(),
    initialRoute: { path: '/', query: { session_id: 'prior' } }
  })
  await harness.flush()

  assert.equal(harness.chat.currentSessionId.value, 'prior')
  harness.chat.createNewSession()
  await harness.flush()
  assert.equal(harness.chat.currentSessionId.value, null)
  assert.deepEqual(readDraftSettings(harness.chat), userDefaultSettings)

  harness.chat.newSessionProfileOverrideId.value = 2
  await harness.flush()
  assert.deepEqual(readDraftSettings(harness.chat), alternateSettings)

  harness.chat.enableMarkdownDefault.value = false
  harness.chat.currentSessionShowToolCalls.value = false
  harness.chat.currentSessionShowReasoning.value = false
  harness.chat.currentSessionGoalMode.value = false
  harness.chat.currentSessionMaxTurns.value = 17
  await harness.chat.setTransportMode('http')
  harness.chat.createNewSession()
  await harness.flush()

  assert.equal(harness.chat.currentSessionId.value, null)
  assert.equal(harness.chat.newSessionProfileOverrideId.value, null)
  assert.deepEqual(readDraftSettings(harness.chat), userDefaultSettings)
})

test('loading an existing session preserves its own settings instead of applying profile defaults', async t => {
  const existingSession = createSession('existing', {
    source: 'ws',
    enable_markdown: true,
    show_tool_calls: true,
    show_reasoning: true,
    goal_mode: true,
    max_turns: 23
  })
  const harness = await createHarness(t, {
    sessions: [existingSession],
    profiles: makeProfiles(),
    initialRoute: { path: '/', query: { session_id: 'existing' } }
  })
  await harness.flush()

  assert.equal(harness.chat.currentSessionId.value, 'existing')
  const loadedSession = harness.chat.sessions.value.find(session => session.session_id === 'existing')
  assert.deepEqual(readSessionSettings(loadedSession), {
    goal_mode: true,
    max_turns: 23,
    stream_llm_request: true,
    enable_markdown: true,
    show_tool_calls: true,
    show_reasoning: true
  })
})

test('the first HTTP send preserves false settings and snapshots them at new-session handshake', async t => {
  const firstResponse = createDeferred()
  const harness = await createHarness(t, {
    sessions: [],
    profiles: makeProfiles(),
    httpResponses: ({ index }) => index === 0
      ? firstResponse.promise
      : { session_id: 'http-new', work_id: 'http-work', submission_status: 'accepted' }
  })
  await harness.flush()
  assert.deepEqual(readDraftSettings(harness.chat), userDefaultSettings)

  harness.module.inputMsg.value = 'first HTTP message'
  const sendPromise = harness.module.send()
  await harness.flush()

  const firstRequest = harness.apiState.completionRequests[0].payload
  assert.equal(firstRequest.session_id, null)
  assert.equal(firstRequest.enable_markdown, false)
  assert.equal(firstRequest.show_tool_calls, false)
  assert.equal(firstRequest.show_reasoning, false)
  assert.equal(firstRequest.goal_mode, false)
  assert.equal(firstRequest.max_turns, 11)

  harness.chat.enableMarkdownDefault.value = true
  harness.chat.currentSessionShowToolCalls.value = true
  harness.chat.currentSessionShowReasoning.value = true
  harness.chat.currentSessionGoalMode.value = true
  harness.chat.currentSessionMaxTurns.value = 7
  const initialSessionSnapshot = observeFirstSessionSettings(t, harness.chat, 'http-new')
  harness.sessions.push(makeServerSession('http-new', firstRequest, 'http'))
  firstResponse.resolve({
    choices: [{ finish_reason: 'new_session', message: { content: 'http-new' } }]
  })
  await sendPromise
  await harness.flush()

  assert.deepEqual(initialSessionSnapshot(), userDefaultSettings)
  const newSession = harness.chat.sessions.value.find(session => session.session_id === 'http-new')
  assert.deepEqual(readSessionSettings(newSession), userDefaultSettings)
  assert.equal(newSession.source, 'http')
  assert.equal(harness.apiState.completionRequests.length, 2)
})

test('the first WebSocket send carries default settings and a temporarily enabled switch', async t => {
  const harness = await createHarness(t, { sessions: [], profiles: makeProfiles() })
  await harness.flush()
  assert.deepEqual(readDraftSettings(harness.chat), userDefaultSettings)
  assert.equal(harness.chat.currentSessionShowToolCalls.value, false)

  await harness.chat.setTransportMode('ws')
  harness.chat.currentSessionShowToolCalls.value = true
  harness.module.inputMsg.value = 'first WebSocket message'
  const sendPromise = harness.module.send()
  await harness.flush()

  const request = harness.wsManager.sent.findLast(item => item.type === 'chat')
  assert.ok(request)
  assert.equal(request.session_id, null)
  assert.equal(request.enable_markdown, false)
  assert.equal(request.show_tool_calls, true)
  assert.equal(request.show_reasoning, false)
  assert.equal(request.goal_mode, false)
  assert.equal(request.max_turns, 11)

  const initialSessionSnapshot = observeFirstSessionSettings(t, harness.chat, 'ws-new')
  harness.sessions.push(makeServerSession('ws-new', request, 'ws'))
  harness.receiveWs({
    type: 'session_id',
    session_id: 'ws-new',
    request_id: request.request_id
  })
  harness.receiveWs({
    type: 'input_accepted',
    session_id: 'ws-new',
    request_id: request.request_id
  })
  await sendPromise
  await harness.flush()

  assert.deepEqual(initialSessionSnapshot(), {
    ...userDefaultSettings,
    stream_llm_request: true,
    show_tool_calls: true
  })
  const newSession = harness.chat.sessions.value.find(session => session.session_id === 'ws-new')
  assert.deepEqual(readSessionSettings(newSession), {
    ...userDefaultSettings,
    stream_llm_request: true,
    show_tool_calls: true
  })
  assert.equal(newSession.source, 'ws')
})

test('new-session sends wait for profiles, preserve drafts on failure, and retry only on user action', async t => {
  const firstProfileLoad = createDeferred()
  const retryProfileLoad = createDeferred()
  const firstHttpResponse = createDeferred()
  const attachment = { uid: 'draft-file', name: 'draft.txt', path: '/uploads/draft.txt' }
  const harness = await createHarness(t, {
    sessions: [],
    profiles: ({ index }) => index === 0 ? firstProfileLoad.promise : retryProfileLoad.promise,
    httpResponses: ({ index }) => index === 0
      ? firstHttpResponse.promise
      : { session_id: 'profile-ready', work_id: 'profile-work', submission_status: 'accepted' }
  })
  await harness.flush()

  const assertPendingDraft = () => {
    assert.equal(harness.module.inputMsg.value, 'send after profiles load')
    assert.deepEqual(harness.chat.attachments.value, [attachment])
    assert.equal(harness.apiState.completionRequests.length, 0)
    assert.deepEqual(harness.wsManager.sent.filter(item => item.type === 'chat'), [])
  }

  harness.module.inputMsg.value = 'send after profiles load'
  harness.chat.attachments.value = [attachment]
  await harness.module.send()
  await harness.flush()
  assert.equal(harness.apiState.profileRequests.length, 1)
  assertPendingDraft()

  firstProfileLoad.reject(new Error('profiles unavailable'))
  await harness.flush()
  assert.equal(harness.module.settings.profilesLoading.value, false)
  assert.equal(harness.module.currentUid.value, null)
  await harness.module.send()
  await harness.flush()
  assertPendingDraft()

  const retryPromise = harness.module.settings.loadProfiles()
  await harness.flush()
  assert.equal(harness.apiState.profileRequests.length, 2)
  assert.equal(harness.module.settings.profilesLoading.value, true)
  await harness.module.send()
  await harness.flush()
  assertPendingDraft()

  retryProfileLoad.resolve(makeProfiles())
  await retryPromise
  await harness.flush()
  assert.equal(harness.module.currentUid.value, 'user-a')
  assert.equal(harness.chat.transportMode.value, 'http')
  assert.deepEqual(readDraftSettings(harness.chat), userDefaultSettings)
  assertPendingDraft()

  const sendPromise = harness.module.send()
  await harness.flush()
  const firstRequest = harness.apiState.completionRequests[0].payload
  assert.equal(firstRequest.session_id, null)
  assert.equal(firstRequest.message, 'send after profiles load')
  assert.deepEqual(firstRequest.attachments, [attachment.path])
  assert.equal(firstRequest.enable_markdown, false)
  assert.equal(firstRequest.show_tool_calls, false)
  assert.equal(firstRequest.show_reasoning, false)
  assert.equal(firstRequest.goal_mode, false)
  assert.equal(firstRequest.max_turns, 11)
  assert.deepEqual(harness.wsManager.sent.filter(item => item.type === 'chat'), [])

  harness.sessions.push(makeServerSession('profile-ready', firstRequest, 'http'))
  firstHttpResponse.resolve({
    choices: [{ finish_reason: 'new_session', message: { content: 'profile-ready' } }]
  })
  await sendPromise
  await harness.flush()

  assert.equal(harness.apiState.completionRequests.length, 2)
  assert.equal(harness.apiState.completionRequests[1].payload.session_id, 'profile-ready')
  assert.deepEqual(harness.apiState.completionRequests[1].payload.attachments, [attachment.path])
})

test('an existing HTTP session remains sendable while profiles are loading', async t => {
  const profileLoad = createDeferred()
  const session = createSession('existing-http', { source: 'http' })
  const harness = await createHarness(t, {
    sessions: [session],
    profiles: () => profileLoad.promise,
    initialRoute: { path: '/', query: { session_id: 'existing-http' } }
  })
  await harness.flush()

  assert.equal(harness.module.currentSessionId.value, 'existing-http')
  assert.equal(harness.module.settings.profilesLoading.value, true)
  harness.module.inputMsg.value = 'send into existing session'
  await harness.module.send()
  await harness.flush()

  assert.equal(harness.apiState.completionRequests.length, 1)
  const request = harness.apiState.completionRequests[0].payload
  assert.equal(request.session_id, 'existing-http')
  for (const field of [
    'profile_override_id',
    'enable_markdown',
    'show_tool_calls',
    'show_reasoning',
    'goal_mode',
    'max_turns'
  ]) {
    assert.equal(Object.hasOwn(request, field), false, `${field} should only be sent for new sessions`)
  }
  assert.deepEqual(harness.wsManager.sent.filter(item => item.type === 'chat'), [])
})
