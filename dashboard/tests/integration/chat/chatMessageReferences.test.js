import assert from 'node:assert/strict'
import test from 'node:test'
import { ref } from 'vue'

import { useChatComposer } from '../../../src/composables/chat/useChatComposer.js'
import { useChatMessageActions } from '../../../src/composables/chat/useChatMessageActions.js'
import { buildQuotedMessage } from '../../../src/utils/chatMessageReferences.js'
import { createDeferred, createHarness, createSession } from '../../chatDraftHarness.js'

const normalize = value => JSON.parse(JSON.stringify(value))

const makeQuote = label => {
  const path = `/uploads/${label}.txt`
  const content = `引用 ${label}`
  return buildQuotedMessage(
    {
      role: 'assistant',
      type: 'text',
      content,
      attachments: [path],
      attachment_types: { [path]: 'file' }
    },
    content,
    [{ name: `${label}.txt` }]
  )
}

const createComposer = harness => useChatComposer({
  chat: harness.chat,
  agentSettingSubmitting: harness.module.settings.agentSettingSubmitting,
  api: {},
  fileApi: {},
  notify: {
    warning: () => {},
    error: () => {},
    success: () => {}
  },
  translate: key => key,
  chatMainRef: ref(null)
})

const expectedReferences = (text, quote) => [{
  user_message: text,
  quoted_messages: [normalize(quote)]
}]

const getHttpPayload = harness => harness.apiState.completionRequests.at(-1)?.payload

const getWsPayload = harness => harness.wsManager.sent
  .filter(message => message.type === 'chat')
  .at(-1)

const assertQuotePreview = (harness, quote) => {
  assert.deepEqual(normalize(harness.chat.quotedMessage.value), normalize(quote))
}

const assertReferences = (payload, userMessage, text, quote) => {
  const references = normalize(payload.message_references)
  assert.deepEqual(references, expectedReferences(text, quote))
  assert.deepEqual(normalize(userMessage.message_references), references)
}

const sendWsAndAccept = async (harness, sendPromise, sessionId) => {
  await harness.flush()
  const payload = getWsPayload(harness)
  assert.ok(payload)
  harness.receiveWs({
    type: 'input_accepted',
    session_id: sessionId,
    request_id: payload.request_id,
    work_id: `work-${payload.request_id}`,
    submission_status: 'accepted'
  })
  await sendPromise
  await harness.flush()
  return payload
}

const sendComposer = async (harness, composer, mode, text, attachments = [], sessionId = 'A') => {
  harness.chat.inputMsg.value = text
  harness.chat.attachments.value = attachments
  const sendPromise = composer.send()
  if (mode === 'ws') return sendWsAndAccept(harness, sendPromise, sessionId)
  await sendPromise
  await harness.flush()
  return getHttpPayload(harness)
}

for (const mode of ['http', 'ws']) {
  test(`${mode} composer sends ordinary quoted text and omits references on the next plain message`, async t => {
    const harness = await createHarness(t, {
      sessions: [createSession('A', { source: mode })],
      initialRoute: { path: '/', query: { session_id: 'A' } }
    })
    await harness.flush()
    await harness.chat.setTransportMode(mode)
    await harness.flush()

    const composer = createComposer(harness)
    const quote = makeQuote(`${mode}-ordinary`)
    const text = `正文 ${mode}`
    await composer.handleQuoteMessage(quote)
    assertQuotePreview(harness, quote)

    const payload = await sendComposer(harness, composer, mode, text)
    const userMessage = harness.chat.messages.value
      .filter(message => message.role === 'user' && message.content === text)
      .at(-1)
    assert.ok(userMessage)
    assertReferences(payload, userMessage, text, quote)
    assert.equal(harness.chat.quotedMessage.value, null)

    const plainText = `后续纯正文 ${mode}`
    const plainPayload = await sendComposer(harness, composer, mode, plainText)
    const plainMessage = harness.chat.messages.value
      .filter(message => message.role === 'user' && message.content === plainText)
      .at(-1)
    assert.ok(plainMessage)
    assert.equal(Object.hasOwn(plainPayload, 'message_references'), false)
    assert.equal(plainMessage.message_references, null)
    assert.equal(harness.chat.quotedMessage.value, null)
  })
}

for (const mode of ['http', 'ws']) {
  test(`${mode} keeps a quote for empty drafts and sends it with an attachment-only draft`, async t => {
    const harness = await createHarness(t, {
      sessions: [createSession('A', { source: mode })],
      initialRoute: { path: '/', query: { session_id: 'A' } }
    })
    await harness.flush()
    await harness.chat.setTransportMode(mode)
    await harness.flush()

    const composer = createComposer(harness)
    const quote = makeQuote(`${mode}-attachment-only`)
    await composer.handleQuoteMessage(quote)
    const initialHttpCount = harness.apiState.completionRequests.length
    const initialWsCount = harness.wsManager.sent.filter(message => message.type === 'chat').length

    harness.chat.inputMsg.value = ''
    await composer.send()
    await harness.flush()
    assert.equal(harness.apiState.completionRequests.length, initialHttpCount)
    assert.equal(
      harness.wsManager.sent.filter(message => message.type === 'chat').length,
      initialWsCount
    )
    assertQuotePreview(harness, quote)

    harness.chat.inputMsg.value = '  '
    await composer.send()
    await harness.flush()
    assert.equal(harness.chat.inputMsg.value, '  ')
    assertQuotePreview(harness, quote)

    const attachment = {
      uid: `${mode}-new-file`,
      name: 'new.txt',
      path: '/uploads/new.txt'
    }
    const payload = await sendComposer(harness, composer, mode, '', [attachment])
    const userMessage = harness.chat.messages.value
      .filter(message => message.role === 'user' && message.content === '')
      .at(-1)
    assert.ok(userMessage)
    assert.deepEqual(normalize(payload.attachments), [attachment.path])
    assert.deepEqual(normalize(userMessage.attachments), [attachment.path])
    assertReferences(payload, userMessage, '', quote)
    assert.equal(harness.chat.quotedMessage.value, null)
  })
}

test('loading composer queue binds each queued message to its own quote snapshot', async t => {
  const firstResponse = createDeferred()
  const secondResponse = createDeferred()
  const harness = await createHarness(t, {
    sessions: [createSession('A', { source: 'http' })],
    initialRoute: { path: '/', query: { session_id: 'A' } },
    httpResponses: [firstResponse.promise, secondResponse.promise]
  })
  await harness.flush()
  await harness.chat.setTransportMode('http')
  await harness.flush()

  const composer = createComposer(harness)
  const firstQuote = makeQuote('queued-first')
  await composer.handleQuoteMessage(firstQuote)
  harness.chat.loading.value = true
  const firstAttachment = {
    uid: 'queued-first-file',
    name: 'first.txt',
    path: '/uploads/first.txt'
  }
  const firstText = '第一条排队输入'
  harness.chat.inputMsg.value = firstText
  harness.chat.attachments.value = [firstAttachment]
  await composer.send()
  await harness.flush()

  const firstPayload = getHttpPayload(harness)
  const firstMessage = harness.chat.messages.value
    .filter(message => message.role === 'user' && message.content === firstText)
    .at(-1)
  assert.ok(firstPayload)
  assert.ok(firstMessage)
  assertReferences(firstPayload, firstMessage, firstText, firstQuote)
  assert.equal(harness.chat.quotedMessage.value, null)

  const secondQuote = makeQuote('queued-second')
  await composer.handleQuoteMessage(secondQuote)
  assertQuotePreview(harness, secondQuote)
  const secondText = '第二条排队输入'
  harness.chat.inputMsg.value = secondText
  await composer.send()
  await harness.flush()

  const secondPayload = getHttpPayload(harness)
  const secondMessage = harness.chat.messages.value
    .filter(message => message.role === 'user' && message.content === secondText)
    .at(-1)
  assert.ok(secondPayload)
  assert.ok(secondMessage)
  assertReferences(secondPayload, secondMessage, secondText, secondQuote)
  assert.notDeepEqual(
    normalize(firstPayload.message_references),
    normalize(secondPayload.message_references)
  )
  assert.equal(harness.chat.quotedMessage.value, null)

  firstResponse.resolve({ session_id: 'A', work_id: 'queued-work-1', submission_status: 'accepted' })
  secondResponse.resolve({ session_id: 'A', work_id: 'queued-work-2', submission_status: 'accepted' })
  await harness.flush()
})

test('new-session HTTP retry reuses the same reference snapshot for both requests', async t => {
  const firstResponse = createDeferred()
  const harness = await createHarness(t, {
    sessions: [],
    httpResponses: [
      firstResponse.promise,
      { session_id: 'new-http', work_id: 'new-http-work', submission_status: 'accepted' }
    ]
  })
  await harness.flush()
  await harness.chat.setTransportMode('http')
  await harness.flush()

  const composer = createComposer(harness)
  const quote = makeQuote('new-session')
  const text = '新会话正文'
  await composer.handleQuoteMessage(quote)
  assertQuotePreview(harness, quote)
  harness.chat.inputMsg.value = text
  const sendPromise = composer.send()
  await harness.flush()

  const firstPayload = getHttpPayload(harness)
  assert.ok(firstPayload)
  assert.equal(firstPayload.session_id, null)
  assert.deepEqual(normalize(firstPayload.message_references), expectedReferences(text, quote))

  harness.sessions.push(createSession('new-http', { source: 'http' }))
  firstResponse.resolve({
    choices: [{
      finish_reason: 'new_session',
      message: { content: 'new-http' }
    }]
  })
  await sendPromise
  await harness.flush()

  assert.equal(harness.apiState.completionRequests.length, 2)
  const secondPayload = getHttpPayload(harness)
  assert.equal(secondPayload.session_id, 'new-http')
  assert.deepEqual(
    normalize(secondPayload.message_references),
    normalize(firstPayload.message_references)
  )
  const userMessage = harness.chat.messages.value
    .filter(message => message.role === 'user' && message.content === text)
    .at(-1)
  assert.ok(userMessage)
  assert.deepEqual(normalize(userMessage.message_references), normalize(firstPayload.message_references))
  assert.equal(harness.chat.currentSessionId.value, 'new-http')
  assert.equal(harness.chat.quotedMessage.value, null)
})

test('WebSocket connection failure falls back to HTTP without consuming a newly selected quote', async t => {
  const connection = createDeferred()
  const harness = await createHarness(t, {
    sessions: [createSession('A', {
      source: 'ws',
      is_loading: false,
      is_reply_running: false
    })],
    initialRoute: { path: '/', query: { session_id: 'A' } },
    httpResponses: [{ session_id: 'A', work_id: 'fallback-http-work', submission_status: 'accepted' }]
  })
  await harness.flush()
  assert.equal(harness.chat.currentSessionId.value, 'A')
  harness.chat.loading.value = false
  await harness.chat.setTransportMode('ws')
  harness.chat.disconnectWebSocket()
  harness.wsManager.connect = () => connection.promise

  const composer = createComposer(harness)
  const firstQuote = makeQuote('fallback-first')
  const secondQuote = makeQuote('fallback-next')
  const text = 'WS 失败后保留原引用'
  await composer.handleQuoteMessage(firstQuote)
  harness.chat.inputMsg.value = text
  const sendPromise = composer.send()
  await harness.flush()
  assert.equal(harness.wsManager.sent.filter(message => message.type === 'chat').length, 0)

  await composer.handleQuoteMessage(secondQuote)
  assertQuotePreview(harness, secondQuote)
  connection.reject(new Error('websocket unavailable'))
  await sendPromise
  await harness.flush()

  assert.equal(harness.chat.transportMode.value, 'http')
  assert.equal(harness.apiState.completionRequests.length, 1)
  const fallbackPayload = getHttpPayload(harness)
  const userMessage = harness.chat.messages.value
    .filter(message => message.role === 'user' && message.content === text)
    .at(-1)
  assert.ok(fallbackPayload)
  assert.ok(userMessage)
  assertReferences(fallbackPayload, userMessage, text, firstQuote)
  assert.deepEqual(normalize(harness.chat.quotedMessage.value), normalize(secondQuote))
})

test('switching sessions clears the active quote before it can reach another session', async t => {
  const harness = await createHarness(t, {
    sessions: [createSession('A'), createSession('B')],
    initialRoute: { path: '/', query: { session_id: 'A' } }
  })
  await harness.flush()

  const composer = createComposer(harness)
  const quoteA = makeQuote('session-a')
  await composer.handleQuoteMessage(quoteA)
  assertQuotePreview(harness, quoteA)

  harness.module.handleSelectSession(harness.sessions[1])
  await harness.flush()
  assert.equal(harness.chat.currentSessionId.value, 'B')
  assert.equal(harness.chat.quotedMessage.value, null)

  const quoteB = makeQuote('session-b')
  await composer.handleQuoteMessage(quoteB)
  assertQuotePreview(harness, quoteB)
  assert.notDeepEqual(normalize(harness.chat.quotedMessage.value), normalize(quoteA))
})

test('creating a new session clears the quote from the previous session', async t => {
  const harness = await createHarness(t, {
    sessions: [createSession('A')],
    initialRoute: { path: '/', query: { session_id: 'A' } }
  })
  await harness.flush()

  const composer = createComposer(harness)
  const quote = makeQuote('before-new-session')
  await composer.handleQuoteMessage(quote)
  assertQuotePreview(harness, quote)

  harness.module.handleCreateNewSession()
  await harness.flush()
  assert.equal(harness.chat.currentSessionId.value, null)
  assert.equal(harness.chat.quotedMessage.value, null)

  const newSessionQuote = makeQuote('new-session-only')
  await composer.handleQuoteMessage(newSessionQuote)
  assertQuotePreview(harness, newSessionQuote)
})

test('changing users clears the quote instead of carrying it across account state', async t => {
  const harness = await createHarness(t, {
    sessions: [createSession('A')],
    initialRoute: { path: '/', query: { session_id: 'A' } }
  })
  await harness.flush()

  const composer = createComposer(harness)
  const quote = makeQuote('user-a-only')
  await composer.handleQuoteMessage(quote)
  assertQuotePreview(harness, quote)

  harness.module.currentUid.value = 'user-b'
  assert.equal(harness.module.currentUid.value, 'user-b')
  assert.equal(harness.chat.quotedMessage.value, null)
  await harness.flush()
  assert.equal(harness.chat.quotedMessage.value, null)
})

for (const mode of ['http', 'ws']) {
  test(`${mode} shared message actions select an immutable quote before composer send`, async t => {
    const harness = await createHarness(t, {
      sessions: [createSession('A', { source: mode })],
      initialRoute: { path: '/', query: { session_id: 'A' } }
    })
    await harness.flush()
    await harness.chat.setTransportMode(mode)
    await harness.flush()

    const composer = createComposer(harness)
    const sourceQuote = buildQuotedMessage({
      role: 'user',
      type: 'text',
      content: '原始用户消息',
      attachments: ['/uploads/shared.png'],
      attachment_types: { '/uploads/shared.png': 'image' }
    })
    const quotedMessage = ref(sourceQuote)
    const readOnly = ref(false)
    const notifications = []
    const notify = {
      success: value => notifications.push(['success', value]),
      error: value => notifications.push(['error', value])
    }
    const { actions } = useChatMessageActions({
      quotedMessage,
      readOnly,
      onQuote: composer.handleQuoteMessage,
      notify,
      translate: key => key
    })
    const quoteAction = () => actions.value.find(action => action.id === 'quote')
    const initialHttpCount = harness.apiState.completionRequests.length
    const initialWsCount = harness.wsManager.sent.filter(message => message.type === 'chat').length

    assert.equal(quoteAction().disabled, false)
    await quoteAction().run(sourceQuote)
    await harness.flush()
    assert.equal(harness.apiState.completionRequests.length, initialHttpCount)
    assert.equal(
      harness.wsManager.sent.filter(message => message.type === 'chat').length,
      initialWsCount
    )

    const selectedSnapshot = normalize(harness.chat.quotedMessage.value)
    assert.equal(selectedSnapshot.role, 'user')
    assert.equal(selectedSnapshot.content, '原始用户消息')
    assert.deepEqual(selectedSnapshot.attachments, [{ type: 'image', path: '/uploads/shared.png' }])

    readOnly.value = true
    assert.equal(quoteAction().disabled, true)
    readOnly.value = false
    assert.equal(quoteAction().disabled, false)

    const secondSourceQuote = buildQuotedMessage({
      role: 'assistant',
      type: 'text',
      content: '另一条助手消息',
      attachments: ['/uploads/second.txt']
    })
    const secondSelected = ref(null)
    const secondActions = useChatMessageActions({
      quotedMessage: ref(secondSourceQuote),
      readOnly: ref(false),
      onQuote: quote => { secondSelected.value = quote },
      notify,
      translate: key => key
    })
    await secondActions.actions.value.find(action => action.id === 'quote').run(secondSourceQuote)
    assert.deepEqual(normalize(secondSelected.value), normalize(secondSourceQuote))
    assert.deepEqual(normalize(harness.chat.quotedMessage.value), selectedSnapshot)

    sourceQuote.content = '修改后的源消息'
    sourceQuote.attachments[0].path = '/uploads/mutated.png'
    assert.deepEqual(normalize(harness.chat.quotedMessage.value), selectedSnapshot)

    const text = `共享 action ${mode} 正文`
    const payload = await sendComposer(harness, composer, mode, text)
    const userMessage = harness.chat.messages.value
      .filter(message => message.role === 'user' && message.content === text)
      .at(-1)
    assert.ok(userMessage)
    assertReferences(payload, userMessage, text, selectedSnapshot)
    assert.equal(harness.chat.quotedMessage.value, null)
    assert.equal(harness.apiState.completionRequests.length, initialHttpCount + (mode === 'http' ? 1 : 0))
    assert.equal(
      harness.wsManager.sent.filter(message => message.type === 'chat').length,
      initialWsCount + (mode === 'ws' ? 1 : 0)
    )
  })
}
