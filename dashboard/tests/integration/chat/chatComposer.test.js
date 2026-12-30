import test from 'node:test'
import assert from 'node:assert/strict'
import { nextTick, ref } from 'vue'
import { useChatComposer } from '../../../src/composables/chat/useChatComposer.js'
import { createHarness } from './sessionNavigationHarness.js'

function deferred() {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

function _dragEvent(target, dataTransfer = { types: ['Files'], files: [] }, relatedTarget = null) {
  return {
    target,
    dataTransfer,
    relatedTarget,
    defaultPrevented: false,
    preventDefault() {
      this.defaultPrevented = true
    }
  }
}

function makeFixture() {
  const sendPayloads = []
  const sentQuotedMessages = []
  const enqueuePayloads = []
  const guidanceRequests = []
  const uploadRequests = []
  const notifications = {
    warning: [],
    error: [],
    success: []
  }
  const sessionsLoaded = []
  const scrollCalls = []
  const agentSettingSubmitting = ref(false)

  const chat = {
    isStopping: ref(false),
    isReplyRunning: ref(false),
    modeSettingSubmitting: ref(false),
    isCurrentSessionReadOnly: ref(false),
    inputMsg: ref(''),
    currentSessionId: ref('session-a'),
    messages: ref([]),
    quotedMessage: ref(null),
    messageList: ref({
      async scrollToBottom(behavior) {
        scrollCalls.push(behavior)
      }
    }),
    loading: ref(false),
    attachments: ref([]),
    async loadSessions() {
      sessionsLoaded.push(true)
    },
    async send() {
      sendPayloads.push({
        content: chat.inputMsg.value,
        attachments: chat.attachments.value.map(attachment => ({ ...attachment }))
      })
      sentQuotedMessages.push(chat.quotedMessage.value)
    },
    enqueueMessage(content, attachmentList) {
      enqueuePayloads.push({
        content,
        attachments: attachmentList.map(attachment => ({ ...attachment }))
      })
    },
    quoteMessage(quote) {
      if (chat.isCurrentSessionReadOnly.value) return false
      const snapshot = {
        role: quote?.role,
        content: quote?.content,
        title: quote?.title,
        attachments: Array.isArray(quote?.attachments)
          ? quote.attachments.map(({ type, path }) => ({ type, path }))
          : []
      }
      chat.quotedMessage.value = snapshot
      return true
    },
    clearQuotedMessage() {
      chat.quotedMessage.value = null
    }
  }

  const api = {
    guidanceResponse: {
      data: {
        data: {
          id: 'default-guidance',
          role: 'user',
          content: 'default'
        }
      }
    },
    async createGuidance(payload) {
      guidanceRequests.push({ ...payload })
      return api.guidanceResponse
    }
  }

  const fileApi = {
    uploadResponse: {
      data: {
        filename: 'server-file.txt',
        path: '/uploads/server-file.txt'
      }
    },
    async upload(file, sessionId) {
      uploadRequests.push({ file, sessionId })
      return fileApi.uploadResponse
    }
  }

  const notify = {
    warning(value) {
      notifications.warning.push(value)
    },
    error(value) {
      notifications.error.push(value)
    },
    success(value) {
      notifications.success.push(value)
    }
  }

  const composer = useChatComposer({
    chat,
    agentSettingSubmitting,
    api,
    fileApi,
    notify,
    translate: key => key,
    chatMainRef: ref({ contains: target => target === 'message' || target === 'input' })
  })

  return {
    chat,
    agentSettingSubmitting,
    api,
    fileApi,
    composer,
    sendPayloads,
    sentQuotedMessages,
    enqueuePayloads,
    guidanceRequests,
    uploadRequests,
    notifications,
    sessionsLoaded,
    scrollCalls
  }
}

test('sends normally, queues while loading, and preserves empty loading input', async () => {
  const fixture = makeFixture()
  const { chat, composer, sendPayloads, enqueuePayloads } = fixture
  const attachment = { uid: 'attachment-1', name: 'notes.txt', path: '/notes.txt' }

  chat.inputMsg.value = 'hello with attachment'
  chat.attachments.value = [attachment]
  composer.uploadFileList.value = [{ uid: attachment.uid, name: attachment.name }]

  await composer.send()

  assert.deepEqual(sendPayloads, [{
    content: 'hello with attachment',
    attachments: [attachment]
  }])
  assert.deepEqual(composer.uploadFileList.value, [])

  chat.loading.value = true
  chat.inputMsg.value = 'queued text'
  chat.attachments.value = [attachment]
  composer.uploadFileList.value = [{ uid: attachment.uid, name: attachment.name }]

  await composer.send()

  assert.deepEqual(enqueuePayloads, [{
    content: 'queued text',
    attachments: [attachment]
  }])
  assert.equal(chat.inputMsg.value, '')
  assert.deepEqual(chat.attachments.value, [])
  assert.deepEqual(composer.uploadFileList.value, [])

  const queuedList = [{ uid: 'existing-upload', name: 'existing.txt' }]
  chat.inputMsg.value = '  '
  chat.attachments.value = []
  composer.uploadFileList.value = queuedList

  await composer.send()

  assert.equal(enqueuePayloads.length, 1)
  assert.equal(chat.inputMsg.value, '  ')
  assert.deepEqual(chat.attachments.value, [])
  assert.deepEqual(composer.uploadFileList.value, queuedList)
})

test('switches reply action for typed drafts and queues only submitted text', async () => {
  const { chat, composer, sendPayloads, enqueuePayloads } = makeFixture()

  assert.equal(composer.showStopReply.value, false)
  assert.equal(composer.actionButtonLabel.value, 'chat.send_message')

  chat.isReplyRunning.value = true
  assert.equal(composer.showStopReply.value, true)
  assert.equal(composer.actionButtonLabel.value, 'chat.stop_reply')

  chat.inputMsg.value = '   '
  assert.equal(composer.showStopReply.value, true)
  assert.equal(composer.actionButtonLabel.value, 'chat.stop_reply')

  chat.inputMsg.value = 'h'
  assert.equal(composer.showStopReply.value, false)
  assert.equal(composer.actionButtonLabel.value, 'chat.send_message')
  chat.inputMsg.value = 'hello during reply'
  assert.equal(composer.showStopReply.value, false)
  assert.equal(composer.actionButtonLabel.value, 'chat.send_message')

  chat.loading.value = true
  await composer.send()

  assert.deepEqual(enqueuePayloads, [{ content: 'hello during reply', attachments: [] }])
  assert.deepEqual(sendPayloads, [])
  assert.equal(chat.inputMsg.value, '')
  assert.equal(composer.showStopReply.value, true)
  assert.equal(composer.actionButtonLabel.value, 'chat.stop_reply')

  await composer.send()
  assert.equal(enqueuePayloads.length, 1)

  chat.inputMsg.value = 'draft to clear'
  assert.equal(composer.showStopReply.value, false)
  chat.inputMsg.value = ''
  assert.equal(composer.showStopReply.value, true)
  assert.equal(composer.actionButtonLabel.value, 'chat.stop_reply')
})

test('switches reply action for attachments and queues attachment-only drafts', async () => {
  const { chat, composer, sendPayloads, enqueuePayloads } = makeFixture()
  const attachment = { uid: 'reply-attachment', name: 'reply.txt', path: '/reply.txt' }
  const uploadItem = { uid: attachment.uid, name: attachment.name }

  chat.isReplyRunning.value = true
  chat.attachments.value = [attachment]
  composer.uploadFileList.value = [uploadItem]

  assert.equal(composer.showStopReply.value, false)
  assert.equal(composer.actionButtonLabel.value, 'chat.send_message')

  composer.handleRemoveCustomFile(attachment)
  composer.handleRemoveCustomFile(attachment)
  assert.deepEqual(chat.attachments.value, [])
  assert.deepEqual(composer.uploadFileList.value, [])
  assert.equal(composer.showStopReply.value, true)
  assert.equal(composer.actionButtonLabel.value, 'chat.stop_reply')

  chat.attachments.value = [attachment]
  composer.uploadFileList.value = [uploadItem]
  chat.loading.value = true
  assert.equal(composer.showStopReply.value, false)

  await composer.send()

  assert.deepEqual(enqueuePayloads, [{ content: '', attachments: [attachment] }])
  assert.deepEqual(sendPayloads, [])
  assert.deepEqual(chat.attachments.value, [])
  assert.deepEqual(composer.uploadFileList.value, [])
  assert.equal(composer.showStopReply.value, true)
  assert.equal(composer.actionButtonLabel.value, 'chat.stop_reply')
})

test('keeps stopping action dominant and preserves drafts until stopping ends', async () => {
  const { chat, composer, sendPayloads, enqueuePayloads } = makeFixture()
  const attachment = { uid: 'stopping-attachment', name: 'keep.txt', path: '/keep.txt' }
  const uploadItem = { uid: attachment.uid, name: attachment.name }

  chat.isStopping.value = true
  chat.isReplyRunning.value = true
  chat.loading.value = true
  chat.inputMsg.value = 'keep this draft'
  chat.attachments.value = [attachment]
  composer.uploadFileList.value = [uploadItem]

  assert.equal(composer.showStopReply.value, true)
  assert.equal(composer.actionButtonLabel.value, 'chat.stopping_reply')

  await composer.send()

  assert.deepEqual(sendPayloads, [])
  assert.deepEqual(enqueuePayloads, [])
  assert.equal(chat.inputMsg.value, 'keep this draft')
  assert.deepEqual(chat.attachments.value, [attachment])
  assert.deepEqual(composer.uploadFileList.value, [uploadItem])

  chat.isReplyRunning.value = false
  assert.equal(composer.showStopReply.value, true)
  assert.equal(composer.actionButtonLabel.value, 'chat.stopping_reply')

  chat.isStopping.value = false
  assert.equal(composer.showStopReply.value, false)
  assert.equal(composer.actionButtonLabel.value, 'chat.send_message')
  assert.equal(chat.inputMsg.value, 'keep this draft')
  assert.deepEqual(chat.attachments.value, [attachment])
})

test('stopping or submitting settings blocks send without changing input or attachments', async () => {
  const blockedCases = [
    ['stopping', 'isStopping'],
    ['mode', 'modeSettingSubmitting'],
    ['agent', 'agentSettingSubmitting']
  ]

  for (const [, blocker] of blockedCases) {
    const fixture = makeFixture()
    const { chat, composer, agentSettingSubmitting, sendPayloads, enqueuePayloads } = fixture
    const attachment = { uid: `blocked-${blocker}`, name: 'blocked.txt', path: '/blocked.txt' }
    const uploadList = [{ uid: attachment.uid, name: attachment.name }]

    if (blocker === 'agentSettingSubmitting') {
      agentSettingSubmitting.value = true
    } else {
      chat[blocker].value = true
    }
    chat.loading.value = true
    chat.inputMsg.value = `keep-${blocker}`
    chat.attachments.value = [attachment]
    composer.uploadFileList.value = uploadList

    await composer.send()

    assert.deepEqual(sendPayloads, [])
    assert.deepEqual(enqueuePayloads, [])
    assert.equal(chat.inputMsg.value, `keep-${blocker}`)
    assert.deepEqual(chat.attachments.value, [attachment])
    assert.deepEqual(composer.uploadFileList.value, uploadList)
  }
})

test('quotes writable messages and focuses the input after the next tick', async () => {
  const { chat, composer } = makeFixture()
  const focusCalls = []
  const quote = {
    role: 'assistant',
    content: 'quoted response',
    title: 'response.txt',
    attachments: [{ type: 'file', path: '/response.txt' }]
  }
  composer.chatInputRef.value = {
    focus() {
      focusCalls.push(true)
    }
  }

  const pending = composer.handleQuoteMessage(quote)

  assert.deepEqual(chat.quotedMessage.value, quote)
  assert.notStrictEqual(chat.quotedMessage.value, quote)
  assert.deepEqual(chat.quotedMessage.value.attachments, quote.attachments)
  assert.equal(focusCalls.length, 0)

  await pending

  assert.equal(focusCalls.length, 1)
})

test('keeps the existing quote and does not focus when quoting a read-only session', async () => {
  const { chat, composer } = makeFixture()
  const focusCalls = []
  const existingQuote = {
    role: 'user',
    content: 'existing quote',
    title: null,
    attachments: []
  }
  const requestedQuote = {
    role: 'assistant',
    content: 'new quote',
    title: null,
    attachments: []
  }
  composer.chatInputRef.value = {
    focus() {
      focusCalls.push(true)
    }
  }

  assert.equal(chat.quoteMessage(existingQuote), true)
  const storedQuote = chat.quotedMessage.value
  chat.isCurrentSessionReadOnly.value = true

  await composer.handleQuoteMessage(requestedQuote)

  assert.strictEqual(chat.quotedMessage.value, storedQuote)
  assert.equal(focusCalls.length, 0)
})

test('creates external guidance with trimmed payload, deduplicates db_id, and isolates late responses', async () => {
  const fixture = makeFixture()
  const {
    chat,
    composer,
    api,
    guidanceRequests,
    notifications,
    sessionsLoaded,
    scrollCalls
  } = fixture

  chat.isCurrentSessionReadOnly.value = true
  chat.currentSessionId.value = 'session-a'
  chat.inputMsg.value = '  first guidance  '
  api.guidanceResponse = {
    data: {
      data: {
        id: 'persistent-guidance-1',
        db_id: 'db-guidance-1',
        role: 'user',
        content: 'first guidance'
      }
    }
  }

  await composer.send()

  assert.deepEqual(guidanceRequests, [{
    session_id: 'session-a',
    content: 'first guidance'
  }])
  assert.deepEqual(chat.messages.value, [{
    id: 'persistent-guidance-1',
    db_id: 'db-guidance-1',
    role: 'user',
    content: 'first guidance'
  }])
  assert.equal(chat.inputMsg.value, '')
  assert.deepEqual(scrollCalls, ['auto'])
  assert.deepEqual(notifications.success, ['chat.guidance_created'])
  assert.equal(sessionsLoaded.length, 1)

  chat.messages.value.push({ db_id: 'db-existing', role: 'user', content: 'existingmessage' })
  chat.inputMsg.value = 'existingmessage'
  api.guidanceResponse = {
    data: {
      data: {
        id: 'persistent-guidance-2',
        db_id: 'db-existing',
        role: 'user',
        content: 'existingmessage'
      }
    }
  }

  await composer.send()

  assert.deepEqual(guidanceRequests[1], {
    session_id: 'session-a',
    content: 'existingmessage'
  })
  assert.equal(chat.messages.value.length, 2)
  assert.equal(chat.inputMsg.value, '')
  assert.equal(sessionsLoaded.length, 2)

  const pending = deferred()
  const lateFixture = makeFixture()
  lateFixture.chat.isCurrentSessionReadOnly.value = true
  lateFixture.chat.currentSessionId.value = 'session-a'
  lateFixture.chat.inputMsg.value = '  late A  '
  lateFixture.api.createGuidance = payload => {
    lateFixture.guidanceRequests.push({ ...payload })
    return pending.promise
  }

  const firstSend = lateFixture.composer.send()
  await nextTick()

  const repeatedSend = lateFixture.composer.send()
  await repeatedSend
  assert.equal(lateFixture.guidanceRequests.length, 1)
  assert.equal(lateFixture.composer.guidanceSubmitting.value, true)

  lateFixture.chat.currentSessionId.value = 'session-b'
  lateFixture.chat.inputMsg.value = 'new B input'
  pending.resolve({
    data: {
      data: {
        id: 'late-guidance-a',
        role: 'user',
        content: 'late A'
      }
    }
  })
  await firstSend

  assert.deepEqual(lateFixture.chat.messages.value, [])
  assert.equal(lateFixture.chat.inputMsg.value, 'new B input')
  assert.equal(lateFixture.composer.guidanceSubmitting.value, false)
})

test('sends each audit decision word and blocks decisions for read-only, loading, or agent submission', async () => {
  const fixture = makeFixture()
  const { chat, composer, agentSettingSubmitting, sendPayloads, sentQuotedMessages } = fixture
  const decisions = [
    ['approve', 'chat.audit_approve_word'],
    ['ignore', 'chat.audit_ignore_word'],
    ['reject', 'chat.audit_reject_word']
  ]

  for (const [decision, translatedWord] of decisions) {
    chat.inputMsg.value = 'old audit input'
    chat.attachments.value = [{ uid: `${decision}-file`, path: `/${decision}` }]
    assert.equal(chat.quoteMessage({
      role: 'assistant',
      content: `old ${decision} quote`,
      title: null,
      attachments: []
    }), true)

    await composer.handleAuditDecision({ decision })

    assert.equal(chat.inputMsg.value, translatedWord)
    assert.deepEqual(chat.attachments.value, [])
    assert.equal(chat.quotedMessage.value, null)
    assert.equal(sentQuotedMessages[sentQuotedMessages.length - 1], null)
  }

  assert.deepEqual(sendPayloads, decisions.map(([, translatedWord]) => ({
    content: translatedWord,
    attachments: []
  })))

  const blockedCases = [
    ['read-only', () => { chat.isCurrentSessionReadOnly.value = true }],
    ['loading', () => { chat.loading.value = true }],
    ['agent', () => { agentSettingSubmitting.value = true }]
  ]

  for (const [, setBlocker] of blockedCases) {
    chat.isCurrentSessionReadOnly.value = false
    chat.loading.value = false
    agentSettingSubmitting.value = false
    assert.equal(chat.quoteMessage({
      role: 'user',
      content: 'preserve audit quote',
      title: null,
      attachments: []
    }), true)
    setBlocker()
    chat.inputMsg.value = 'preserve audit input'
    chat.attachments.value = [{ uid: 'preserve-file', path: '/preserve' }]
    const inputBefore = chat.inputMsg.value
    const attachmentsBefore = [...chat.attachments.value]
    const quotedMessageBefore = chat.quotedMessage.value
    const sendCountBefore = sendPayloads.length

    await composer.handleAuditDecision({ decision: 'approve' })

    assert.equal(sendPayloads.length, sendCountBefore)
    assert.equal(chat.inputMsg.value, inputBefore)
    assert.deepEqual(chat.attachments.value, attachmentsBefore)
    assert.strictEqual(chat.quotedMessage.value, quotedMessageBefore)
  }
})

test('uploads plain files, records backend paths, reports callbacks, and removes repeatedly', async () => {
  const fixture = makeFixture()
  const {
    chat,
    composer,
    fileApi,
    uploadRequests,
    notifications
  } = fixture
  const file = {
    uid: 'plain-file-1',
    name: 'report.txt',
    type: 'text/plain',
    size: 12
  }
  const successResults = []
  const errors = []

  await composer.handleUpload({
    file,
    onSuccess: value => successResults.push(value),
    onError: error => errors.push(error)
  })

  assert.deepEqual(uploadRequests, [{ file, sessionId: 'session-a' }])
  assert.deepEqual(chat.attachments.value, [{
    uid: 'plain-file-1',
    name: 'server-file.txt',
    path: '/uploads/server-file.txt'
  }])
  assert.deepEqual(composer.uploadFileList.value, [{
    uid: 'plain-file-1',
    name: 'report.txt',
    status: 'success',
    url: ''
  }])
  assert.deepEqual(successResults, [fileApi.uploadResponse.data])
  assert.deepEqual(errors, [])
  assert.deepEqual(notifications.success, ['chat.upload_success'])

  composer.handleRemoveCustomFile(file)
  composer.handleRemoveCustomFile(file)
  assert.deepEqual(chat.attachments.value, [])
  assert.deepEqual(composer.uploadFileList.value, [])

  const failedFixture = makeFixture()
  const failedError = new Error('backend rejected file')
  failedFixture.fileApi.upload = async () => {
    throw failedError
  }
  const failedSuccess = []
  const failedErrors = []

  await failedFixture.composer.handleUpload({
    file: {
      uid: 'failed-file',
      name: 'failed.txt',
      type: 'text/plain'
    },
    onSuccess: value => failedSuccess.push(value),
    onError: error => failedErrors.push(error)
  })

  assert.deepEqual(failedSuccess, [])
  assert.deepEqual(failedErrors, [failedError])
  assert.deepEqual(failedFixture.chat.attachments.value, [])
  assert.deepEqual(failedFixture.composer.uploadFileList.value, [])
  assert.deepEqual(failedFixture.notifications.error, ['backend rejected file'])

  const readOnlyFixture = makeFixture()
  readOnlyFixture.chat.isCurrentSessionReadOnly.value = true
  const readOnlyErrors = []
  await readOnlyFixture.composer.handleUpload({
    file: {
      uid: 'readonly-file',
      name: 'readonly.txt',
      type: 'text/plain'
    },
    onError: error => readOnlyErrors.push(error)
  })

  assert.deepEqual(readOnlyFixture.uploadRequests, [])
  assert.equal(readOnlyErrors.length, 1)
  assert.equal(readOnlyErrors[0].message, 'chat.external_session_read_only')
  assert.deepEqual(readOnlyFixture.notifications.warning, ['chat.external_session_read_only'])
  assert.deepEqual(readOnlyFixture.chat.attachments.value, [])
})

test('pastes explicit clipboard files through upload, ignores directories, and leaves empty or read-only state unchanged', async () => {
  const fixture = makeFixture()
  const { chat, composer, uploadRequests } = fixture
  const pastedFile = {
    name: 'pasted.txt',
    type: 'text/plain',
    size: 7
  }
  const directoryFile = {
    name: 'folder-entry',
    type: '',
    size: 0
  }
  const directoryItem = {
    kind: 'file',
    getAsFile: () => directoryFile,
    webkitGetAsEntry: () => ({ isDirectory: true })
  }
  const fileItem = {
    kind: 'file',
    getAsFile: () => pastedFile,
    webkitGetAsEntry: () => ({ isDirectory: false })
  }

  composer.handlePaste({
    clipboardData: {
      items: [fileItem, directoryItem]
    }
  })
  assert.equal(uploadRequests.length, 1)
  assert.equal(uploadRequests[0].file, pastedFile)
  assert.equal(typeof pastedFile.uid, 'number')
  await nextTick()
  await nextTick()

  assert.deepEqual(chat.attachments.value, [{
    uid: pastedFile.uid,
    name: 'server-file.txt',
    path: '/uploads/server-file.txt'
  }])

  const uploadCount = uploadRequests.length
  const attachmentsBeforeEmptyPaste = [...chat.attachments.value]
  composer.handlePaste({ clipboardData: { items: [] } })
  composer.handlePaste({ clipboardData: {} })
  await nextTick()
  assert.equal(uploadRequests.length, uploadCount)
  assert.deepEqual(chat.attachments.value, attachmentsBeforeEmptyPaste)

  const readOnlyFixture = makeFixture()
  readOnlyFixture.chat.isCurrentSessionReadOnly.value = true
  const existingAttachment = { uid: 'existing', name: 'existing.txt', path: '/existing' }
  readOnlyFixture.chat.attachments.value = [existingAttachment]
  readOnlyFixture.composer.uploadFileList.value = [{ uid: 'existing', name: 'existing.txt' }]

  readOnlyFixture.composer.handlePaste({
    clipboardData: {
      items: [fileItem]
    }
  })
  await nextTick()

  assert.deepEqual(readOnlyFixture.uploadRequests, [])
  assert.deepEqual(readOnlyFixture.chat.attachments.value, [existingAttachment])
  assert.deepEqual(readOnlyFixture.composer.uploadFileList.value, [{
    uid: 'existing',
    name: 'existing.txt'
  }])
})

test('shows file drag guidance across chat children and clears it when leaving the window', () => {
  const { chat, composer, uploadRequests } = makeFixture()
  const { fileDragEvents: events, isFileDragActive } = composer

  for (const action of ['dragenter', 'dragover', 'dragover']) {
    const event = _dragEvent('message')
    events[action](event)

    assert.equal(event.defaultPrevented, true)
    assert.equal(event.dataTransfer.dropEffect, 'copy')
    assert.equal(isFileDragActive.value, true)
  }

  events.dragenter(_dragEvent('input'))
  events.dragleave(_dragEvent('message'))
  assert.equal(isFileDragActive.value, true)

  events.dragleave(_dragEvent('input', undefined, 'message'))
  assert.equal(isFileDragActive.value, true)

  events.dragenter(_dragEvent('message'))

  const windowDragLeave = _dragEvent('message', { types: [] })
  events.dragleave(windowDragLeave)
  assert.equal(isFileDragActive.value, false)

  events.dragleave(windowDragLeave)
  assert.equal(isFileDragActive.value, false)
  assert.deepEqual(chat.attachments.value, [])
  assert.deepEqual(composer.uploadFileList.value, [])
  assert.deepEqual(uploadRequests, [])
})

test('uploads eligible files dropped into the chat and keeps attachments independent', async t => {
  const { chat, composer, uploadRequests, sendPayloads, enqueuePayloads } = makeFixture()
  const { fileDragEvents: events, isFileDragActive } = composer

  chat.inputMsg.value = 'keep this draft'
  const imageFile = new File(['image'], 'image.png', { type: 'image/png' })
  const emptyFile = new File([], 'empty.bin')
  const directoryFile = new File([], 'folder')
  const transfer = {
    types: ['Files'],
    files: [imageFile, emptyFile, directoryFile],
    items: [
      { kind: 'file', getAsFile: () => imageFile },
      { kind: 'file', getAsFile: () => emptyFile },
      { kind: 'string' },
      { kind: 'file', getAsFile: () => directoryFile, webkitGetAsEntry: () => ({ isDirectory: true }) },
      { kind: 'file', getAsFile: () => null }
    ]
  }

  events.dragenter(_dragEvent('input', transfer))
  assert.equal(isFileDragActive.value, true)

  const dropEvent = _dragEvent('input', transfer)
  events.drop(dropEvent)
  assert.equal(dropEvent.defaultPrevented, true)
  assert.equal(isFileDragActive.value, false)
  await nextTick()

  assert.deepEqual(uploadRequests.map(({ file, sessionId }) => [file.name, sessionId]), [
    ['image.png', 'session-a'],
    ['empty.bin', 'session-a']
  ])
  assert.equal(chat.attachments.value.length, 2)
  assert.notEqual(chat.attachments.value[0].uid, chat.attachments.value[1].uid)

  const imageUpload = composer.uploadFileList.value.find(file => file.name === 'image.png')
  const emptyUpload = composer.uploadFileList.value.find(file => file.name === 'empty.bin')
  t.after(() => URL.revokeObjectURL(imageUpload.url))
  assert.match(imageUpload.url, /^blob:/)
  assert.equal(emptyUpload.url, '')
  const imageAttachment = chat.attachments.value.find(({ uid }) => uid === imageUpload.uid)
  assert.ok(imageAttachment)

  composer.handleRemoveCustomFile(emptyUpload)
  assert.deepEqual(chat.attachments.value, [imageAttachment])
  assert.deepEqual(composer.uploadFileList.value, [imageUpload])
  assert.equal(chat.inputMsg.value, 'keep this draft')
  assert.deepEqual(sendPayloads, [])
  assert.deepEqual(enqueuePayloads, [])
})

test('blocks external file drops outside writable chat targets', () => {
  for (const target of ['sidebar', 'input']) {
    const { chat, composer, uploadRequests } = makeFixture()
    const { fileDragEvents: events, isFileDragActive } = composer
    const existingAttachment = { uid: 'existing', name: 'existing.txt', path: '/existing' }
    const existingUpload = { uid: 'existing', name: 'existing.txt' }
    const transfer = {
      types: ['Files'],
      files: [new File(['blocked'], 'blocked.txt')]
    }

    chat.attachments.value = [existingAttachment]
    composer.uploadFileList.value = [existingUpload]
    events.dragenter(_dragEvent('input', transfer))
    assert.equal(isFileDragActive.value, true)

    chat.isCurrentSessionReadOnly.value = target === 'input'
    const dropEvent = _dragEvent(target, transfer)
    events.drop(dropEvent)
    assert.equal(dropEvent.defaultPrevented, true)
    assert.equal(isFileDragActive.value, false)

    const dragOverEvent = _dragEvent(target, transfer)
    events.dragover(dragOverEvent)
    assert.equal(dragOverEvent.defaultPrevented, true)
    assert.equal(dragOverEvent.dataTransfer.dropEffect, 'none')
    assert.deepEqual(uploadRequests, [])
    assert.deepEqual(chat.attachments.value, [existingAttachment])
    assert.deepEqual(composer.uploadFileList.value, [existingUpload])
  }
})

test('preserves default handling for text and link drops', () => {
  const { composer, uploadRequests } = makeFixture()
  const { fileDragEvents: events, isFileDragActive } = composer

  for (const types of [['text/plain'], ['text/uri-list', 'text/plain']]) {
    for (const action of ['dragenter', 'dragover', 'drop']) {
      const event = _dragEvent('input', { types })
      events[action](event)

      assert.equal(event.defaultPrevented, false)
      assert.equal(isFileDragActive.value, false)
      assert.deepEqual(uploadRequests, [])
    }
  }
})

test('accepts external file drops after an internal drag ends and removes page listeners', async t => {
  const uploads = []
  const harness = await createHarness(t, {
    fileApi: {
      async upload(file, sessionId) {
        uploads.push({ file, sessionId })
        return { data: { path: `/uploads/${file.name}` } }
      }
    }
  })
  const input = {}
  harness.module.chatMainRef.value = { contains: target => target === input }
  const { isFileDragActive } = harness.module
  const file = new File(['external'], 'external.txt', { type: 'text/plain' })
  const _dispatch = type => {
    const event = new Event(type, { cancelable: true })
    Object.defineProperty(event, 'target', { value: input })
    event.dataTransfer = { types: ['Files'], files: type === 'drop' ? [file] : [] }
    harness.document.dispatchEvent(event)
    return event.defaultPrevented
  }

  assert.equal(_dispatch('dragstart'), false)
  assert.equal(_dispatch('dragover'), false)
  assert.equal(_dispatch('drop'), false)
  assert.equal(isFileDragActive.value, false)
  assert.deepEqual(uploads, [])

  assert.equal(_dispatch('dragend'), false)
  assert.equal(_dispatch('dragenter'), true)
  assert.equal(isFileDragActive.value, true)
  assert.equal(_dispatch('dragover'), true)
  assert.equal(_dispatch('dragleave'), false)
  assert.equal(isFileDragActive.value, false)
  assert.equal(_dispatch('dragenter'), true)

  assert.equal(_dispatch('drop'), true)
  assert.equal(isFileDragActive.value, false)
  await harness.flush()

  assert.deepEqual(uploads, [{ file, sessionId: '' }])
  assert.deepEqual(harness.chat.attachments.value, [{
    uid: file.uid,
    name: file.name,
    path: `/uploads/${file.name}`
  }])

  harness.unmount()
  for (const type of ['dragenter', 'dragover', 'drop']) {
    assert.equal(_dispatch(type), false)
  }
  assert.deepEqual(uploads, [{ file, sessionId: '' }])
})
