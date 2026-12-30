import assert from 'node:assert/strict'
import test from 'node:test'
import { effectScope, ref } from 'vue'

import {
  buildQuotedMessage,
  cloneQuotedMessage,
  getReferenceFilename,
  isMessageContextTarget
} from '../../../src/utils/chatMessageReferences.js'
import { useChatMessageReferences } from '../../../src/composables/chat/useChatMessageReferences.js'

const createReferencesHarness = (t, options = {}) => {
  const currentUid = ref(Object.hasOwn(options, 'uid') ? options.uid : 'user-a')
  const currentSessionId = ref(
    Object.hasOwn(options, 'sessionId') ? options.sessionId : 'session-a'
  )
  const isCurrentSessionReadOnly = ref(Boolean(options.readOnly))
  const scope = effectScope()
  const references = scope.run(() => useChatMessageReferences({
    currentUid,
    currentSessionId,
    isCurrentSessionReadOnly
  }))

  t.after(() => scope.stop())

  return {
    ...references,
    currentUid,
    currentSessionId,
    isCurrentSessionReadOnly,
    scope
  }
}

test('builds exact user and assistant quotes without changing multiline JSON text', () => {
  const userText = '用户第一行\n用户第二行\n{"value":[1,2],"ok":true}'
  const assistantText = '助手第一行\n助手第二行\n{"answer":"原样保留"}'

  assert.deepEqual(buildQuotedMessage({
    role: 'user',
    type: 'text',
    content: userText
  }), {
    role: 'user',
    content: userText,
    title: null,
    attachments: []
  })
  assert.deepEqual(buildQuotedMessage({
    role: 'assistant',
    type: 'text',
    content: assistantText
  }), {
    role: 'assistant',
    content: assistantText,
    title: null,
    attachments: []
  })
})

test('returns null for blank, reference-only, and reasoning-only messages', () => {
  const emptyMessages = [
    { role: 'user', content: '  \n\t' },
    { role: 'assistant', content: '\n ', reasoning_content: '只有推理内容' },
    {
      role: 'user',
      content: '',
      message_references: [{ user_message: '已有引用' }]
    }
  ]

  for (const message of emptyMessages) {
    assert.equal(buildQuotedMessage(message), null)
  }
})

test('does not quote real non-text message types or non-quotable roles', () => {
  for (const type of [
    'guidance',
    'audit_confirmation',
    'audit_decision',
    'tool_call',
    'tool_result',
    'background_result',
    'subagent_result',
    'scheduled_task_trigger'
  ]) {
    assert.equal(buildQuotedMessage({
      role: 'assistant',
      type,
      content: '特殊消息正文'
    }), null)
  }

  for (const role of ['reasoning', 'thinking', 'tool', 'system', 'err']) {
    assert.equal(buildQuotedMessage({
      role,
      type: 'text',
      content: '特殊角色正文'
    }), null)
  }
})

test('quotes only the visible assistant commentary of a tool group', () => {
  assert.deepEqual(buildQuotedMessage({
    role: 'assistant',
    type: 'tool_group',
    content: '工具执行前的可见旁白',
    pairs: [{ id: 'pair-1', toolCall: { name: 'shell' }, resultMessage: { content: '工具结果' } }],
    reasoning_content: '内部推理'
  }), {
    role: 'assistant',
    content: '工具执行前的可见旁白',
    title: null,
    attachments: []
  })
})

test('keeps only text parts and valid file or audio paths from multimodal content', () => {
  const message = {
    role: 'user',
    type: 'text',
    content: [
      { type: 'text', text: '正文第一行' },
      { type: 'image_url', image_url: { url: 'https://example.test/image.png' } },
      { type: 'file', path: 'C:\\chat\\引用.txt' },
      { type: 'audio', path: '/srv/chat/语音.wav' },
      { type: 'tool_call', name: 'ignored' },
      { type: 'file', path: null },
      { type: 'text', text: '正文第二行' }
    ]
  }
  const original = structuredClone(message)

  assert.deepEqual(buildQuotedMessage(message), {
    role: 'user',
    content: '正文第一行\n正文第二行',
    title: null,
    attachments: [
      { type: 'file', path: 'C:\\chat\\引用.txt' },
      { type: 'file', path: '/srv/chat/语音.wav' }
    ]
  })
  assert.deepEqual(message, original)
})

test('deduplicates attachments and prefers declarations before common image extension detection', () => {
  const png = 'C:\\chat\\photo.PNG'
  const declaredImage = '/srv/chat/document.txt'
  const jpg = '/srv/chat/photo.jpg'
  const jpeg = '/srv/chat/photo.jpeg'
  const gif = '/srv/chat/animation.gif'
  const webp = '/srv/chat/preview.webp'
  const message = {
    role: 'user',
    content: [
      { type: 'text', text: '附件正文' },
      { type: 'file', path: png },
      { type: 'audio', path: declaredImage },
      { type: 'file', path: jpg },
      { type: 'file', path: jpeg },
      { type: 'file', path: gif },
      { type: 'file', path: webp }
    ],
    attachments: [png, png, declaredImage, jpg, jpeg, gif, webp],
    attachment_types: {
      [png]: 'file',
      [declaredImage]: 'image'
    }
  }

  const quote = buildQuotedMessage(message)

  assert.deepEqual(quote?.attachments, [
    { type: 'file', path: png },
    { type: 'image', path: declaredImage },
    { type: 'image', path: jpg },
    { type: 'image', path: jpeg },
    { type: 'image', path: gif },
    { type: 'image', path: webp }
  ])
})

test('uses assistant delivery file names as a title and never treats URL or token fields as paths', () => {
  assert.deepEqual(buildQuotedMessage(
    { role: 'assistant', type: 'text', content: '' },
    '',
    [
      { name: 'result.pdf', path: 'download-token', url: 'https://example.test/result.pdf' },
      { name: '结果图.png', token: 'secret-token' },
      { url: 'https://example.test/ignored.txt', token: 'ignored-token' },
      { name: '  ' }
    ]
  ), {
    role: 'assistant',
    content: '',
    title: 'result.pdf, 结果图.png',
    attachments: []
  })
})

test('clones quote fields and attachment records independently', () => {
  const original = {
    role: 'assistant',
    content: '原始正文',
    title: '原始标题',
    attachments: [{ type: 'file', path: '/srv/original.txt' }]
  }
  const snapshot = structuredClone(original)
  const clone = cloneQuotedMessage(original)

  assert.deepEqual(clone, original)
  clone.role = 'user'
  clone.content = '修改后的正文'
  clone.title = '修改后的标题'
  clone.attachments[0].path = '/srv/changed.txt'
  clone.attachments.push({ type: 'image', path: '/srv/added.png' })

  assert.deepEqual(original, snapshot)
})

test('extracts Windows and POSIX upload prefixes while preserving Chinese filenames', () => {
  assert.equal(
    getReferenceFilename('C:\\uploads\\20261230_报告.png'),
    '报告.png'
  )
  assert.equal(
    getReferenceFilename('/var/uploads/20261230_报告.png'),
    '报告.png'
  )
  assert.equal(getReferenceFilename('/var/uploads/最终报告.txt'), '最终报告.txt')
})

test('matches message context surfaces and their descendants only within the message', () => {
  const createNode = (className, parent = null) => {
    const node = { className, parent }
    node.closest = selector => {
      const selectors = selector.split(',').map(item => item.trim())
      let candidate = node
      while (candidate) {
        if (selectors.includes(`.${candidate.className}`)) return candidate
        candidate = candidate.parent
      }
      return null
    }
    return node
  }
  const messageListWrapper = createNode('message-list-wrapper')
  const messageListItem = createNode('message-list-item', messageListWrapper)
  const messageElement = createNode('message-item', messageListItem)
  messageElement.contains = candidate => {
    let current = candidate
    while (current) {
      if (current === messageElement) return true
      current = current.parent
    }
    return false
  }
  const eventFor = target => ({ target, currentTarget: messageElement })

  const content = createNode('content', messageElement)
  const references = createNode('message-references', messageElement)
  const attachmentList = createNode('message-attachments', messageElement)
  const attachmentCard = createNode('message-attachment-item', attachmentList)

  for (const surface of [content, references, attachmentCard]) {
    assert.equal(isMessageContextTarget(eventFor(surface)), true)
  }
  assert.equal(isMessageContextTarget(eventFor(createNode('span', content))), true)
  assert.equal(isMessageContextTarget(eventFor(createNode('svg', attachmentCard))), true)

  const messageHeader = createNode('message-header', messageElement)
  const timestamp = createNode('message-time', messageHeader)
  const outsideContent = createNode('content', messageListWrapper)
  const nonSurfaceTargets = [
    ['message container blank', messageElement],
    ['message spacing', messageListItem],
    ['timestamp', timestamp],
    ['message outside blank', messageListWrapper],
    ['external content surface', outsideContent],
    ['attachment list gap', attachmentList],
    ['tool title', createNode('tool-round-title', messageElement)],
    ['thinking block', createNode('thinking-block', messageElement)]
  ]
  for (const [label, target] of nonSurfaceTargets) {
    assert.equal(isMessageContextTarget(eventFor(target)), false, label)
  }
})

test('selects a quote, clears repeatedly, and replaces it with the later selection', t => {
  const harness = createReferencesHarness(t)
  const first = buildQuotedMessage({ role: 'user', content: '第一条' })
  const second = buildQuotedMessage({ role: 'assistant', content: '第二条' })

  assert.equal(harness.quoteMessage(first), true)
  assert.deepEqual(harness.quotedMessage.value, first)
  harness.clearQuotedMessage()
  harness.clearQuotedMessage()
  assert.equal(harness.quotedMessage.value, null)

  assert.equal(harness.quoteMessage(first), true)
  assert.equal(harness.quoteMessage(second), true)
  assert.deepEqual(harness.quotedMessage.value, second)
})

test('takes one reference group with the current user message and consumes it once', t => {
  const harness = createReferencesHarness(t)
  const quote = buildQuotedMessage({ role: 'assistant', content: '被引用正文' })

  harness.quoteMessage(quote)
  assert.deepEqual(harness.takeMessageReferences('本次发送正文'), [{
    user_message: '本次发送正文',
    quoted_messages: [quote]
  }])
  assert.equal(harness.quotedMessage.value, null)
  assert.equal(harness.takeMessageReferences('重复发送正文'), null)
})

test('keeps taken snapshots isolated from source mutations and later selections', t => {
  const harness = createReferencesHarness(t)
  const source = {
    role: 'user',
    content: '原始引用',
    title: '原始标题',
    attachments: [{ type: 'file', path: '/srv/original.txt' }]
  }
  const later = {
    role: 'assistant',
    content: '后续引用',
    title: '后续标题',
    attachments: []
  }

  harness.quoteMessage(source)
  source.content = '发送前修改'
  source.attachments[0].path = '/srv/changed-before-take.txt'
  const taken = harness.takeMessageReferences('发送请求')

  source.role = 'assistant'
  source.title = '发送后修改'
  harness.quoteMessage(later)
  later.content = '后续对象修改'

  assert.deepEqual(taken, [{
    user_message: '发送请求',
    quoted_messages: [{
      role: 'user',
      content: '原始引用',
      title: '原始标题',
      attachments: [{ type: 'file', path: '/srv/original.txt' }]
    }]
  }])
})

test('clears immediately on identity or read-only changes and rejects read-only selection', t => {
  const harness = createReferencesHarness(t)
  const quote = buildQuotedMessage({ role: 'user', content: '可引用正文' })

  harness.quoteMessage(quote)
  harness.currentUid.value = 'user-b'
  assert.equal(harness.quotedMessage.value, null)

  harness.quoteMessage(quote)
  harness.currentSessionId.value = 'session-b'
  assert.equal(harness.quotedMessage.value, null)

  harness.quoteMessage(quote)
  harness.isCurrentSessionReadOnly.value = true
  assert.equal(harness.quotedMessage.value, null)
  assert.equal(harness.quoteMessage(quote), false)
  assert.equal(harness.quotedMessage.value, null)
})

test('clears the selected quote when its effect scope is stopped', t => {
  const harness = createReferencesHarness(t)
  const quote = buildQuotedMessage({ role: 'assistant', content: '作用域引用' })

  harness.quoteMessage(quote)
  harness.scope.stop()

  assert.equal(harness.quotedMessage.value, null)
  harness.currentUid.value = 'after-stop'
  assert.equal(harness.quotedMessage.value, null)
})
