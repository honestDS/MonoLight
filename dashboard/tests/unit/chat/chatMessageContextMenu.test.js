import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import vm from 'node:vm'
import {
  computed,
  effectScope,
  nextTick,
  reactive,
  shallowRef,
  watch,
} from 'vue'

import { cloneQuotedMessage } from '../../../src/utils/chatMessageReferences.js'

const componentSource = readFileSync(
  new URL('../../../src/components/ChatMessageContextMenu.vue', import.meta.url),
  'utf8',
)
const actionsSource = readFileSync(
  new URL('../../../src/composables/chat/useChatMessageActions.js', import.meta.url),
  'utf8',
)
const scriptMatch = componentSource.match(
  /<script\s+setup(?:\s[^>]*)?>([\s\S]*?)<\/script>/,
)
if (!scriptMatch) throw new Error('ChatMessageContextMenu.vue script setup was not found')

const stripImports = sourceText => {
  const keptLines = []
  let inImport = false

  for (const line of sourceText.split(/\r?\n/)) {
    if (!inImport && /^\s*import\b/.test(line)) {
      inImport = !/\bfrom\s+["'][^"']+["']\s*;?\s*$/.test(line)
      continue
    }
    if (inImport) {
      if (/\bfrom\s+["'][^"']+["']\s*;?\s*$/.test(line)) inImport = false
      continue
    }
    keptLines.push(line)
  }

  return keptLines.join('\n')
}

class MinimalEventTarget {
  constructor() {
    this.listeners = new Map()
  }

  addEventListener(type, listener) {
    if (typeof listener !== 'function') return
    const listeners = this.listeners.get(type) || new Set()
    listeners.add(listener)
    this.listeners.set(type, listeners)
  }

  removeEventListener(type, listener) {
    const listeners = this.listeners.get(type)
    if (!listeners) return
    listeners.delete(listener)
    if (listeners.size === 0) this.listeners.delete(type)
  }

  dispatchEvent(event) {
    if (event.target === undefined) event.target = this
    event.currentTarget = this
    for (const listener of Array.from(this.listeners.get(event.type) || [])) listener(event)
    return !event.defaultPrevented
  }

  listenerCount(type) {
    return this.listeners.get(type)?.size || 0
  }
}

class MinimalElement {
  constructor(ownerDocument, tagName = 'div') {
    this.ownerDocument = ownerDocument
    this.tagName = tagName.toUpperCase()
    this.parentNode = null
    this.children = []
    this.disabled = false
    this.focusCalls = []
    this.rect = { left: 0, top: 0, width: 0, height: 0 }
    this.buttons = []
  }

  setRect(rect) {
    this.rect = { ...this.rect, ...rect }
  }

  getBoundingClientRect() {
    return { ...this.rect, right: this.rect.left + this.rect.width, bottom: this.rect.top + this.rect.height }
  }

  focus(options) {
    this.focusCalls.push(options)
    this.ownerDocument.activeElement = this
  }

  select() {}

  appendChild(child) {
    child.parentNode = this
    this.children.push(child)
    return child
  }

  removeChild(child) {
    const index = this.children.indexOf(child)
    if (index >= 0) this.children.splice(index, 1)
    child.parentNode = null
  }

  remove() {
    if (this.parentNode) this.parentNode.removeChild(this)
  }

  contains(target) {
    let current = target
    while (current) {
      if (current === this) return true
      current = current.parentNode
    }
    return false
  }

  querySelectorAll(selector) {
    if (selector !== 'button:not(:disabled)') return []
    return this.buttons.filter(button => !button.disabled)
  }

  setButtons(buttons) {
    this.children = []
    this.buttons = buttons
    for (const button of buttons) this.appendChild(button)
  }
}

class MinimalDocument extends MinimalEventTarget {
  constructor() {
    super()
    this.documentElement = { clientWidth: 1366, clientHeight: 768 }
    this.activeElement = null
    this.body = new MinimalElement(this, 'body')
    this.execCommand = () => false
  }

  createElement(tagName) {
    return new MinimalElement(this, tagName)
  }
}

class MinimalWindow extends MinimalEventTarget {
  constructor() {
    super()
    this.isSecureContext = false
  }
}

const createEvent = (type, fields = {}) => {
  let defaultPrevented = false
  return {
    type,
    ...fields,
    get defaultPrevented() {
      return defaultPrevented
    },
    preventDefault() {
      defaultPrevented = true
    },
  }
}

const componentScript = stripImports(scriptMatch[1])
const actionsScript = stripImports(actionsSource).replace(
  'export const useChatMessageActions',
  'const useChatMessageActions',
)

const loadChatMessageActions = ({ document, window, navigator }) => {
  const context = vm.createContext({
    computed,
    cloneQuotedMessage,
    ChatLineSquare: {},
    CopyDocument: {},
    document,
    window,
    navigator,
  })
  vm.runInContext(
    `${actionsScript}\nglobalThis.__useChatMessageActions = useChatMessageActions`,
    context,
    { filename: 'useChatMessageActions.js' },
  )
  return context.__useChatMessageActions
}

const createHarness = ({ currentSessionId = null, currentSessionReadOnly = false } = {}) => {
  const document = new MinimalDocument()
  const window = new MinimalWindow()
  const navigator = { clipboard: { writeText: async () => {} } }
  const props = reactive({ currentSessionId, currentSessionReadOnly })
  const emitted = []
  const messages = { success: [], error: [] }
  const lifecycle = { mounted: [], beforeUnmount: [] }
  const exposed = {}
  const useChatMessageActions = loadChatMessageActions({ document, window, navigator })
  const context = vm.createContext({
    computed,
    nextTick,
    shallowRef,
    watch,
    reactive,
    defineProps: () => reactive(props),
    defineEmits: () => (...args) => emitted.push(args),
    defineExpose: value => Object.assign(exposed, value),
    onMounted: callback => lifecycle.mounted.push(callback),
    onBeforeUnmount: callback => lifecycle.beforeUnmount.push(callback),
    useI18n: () => ({ t: key => key }),
    ElMessage: {
      success: message => messages.success.push(message),
      error: message => messages.error.push(message),
    },
    cloneQuotedMessage,
    useChatMessageActions,
    document,
    window,
    navigator,
    Element: MinimalElement,
    __exposed: exposed,
  })
  const scope = effectScope()
  let module
  scope.run(() => {
    vm.runInContext(
      `${componentScript}
globalThis.__module = {
  ...globalThis.__exposed,
  currentQuote,
  menuRef,
  actions,
  menuStyle,
  _handleAction,
  _handleMenuKeydown,
}`,
      context,
      { filename: 'ChatMessageContextMenu.vue?script-setup' },
    )
    module = context.__module
  })

  const menu = new MinimalElement(document)
  menu.setRect({ width: 240, height: 120 })
  module.menuRef.value = menu
  let mounted = false
  let unmounted = false
  const mount = () => {
    if (mounted || unmounted) return
    mounted = true
    for (const callback of lifecycle.mounted) callback()
  }
  const unmount = () => {
    if (unmounted) return
    unmounted = true
    for (const callback of lifecycle.beforeUnmount.splice(0)) callback()
    scope.stop()
  }
  const syncMenuButtons = () => {
    const buttons = module.actions.value.map(action => {
      const button = new MinimalElement(document, 'button')
      button.disabled = action.disabled
      button.actionId = action.id
      return button
    })
    menu.setButtons(buttons)
    return buttons
  }
  const open = (quote, { origin, clientX = 32, clientY = 24 } = {}) => {
    const focusOrigin = origin || new MinimalElement(document, 'button')
    const event = createEvent('contextmenu', {
      clientX,
      clientY,
      currentTarget: focusOrigin,
      target: focusOrigin,
    })
    module.open(event, quote)
    const buttons = syncMenuButtons()
    return { event, origin: focusOrigin, buttons }
  }
  const flush = async () => {
    for (let index = 0; index < 4; index += 1) {
      await nextTick()
      await Promise.resolve()
    }
  }
  const runAction = async actionId => {
    const action = module.actions.value.find(item => item.id === actionId)
    module._handleAction(action)
    await flush()
  }

  mount()
  return {
    document,
    window,
    navigator,
    props,
    emitted,
    messages,
    menu,
    module,
    open,
    runAction,
    syncMenuButtons,
    flush,
    mount,
    unmount,
  }
}

const trackedHarness = (t, options) => {
  const harness = createHarness(options)
  t.after(() => harness.unmount())
  return harness
}

const getAction = (harness, id) => harness.module.actions.value.find(action => action.id === id)

test('snapshots user and assistant quotes and ignores stale repeated-open nextTick work', async t => {
  const harness = trackedHarness(t)
  const userQuote = {
    role: 'user',
    content: 'user input',
    title: 'user.txt',
    attachments: [{ type: 'file', path: '/user.txt' }],
  }
  const firstOpen = harness.open(userQuote, { clientX: 40, clientY: 50 })
  userQuote.content = 'mutated user input'
  userQuote.attachments[0].path = '/mutated-user.txt'
  assert.deepEqual(harness.module.currentQuote.value, {
    role: 'user',
    content: 'user input',
    title: 'user.txt',
    attachments: [{ type: 'file', path: '/user.txt' }],
  })

  const assistantQuote = {
    role: 'assistant',
    content: 'assistant output',
    title: null,
    attachments: [{ type: 'image', path: '/answer.png' }],
  }
  harness.open(assistantQuote, { clientX: 320, clientY: 180 })
  assistantQuote.content = 'mutated assistant output'
  await harness.flush()

  assert.deepEqual(harness.module.currentQuote.value, {
    role: 'assistant',
    content: 'assistant output',
    title: null,
    attachments: [{ type: 'image', path: '/answer.png' }],
  })
  assert.deepEqual({ ...harness.module.menuStyle.value }, { left: '320px', top: '180px' })
  assert.equal(firstOpen.event.defaultPrevented, true)
})

test('clamps the menu to both edges of a 1366 by 768 viewport', async t => {
  const harness = trackedHarness(t)
  harness.menu.setRect({ width: 240, height: 120 })
  const quote = { role: 'user', content: 'edge test', attachments: [] }

  harness.open(quote, { clientX: -20, clientY: -30 })
  await harness.flush()
  assert.deepEqual({ ...harness.module.menuStyle.value }, { left: '8px', top: '8px' })

  harness.open(quote, { clientX: 1360, clientY: 764 })
  await harness.flush()
  assert.deepEqual({ ...harness.module.menuStyle.value }, { left: '1118px', top: '640px' })
})

test('keeps the menu for internal pointer, click, focus, and scroll events', async t => {
  const harness = trackedHarness(t)
  const quote = { role: 'assistant', content: 'inside test', attachments: [] }
  const outside = new MinimalElement(harness.document)

  for (const type of ['pointerdown', 'click', 'focusin', 'scroll']) {
    harness.open(quote)
    await harness.flush()
    harness.document.dispatchEvent(createEvent(type, { target: harness.menu.buttons[0] }))
    assert.notEqual(harness.module.currentQuote.value, null, `${type} inside menu should stay open`)
    harness.document.dispatchEvent(createEvent(type, { target: outside }))
    assert.equal(harness.module.currentQuote.value, null, `${type} outside menu should close it`)
  }
})

test('Escape restores the origin focus while an outside close leaves focus alone', async t => {
  const harness = trackedHarness(t)
  const escapeOrigin = new MinimalElement(harness.document, 'button')
  harness.open({ role: 'user', content: 'escape test', attachments: [] }, { origin: escapeOrigin })
  await harness.flush()
  const escapeEvent = createEvent('keydown', { key: 'Escape', target: harness.menu.buttons[0] })
  harness.document.dispatchEvent(escapeEvent)
  assert.equal(escapeEvent.defaultPrevented, true)
  assert.equal(harness.module.currentQuote.value, null)
  assert.equal(escapeOrigin.focusCalls.length, 1)
  assert.equal(harness.document.activeElement, escapeOrigin)

  const outsideOrigin = new MinimalElement(harness.document, 'button')
  harness.open({ role: 'assistant', content: 'outside close', attachments: [] }, { origin: outsideOrigin })
  await harness.flush()
  const focusedMenuButton = harness.document.activeElement
  harness.document.dispatchEvent(createEvent('pointerdown', { target: new MinimalElement(harness.document) }))
  assert.equal(harness.module.currentQuote.value, null)
  assert.equal(outsideOrigin.focusCalls.length, 0)
  assert.equal(harness.document.activeElement, focusedMenuButton)
})

test('copies through secure clipboard, execCommand fallback, and reports failure', async t => {
  const harness = trackedHarness(t)
  const writes = []
  const commands = []
  harness.window.isSecureContext = true
  harness.navigator.clipboard.writeText = async text => {
    writes.push(text)
  }
  harness.open({ role: 'user', content: 'secure copy', attachments: [] })
  await harness.runAction('copy')
  assert.deepEqual(writes, ['secure copy'])
  assert.deepEqual(harness.messages.success, ['common.code.copy_success'])

  harness.navigator.clipboard.writeText = async text => {
    writes.push(text)
    throw new Error('clipboard denied')
  }
  harness.document.execCommand = command => {
    commands.push(command)
    return true
  }
  harness.open({ role: 'assistant', content: 'fallback copy', attachments: [] })
  await harness.runAction('copy')
  assert.deepEqual(commands, ['copy'])
  assert.equal(harness.messages.success.length, 2)

  harness.window.isSecureContext = false
  harness.document.execCommand = () => false
  harness.open({ role: 'assistant', content: 'failed copy', attachments: [] })
  await harness.runAction('copy')
  assert.deepEqual(harness.messages.error, ['common.code.copy_failed'])
})

test('quotes once with a snapshot and closes without a request flow', async t => {
  const harness = trackedHarness(t)
  const quote = {
    role: 'assistant',
    content: 'quote this',
    title: 'result.md',
    attachments: [{ type: 'file', path: '/result.md' }],
  }
  harness.open(quote)
  quote.content = 'changed after open'
  const quoteAction = getAction(harness, 'quote')
  harness.module._handleAction(quoteAction)
  await harness.flush()
  harness.module._handleAction(quoteAction)

  assert.deepEqual(harness.emitted, [[
    'quote-message',
    {
      role: 'assistant',
      content: 'quote this',
      title: 'result.md',
      attachments: [{ type: 'file', path: '/result.md' }],
    },
  ]])
  assert.equal(harness.module.currentQuote.value, null)
})

test('disables quote in read-only sessions and copy for empty content', async t => {
  const harness = trackedHarness(t, { currentSessionReadOnly: true })
  harness.open({ role: 'user', content: 'read-only quote', attachments: [] })
  assert.equal(getAction(harness, 'copy').disabled, false)
  assert.equal(getAction(harness, 'quote').disabled, true)
  harness.module._handleAction(getAction(harness, 'quote'))
  assert.deepEqual(harness.emitted, [])
  assert.notEqual(harness.module.currentQuote.value, null)

  harness.props.currentSessionReadOnly = false
  harness.open({ role: 'assistant', content: '  ', attachments: [] })
  assert.equal(getAction(harness, 'copy').disabled, true)
  assert.equal(getAction(harness, 'quote').disabled, false)
  harness.module._handleAction(getAction(harness, 'copy'))
  assert.deepEqual(harness.messages, { success: [], error: [] })
  assert.notEqual(harness.module.currentQuote.value, null)
})

test('supports arrow, Home, End, and Tab menu keyboard behavior', async t => {
  const harness = trackedHarness(t)
  const opened = harness.open({ role: 'user', content: 'keyboard test', attachments: [] })
  await harness.flush()
  const [copyButton, quoteButton] = harness.menu.buttons

  const press = (key, target) => {
    const event = createEvent('keydown', { key, target })
    harness.module._handleMenuKeydown(event)
    return event
  }

  assert.equal(harness.document.activeElement, copyButton)
  assert.equal(press('ArrowDown', copyButton).defaultPrevented, true)
  assert.equal(harness.document.activeElement, quoteButton)
  assert.equal(press('ArrowUp', quoteButton).defaultPrevented, true)
  assert.equal(harness.document.activeElement, copyButton)
  press('End', copyButton)
  assert.equal(harness.document.activeElement, quoteButton)
  press('Home', quoteButton)
  assert.equal(harness.document.activeElement, copyButton)

  const tabEvent = press('Tab', copyButton)
  assert.equal(tabEvent.defaultPrevented, false)
  assert.equal(harness.module.currentQuote.value, null)
  assert.equal(opened.origin.focusCalls.length, 1)
  assert.equal(harness.document.activeElement, opened.origin)
})

test('closes on session change and resize, then removes all listeners on unmount', async t => {
  const harness = trackedHarness(t)
  for (const type of ['pointerdown', 'click', 'focusin', 'scroll', 'keydown']) {
    assert.equal(harness.document.listenerCount(type), 1)
  }
  assert.equal(harness.window.listenerCount('resize'), 1)
  assert.equal(harness.window.listenerCount('blur'), 1)

  harness.open({ role: 'user', content: 'session close', attachments: [] })
  harness.props.currentSessionId = 'session-b'
  assert.equal(harness.module.currentQuote.value, null)

  harness.open({ role: 'assistant', content: 'resize close', attachments: [] })
  harness.window.dispatchEvent(createEvent('resize'))
  assert.equal(harness.module.currentQuote.value, null)

  harness.open({ role: 'assistant', content: 'unmount close', attachments: [] })
  harness.unmount()
  assert.equal(harness.module.currentQuote.value, null)
  for (const type of ['pointerdown', 'click', 'focusin', 'scroll', 'keydown']) {
    assert.equal(harness.document.listenerCount(type), 0)
  }
  assert.equal(harness.window.listenerCount('resize'), 0)
  assert.equal(harness.window.listenerCount('blur'), 0)
})
