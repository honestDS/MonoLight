<template>
  <Teleport to="body">
    <div
      v-if="currentQuote"
      ref="menuRef"
      class="chat-message-context-menu"
      role="menu"
      :aria-label="t('chat.message_actions')"
      :style="menuStyle"
      @contextmenu.prevent
      @click.stop
    >
      <button
        v-for="action in actions"
        :key="action.id"
        type="button"
        role="menuitem"
        class="chat-message-context-menu__item"
        :disabled="action.disabled"
        @click="_handleAction(action)"
        @keydown="_handleMenuKeydown"
      >
        <component :is="action.icon" aria-hidden="true" />
        <span>{{ t(action.labelKey) }}</span>
      </button>
    </div>
  </Teleport>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, shallowRef, watch } from 'vue'
import { ElMessage } from 'element-plus'
import { useI18n } from 'vue-i18n'

import { useChatMessageActions } from '../composables/chat/useChatMessageActions.js'
import { cloneQuotedMessage } from '../utils/chatMessageReferences.js'

const props = defineProps({
  currentSessionId: { type: String, default: null },
  currentSessionReadOnly: { type: Boolean, default: false }
})

const emit = defineEmits(['quote-message'])
const { t } = useI18n()

const _MENU_EDGE_PADDING = 8
const _NAVIGATION_KEYS = new Set(['ArrowUp', 'ArrowDown', 'Home', 'End'])

const currentQuote = shallowRef(null)
const menuRef = shallowRef(null)
const menuStyle = shallowRef({ left: '0px', top: '0px' })
let _focusOrigin = null
let _openGeneration = 0

const { actions } = useChatMessageActions({
  quotedMessage: currentQuote,
  readOnly: computed(() => props.currentSessionReadOnly),
  onQuote: quote => emit('quote-message', quote),
  notify: ElMessage,
  translate: t
})

const _focusElement = (element) => {
  if (!element || typeof element.focus !== 'function') return
  element.focus({ preventScroll: true })
}

const _getOriginRect = () => {
  if (typeof Element === 'undefined') return null
  if (!(_focusOrigin instanceof Element)) return null
  return _focusOrigin.getBoundingClientRect()
}

const _getInitialPosition = (event) => {
  const left = Number.isFinite(event?.clientX) ? event.clientX : 0
  const top = Number.isFinite(event?.clientY) ? event.clientY : 0
  if (left !== 0 || top !== 0) return { left, top }

  const originRect = _getOriginRect()
  if (!originRect) return { left, top }
  return { left: originRect.left, top: originRect.bottom }
}

const _setMenuPosition = (left, top) => {
  menuStyle.value = { left: `${left}px`, top: `${top}px` }
}

const _positionMenu = (generation, position) => {
  if (generation !== _openGeneration) return
  const menu = menuRef.value
  if (!menu) return

  const menuRect = menu.getBoundingClientRect()
  const viewportWidth = document.documentElement.clientWidth
  const viewportHeight = document.documentElement.clientHeight
  const maxLeft = Math.max(_MENU_EDGE_PADDING, viewportWidth - menuRect.width - _MENU_EDGE_PADDING)
  const maxTop = Math.max(_MENU_EDGE_PADDING, viewportHeight - menuRect.height - _MENU_EDGE_PADDING)
  const left = Math.min(Math.max(position.left, _MENU_EDGE_PADDING), maxLeft)
  const top = Math.min(Math.max(position.top, _MENU_EDGE_PADDING), maxTop)
  _setMenuPosition(left, top)
}

const _getEnabledButtons = () => {
  const menu = menuRef.value
  if (!menu) return []
  return Array.from(menu.querySelectorAll('button:not(:disabled)'))
}

const _focusFirstAvailableAction = () => {
  const button = _getEnabledButtons()[0]
  if (!button) return
  button.focus({ preventScroll: true })
}

const _isInsideMenu = (event) => {
  const menu = menuRef.value
  if (!menu) return false
  return menu.contains(event.target)
}

const close = (restoreFocus = false) => {
  _openGeneration += 1
  const focusElement = _focusOrigin
  currentQuote.value = null
  _focusOrigin = null
  if (restoreFocus === true) _focusElement(focusElement)
}

const open = (event, quote) => {
  if (!quote) return
  event?.preventDefault?.()
  _focusOrigin = event?.currentTarget || document.activeElement
  const position = _getInitialPosition(event)
  const generation = ++_openGeneration
  currentQuote.value = cloneQuotedMessage(quote)
  _setMenuPosition(position.left, position.top)
  nextTick(() => {
    if (generation !== _openGeneration || !currentQuote.value) return
    _positionMenu(generation, position)
    _focusFirstAvailableAction()
  })
}

const _handleAction = (action) => {
  if (!action || action.disabled) return
  const quote = currentQuote.value
  if (!quote) return
  close(true)
  void action.run(quote)
}

const _handleMenuKeydown = (event) => {
  if (event.key === 'Tab') {
    close(true)
    return
  }
  if (!_NAVIGATION_KEYS.has(event.key)) return

  const buttons = _getEnabledButtons()
  if (buttons.length === 0) return
  event.preventDefault()
  const currentIndex = buttons.indexOf(event.target)
  let nextIndex = currentIndex < 0 ? 0 : currentIndex
  if (event.key === 'ArrowDown') nextIndex = (nextIndex + 1) % buttons.length
  if (event.key === 'ArrowUp') nextIndex = (nextIndex - 1 + buttons.length) % buttons.length
  if (event.key === 'Home') nextIndex = 0
  if (event.key === 'End') nextIndex = buttons.length - 1
  buttons[nextIndex].focus({ preventScroll: true })
}

const _handleOutsideEvent = (event) => {
  if (!currentQuote.value) return
  if (_isInsideMenu(event)) return
  close()
}

const _handleDocumentKeydown = (event) => {
  if (!currentQuote.value) return
  if (event.key !== 'Escape') return
  event.preventDefault()
  close(true)
}

onMounted(() => {
  document.addEventListener('pointerdown', _handleOutsideEvent, true)
  document.addEventListener('click', _handleOutsideEvent, true)
  document.addEventListener('focusin', _handleOutsideEvent, true)
  document.addEventListener('scroll', _handleOutsideEvent, true)
  document.addEventListener('keydown', _handleDocumentKeydown, true)
  window.addEventListener('resize', close)
  window.addEventListener('blur', close)
})

onBeforeUnmount(() => {
  document.removeEventListener('pointerdown', _handleOutsideEvent, true)
  document.removeEventListener('click', _handleOutsideEvent, true)
  document.removeEventListener('focusin', _handleOutsideEvent, true)
  document.removeEventListener('scroll', _handleOutsideEvent, true)
  document.removeEventListener('keydown', _handleDocumentKeydown, true)
  window.removeEventListener('resize', close)
  window.removeEventListener('blur', close)
  close()
})

watch(
  [() => props.currentSessionId, () => props.currentSessionReadOnly],
  close,
  { flush: 'sync' }
)

defineExpose({ open, close })
</script>
