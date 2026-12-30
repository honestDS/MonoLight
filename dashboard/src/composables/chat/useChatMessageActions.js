import { computed } from 'vue'
import { ChatLineSquare, CopyDocument } from '@element-plus/icons-vue'

import { cloneQuotedMessage } from '../../utils/chatMessageReferences.js'

export const useChatMessageActions = ({ quotedMessage, readOnly, onQuote, notify, translate }) => {
  const _focusElement = (element) => {
    if (!element || typeof element.focus !== 'function') return
    element.focus({ preventScroll: true })
  }

  const _copyWithExecCommand = (text) => {
    const focusElement = document.activeElement
    let textArea = null
    let copied = false
    try {
      textArea = document.createElement('textarea')
      textArea.className = 'chat-message-copy-buffer'
      textArea.value = text
      document.body.appendChild(textArea)
      textArea.focus()
      textArea.select()
      if (typeof document.execCommand === 'function') copied = document.execCommand('copy')
    } catch {
      copied = false
    } finally {
      if (textArea) textArea.remove()
      _focusElement(focusElement)
    }
    return copied
  }

  const _copyQuote = async (quote) => {
    const text = quote?.content
    if (typeof text !== 'string' || !text.trim()) return

    let copied = false
    if (window.isSecureContext && navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(text)
        copied = true
      } catch {
        copied = false
      }
    }
    if (!copied) copied = _copyWithExecCommand(text)
    if (copied) {
      notify.success(translate('common.code.copy_success'))
      return
    }
    notify.error(translate('common.code.copy_failed'))
  }

  const _quoteMessage = (quote) => {
    onQuote(cloneQuotedMessage(quote))
  }

  const actions = computed(() => [
    {
      id: 'copy',
      labelKey: 'chat.copy_message',
      icon: CopyDocument,
      disabled: typeof quotedMessage.value?.content !== 'string' || !quotedMessage.value.content.trim(),
      run: _copyQuote
    },
    {
      id: 'quote',
      labelKey: 'chat.quote_message',
      icon: ChatLineSquare,
      disabled: !quotedMessage.value || readOnly.value,
      run: _quoteMessage
    }
  ])

  return { actions }
}
