import { ref, watch, onScopeDispose } from 'vue'

import { cloneQuotedMessage } from '../../utils/chatMessageReferences.js'

export const useChatMessageReferences = ({
  currentUid,
  currentSessionId,
  isCurrentSessionReadOnly
}) => {
  const quotedMessage = ref(null)

  const quoteMessage = (quote) => {
    if (isCurrentSessionReadOnly.value || (quote?.role !== 'user' && quote?.role !== 'assistant')) return false
    quotedMessage.value = cloneQuotedMessage(quote)
    return true
  }

  const clearQuotedMessage = () => {
    quotedMessage.value = null
  }

  const takeMessageReferences = (text) => {
    if (quotedMessage.value === null) return null
    const snapshot = cloneQuotedMessage(quotedMessage.value)
    clearQuotedMessage()
    return [{ user_message: text, quoted_messages: [snapshot] }]
  }

  watch([currentUid, currentSessionId, isCurrentSessionReadOnly], clearQuotedMessage, { flush: 'sync' })
  onScopeDispose(clearQuotedMessage)

  return {
    quotedMessage,
    quoteMessage,
    clearQuotedMessage,
    takeMessageReferences
  }
}
