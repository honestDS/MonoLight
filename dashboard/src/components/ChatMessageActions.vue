<template>
  <div
    v-if="quote"
    class="message-actions"
    role="group"
    :aria-label="t('chat.message_actions')"
  >
    <button
      v-for="action in actions"
      :key="action.id"
      class="message-actions__button"
      type="button"
      :disabled="action.disabled"
      :title="t(action.labelKey)"
      :aria-label="t(action.labelKey)"
      @click="handleAction(action)"
    >
      <component :is="action.icon" aria-hidden="true" />
    </button>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { ElMessage } from 'element-plus'
import { useI18n } from 'vue-i18n'

import { useChatMessageActions } from '../composables/chat/useChatMessageActions.js'
import { cloneQuotedMessage } from '../utils/chatMessageReferences.js'

const props = defineProps({
  quote: { type: Object, default: null },
  readOnly: { type: Boolean, default: false }
})

const emit = defineEmits(['quote-message'])
const { t } = useI18n()

const quotedMessage = computed(() => props.quote)
const readOnly = computed(() => props.readOnly)
const onQuote = (quote) => emit('quote-message', quote)

const { actions } = useChatMessageActions({
  quotedMessage,
  readOnly,
  onQuote,
  notify: ElMessage,
  translate: t
})

const handleAction = (action) => {
  if (action.disabled || !props.quote) return
  void action.run(cloneQuotedMessage(props.quote))
}
</script>
