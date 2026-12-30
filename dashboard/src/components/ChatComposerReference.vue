<script setup>
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { Close } from '@element-plus/icons-vue'
import { getReferenceFilename } from '../utils/chatMessageReferences.js'

const props = defineProps({
  quote: { type: Object, required: true }
})

const emit = defineEmits(['cancel'])
const { t } = useI18n()

const roleLabelKeys = {
  user: 'chat.reference_role_user',
  assistant: 'chat.reference_role_assistant'
}

const roleLabel = computed(() => {
  const key = roleLabelKeys[props.quote.role]
  return key ? t(key) : props.quote.role
})
</script>

<template>
  <div
    class="chat-composer-reference"
    role="group"
    :aria-label="t('chat.message_references')"
  >
    <div class="chat-composer-reference__body">
      <div class="chat-composer-reference__label">
        {{ t('chat.quote_message') }} · {{ roleLabel }}
      </div>
      <div
        class="chat-composer-reference__content"
        tabindex="0"
        :aria-label="t('chat.message_references')"
      >
        <div v-if="quote.title" class="chat-composer-reference__title">
          {{ quote.title }}
        </div>
        <div v-if="quote.content">
          {{ quote.content }}
        </div>
        <div
          v-if="quote.attachments?.length"
          class="chat-composer-reference__attachments"
        >
          <span
            v-for="attachment in quote.attachments"
            :key="attachment.path"
            class="chat-composer-reference__attachment"
            :title="getReferenceFilename(attachment.path)"
          >
            {{ getReferenceFilename(attachment.path) }}
          </span>
        </div>
      </div>
    </div>
    <button
      class="chat-composer-reference__remove"
      type="button"
      :title="t('chat.cancel_quote')"
      :aria-label="t('chat.cancel_quote')"
      @click="emit('cancel')"
    >
      <Close aria-hidden="true" />
    </button>
  </div>
</template>
