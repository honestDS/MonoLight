<template>
  <div class="llm-request-metadata" v-show="!requestMetadataCollapsed">
    <section
      id="llm-request-metadata-content"
      class="request-metadata-details"
      ref="detailsRef"
      tabindex="-1"
      role="region"
      :aria-label="$t('chat.llm_request_metadata_label')"
      @keydown.esc.stop="closeRequestMetadata"
    >
      <div class="llm-request-metadata-content">
        <el-tooltip
          :content="$t('chat.cumulative_usage_hint')"
          placement="top"
          :show-after="300"
          :trigger="['hover', 'focus']"
        >
          <span class="llm-request-metadata-item" tabindex="0">
            <span>{{ $t('chat.input_tokens') }}</span>
            <strong>{{ formatTokenCount(metadata?.total_input_tokens) }}</strong>
          </span>
        </el-tooltip>
        <el-tooltip
          :content="$t('chat.cumulative_usage_hint')"
          placement="top"
          :show-after="300"
          :trigger="['hover', 'focus']"
        >
          <span class="llm-request-metadata-item" tabindex="0">
            <span>{{ $t('chat.total_output') }}</span>
            <strong>{{ formatTokenCount(metadata?.total_output_tokens) }}</strong>
          </span>
        </el-tooltip>
        <el-tooltip
          :content="$t('chat.cache_usage_hint')"
          placement="top"
          :show-after="300"
          :trigger="['hover', 'focus']"
        >
          <span class="llm-request-metadata-item" tabindex="0">
            <span>{{ $t('chat.cache_hit_rate') }}</span>
            <strong>{{ cacheHitRateText }}</strong>
          </span>
        </el-tooltip>
        <span class="llm-request-metadata-item">
          <span>{{ $t('chat.context_limit') }}</span>
          <strong>{{ formatTokenCount(metadata?.context_window_tokens) }}</strong>
        </span>
        <span class="llm-request-metadata-item">
          <span>{{ $t('chat.max_output') }}</span>
          <strong>{{ formatTokenCount(metadata?.max_output_tokens) }}</strong>
        </span>
      </div>

      <dl v-if="sessionInfo" class="request-metadata-session-times">
        <div class="request-metadata-session-time">
          <dt>{{ $t('chat.session_created_at') }}</dt>
          <dd>{{ sessionInfo.created_at || '-' }}</dd>
        </div>
        <div class="request-metadata-session-time">
          <dt>{{ $t('chat.session_last_active') }}</dt>
          <dd>{{ sessionInfo.last_active || '-' }}</dd>
        </div>
      </dl>
    </section>
  </div>

  <Teleport defer to="#chat-request-metadata-trigger-slot">
    <button
      ref="triggerRef"
      type="button"
      class="chat-composer-action"
      :aria-label="$t(requestMetadataCollapsed ? 'chat.expand_request_metadata' : 'chat.collapse_request_metadata')"
      :title="$t(requestMetadataCollapsed ? 'chat.expand_request_metadata' : 'chat.collapse_request_metadata')"
      :aria-expanded="!requestMetadataCollapsed"
      aria-controls="llm-request-metadata-content"
      @click="toggleRequestMetadata"
      @keydown.esc.stop="closeRequestMetadata"
    >
      <el-icon aria-hidden="true"><DataAnalysis /></el-icon>
      <span>{{ $t('chat.request_metadata_short_label') }}</span>
    </button>
    <el-tooltip placement="top-end" :show-after="200" :trigger="['hover', 'focus']">
      <section
        class="context-usage"
        :class="{ 'is-near-threshold': contextSummaryProgress.nearThreshold === true }"
        tabindex="0"
        :aria-label="$t('chat.context_summary_usage')"
        role="status"
        aria-live="polite"
      >
        <el-progress
          v-if="hasContextSummaryProgress"
          class="context-usage-progress"
          :aria-label="$t('chat.context_summary_usage')"
          :aria-valuetext="contextSummaryAriaValueText"
          :percentage="contextSummaryProgress.ratio * 100"
          type="circle"
          :width="44"
          :stroke-width="3"
        >
          <span class="context-usage-percent">
            {{ formatPercent(contextSummaryProgress.ratio) }}
          </span>
        </el-progress>
        <span
          v-else
          class="context-usage-placeholder"
          role="img"
          :aria-label="contextSummaryStatusText"
        >-</span>
      </section>
      <template #content>
        <div class="context-usage-tooltip">
          <div v-if="!hasContextSummaryProgress || contextSummaryProgress.status === 'threshold_reached'">{{ contextSummaryStatusText }}</div>
          <div v-else>{{ $t('chat.context_summary_remaining', { percent: formatPercent(contextSummaryProgress.remainingRatio) }) }}</div>
          <div v-if="hasContextSummaryProgress">{{ contextSummaryUsageDetails }}</div>
          <div>{{ $t('chat.context_summary_usage_hint') }}</div>
        </div>
      </template>
    </el-tooltip>
  </Teleport>
</template>

<script setup>
import { computed, nextTick, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { DataAnalysis } from '@element-plus/icons-vue'

import {
  formatTokenCount,
  getSessionCacheHitRate,
  getContextSummaryProgress
} from '../composables/chat/requestUsagePresentation.js'
import { getClientSetting, setClientSetting } from '../utils/clientSettings.js'

const props = defineProps({
  metadata: { type: Object, default: null },
  sessionInfo: { type: Object, default: null },
  contextSummarizing: { type: Boolean, default: false }
})
const { t } = useI18n()
const percentNumberFormatter = new Intl.NumberFormat(undefined, {
  style: 'percent',
  maximumFractionDigits: 2
})

const storedRequestMetadataCollapsed = getClientSetting('requestMetadataCollapsed', true)
const requestMetadataCollapsed = ref(
  typeof storedRequestMetadataCollapsed === 'boolean' ? storedRequestMetadataCollapsed : true
)
watch(requestMetadataCollapsed, value => setClientSetting('requestMetadataCollapsed', value))

const detailsRef = ref(null)
const triggerRef = ref(null)

const closeRequestMetadata = () => {
  if (requestMetadataCollapsed.value) return
  requestMetadataCollapsed.value = true
  triggerRef.value?.focus({ preventScroll: true })
}

const toggleRequestMetadata = async () => {
  if (!requestMetadataCollapsed.value) {
    closeRequestMetadata()
    return
  }
  requestMetadataCollapsed.value = false
  await nextTick()
  if (!requestMetadataCollapsed.value) {
    detailsRef.value?.focus({ preventScroll: true })
  }
}

const contextSummaryProgress = computed(() => getContextSummaryProgress(props.metadata, props.contextSummarizing))
const hasContextSummaryProgress = computed(() => (
  contextSummaryProgress.value.status === 'ready' ||
  contextSummaryProgress.value.status === 'threshold_reached' ||
  contextSummaryProgress.value.status === 'previous'
))

const formatPercent = value => percentNumberFormatter.format(value)
const formatPercentOrUnknown = value => Number.isFinite(value) ? formatPercent(value) : t('chat.usage_unknown')

const cacheHitRateText = computed(() => formatPercentOrUnknown(getSessionCacheHitRate(props.metadata)))

const contextSummaryUsageDetails = computed(() => {
  const { inputTokens, triggerTokens, remainingTokens } = contextSummaryProgress.value
  return t('chat.context_summary_usage_details', {
    input: formatTokenCount(inputTokens),
    threshold: formatTokenCount(triggerTokens),
    remaining: formatTokenCount(remainingTokens)
  })
})

const contextSummaryStatusText = computed(() => {
  if (contextSummaryProgress.value.status === 'summarizing') return t('chat.context_summarizing')
  if (contextSummaryProgress.value.status === 'threshold_reached') return t('chat.context_summary_reached')
  return t('chat.context_summary_waiting')
})

const contextSummaryAriaValueText = computed(() => t(
  contextSummaryProgress.value.status === 'previous' ? 'chat.context_summary_previous_usage' : 'chat.context_summary_used',
  {
    percent: formatPercent(contextSummaryProgress.value.ratio)
  }
))
</script>
