<template>
  <div>
    <el-alert
      type="info"
      :closable="false"
      :title="$t('profiles.session_defaults_hint')"
    />

    <el-collapse v-model="expandedGroups">
      <el-collapse-item name="conversation" :title="$t('chat.more_options_conversation_settings')">
        <el-form-item>
          <template #label>
            <span>{{ $t('chat.goal_mode') }}</span>
            <HelpTooltip :content="$t('chat.goal_mode_hint')" />
          </template>
          <el-switch v-model="localSettings.goal_mode" :aria-label="$t('chat.goal_mode')" />
        </el-form-item>

        <el-form-item>
          <template #label>
            <span>{{ $t('chat.max_turns') }}</span>
            <HelpTooltip :content="$t('chat.max_turns_hint')" />
          </template>
          <el-input-number
            v-model="localSettings.max_turns"
            :min="1"
            :max="SESSION_MAX_TURNS_UPPER_BOUND"
            :precision="0"
            :step="1"
            step-strictly
            :value-on-clear="5"
            controls-position="right"
            :aria-label="$t('chat.max_turns')"
            :disabled="localSettings.goal_mode"
          />
        </el-form-item>

        <el-form-item :label="$t('messagePlatforms.stream_llm_request')">
          <el-radio-group v-model="localSettings.stream_llm_request" :aria-label="$t('messagePlatforms.stream_llm_request')">
            <el-radio-button :label="false">{{ $t('chat.more_options_non_stream') }}</el-radio-button>
            <el-radio-button :label="true">{{ $t('chat.more_options_stream') }}</el-radio-button>
          </el-radio-group>
        </el-form-item>
      </el-collapse-item>

      <el-collapse-item name="display" :title="$t('chat.more_options_display_settings')">
        <el-form-item :label="$t('chat.more_options_message_format')">
          <el-radio-group v-model="localSettings.enable_markdown" :aria-label="$t('chat.more_options_message_format')">
            <el-radio-button :label="false">{{ $t('chat.more_options_plain') }}</el-radio-button>
            <el-radio-button :label="true">{{ $t('chat.more_options_markdown') }}</el-radio-button>
          </el-radio-group>
        </el-form-item>

        <el-form-item :label="$t('chat.more_options_tool_output')">
          <el-switch v-model="localSettings.show_tool_calls" :aria-label="$t('chat.more_options_tool_output')" />
        </el-form-item>

        <el-form-item :label="$t('chat.show_reasoning')">
          <el-switch v-model="localSettings.show_reasoning" :aria-label="$t('chat.show_reasoning')" />
        </el-form-item>
      </el-collapse-item>
    </el-collapse>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import { SESSION_MAX_TURNS_UPPER_BOUND } from '../constants/index.js'
import HelpTooltip from './HelpTooltip.vue'

const props = defineProps({
  settings: { type: Object, required: true }
})

const localSettings = computed(() => props.settings)
const expandedGroups = ref(['conversation', 'display'])
</script>
