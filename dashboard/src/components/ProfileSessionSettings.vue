<template>
  <div class="profile-session-settings">
    <p class="profile-session-settings__hint">{{ $t('profiles.session_defaults_hint') }}</p>

    <section class="profile-session-settings__group" aria-labelledby="profile-conversation-settings-title">
      <h3 id="profile-conversation-settings-title" class="profile-session-settings__title">
        {{ $t('chat.more_options_conversation_settings') }}
      </h3>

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

      <el-form-item class="profile-session-settings__choice" :label="$t('messagePlatforms.stream_llm_request')">
        <el-radio-group v-model="localSettings.stream_llm_request" :aria-label="$t('messagePlatforms.stream_llm_request')">
          <el-radio-button :label="false">{{ $t('chat.more_options_non_stream') }}</el-radio-button>
          <el-radio-button :label="true">{{ $t('chat.more_options_stream') }}</el-radio-button>
        </el-radio-group>
      </el-form-item>
    </section>

    <section class="profile-session-settings__group" aria-labelledby="profile-display-settings-title">
      <h3 id="profile-display-settings-title" class="profile-session-settings__title">
        {{ $t('chat.more_options_display_settings') }}
      </h3>

      <el-form-item :label="$t('chat.more_options_tool_output')">
        <el-switch v-model="localSettings.show_tool_calls" :aria-label="$t('chat.more_options_tool_output')" />
      </el-form-item>

      <el-form-item :label="$t('chat.show_reasoning')">
        <el-switch v-model="localSettings.show_reasoning" :aria-label="$t('chat.show_reasoning')" />
      </el-form-item>

      <el-form-item class="profile-session-settings__choice" :label="$t('chat.more_options_message_format')">
        <el-radio-group v-model="localSettings.enable_markdown" :aria-label="$t('chat.more_options_message_format')">
          <el-radio-button :label="false">{{ $t('chat.more_options_plain') }}</el-radio-button>
          <el-radio-button :label="true">{{ $t('chat.more_options_markdown') }}</el-radio-button>
        </el-radio-group>
      </el-form-item>
    </section>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { SESSION_MAX_TURNS_UPPER_BOUND } from '../constants/index.js'
import HelpTooltip from './HelpTooltip.vue'

const props = defineProps({
  settings: { type: Object, required: true }
})

const localSettings = computed(() => props.settings)
</script>

<style scoped lang="scss">
@use '../assets/css/ProfileSessionSettings.scss';
</style>
