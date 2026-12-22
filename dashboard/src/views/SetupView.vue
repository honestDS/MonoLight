<template>
  <div class="setup-page">
    <main class="setup-shell">
      <aside class="setup-sidebar">
        <header class="setup-brand">
          <img class="setup-brand-image" :src="logoImage" alt="" aria-hidden="true" />
          <span class="setup-brand-name">MonoLight</span>
        </header>
        <div class="setup-sidebar-intro">
          <h1 id="setup-title" class="setup-title">{{ t('setup.title') }}</h1>
        </div>
        <nav v-if="setupStatus.phase === 'ready' && setupStatus.required" class="setup-progress" :aria-label="t('setup.progress_label')">
          <ol class="setup-step-list">
            <li
              v-for="(step, index) in progressSteps"
              :key="step.titleKey"
              class="setup-step"
              :class="{ 'is-current': index === activeStep, 'is-complete': index < activeStep }"
              :aria-current="index === activeStep ? 'step' : undefined"
            >
              <span class="setup-step__number" aria-hidden="true">
                <el-icon v-if="index < activeStep"><Check /></el-icon>
                <template v-else>{{ index + 1 }}</template>
              </span>
              <span class="setup-step__copy">
                <span class="setup-step__title">{{ t(step.titleKey) }}</span>
              </span>
            </li>
          </ol>
        </nav>
      </aside>

      <div class="setup-workspace">
        <div class="setup-toolbar">
          <span v-if="setupStatus.phase === 'ready' && setupStatus.required" class="setup-step-counter">
            {{ t('setup.step_counter', { current: activeStep + 1, total: 5 }) }}
          </span>
          <div class="setup-language">
            <LanguageSwitcher />
          </div>
        </div>

        <section v-if="setupStatus.phase === 'idle' || setupStatus.phase === 'checking'" class="setup-status">
          <el-icon class="is-loading"><Loading /></el-icon>
          <span>{{ t('setup.status_checking') }}</span>
        </section>

        <section v-else-if="setupStatus.phase === 'error'" class="setup-status">
          <el-result icon="error" :title="t('setup.status_error_title')" :sub-title="statusErrorMessage">
            <template #extra>
              <el-button type="primary" @click="refreshStatus">
                <el-icon><Refresh /></el-icon>
                <span>{{ t('setup.status_retry') }}</span>
              </el-button>
            </template>
          </el-result>
        </section>

        <section v-else-if="setupStatus.phase === 'ready' && setupStatus.required" class="setup-content" aria-labelledby="setup-step-title" :aria-busy="busy">
          <div class="setup-section">
            <div class="setup-section-header">
              <h2 id="setup-step-title">{{ stepTitle }}</h2>
              <p v-show="activeStep === 0" class="setup-section-description">{{ t('setup.admin_hint') }}</p>
              <p v-show="activeStep === 1" class="setup-section-description">{{ t('setup.service_hint') }}</p>
            </div>

            <div class="setup-content-viewport">
              <div class="setup-step-content">
                <el-form
                  ref="adminFormRef"
                  class="setup-form"
                  v-show="activeStep === 0"
                  :model="form.admin"
                  :rules="adminRules"
                  :disabled="busy"
                  label-position="top"
                  @submit.prevent="nextStep"
                >
                  <div class="setup-form-grid">
                    <el-form-item class="setup-field--wide" :label="t('setup.username')" prop="username" for="setup-username">
                      <el-input id="setup-username" v-model="form.admin.username" :placeholder="t('setup.username_placeholder')" maxlength="50" autocomplete="username" aria-describedby="setup-username-hint">
                        <template #prefix><el-icon aria-hidden="true"><User /></el-icon></template>
                      </el-input>
                      <p id="setup-username-hint" class="setup-field-hint">{{ t('setup.username_hint') }}</p>
                    </el-form-item>
                    <el-form-item class="setup-field--wide" :label="t('setup.password')" prop="password" for="setup-password">
                      <el-input id="setup-password" v-model="form.admin.password" :placeholder="t('setup.password_placeholder')" type="password" show-password maxlength="72" autocomplete="new-password" aria-describedby="setup-password-hint">
                        <template #prefix><el-icon aria-hidden="true"><Lock /></el-icon></template>
                      </el-input>
                      <p id="setup-password-hint" class="setup-field-hint">{{ t('setup.password_hint') }}</p>
                    </el-form-item>
                    <el-form-item class="setup-field--wide" :label="t('setup.password_confirm')" prop="password_confirm" for="setup-password-confirm">
                      <el-input id="setup-password-confirm" v-model="form.admin.password_confirm" :placeholder="t('setup.password_confirm_placeholder')" type="password" show-password maxlength="72" autocomplete="new-password" aria-describedby="setup-password-confirm-hint">
                        <template #prefix><el-icon aria-hidden="true"><Lock /></el-icon></template>
                      </el-input>
                      <p id="setup-password-confirm-hint" class="setup-field-hint">{{ t('setup.password_confirm_hint') }}</p>
                    </el-form-item>
                  </div>
                </el-form>

                <el-form v-show="activeStep === 1" class="setup-form" :model="form.channel" :disabled="busy" label-position="top" @submit.prevent="nextStep">
                  <div class="setup-form-grid">
                    <el-form-item class="setup-field--wide" :label="t('setup.service_label')">
                      <el-radio-group class="setup-service-options" :aria-label="t('setup.service_label')" :model-value="serviceId" @update:model-value="handleServiceChange">
                        <el-radio v-for="item in services" :key="item.id" class="setup-service-card" :value="item.id">
                          <span class="setup-service-card__icon" aria-hidden="true"><el-icon><Connection /></el-icon></span>
                          <span class="setup-service-card__body">
                            <span class="setup-service-card__name">{{ t(item.labelKey) }}</span>
                            <span class="setup-service-card__description">{{ t(item.descriptionKey) }}</span>
                          </span>
                        </el-radio>
                      </el-radio-group>
                    </el-form-item>
                  </div>
                </el-form>

                <el-form
                  ref="channelFormRef"
                  class="setup-form"
                  v-show="activeStep === 2"
                  :model="form.channel"
                  :rules="channelRules"
                  :disabled="busy"
                  label-position="top"
                  @submit.prevent="nextStep"
                  @validate="handleChannelValidation"
                >
                  <div class="setup-form-grid">
                    <el-form-item v-if="isCustomService" class="setup-field--wide" :label="t('setup.base_url')" prop="base_url" for="setup-base-url">
                      <el-input id="setup-base-url" v-model="form.channel.base_url" :placeholder="t('setup.base_url_placeholder')" maxlength="2048" aria-describedby="setup-base-url-hint">
                        <template #prefix><el-icon aria-hidden="true"><Connection /></el-icon></template>
                      </el-input>
                      <p id="setup-base-url-hint" class="setup-field-hint">{{ t('setup.base_url_hint') }}</p>
                    </el-form-item>
                    <el-form-item class="setup-field--wide" :label="t('setup.api_key')" prop="api_key" for="setup-api-key">
                      <el-input id="setup-api-key" v-model="form.channel.api_key" :placeholder="t('setup.api_key_placeholder')" type="password" show-password autocomplete="off" aria-describedby="setup-api-key-hint">
                        <template #prefix><el-icon aria-hidden="true"><Key /></el-icon></template>
                      </el-input>
                    </el-form-item>
                  </div>

                  <div class="setup-disclosure setup-parameter-disclosure" :class="{ 'is-open': disclosureExpanded.keyHelp }">
                    <button
                      class="setup-disclosure__trigger"
                      type="button"
                      :aria-expanded="disclosureExpanded.keyHelp"
                      aria-controls="setup-key-help-content"
                      @click="disclosureExpanded.keyHelp = !disclosureExpanded.keyHelp"
                    >
                      <span class="setup-disclosure__heading">
                        <el-icon aria-hidden="true"><QuestionFilled /></el-icon>
                        {{ t('setup.key_help_title') }}
                      </span>
                      <el-icon class="setup-disclosure__chevron" aria-hidden="true"><ArrowDown /></el-icon>
                    </button>
                    <el-collapse-transition>
                      <div id="setup-key-help-content" v-show="disclosureExpanded.keyHelp" class="setup-fold-content">
                        <div class="setup-disclosure__body">
                          <p id="setup-api-key-hint" class="setup-field-hint">{{ t('setup.api_key_hint') }}</p>
                          <template v-if="!isCustomService && service.key_url">
                            <p>
                              <a class="setup-inline-link" :href="service.key_url" target="_blank" rel="noopener noreferrer">{{ t('setup.open_key_page', { service: serviceDisplayName }) }}</a>
                            </p>
                            <ol class="setup-help-steps">
                              <li>{{ t('setup.key_help_steps_login') }}</li>
                              <li>{{ t('setup.key_help_steps_balance') }}</li>
                              <li>{{ t('setup.key_help_steps_create') }}</li>
                            </ol>
                          </template>
                          <p v-if="isCustomService">{{ t('setup.key_help_custom') }}</p>
                        </div>
                      </div>
                    </el-collapse-transition>
                  </div>
                  <div class="setup-disclosure setup-parameter-disclosure" :class="{ 'is-open': disclosureExpanded.connectionOptions }">
                    <button
                      class="setup-disclosure__trigger"
                      type="button"
                      :aria-expanded="disclosureExpanded.connectionOptions"
                      aria-controls="setup-connection-options-content"
                      @click="disclosureExpanded.connectionOptions = !disclosureExpanded.connectionOptions"
                    >
                      <span class="setup-disclosure__heading">
                        <el-icon aria-hidden="true"><Setting /></el-icon>
                        {{ t('setup.connection_options') }}
                      </span>
                      <el-icon class="setup-disclosure__chevron" aria-hidden="true"><ArrowDown /></el-icon>
                    </button>
                    <el-collapse-transition>
                      <div id="setup-connection-options-content" v-show="disclosureExpanded.connectionOptions" class="setup-fold-content">
                        <div class="setup-disclosure__body">
                          <div class="setup-form-grid">
                            <el-form-item class="setup-field--wide" :label="t('channels.http_proxy')" prop="http_proxy" for="setup-http-proxy">
                              <el-input id="setup-http-proxy" v-model="form.channel.http_proxy" :placeholder="t('channels.http_proxy_placeholder')" aria-describedby="setup-http-proxy-hint">
                                <template #prefix><el-icon aria-hidden="true"><Connection /></el-icon></template>
                              </el-input>
                              <p id="setup-http-proxy-hint" class="setup-field-hint">{{ t('setup.proxy_hint') }}</p>
                            </el-form-item>
                            <el-form-item v-if="isCustomService" class="setup-field--wide" :label="t('setup.protocol')" prop="model_ids.0.protocol" for="setup-protocol">
                              <el-select id="setup-protocol" v-model="form.channel.model_ids[0].protocol" :placeholder="t('setup.protocol_placeholder')" aria-describedby="setup-protocol-hint">
                                <el-option v-for="protocol in SETUP_PROTOCOLS" :key="protocol" :label="getModelProtocolLabel(protocol)" :value="protocol" />
                              </el-select>
                              <p id="setup-protocol-hint" class="setup-field-hint">{{ t('setup.protocol_hint') }}</p>
                            </el-form-item>
                          </div>
                        </div>
                      </div>
                    </el-collapse-transition>
                  </div>

                  <p v-if="!isCustomService && service.pricing_url" class="setup-note">
                    <a class="setup-inline-link" :href="service.pricing_url" target="_blank" rel="noopener noreferrer">{{ t('setup.view_pricing') }}</a>
                  </p>

                  <el-alert v-if="modelsError" class="setup-feedback" :title="modelsError" type="error" :closable="false" show-icon />
                  <div v-if="modelsError && modelsErrorDetail" class="setup-disclosure setup-disclosure--error" :class="{ 'is-open': disclosureExpanded.modelsError }">
                    <button
                      class="setup-disclosure__trigger"
                      type="button"
                      :aria-expanded="disclosureExpanded.modelsError"
                      aria-controls="setup-model-list-error-content"
                      @click="disclosureExpanded.modelsError = !disclosureExpanded.modelsError"
                    >
                      <span class="setup-disclosure__heading">
                        <el-icon aria-hidden="true"><QuestionFilled /></el-icon>
                        {{ t('setup.error_details') }}
                      </span>
                      <el-icon class="setup-disclosure__chevron" aria-hidden="true"><ArrowDown /></el-icon>
                    </button>
                    <el-collapse-transition>
                      <div id="setup-model-list-error-content" v-show="disclosureExpanded.modelsError" class="setup-fold-content">
                        <div class="setup-disclosure__body"><p class="setup-error-detail">{{ modelsErrorDetail }}</p></div>
                      </div>
                    </el-collapse-transition>
                  </div>
                </el-form>

                <el-form
                  ref="modelFormRef"
                  class="setup-form"
                  v-show="activeStep === 3"
                  :model="form.channel.model_ids[0]"
                  :rules="modelRules"
                  :disabled="busy"
                  label-position="top"
                  @submit.prevent="nextStep"
                >
                  <div v-if="isRecommendedModel && !modelSelectionExpanded" class="setup-model-card">
                    <span class="setup-model-card__icon" aria-hidden="true"><el-icon><ChatLineSquare /></el-icon></span>
                    <div class="setup-model-card__body">
                      <span class="setup-model-card__eyebrow">{{ t('setup.recommended_model') }}</span>
                      <h3 class="setup-model-card__name">{{ selectedModel }}</h3>
                    </div>
                    <el-button class="setup-model-card__action" :icon="Refresh" native-type="button" aria-controls="setup-model-picker" :disabled="busy" @click="modelSelectionExpanded = true">{{ t('setup.change_model') }}</el-button>
                  </div>
                  <div class="setup-form-grid">
                    <el-form-item
                      id="setup-model-picker"
                      v-show="isCustomService || !isRecommendedModel || modelSelectionExpanded"
                      class="setup-field--wide"
                      :label="t('setup.model_label')"
                      prop="model_id"
                      for="setup-model"
                    >
                      <el-select
                        id="setup-model"
                        v-model="selectedModel"
                        aria-describedby="setup-model-hint"
                        filterable
                        allow-create
                        default-first-option
                        :reserve-keyword="false"
                        :placeholder="t('setup.model_placeholder')"
                      >
                        <el-option v-for="model in modelOptions" :key="model" :label="model" :value="model" />
                      </el-select>
                      <p id="setup-model-hint" class="setup-field-hint">{{ t('setup.model_custom_hint') }}</p>
                    </el-form-item>
                  </div>
                  <div v-if="isCustomService" class="setup-parameter-mode">
                    <el-button
                      id="setup-manual-parameters-toggle"
                      class="setup-parameter-toggle"
                      ref="manualParametersToggleRef"
                      :class="{ 'is-expanded': manualParametersExpanded }"
                      native-type="button"
                      :disabled="busy"
                      aria-controls="setup-manual-parameters"
                      :aria-expanded="manualParametersExpanded"
                      @click="toggleManualParameters"
                    >
                      <el-icon aria-hidden="true"><Edit /></el-icon>
                      <span class="setup-parameter-toggle__label">{{ t('setup.manual_parameters') }}</span>
                      <el-icon class="setup-parameter-toggle__chevron" aria-hidden="true"><ArrowDown /></el-icon>
                    </el-button>
                  </div>
                  <el-collapse-transition>
                    <div v-if="isCustomService && manualParameters" v-show="manualParametersExpanded" class="setup-fold-content">
                      <div
                        id="setup-manual-parameters"
                        class="setup-manual-parameters"
                        role="region"
                        aria-labelledby="setup-manual-parameters-toggle"
                      >
                        <div class="setup-manual-parameters__intro">
                          <p>{{ t('setup.manual_parameters_hint') }}</p>
                          <el-button size="small" native-type="button" :icon="Refresh" :disabled="busy" @click="useAutomaticParameters">
                            {{ t('setup.automatic_parameters') }}
                          </el-button>
                        </div>
                        <div class="setup-form-grid setup-manual-grid">
                          <el-form-item :label="t('channels.context_window_k')" prop="context_window_k" for="setup-context-window" required>
                            <el-input-number
                              id="setup-context-window"
                              v-model="form.channel.model_ids[0].context_window_k"
                              controls-position="right"
                              :min="1"
                              :precision="0"
                              :step="1"
                              step-strictly
                              aria-describedby="setup-context-window-hint"
                            />
                            <p id="setup-context-window-hint" class="setup-field-hint">{{ t('setup.manual_context_hint') }}</p>
                          </el-form-item>
                        </div>
                        <div class="setup-disclosure setup-parameter-disclosure" :class="{ 'is-open': disclosureExpanded.optionalParameters }">
                          <button
                            class="setup-disclosure__trigger"
                            type="button"
                            :aria-expanded="disclosureExpanded.optionalParameters"
                            aria-controls="setup-optional-parameters-content"
                            @click="disclosureExpanded.optionalParameters = !disclosureExpanded.optionalParameters"
                          >
                            <span class="setup-disclosure__heading">
                              <el-icon aria-hidden="true"><Setting /></el-icon>
                              {{ t('setup.manual_optional_parameters') }}
                            </span>
                            <el-icon class="setup-disclosure__chevron" aria-hidden="true"><ArrowDown /></el-icon>
                          </button>
                          <el-collapse-transition>
                            <div id="setup-optional-parameters-content" v-show="disclosureExpanded.optionalParameters" class="setup-fold-content">
                              <div class="setup-disclosure__body">
                                <div class="setup-form-grid setup-manual-grid">
                                  <el-form-item :label="t('channels.max_tokens')" prop="max_tokens" for="setup-max-tokens">
                                    <el-input-number
                                      id="setup-max-tokens"
                                      v-model="form.channel.model_ids[0].max_tokens"
                                      controls-position="right"
                                      :min="0"
                                      :value-on-clear="0"
                                      :precision="0"
                                      :step="1"
                                      step-strictly
                                      aria-describedby="setup-max-tokens-hint"
                                    />
                                    <p id="setup-max-tokens-hint" class="setup-field-hint">{{ t('channels.max_tokens_hint') }}</p>
                                  </el-form-item>
                                  <el-form-item class="setup-field--wide" :label="t('channels.reasoning_effort')" for="setup-reasoning-effort">
                                    <el-select
                                      id="setup-reasoning-effort"
                                      v-model="manualReasoningEffort"
                                      clearable
                                      filterable
                                      default-first-option
                                      :reserve-keyword="false"
                                      :allow-create="reasoningEffortOptions.length === 0"
                                      :placeholder="t('channels.reasoning_effort_placeholder')"
                                      aria-describedby="setup-reasoning-effort-hint"
                                    >
                                      <el-option v-for="effort in reasoningEffortOptions" :key="effort" :label="effort" :value="effort" />
                                    </el-select>
                                    <p id="setup-reasoning-effort-hint" class="setup-field-hint">{{ t('setup.manual_reasoning_hint') }}</p>
                                  </el-form-item>
                                  <el-form-item :label="t('channels.temperature')" prop="temperature" for="setup-temperature">
                                    <el-input-number
                                      id="setup-temperature"
                                      v-model="form.channel.model_ids[0].temperature"
                                      controls-position="right"
                                      :min="0"
                                      :max="2"
                                      :step="0.1"
                                      :value-on-clear="null"
                                      aria-describedby="setup-sampling-hint"
                                    />
                                  </el-form-item>
                                  <el-form-item :label="t('channels.top_p')" prop="top_p" for="setup-top-p">
                                    <el-input-number
                                      id="setup-top-p"
                                      v-model="form.channel.model_ids[0].top_p"
                                      controls-position="right"
                                      :min="0"
                                      :max="1"
                                      :step="0.05"
                                      :value-on-clear="null"
                                      aria-describedby="setup-sampling-hint"
                                    />
                                  </el-form-item>
                                  <p id="setup-sampling-hint" class="setup-field-hint setup-field--wide">{{ t('setup.manual_sampling_hint') }}</p>
                                  <el-form-item class="setup-field--wide" :label="t('setup.manual_modalities')">
                                    <div class="setup-manual-capabilities">
                                      <el-checkbox v-model="form.channel.model_ids[0].image_understanding">{{ t('channels.image_understanding') }}</el-checkbox>
                                      <el-checkbox v-model="form.channel.model_ids[0].audio_understanding">{{ t('channels.audio_understanding') }}</el-checkbox>
                                      <el-checkbox v-model="form.channel.model_ids[0].video_understanding">{{ t('channels.video_understanding') }}</el-checkbox>
                                    </div>
                                  </el-form-item>
                                </div>
                              </div>
                            </div>
                          </el-collapse-transition>
                        </div>
                      </div>
                    </div>
                  </el-collapse-transition>
                  <div class="setup-note setup-note--usage">
                    <el-icon aria-hidden="true"><InfoFilled /></el-icon>
                    <p>{{ t('setup.connection_check_hint') }}</p>
                  </div>
                  <el-alert v-if="!manualParameters && metadataError" class="setup-feedback" :title="metadataError" type="error" :closable="false" show-icon />
                  <div v-if="!manualParameters && metadataError && metadataErrorDetail" class="setup-disclosure setup-disclosure--error" :class="{ 'is-open': disclosureExpanded.metadataError }">
                    <button
                      class="setup-disclosure__trigger"
                      type="button"
                      :aria-expanded="disclosureExpanded.metadataError"
                      aria-controls="setup-metadata-error-content"
                      @click="disclosureExpanded.metadataError = !disclosureExpanded.metadataError"
                    >
                      <span class="setup-disclosure__heading">
                        <el-icon aria-hidden="true"><QuestionFilled /></el-icon>
                        {{ t('setup.error_details') }}
                      </span>
                      <el-icon class="setup-disclosure__chevron" aria-hidden="true"><ArrowDown /></el-icon>
                    </button>
                    <el-collapse-transition>
                      <div id="setup-metadata-error-content" v-show="disclosureExpanded.metadataError" class="setup-fold-content">
                        <div class="setup-disclosure__body"><p class="setup-error-detail">{{ metadataErrorDetail }}</p></div>
                      </div>
                    </el-collapse-transition>
                  </div>
                  <el-alert v-if="connectionError" class="setup-feedback" :title="connectionError" type="error" :closable="false" show-icon />
                  <div v-if="connectionError && connectionErrorDetail" class="setup-disclosure setup-disclosure--error" :class="{ 'is-open': disclosureExpanded.connectionError }">
                    <button
                      class="setup-disclosure__trigger"
                      type="button"
                      :aria-expanded="disclosureExpanded.connectionError"
                      aria-controls="setup-connection-error-content"
                      @click="disclosureExpanded.connectionError = !disclosureExpanded.connectionError"
                    >
                      <span class="setup-disclosure__heading">
                        <el-icon aria-hidden="true"><QuestionFilled /></el-icon>
                        {{ t('setup.error_details') }}
                      </span>
                      <el-icon class="setup-disclosure__chevron" aria-hidden="true"><ArrowDown /></el-icon>
                    </button>
                    <el-collapse-transition>
                      <div id="setup-connection-error-content" v-show="disclosureExpanded.connectionError" class="setup-fold-content">
                        <div class="setup-disclosure__body"><p class="setup-error-detail">{{ connectionErrorDetail }}</p></div>
                      </div>
                    </el-collapse-transition>
                  </div>
                </el-form>

                <p v-if="completionError" class="setup-error" role="alert">{{ completionError }}</p>
                <div class="setup-actions">
                  <el-button v-if="activeStep > 0" :disabled="busy" @click="previousStep">
                    <el-icon><ArrowLeft /></el-icon>
                    <span>{{ t('setup.back') }}</span>
                  </el-button>
                  <span v-else class="setup-actions-spacer" />
                  <div class="setup-actions-right">
                    <el-button v-if="activeStep === 2 && modelsError" text :disabled="busy" @click="manualModel">
                      {{ t('setup.manual_model') }}
                    </el-button>
                    <el-button
                      class="setup-next-button"
                      type="primary"
                      :loading="busy || (activeStep === 3 && !manualParameters && metadataLoading)"
                      :disabled="busy || (activeStep === 3 && !manualParameters && !metadataReady && !metadataError)"
                      @click="nextStep"
                    >
                      {{ nextLabel }}
                      <el-icon v-if="metadataRetryNeeded"><Refresh /></el-icon>
                      <el-icon v-else><ArrowRight /></el-icon>
                    </el-button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section v-else-if="setupStatus.phase === 'ready' && setupStatus.required === false" class="setup-status">
          <el-result icon="success" :title="t('setup.status_completed_title')" :sub-title="t('setup.status_completed_description')">
            <template #extra>
              <el-button type="primary" @click="continueFromCompleted">
                <span>{{ t('setup.continue') }}</span>
                <el-icon><ArrowRight /></el-icon>
              </el-button>
            </template>
          </el-result>
        </section>

        <section v-else class="setup-status">
          <el-icon class="is-loading"><Loading /></el-icon>
          <span>{{ t('setup.status_checking') }}</span>
        </section>
      </div>
    </main>
  </div>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { useI18n } from 'vue-i18n'
import { ArrowDown, ArrowLeft, ArrowRight, ChatLineSquare, Check, Connection, Edit, InfoFilled, Key, Loading, Lock, QuestionFilled, Refresh, Setting, User } from '@element-plus/icons-vue'
import { openRouterApi, setupApi } from '@/api'
import LanguageSwitcher from '@/components/LanguageSwitcher.vue'
import { useSetupChannelConfiguration } from '@/composables/setup/useSetupChannelConfiguration.js'
import { SETUP_PROTOCOLS, getModelProtocolLabel } from '@/utils/channelModelMetadata'
import { SETUP_SERVICES, buildSetupRequest, createSetupModel, readSetupTokenData } from '@/utils/setupForm'
import { HOME_PATH, LOGIN_PATH, normalizeSetupError, refreshSetupStatus, setupStatusState } from '@/router/setupGuard'
import logoImage from '../../../logo.jpg'

const progressSteps = [
  { titleKey: 'setup.step_admin' },
  { titleKey: 'setup.step_service' },
  { titleKey: 'setup.step_connection' },
  { titleKey: 'setup.step_model' },
  { titleKey: 'setup.step_chat' },
]

const router = useRouter()
const { t } = useI18n()
const activeStep = ref(0)
const submitting = ref(false)
const completionError = ref('')
const modelSelectionExpanded = ref(false)
const manualParametersExpanded = ref(false)
const manualParametersToggleRef = ref(null)
const disclosureExpanded = reactive({
  keyHelp: false,
  connectionOptions: false,
  modelsError: false,
  optionalParameters: false,
  metadataError: false,
  connectionError: false,
})
const setupStatus = ref(setupStatusState.getSnapshot())

const form = reactive({
  admin: { username: 'admin', password: '', password_confirm: '' },
  channel: {
    name: SETUP_SERVICES[0].name,
    base_url: SETUP_SERVICES[0].base_url,
    api_key: '',
    http_proxy: '',
    model_ids: [createSetupModel(SETUP_SERVICES[0])],
  },
  profile: { name: 'default' },
})

const {
  adminFormRef, channelFormRef, modelFormRef,
  adminRules, channelRules, modelRules,
  services, serviceId, service, isCustomService,
  selectedModel, modelOptions, isRecommendedModel, manualParameters, manualReasoningEffort, reasoningEffortOptions,
  detectingModels, modelsError, modelsErrorDetail,
  metadataLoading, metadataReady, metadataError, metadataErrorDetail, retryModelMetadata,
  connectionTesting, connectionError, connectionErrorDetail,
  selectService, detectModelList, testConnection, validateStep, cancelPendingRequests, setManualParameters,
} = useSetupChannelConfiguration({ form, t, openRouterApi, setupApi })

const busy = computed(() => submitting.value || detectingModels.value || connectionTesting.value)
const metadataRetryNeeded = computed(() => activeStep.value === 3 && !manualParameters.value && Boolean(metadataError.value))

watch(manualParameters, value => {
  manualParametersExpanded.value = value
}, { flush: 'sync' })

const serviceDisplayName = computed(() => {
  if (isCustomService.value) return t('setup.service_custom')
  return service.value.name
})

const stepTitle = computed(() => {
  if (activeStep.value === 0) return t('setup.admin_title')
  if (activeStep.value === 1) return t('setup.service_title')
  if (activeStep.value === 2) return t('setup.connection_title', { service: serviceDisplayName.value })
  return t('setup.model_title')
})

const nextLabel = computed(() => {
  if (activeStep.value < 2) return t('setup.next')
  if (activeStep.value === 2 && detectingModels.value) return t('setup.models_loading')
  if (activeStep.value === 2) return t('setup.fetch_models')
  if (activeStep.value === 3 && !manualParameters.value && metadataLoading.value) return t('setup.metadata_loading')
  if (metadataRetryNeeded.value) return t('setup.metadata_retry')
  if (connectionTesting.value) return t('setup.connection_testing')
  return t('setup.connect_and_start')
})

const statusErrorMessage = computed(() => {
  const error = setupStatus.value.error
  if (error?.message) return error.message
  return t('setup.status_error_description')
})

let unsubscribeSetupStatus

function handleServiceChange(id) {
  if (busy.value) return
  selectService(id)
  modelSelectionExpanded.value = false
}

function handleChannelValidation(prop, valid) {
  if (!valid && ['http_proxy', 'model_ids.0.protocol'].includes(prop)) disclosureExpanded.connectionOptions = true
}

function toggleManualParameters() {
  if (busy.value) return
  manualParametersExpanded.value = !manualParametersExpanded.value
  if (manualParametersExpanded.value) setManualParameters(true)
}

async function useAutomaticParameters() {
  if (busy.value) return
  setManualParameters(false)
  await nextTick()
  manualParametersToggleRef.value?.$el?.focus()
}

function continueFromCompleted() {
  router.replace(localStorage.getItem('token') ? HOME_PATH : LOGIN_PATH)
}

async function refreshStatus() {
  try {
    const required = await refreshSetupStatus({
      statusRequest: () => setupApi.status(),
      state: setupStatusState,
    })
    if (!required) continueFromCompleted()
  } catch {
    // The shared setup state provides the retryable error view.
  }
}

function previousStep() {
  if (busy.value || activeStep.value <= 0) return
  activeStep.value -= 1
  completionError.value = ''
}

async function manualModel() {
  if (busy.value) return
  submitting.value = true
  completionError.value = ''
  try {
    if (!await validateStep(2)) return
    modelSelectionExpanded.value = true
    activeStep.value = 3
  } finally {
    submitting.value = false
  }
}

async function _completeSetup() {
  for (const step of [0, 2, 3]) {
    const valid = await validateStep(step)
    if (!valid && step === 3 && manualParameters.value) {
      manualParametersExpanded.value = true
      disclosureExpanded.optionalParameters = true
    }
    if (!valid) {
      activeStep.value = step
      return
    }
  }

  if (!await testConnection()) return
  const response = await setupApi.complete(buildSetupRequest(form))
  const tokenData = readSetupTokenData(response)
  if (!tokenData) {
    completionError.value = t('setup.invalid_token_response')
    return
  }

  localStorage.setItem('token', tokenData.access_token)
  form.admin.password = ''
  form.admin.password_confirm = ''
  form.channel.api_key = ''
  setupStatusState.setReady(false)
  await router.replace({ path: HOME_PATH, query: { setup: '1' } })
}

async function nextStep() {
  if (busy.value) return
  submitting.value = true
  completionError.value = ''
  try {
    if (activeStep.value === 0 && !await validateStep(0)) return
    if (activeStep.value === 2 && !await detectModelList()) return
    if (metadataRetryNeeded.value) {
      await retryModelMetadata()
      return
    }
    if (activeStep.value === 3) return await _completeSetup()
    activeStep.value += 1
  } catch (error) {
    const normalized = normalizeSetupError(error)
    completionError.value = normalized?.message || t('setup.complete_failed')
  } finally {
    submitting.value = false
  }
}

onMounted(() => {
  unsubscribeSetupStatus = setupStatusState.subscribe(snapshot => {
    setupStatus.value = snapshot
  })
  setupStatus.value = setupStatusState.getSnapshot()
  if (setupStatus.value.phase === 'idle') void refreshStatus()
})

onBeforeUnmount(() => {
  unsubscribeSetupStatus?.()
  unsubscribeSetupStatus = undefined
  cancelPendingRequests()
})
</script>

<style lang="scss">
@import '@/assets/css/SetupView.scss';
</style>
