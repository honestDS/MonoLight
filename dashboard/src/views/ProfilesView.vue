<template>
  <div class="view-container">
    <div v-if="userPermissions.isSuperuser" class="profile-filter-card">
      <el-form :inline="true" :model="filters" @submit.prevent>
        <el-form-item :label="$t('profiles.owner_username')">
          <el-input
            v-model="filters.ownerUsername"
            :placeholder="$t('profiles.owner_search_placeholder')"
            clearable
            class="profile-owner-filter-input"
            @keyup.enter="handleSearch"
          />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleSearch">{{ $t('profiles.search') }}</el-button>
          <el-button @click="resetFilters">{{ $t('profiles.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </div>

    <BaseDataTable
      :data="profiles"
      :loading="loading"
      :total="total"
      v-model:current-page="currentPage"
      v-model:page-size="pageSize"
      :create-text="''"
      :refresh-text="''"
      @create="showDialog('create')"
      @refresh="handleRefresh"
      @page-change="loadProfiles"
      @size-change="handleSizeChange">
      <template #actions>
        <el-button type="primary" size="default" @click="showDialog('create')">{{ $t('profiles.create_profile') }}</el-button>
        <el-button size="default" @click="handleRefresh">{{ $t('profiles.refresh') }}</el-button>
        <el-button v-if="userPermissions.isSuperuser" size="default" @click="showSystemSettingsDialog">{{ $t('profiles.global_settings') }}</el-button>
      </template>

      <el-table-column :resizable="false" prop="name" :label="$t('profiles.profile_name')" min-width="120" sortable></el-table-column>
      <el-table-column v-if="showOwnerColumn" :resizable="false" prop="username" :label="$t('profiles.owner_username')" min-width="120" sortable>
        <template #default="scope">
          <span>{{ scope.row.username || $t('profiles.owner_unknown') }}</span>
        </template>
      </el-table-column>
      <el-table-column :resizable="false" :label="$t('profiles.chat_channel_label')" min-width="200">
        <template #default="scope">
          <div class="models-list" v-if="scope.row.configs?.channel?.chat_channel?.rules?.length">
            <el-tag v-for="(r, idx) in scope.row.configs.channel.chat_channel.rules" :key="idx" class="model-tag">
              {{ r.model_id }}
            </el-tag>
          </div>
          <span v-else class="text-muted">{{ $t('profiles.not_set') }}</span>
        </template>
      </el-table-column>
      <el-table-column :resizable="false" :label="$t('profiles.status')" align="center" sortable>
        <template #default="scope">
          <StatusTag :status="scope.row.is_default" :active-text="$t('profiles.default')" :inactive-text="$t('profiles.not_default')" />
        </template>
      </el-table-column>

      <el-table-column :resizable="false" :label="$t('profiles.actions')" width="380" align="center" fixed="right">
        <template #default="scope">
          <div class="action-buttons">
            <el-button v-if="canSetDefaultProfile(scope.row)" :type="scope.row.is_default ? 'info' : 'success'" size="small" :disabled="scope.row.is_default" @click="handleSetDefault(scope.row.id)">{{ $t('profiles.set_default') }}</el-button>
            <el-button type="primary" size="small" @click="showDialog('edit', scope.row)">{{ $t('profiles.edit') }}</el-button>
            <el-button type="danger" size="small" @click="handleDelete(scope.row.id, scope.row.name)">{{ $t('profiles.delete') }}</el-button>
          </div>
        </template>
      </el-table-column>
    </BaseDataTable>

    <ProfileFormDialog
      v-model:active-tab="activeTab"
      v-model:allowed-operation-dir-input="allowedOperationDirInput"
      v-model:audit-model-key="auditModelKey"
      v-model:dialog-visible="dialogVisible"
      v-model:file-send-blocked-extension-input="fileSendBlockedExtensionInput"
      :audit-model-options="auditModelOptions"
      :channels="channels"
      :config-permissions="configPermissions"
      :context-summary-threshold-options="contextSummaryThresholdOptions"
      :dialog-type="dialogType"
      :form="form"
      :knowledge-base-options="knowledgeBaseOptions"
      :knowledge-bases-loading="knowledgeBasesLoading"
      :knowledge-bases-ready="knowledgeBasesReady"
      :knowledge-bases-unavailable="knowledgeBasesUnavailable"
      :locale-options="localeOptions"
      :memory-embedding-configured="memoryEmbeddingConfigured"
      :memory-embedding-current-label="memoryEmbeddingCurrentLabel"
      :memory-embedding-migration-active="memoryEmbeddingMigrationActive"
      :memory-embedding-migration-status-text="memoryEmbeddingMigrationStatusText"
      :memory-embedding-migration-status-type="memoryEmbeddingMigrationStatusType"
      :memory-embedding-target-label="memoryEmbeddingTargetLabel"
      v-model:memory-organization-model-key="memoryOrganizationModelKey"
      :memory-organization-model-options="memoryOrganizationModelOptions"
      :memory-organization-model="memoryOrganizationModel"
      :memory-organization-required-output-tokens="memoryOrganizationRequiredOutputTokens"
      :memory-settings-loading="memorySettingsLoading"
      :memory-settings-ready="memorySettingsReady"
      :memory-settings-unavailable="memorySettingsUnavailable"
      :memory-storage-configured="memoryStorageConfigured"
      :prompts="prompts"
      :show-owner-column="showOwnerColumn"
      :submitting="submitting"
      :tool-options="toolOptions"
      :users="users"
      @update:dialog-visible="handleDialogVisibilityChange"
      @owner-change="handleMemoryOwnerChange"
      @add-allowed-operation-dir="addAllowedOperationDir"
      @add-file-send-blocked-extension="addFileSendBlockedExtension"
      @remove-allowed-operation-dir="removeAllowedOperationDir"
      @remove-file-send-blocked-extension="removeFileSendBlockedExtension"
      @manage-memory-embedding="openMemoryEmbeddingDialog"
      @submit="submitForm"
    />

    <MemoryEmbeddingDialog
      v-model:visible="memoryEmbeddingDialogVisible"
      v-model:target-key="memoryEmbeddingTargetKey"
      v-model:confirmation-checked="memoryConfirmationChecked"
      :configured="memoryEmbeddingConfigured"
      :current-label="memoryEmbeddingCurrentLabel"
      :options="memoryEmbeddingOptions"
      :preview="memoryPreview"
      :previewing="memoryEmbeddingPreviewing"
      :confirming="memoryEmbeddingConfirming"
      :requires-migration="memoryPreviewRequiresMigration"
      @detect="previewMemoryEmbedding"
      @confirm="confirmMemoryEmbedding"
      @closed="closeMemoryEmbeddingDialog"
    />

    <el-dialog v-if="userPermissions.isSuperuser" :title="$t('profiles.global_settings')" v-model="settingsDialogVisible" width="800px" class="standard-dialog dialog-with-scroll-body global-settings-dialog" center align-center>
      <el-form :model="systemSettings" label-position="top" class="global-settings-form" size="default">
        <section class="settings-section" aria-labelledby="global-error-settings-title">
          <h3 class="settings-section-title" id="global-error-settings-title">{{ $t('profiles.global_error_settings') }}</h3>
          <el-form-item :label="$t('profiles.show_error_details')">
            <template #label>
              {{ $t('profiles.show_error_details') }}
              <HelpTooltip :content="$t('profiles.show_error_details_hint')" />
            </template>
            <el-switch
              v-model="systemSettings.show_error_details"
              :aria-label="$t('profiles.show_error_details')"
              :disabled="settingsSubmitting"
            />
          </el-form-item>
          <el-form-item :label="$t('profiles.custom_error_message')" :required="!systemSettings.show_error_details" :error="customErrorMessageInvalid ? $t('profiles.custom_error_message_required') : ''">
            <el-input
              v-model="systemSettings.custom_error_message"
              type="textarea"
              :rows="3"
              resize="vertical"
              :maxlength="500"
              show-word-limit
              :placeholder="$t('profiles.custom_error_message_placeholder')"
              :aria-label="$t('profiles.custom_error_message')"
              :aria-required="!systemSettings.show_error_details"
              :aria-invalid="customErrorMessageInvalid"
              aria-describedby="global-custom-error-message-hint"
              class="full-width-input"
              :disabled="settingsSubmitting"
            />
          </el-form-item>
          <p class="global-settings-note" id="global-custom-error-message-hint">{{ $t('profiles.custom_error_message_hint') }}</p>
        </section>

        <section class="settings-section" aria-labelledby="global-log-settings-title">
          <h3 class="settings-section-title" id="global-log-settings-title">{{ $t('profiles.global_log_settings') }}</h3>
          <div class="global-settings-grid">
            <el-form-item :label="$t('profiles.log_locale')">
              <template #label>
                {{ $t('profiles.log_locale') }}
                <HelpTooltip :content="$t('profiles.log_locale_hint')" />
              </template>
              <el-select v-model="systemSettings.log_locale" class="full-width-input">
                <el-option v-for="locale in localeOptions" :key="locale.value" :label="locale.label" :value="locale.value" />
              </el-select>
            </el-form-item>
            <el-form-item :label="$t('profiles.log_redaction_enabled')">
              <template #label>
                {{ $t('profiles.log_redaction_enabled') }}
                <HelpTooltip :content="$t('profiles.log_redaction_enabled_hint')" />
              </template>
              <el-switch
                v-model="systemSettings.log_redaction_enabled"
                :aria-label="$t('profiles.log_redaction_enabled')"
                aria-describedby="global-log-safety-notice"
                :disabled="settingsSubmitting"
              />
            </el-form-item>
            <el-form-item :label="$t('profiles.log_retention_days')" required>
              <template #label>
                {{ $t('profiles.log_retention_days') }}
                <HelpTooltip :content="$t('profiles.log_retention_days_hint')" />
              </template>
              <el-input-number
                v-model="systemSettings.log_retention_days"
                :min="1"
                :max="3650"
                :precision="0"
                :step="1"
                step-strictly
                class="full-width-input"
                controls-position="right"
                :aria-label="[$t('profiles.log_retention_days'), $t('profiles.log_retention_days_hint')].join(' ')"
                :disabled="settingsSubmitting"
              />
            </el-form-item>
            <el-form-item :label="$t('profiles.log_max_entries')" required>
              <template #label>
                {{ $t('profiles.log_max_entries') }}
                <HelpTooltip :content="$t('profiles.log_max_entries_hint')" />
              </template>
              <el-input-number
                v-model="systemSettings.log_max_entries"
                :min="1"
                :max="1000000"
                :precision="0"
                :step="1"
                step-strictly
                class="full-width-input"
                controls-position="right"
                :aria-label="[$t('profiles.log_max_entries'), $t('profiles.log_max_entries_hint')].join(' ')"
                :disabled="settingsSubmitting"
              />
            </el-form-item>
          </div>
          <p id="global-log-safety-notice" class="global-settings-notice">{{ $t('profiles.global_log_safety_notice') }}</p>
        </section>

        <section class="settings-section" aria-labelledby="global-resource-settings-title">
          <h3 class="settings-section-title" id="global-resource-settings-title">{{ $t('profiles.global_resource_settings') }}</h3>
          <div class="global-settings-grid global-settings-grid--resources">
            <el-form-item :label="$t('profiles.temp_dir_max_size_mb')">
              <template #label>
                <span class="global-settings-label-text">{{ $t('profiles.temp_dir_max_size_mb') }}</span>
                <HelpTooltip :content="$t('profiles.temp_dir_max_size_mb_hint')" />
              </template>
              <el-input-number v-model="systemSettings.temp_dir_max_size_mb" :min="1" :max="1048576" class="full-width-input" controls-position="right" />
            </el-form-item>
            <el-form-item :label="$t('profiles.llm_request_max_size_mb')">
              <template #label>
                <span class="global-settings-label-text">{{ $t('profiles.llm_request_max_size_mb') }}</span>
                <HelpTooltip :content="$t('profiles.llm_request_max_size_mb_hint')" />
              </template>
              <el-input-number v-model="systemSettings.llm_request_max_size_mb" :min="1" :max="1024" :precision="0" :step="1" step-strictly class="full-width-input" controls-position="right" :aria-label="$t('profiles.llm_request_max_size_mb')" />
            </el-form-item>
            <el-form-item :label="$t('profiles.agent_work_max_concurrency')">
              <template #label>
                <span class="global-settings-label-text">{{ $t('profiles.agent_work_max_concurrency') }}</span>
                <HelpTooltip :content="$t('profiles.agent_work_max_concurrency_hint')" />
              </template>
              <el-input-number v-model="systemSettings.agent_work_max_concurrency" :min="1" :max="100" class="full-width-input" controls-position="right" />
            </el-form-item>
            <el-form-item :label="$t('profiles.subagent_retention_limit')" required>
              <template #label>
                <span class="global-settings-label-text">{{ $t('profiles.subagent_retention_limit') }}</span>
                <HelpTooltip :content="$t('profiles.subagent_retention_limit_hint')" />
              </template>
              <el-input-number
                v-model="systemSettings.subagent_retention_limit"
                :min="1"
                :max="1000000"
                :precision="0"
                :step="1"
                step-strictly
                class="full-width-input"
                controls-position="right"
                :aria-label="[$t('profiles.subagent_retention_limit'), $t('profiles.subagent_retention_limit_hint')].join(' ')"
                :disabled="settingsSubmitting"
              />
            </el-form-item>
          </div>
        </section>

        <section class="settings-section" aria-labelledby="global-audit-settings-title">
          <h3 class="settings-section-title" id="global-audit-settings-title">{{ $t('profiles.global_audit_settings') }}</h3>
          <div class="global-settings-grid">
            <el-form-item :label="$t('profiles.audit_retention_days')">
              <template #label>
                {{ $t('profiles.audit_retention_days') }}
                <HelpTooltip :content="$t('profiles.audit_retention_days_hint')" />
              </template>
              <el-input-number v-model="systemSettings.audit_retention_days" :min="1" :max="3650" class="full-width-input" controls-position="right" />
            </el-form-item>
            <el-form-item :label="$t('profiles.audit_report_email')">
              <template #label>
                {{ $t('profiles.audit_report_email') }}
                <HelpTooltip :content="$t('profiles.audit_report_email_hint')" />
              </template>
              <el-input v-model.trim="systemSettings.audit_report_email" type="email" :placeholder="$t('profiles.audit_report_email_placeholder')" class="full-width-input" aria-describedby="global-audit-email-hint" />
            </el-form-item>
          </div>
          <p id="global-audit-email-hint" class="global-settings-note">{{ $t('profiles.audit_report_email_hint') }}</p>
        </section>
      </el-form>
      <template #footer>
        <el-button @click="settingsDialogVisible = false" size="default">{{ $t('profiles.cancel') }}</el-button>
        <el-button
          type="primary"
          @click="saveSystemSettings"
          size="default"
          :loading="settingsSubmitting"
          :disabled="systemSettings.log_retention_days == null || systemSettings.log_max_entries == null || systemSettings.subagent_retention_limit == null || customErrorMessageInvalid"
        >
          {{ $t('profiles.save') }}
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup>
import '@/assets/css/ProfilesView.scss'
import BaseDataTable from '../components/BaseDataTable.vue'
import StatusTag from '../components/StatusTag.vue'
import ProfileFormDialog from '../components/ProfileFormDialog.vue'
import MemoryEmbeddingDialog from '../components/MemoryEmbeddingDialog.vue'
import HelpTooltip from '../components/HelpTooltip.vue'
import { useProfilesView } from '../composables/profiles/useProfilesView.js'

const {
  userPermissions,
  configPermissions,
  filters,
  handleSearch,
  resetFilters,
  profiles,
  loading,
  total,
  currentPage,
  pageSize,
  showDialog,
  handleRefresh,
  loadProfiles,
  handleSizeChange,
  showSystemSettingsDialog,
  showOwnerColumn,
  canSetDefaultProfile,
  handleSetDefault,
  handleDelete,
  activeTab,
  allowedOperationDirInput,
  auditModelKey,
  dialogVisible,
  fileSendBlockedExtensionInput,
  auditModelOptions,
  channels,
  contextSummaryThresholdOptions,
  dialogType,
  form,
  knowledgeBaseOptions,
  knowledgeBasesLoading,
  knowledgeBasesReady,
  knowledgeBasesUnavailable,
  localeOptions,
  memoryEmbeddingConfigured,
  memoryEmbeddingCurrentLabel,
  memoryEmbeddingMigrationActive,
  memoryEmbeddingMigrationStatusText,
  memoryEmbeddingMigrationStatusType,
  memoryEmbeddingTargetLabel,
  memoryOrganizationModelKey,
  memoryOrganizationModelOptions,
  memoryOrganizationModel,
  memoryOrganizationRequiredOutputTokens,
  memorySettingsLoading,
  memorySettingsReady,
  memorySettingsUnavailable,
  memoryStorageConfigured,
  prompts,
  submitting,
  toolOptions,
  users,
  handleDialogVisibilityChange,
  handleMemoryOwnerChange,
  addAllowedOperationDir,
  addFileSendBlockedExtension,
  removeAllowedOperationDir,
  removeFileSendBlockedExtension,
  openMemoryEmbeddingDialog,
  submitForm,
  memoryEmbeddingDialogVisible,
  memoryEmbeddingTargetKey,
  memoryConfirmationChecked,
  memoryEmbeddingOptions,
  memoryPreview,
  memoryEmbeddingPreviewing,
  memoryEmbeddingConfirming,
  memoryPreviewRequiresMigration,
  previewMemoryEmbedding,
  confirmMemoryEmbedding,
  closeMemoryEmbeddingDialog,
  settingsDialogVisible,
  systemSettings,
  customErrorMessageInvalid,
  settingsSubmitting,
  saveSystemSettings,
} = useProfilesView()
</script>
