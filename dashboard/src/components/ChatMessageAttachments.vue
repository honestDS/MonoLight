<script setup>
import { computed } from 'vue'
import { Document } from '@element-plus/icons-vue'
import { getSentFilePresentation } from '../utils/sentFilePresentation.js'

const props = defineProps({
  files: { type: Array, required: true },
  previewUrls: { type: Array, required: true },
})

const emit = defineEmits(['image-load', 'download'])

const images = computed(() => props.files.filter(file => file.isImage))
const documents = computed(() => props.files
  .filter(file => !file.isImage)
  .map(file => ({ ...file, presentation: getSentFilePresentation(file.name) })))
</script>

<template>
  <div class="message-sent-files">
    <div v-if="images.length > 0" class="message-attachments message-sent-images">
      <div v-for="file in images" :key="file.id" class="message-attachment-item">
        <el-image
          v-if="file.objectUrl"
          :src="file.objectUrl"
          :alt="file.name"
          :preview-src-list="previewUrls"
          preview-teleported
          :hide-on-click-modal="true"
          fit="contain"
          class="msg-attachment-image"
          @load="emit('image-load')"
        ></el-image>
        <div v-else class="msg-attachment-image is-loading" aria-hidden="true"></div>
      </div>
    </div>
    <div v-if="documents.length > 0" class="message-attachments message-sent-documents">
      <div v-for="file in documents" :key="file.id" class="message-attachment-item">
        <a
          :href="file.objectUrl || '#'"
          rel="noopener noreferrer"
          class="msg-attachment-file"
          @click.prevent="emit('download', file.sourceUrl, file.name)"
        >
          <span :class="['sent-file-type-icon', `is-${file.presentation.type}`]" aria-hidden="true">
            <span v-if="file.presentation.label">{{ file.presentation.label }}</span>
            <el-icon v-else><Document /></el-icon>
          </span>
          <span class="sent-file-details">
            <span class="file-name" :title="file.name">
              <span class="file-name-base">{{ file.presentation.baseName }}</span>
              <span v-if="file.presentation.extension" class="file-name-extension">{{ file.presentation.extension }}</span>
            </span>
            <span v-if="file.sizeLabel" class="sent-file-size">{{ file.sizeLabel }}</span>
          </span>
        </a>
      </div>
    </div>
  </div>
</template>
