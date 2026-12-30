import { genFileId } from 'element-plus'
import { computed, nextTick, ref, shallowRef } from 'vue'

function _getTransferFiles(transfer) {
  const items = transfer?.items
  if (!items || items.length === 0) return transfer?.files || []

  const files = []
  for (const item of items) {
    if (item.kind !== 'file') continue
    if (item.webkitGetAsEntry?.()?.isDirectory) continue
    const file = item.getAsFile()
    if (!file) continue
    files.push(file)
  }
  return files
}

export function useChatComposer({
  chat,
  agentSettingSubmitting,
  api,
  fileApi,
  notify,
  translate,
  chatMainRef
}) {
  const {
    isStopping,
    isReplyRunning,
    modeSettingSubmitting,
    isCurrentSessionReadOnly,
    inputMsg,
    currentSessionId,
    messages,
    messageList,
    loading,
    attachments,
    loadSessions,
    send: originalSend
  } = chat
  const t = translate

  const uploadTriggerRef = ref(null)
  const chatInputRef = ref(null)

  const openUploadPicker = () => {
    const triggerEl = uploadTriggerRef.value?.$el || uploadTriggerRef.value
    const input = triggerEl?.querySelector?.('input[type="file"]')
    if (input) input.click()
  }

  const handleQuoteMessage = async quote => {
    if (!chat.quoteMessage(quote)) return
    await nextTick()
    chatInputRef.value?.focus()
  }

  const guidanceSubmitting = ref(false)

  const showStopReply = computed(() => isStopping.value || (
    isReplyRunning.value &&
    !inputMsg.value.trim() &&
    attachments.value.length === 0
  ))

  const actionButtonLabel = computed(() => t(
    isStopping.value
      ? 'chat.stopping_reply'
      : showStopReply.value
        ? 'chat.stop_reply'
        : 'chat.send_message'
  ))

  // 上传组件文件列表状态绑定
  const uploadFileList = ref([])

  // 拦截发送，发送完成后清空列表
  const send = async () => {
    if (isStopping.value) return

    if (modeSettingSubmitting.value || agentSettingSubmitting.value) return

    if (isCurrentSessionReadOnly.value) {
      const content = inputMsg.value.trim()
      const sessionId = currentSessionId.value
      if (!content || !sessionId || guidanceSubmitting.value) return

      guidanceSubmitting.value = true
      try {
        const response = await api.createGuidance({ session_id: sessionId, content })
        const guidanceMessage = response.data?.data
        const guidanceMessageIds = [guidanceMessage?.id, guidanceMessage?.db_id]
          .filter(id => id !== undefined && id !== null)
          .map(String)

        if (sessionId === currentSessionId.value && guidanceMessage) {
          const exists = guidanceMessageIds.length > 0 && messages.value.some(message =>
            [message.id, message.db_id].some(id => guidanceMessageIds.includes(String(id)))
          )
          if (!exists) {
            messages.value.push({
              ...guidanceMessage,
              db_id: guidanceMessage.db_id ?? guidanceMessage.id
            })
            await nextTick()
            await messageList.value?.scrollToBottom('auto')
          }
        }
        if (
          sessionId === currentSessionId.value &&
          isCurrentSessionReadOnly.value &&
          inputMsg.value.trim() === content
        ) {
          inputMsg.value = ''
        }
        notify.success(t('chat.guidance_created'))
        void loadSessions()
      } catch (error) {
        notify.error(error.message || t('chat.guidance_create_failed'))
      } finally {
        guidanceSubmitting.value = false
      }
      return
    }

    if (loading.value) {
      // LLM响应中，加入前端队列并显示临时消息
      const tempMsg = inputMsg.value
      const tempAttachments = [...attachments.value]

      // 如果没有内容直接返回
      if (!tempMsg.trim() && tempAttachments.length === 0) return

      // 清空输入框和附件
      inputMsg.value = ''
      uploadFileList.value = []
      attachments.value = []

      // 加入队列视觉状态并直接发送
      chat.enqueueMessage(tempMsg, tempAttachments)
      return
    }

    // 正常发送
    const promise = originalSend()
    uploadFileList.value = []
    await promise
  }

  const handleAuditDecision = async ({ decision }) => {
    if (isCurrentSessionReadOnly.value || loading.value || agentSettingSubmitting.value) return
    chat.clearQuotedMessage()
    inputMsg.value = decision === 'approve'
      ? t('chat.audit_approve_word')
      : decision === 'ignore'
        ? t('chat.audit_ignore_word')
        : t('chat.audit_reject_word')
    attachments.value = []
    await originalSend()
  }

  // 附件上传处理
  const handleUpload = async (options) => {
    const { file, onSuccess, onError } = options

    if (isCurrentSessionReadOnly.value) {
      if (onError) onError(new Error(t('chat.external_session_read_only')))
      notify.warning(t('chat.external_session_read_only'))
      return
    }

    try {
      // 允许 session_id 为空，由后端分配未绑定的临时目录
      const res = await fileApi.upload(file, currentSessionId.value || '')

      // 维护后端真实路径
      attachments.value.push({
        uid: file.uid, // 用于和 el-upload 的 file_list 关联
        name: res.data?.filename || file.name,
        path: res.data?.path
      })

      // 通知 el-upload 组件该文件上传成功
      if (onSuccess) onSuccess(res.data)

      // 将文件添加到 el-upload 维护的文件列表中（如果是通过独立按钮触发的话需要手动 push）
      const isImage = file.type.startsWith('image/')
      const newFileItem = {
        uid: file.uid,
        name: file.name,
        status: 'success',
        url: isImage ? URL.createObjectURL(file) : '' // 仅图片生成本地预览图 URL
      }

      // 防止重复添加（el-upload 自身的 picture-card 也会触发 push，这里做去重）
      const exists = uploadFileList.value.find(f => f.uid === file.uid)
      if (!exists) {
        uploadFileList.value.push(newFileItem)
      }

      notify.success(t('chat.upload_success'))
    } catch (error) {
      if (onError) onError(error)
      notify.error(error.message || t('chat.upload_failed'))
    }
  }

  const handleRemoveCustomFile = (file) => {
    // 根据 uid 找到并移除对应的附件数据
    const attIndex = attachments.value.findIndex(a => a.uid === file.uid)
    if (attIndex !== -1) {
      attachments.value.splice(attIndex, 1)
    }
    // 从上传列表中移除
    const listIndex = uploadFileList.value.findIndex(f => f.uid === file.uid)
    if (listIndex !== -1) {
      uploadFileList.value.splice(listIndex, 1)
    }
  }

  const _uploadTransferFiles = (transfer, isPaste = false) => {
    if (isCurrentSessionReadOnly.value) return

    for (const file of _getTransferFiles(transfer)) {
      if (isPaste && (file.name === 'image.png' || !file.name)) {
        Object.defineProperty(file, 'name', {
          writable: true,
          value: `screenshot_${Date.now()}.png`
        })
      }
      file.uid = genFileId()
      handleUpload({ file })
    }
  }

  // 处理粘贴上传
  const handlePaste = (e) => {
    _uploadTransferFiles(e.clipboardData || window.clipboardData, true)
  }

  const lastDroppableTarget = shallowRef(null)
  let isInternalDrag = false

  const isFileDragActive = computed(() =>
    Boolean(lastDroppableTarget.value) && !isCurrentSessionReadOnly.value
  )

  const _isExternalFileDrag = (event) =>
    !isInternalDrag && event.dataTransfer?.types?.includes('Files')

  const _isWritableChatDropTarget = (target) =>
    !isCurrentSessionReadOnly.value && chatMainRef.value?.contains(target)

  const _handleFileDragStart = (event) => {
    isInternalDrag = !event.defaultPrevented
  }

  const _handleFileDragEnd = () => {
    isInternalDrag = false
    lastDroppableTarget.value = null
  }

  const _handleFileDragOver = (event) => {
    if (!_isExternalFileDrag(event)) return
    event.preventDefault()
    if (_isWritableChatDropTarget(event.target)) {
      event.dataTransfer.dropEffect = 'copy'
      lastDroppableTarget.value = event.target
      return
    }
    event.dataTransfer.dropEffect = 'none'
    lastDroppableTarget.value = null
  }

  const _handleFileDragLeave = (event) => {
    // 新子元素的 dragenter 可能先于原元素的 dragleave。
    if (
      event.target !== lastDroppableTarget.value ||
      chatMainRef.value?.contains(event.relatedTarget)
    ) return
    lastDroppableTarget.value = null
  }

  const _handleFileDrop = (event) => {
    lastDroppableTarget.value = null
    if (!_isExternalFileDrag(event)) return
    event.preventDefault()
    if (!_isWritableChatDropTarget(event.target)) return
    _uploadTransferFiles(event.dataTransfer)
  }

  const fileDragEvents = {
    dragstart: _handleFileDragStart,
    dragend: _handleFileDragEnd,
    dragenter: _handleFileDragOver,
    dragover: _handleFileDragOver,
    dragleave: _handleFileDragLeave,
    drop: _handleFileDrop
  }

  return {
    uploadTriggerRef,
    chatInputRef,
    openUploadPicker,
    handleQuoteMessage,
    guidanceSubmitting,
    showStopReply,
    actionButtonLabel,
    send,
    handleAuditDecision,
    uploadFileList,
    handleUpload,
    handleRemoveCustomFile,
    handlePaste,
    isFileDragActive,
    fileDragEvents
  }
}
