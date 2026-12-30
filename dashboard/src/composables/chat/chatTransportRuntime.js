import { ref } from 'vue'
import { truncateErrorMessage } from '../../utils/errorMessage.js'
import { getStreamEventIdentity } from './streamEventIdentity.js'

const resolveErrorMessage = (data, fallback) => truncateErrorMessage(data?.message || data?.content || data?.detail || data?.error || fallback)

const isWsErrorPayload = (data) => {
  if (data?.type === 'error' || data?.error || data?.detail) return true
  const choice = Array.isArray(data?.choices) ? data.choices[0] : null
  return choice?.message?.role === 'err'
}

const lifecycleEventTypes = new Set([
  'input_accepted',
  'input_queued',
  'input_dequeued',
  'agent_loop_start',
  'agent_loop_output',
  'llm_request_metadata',
  'reply_activity',
  'stream_start',
  'reasoning',
  'content',
  'fragments_retracted',
  'response_retracted',
  'response_saved',
  'turn_end',
  'tool_start',
  'tool_end',
  'todo_update',
  'done',
  'cancelled',
  'resume_complete',
  'work_suspended',
  'tool_results_update',
  'error',
  'proactive_reply'
])

const hasIdentity = value => value !== undefined && value !== null && value !== ''

const getEventRequestIds = data => {
  const requestIds = new Set()
  if (Array.isArray(data?.request_ids)) {
    data.request_ids.forEach(requestId => {
      if (hasIdentity(requestId)) requestIds.add(requestId)
    })
  }
  if (hasIdentity(data?.request_id)) requestIds.add(data.request_id)
  return [...requestIds]
}

export const sendHttpNonStream = async ({
  api,
  message,
  sessionId,
  attachments,
  requestId,
  profileOverrideId,
  enableMarkdown,
  showToolCalls,
  showReasoning,
  goalMode,
  maxTurns,
  messageReferences
}) => {
  const payload = {
    message,
    session_id: sessionId || null,
    attachments: attachments || null,
    request_id: requestId
  }
  if (Array.isArray(messageReferences) && messageReferences.length > 0) {
    payload.message_references = messageReferences
  }
  if (profileOverrideId !== null && profileOverrideId !== undefined) {
    payload.profile_override_id = profileOverrideId
  }
  if (!sessionId && typeof enableMarkdown === 'boolean') {
    payload.enable_markdown = enableMarkdown
  }
  if (!sessionId && typeof showToolCalls === 'boolean') {
    payload.show_tool_calls = showToolCalls
  }
  if (!sessionId && typeof showReasoning === 'boolean') {
    payload.show_reasoning = showReasoning
  }
  if (!sessionId && goalMode !== undefined) {
    payload.goal_mode = goalMode
  }
  if (!sessionId && maxTurns !== undefined) {
    payload.max_turns = maxTurns
  }
  const response = await api.completions({ ...payload, stream: false })
  return response.data?.data ?? response.data
}

export function createChatTransport({ wsManager, api, getToken, reportError, translate }) {
  const t = translate

  // ==================== 通信模式管理 ====================

  // 通信模式: 'http' - 普通HTTP模式, 'ws' - WebSocket流式模式
  const transportMode = ref('ws')  // 默认使用流式模式
  const wsConnected = ref(false)     // WebSocket连接状态

  // 并发请求回调映射管理: requestId -> callbacks
  const callbacksMap = new Map()
  const submissionAcknowledgements = new Map()
  let sessionEventCallbacks = null
  let reconnectHandler = null
  let transportGeneration = 0
  const isCurrentWebSocketOperation = generation => (
    generation === transportGeneration
    && transportMode.value === 'ws'
  )

  const resolveSubmissionAcknowledgement = (requestId, status, data = null) => {
    if (!hasIdentity(requestId)) return
    const entry = submissionAcknowledgements.get(requestId)
    if (!entry || entry.status !== 'pending') return
    entry.status = status
    entry.data = data
    entry.resolve({ status, data })
  }

  const createSubmissionAcknowledgement = (requestId) => {
    if (!hasIdentity(requestId)) return
    let resolve
    const promise = new Promise(resolvePromise => {
      resolve = resolvePromise
    })
    submissionAcknowledgements.set(requestId, {
      status: 'pending',
      data: null,
      promise,
      resolve
    })
  }

  const settlePendingSubmissionsAsUnknown = () => {
    for (const requestId of submissionAcknowledgements.keys()) {
      resolveSubmissionAcknowledgement(requestId, 'unknown')
    }
    submissionAcknowledgements.clear()
  }

  const waitForSubmissionAcknowledgement = async (requestId, timeoutMs = 5000) => {
    if (!hasIdentity(requestId)) return { status: 'unknown', data: null }
    const entry = submissionAcknowledgements.get(requestId)
    if (!entry) return { status: 'unknown', data: null }
    if (entry.status !== 'pending') {
      submissionAcknowledgements.delete(requestId)
      return { status: entry.status, data: entry.data }
    }

    let timeoutId
    const timeoutResult = new Promise(resolve => {
      timeoutId = setTimeout(() => resolve({ status: 'unknown', data: null }), timeoutMs)
    })
    const result = await Promise.race([entry.promise, timeoutResult])
    clearTimeout(timeoutId)
    submissionAcknowledgements.delete(requestId)
    return result
  }

  // 注册唯一持久的消息分发器，支持多请求并行分发
  wsManager.onMessage((data) => {
    if (data.type === 'connection_closed') {
      wsConnected.value = false
      settlePendingSubmissionsAsUnknown()
      callbacksMap.clear()
      sessionEventCallbacks = null
      return
    }

    if (data.type === 'connection_reopened') {
      if (transportMode.value !== 'ws') {
        disconnectWebSocket()
        return
      }
      wsConnected.value = true
      if (reconnectHandler) {
        void Promise.resolve().then(() => reconnectHandler()).catch(console.error)
      }
      return
    }

    const requestId = hasIdentity(data.request_id)
      ? data.request_id
      : getEventRequestIds(data).find(eventRequestId => callbacksMap.has(eventRequestId)) || 'default'
    const callbacks = callbacksMap.get(requestId)
    if (callbacks) {
      if (data.session_id && callbacks.sessionId && data.session_id !== callbacks.sessionId) return
      handleWsMessage(data, callbacks)
    } else if (
      lifecycleEventTypes.has(data.type) ||
      data.type === 'proactive_reply_error' ||
      data.type === 'audit_confirmation_status' ||
      data.type === 'audit_tool_results_update' ||
      data.type === 'context_summary_start' ||
      data.type === 'context_summary_end' ||
      isWsErrorPayload(data)
    ) {
      if (sessionEventCallbacks) {
        if (data.session_id && sessionEventCallbacks.sessionId && data.session_id !== sessionEventCallbacks.sessionId) return
        handleWsMessage(data, sessionEventCallbacks)
      }
    }
  })

  // ==================== WebSocket 相关方法 ====================

  // 处理 WebSocket 消息
  const handleWsMessage = (data, options = {}) => {
    const {
      onContent,
      onStreamStart,
      onFragmentsRetracted,
      onResponseRetracted,
      onResponseSaved,
      onReasoning,
      onToolStart,
      onToolEnd,
      onTodoUpdate,
      onComplete,
      onResumeComplete,
      onError,
      onSessionId,
      onProactiveReply,
      onProactiveReplyError,
      onAuditConfirmationStatus,
      onAuditToolResultsUpdate,
      onContextSummaryStart,
      onContextSummaryEnd,
      onInputAccepted,
      onInputQueued,
      onInputDequeued,
      onAgentLoopStart,
      onAgentLoopOutput,
      onLlmRequestMetadata,
      onReplyActivity,
      onWorkFinished,
      onWorkEvent,
      onWorkSuspended,
      onToolResultsUpdate,
      deferAgentLoopOutput = false,
      completeBeforeWorkFinished = false,
      deferLoadingUntilResumeComplete = false,
      scrollToBottom,
      setLoading,
      requestId: currentRequestId
    } = options

    // 忽略心跳响应
    if (data.type === 'pong' || data.type === 'ping') return
    if (onWorkEvent && onWorkEvent(data) === false) return

    const type = data.type
    const requestId = hasIdentity(data.request_id) ? data.request_id : currentRequestId

    if (type === 'context_summary_start') {
      if (onContextSummaryStart) onContextSummaryStart(data)
      return
    }

    if (type === 'context_summary_end') {
      if (onContextSummaryEnd) onContextSummaryEnd(data)
      return
    }

    if (type === 'llm_request_metadata') {
      if (onLlmRequestMetadata) onLlmRequestMetadata(data)
      return
    }

    if (type === 'reply_activity') {
      onReplyActivity?.(data)
      return
    }

    if (type === 'input_accepted') {
      resolveSubmissionAcknowledgement(requestId, 'accepted', data)
      if (onInputAccepted) onInputAccepted(data)
      return
    }

    if (type === 'input_queued') {
      if (onInputQueued) onInputQueued(data)
      if (scrollToBottom) scrollToBottom()
      return
    }

    if (type === 'input_dequeued') {
      if (onInputDequeued) onInputDequeued(data)
      if (scrollToBottom) scrollToBottom()
      return
    }

    if (type === 'agent_loop_start') {
      if (onAgentLoopStart) onAgentLoopStart(data)
      if (scrollToBottom) scrollToBottom()
      return
    }

    if (type === 'agent_loop_output') {
      if (!deferAgentLoopOutput && onAgentLoopOutput) onAgentLoopOutput(data)
      if (scrollToBottom) scrollToBottom()
      return
    }

    if (type === 'stream_start') {
      onStreamStart?.(data, requestId)
      scrollToBottom?.()
      return
    }

    if (type === 'reasoning') {
      if (onReasoning) {
        onReasoning(data.content, data.turn, data.response_id, requestId, data.work_id, getStreamEventIdentity(data), data)
      }
      if (scrollToBottom) scrollToBottom()
      return
    }

    // 1. 处理增量文本推送
    if (type === 'content') {
      if (onContent) {
        onContent(data.content, data.turn, null, data.finish_reason, data.response_id, requestId, data.work_id, getStreamEventIdentity(data), data)
      }
      if (scrollToBottom) {
        scrollToBottom()
      }
      return
    }

    if (type === 'fragments_retracted') {
      onFragmentsRetracted?.(data, requestId)
      scrollToBottom?.()
      return
    }

    if (type === 'response_retracted') {
      onResponseRetracted?.(data, requestId)
      scrollToBottom?.()
      return
    }

    if (type === 'response_saved') {
      onResponseSaved?.(data, requestId)
      return
    }

    // 1.5 处理每一轮结束（覆盖最终清洗后的文本，清理占位符）
    if (type === 'turn_end') {
      if (onComplete) {
        // 调用基于 response_id 的覆盖逻辑
        onComplete(data, null, requestId, 'turn_end')
      }
      if (scrollToBottom) {
        scrollToBottom()
      }
      return
    }

    // 2. 处理工具调用开始
    if (type === 'tool_start') {
      if (onToolStart) {
        onToolStart({
          id: data.tool_call_id,
          name: data.name,
          arguments: data.arguments
        }, null, data.response_id, requestId, data.work_id)
      }
      if (scrollToBottom) {
        scrollToBottom()
      }
      return
    }

    // 3. 处理工具调用结束
    if (type === 'tool_end') {
      if (onToolEnd) {
        onToolEnd({
          tool_call_id: data.tool_call_id,
          name: data.name,
          result: data.result
        }, data.response_id, requestId, data.work_id)
      }
      if (scrollToBottom) {
        scrollToBottom()
      }
      return
    }

    if (type === 'todo_update') {
      if (onTodoUpdate) onTodoUpdate(data)
      return
    }

    // 4. 处理对话结束
    if (type === 'done') {
      const complete = () => {
        if (onComplete) onComplete(data, null, requestId)
      }
      if (completeBeforeWorkFinished) {
        complete()
        if (onWorkFinished) onWorkFinished(data)
      } else {
        if (onWorkFinished) onWorkFinished(data)
        complete()
      }
      getEventRequestIds(data).forEach(terminalRequestId => callbacksMap.delete(terminalRequestId))
      if (setLoading && !deferLoadingUntilResumeComplete) {
        setLoading(false)
      }
      if (scrollToBottom) {
        scrollToBottom()
      }
      return
    }

    if (type === 'cancelled') {
      if (onWorkFinished) onWorkFinished(data)
      getEventRequestIds(data).forEach(terminalRequestId => callbacksMap.delete(terminalRequestId))
      if (setLoading && !deferLoadingUntilResumeComplete) {
        setLoading(false)
      }
      if (scrollToBottom) {
        scrollToBottom()
      }
      return
    }

    if (type === 'work_suspended') {
      if (onWorkSuspended) onWorkSuspended(data)
      getEventRequestIds(data).forEach(suspendedRequestId => callbacksMap.delete(suspendedRequestId))
      if (setLoading && !deferLoadingUntilResumeComplete) {
        setLoading(false)
      }
      if (scrollToBottom) scrollToBottom()
      return
    }

    if (type === 'resume_complete') {
      if (onResumeComplete) onResumeComplete(data)
      if (setLoading) setLoading(false)
      if (scrollToBottom) scrollToBottom()
      return
    }

    // 5. 处理会话 ID 同步
    if (type === 'session_id') {
      if (onSessionId) {
        onSessionId(data.session_id)
      }
      return
    }

    if (type === 'proactive_reply' || type === 'proactive_reply_error') {
      if (data.source === 'foreground' || data.source === 'confirmed_tool_execution') return
      if (onWorkFinished) onWorkFinished(data)
      if (type === 'proactive_reply') {
        if (onProactiveReply) {
          onProactiveReply(data)
        } else if (onComplete) {
          onComplete(data, null, requestId, 'proactive_reply')
        }
      } else {
        if (onProactiveReplyError) {
          onProactiveReplyError(data)
        } else if (onError) {
          onError(resolveErrorMessage(data, 'Background proactive reply failed'), null, requestId, data)
        }
      }
      getEventRequestIds(data).forEach(terminalRequestId => callbacksMap.delete(terminalRequestId))
      if (scrollToBottom) {
        scrollToBottom()
      }
      return
    }

    if (type === 'audit_confirmation_status') {
      if (onAuditConfirmationStatus) onAuditConfirmationStatus(data)
      return
    }

    if (type === 'audit_tool_results_update') {
      if (onAuditToolResultsUpdate) onAuditToolResultsUpdate(data)
      return
    }

    if (type === 'tool_results_update') {
      if (onToolResultsUpdate) {
        onToolResultsUpdate(data)
      } else if (onAuditToolResultsUpdate) {
        onAuditToolResultsUpdate(data)
      }
      return
    }

    // 处理任务开始确认
    if (type === 'task_start') {
      if (options.onTaskStart) {
        options.onTaskStart()
      }
      return
    }

    // 6. 处理异常通知
    if (type === 'error' || data.error || data.detail) {
      const errorMessage = resolveErrorMessage(data, t('chat.stream_error'))
      const errorEvent = Object.freeze({
        ...data,
        ...(hasIdentity(data.request_id) || !hasIdentity(requestId) ? {} : { request_id: requestId })
      })
      console.error('WebSocket业务错误:', errorMessage)
      resolveSubmissionAcknowledgement(requestId, 'rejected', errorEvent)
      if (onWorkFinished) onWorkFinished(errorEvent)
      if (onError) {
        onError(errorMessage, null, requestId, errorEvent)
      }
      getEventRequestIds(errorEvent).forEach(terminalRequestId => callbacksMap.delete(terminalRequestId))
      if (setLoading && !deferLoadingUntilResumeComplete) {
        setLoading(false)
      }
      return
    }

    // 7. 兼容逻辑处理（LLMResponse 格式）
    if (data.choices && Array.isArray(data.choices)) {
      const choice = data.choices[0]
      if (!choice) return

      const content = resolveErrorMessage(choice.message, '')
      const finishReason = choice.finish_reason

      if (choice.message?.role === 'err') {
        const errorEvent = Object.freeze({
          ...data,
          ...(hasIdentity(data.request_id) || !hasIdentity(requestId) ? {} : { request_id: requestId })
        })
        resolveSubmissionAcknowledgement(requestId, 'rejected', errorEvent)
        if (onWorkFinished) onWorkFinished(errorEvent)
        if (onError) onError(content, null, requestId, errorEvent)
        getEventRequestIds(errorEvent).forEach(terminalRequestId => callbacksMap.delete(terminalRequestId))
        if (setLoading && !deferLoadingUntilResumeComplete) setLoading(false)
        return
      }

      if (finishReason) {
        if (onWorkFinished) onWorkFinished(data)
        if (onComplete) onComplete(data, null, requestId)
        getEventRequestIds(data).forEach(terminalRequestId => callbacksMap.delete(terminalRequestId))
        if (setLoading && !deferLoadingUntilResumeComplete) setLoading(false)
        if (scrollToBottom) scrollToBottom()
      }
    }
  }

  // 断开 WebSocket 连接
  const disconnectWebSocket = () => {
    transportGeneration += 1
    settlePendingSubmissionsAsUnknown()
    wsManager.disconnect()
    wsConnected.value = false
    callbacksMap.clear()
    sessionEventCallbacks = null
  }

  // ==================== 发送方法 ====================

  const httpSend = async options => sendHttpNonStream({
    api,
    ...options
  })

  const wsSend = async ({ message, sessionId, attachments, requestId, profileOverrideId, enableMarkdown, showToolCalls, showReasoning, goalMode, maxTurns, messageReferences, historyMessageId = 0, callbacks = {} }) => {
    if (transportMode.value !== 'ws') return false
    const operationGeneration = transportGeneration
    const token = getToken()
    if (!token) throw new Error(t('chat.not_logged_in'))

    const finalCallbacks = { ...callbacks, requestId, sessionId }
    sessionEventCallbacks = finalCallbacks
    if (requestId) {
      callbacksMap.set(requestId, finalCallbacks)
      createSubmissionAcknowledgement(requestId)
    }

    if (!wsManager.isConnected.value) {
      try {
        await wsManager.connect(token)
      } catch (e) {
        if (!isCurrentWebSocketOperation(operationGeneration)) {
          if (requestId) {
            callbacksMap.delete(requestId)
            submissionAcknowledgements.delete(requestId)
          }
          return false
        }
        console.error('WebSocket连接失败:', e)
        resolveSubmissionAcknowledgement(requestId, 'not_sent')
        if (requestId) {
          callbacksMap.delete(requestId)
          submissionAcknowledgements.delete(requestId)
        }
        return false
      }
    }

    if (!isCurrentWebSocketOperation(operationGeneration)) {
      if (requestId) {
        callbacksMap.delete(requestId)
        submissionAcknowledgements.delete(requestId)
      }
      return false
    }
    wsConnected.value = true

    const wsData = {
      type: 'chat',
      message,
      session_id: sessionId || null,
      history_message_id: historyMessageId,
      attachments: attachments || null,
      request_id: requestId
    }
    if (Array.isArray(messageReferences) && messageReferences.length > 0) {
      wsData.message_references = messageReferences
    }
    if (profileOverrideId !== null && profileOverrideId !== undefined) {
      wsData.profile_override_id = profileOverrideId
    }
    if (!sessionId && typeof enableMarkdown === 'boolean') {
      wsData.enable_markdown = enableMarkdown
    }
    if (!sessionId && typeof showToolCalls === 'boolean') {
      wsData.show_tool_calls = showToolCalls
    }
    if (!sessionId && typeof showReasoning === 'boolean') {
      wsData.show_reasoning = showReasoning
    }
    if (!sessionId && goalMode !== undefined) {
      wsData.goal_mode = goalMode
    }
    if (!sessionId && maxTurns !== undefined) {
      wsData.max_turns = maxTurns
    }

    if (!wsManager.sendMessage(wsData)) {
      resolveSubmissionAcknowledgement(requestId, 'not_sent')
      if (requestId) {
        callbacksMap.delete(requestId)
        submissionAcknowledgements.delete(requestId)
      }
      return false
    }
    return true
  }

  const resumeSession = async ({ sessionId, historyMessageId = 0, callbacks = {} }) => {
    if (!sessionId || transportMode.value !== 'ws') return false
    const operationGeneration = transportGeneration

    const token = getToken()
    if (!token) throw new Error(t('chat.not_logged_in'))

    const finalCallbacks = { ...callbacks, sessionId }
    sessionEventCallbacks = finalCallbacks

    if (!wsManager.isConnected.value) {
      try {
        await wsManager.connect(token)
      } catch (e) {
        if (!isCurrentWebSocketOperation(operationGeneration)) {
          if (sessionEventCallbacks === finalCallbacks) sessionEventCallbacks = null
          return false
        }
        console.error('WebSocket恢复连接失败:', e)
        reportError(t('chat.ws_connect_failed'))
        if (sessionEventCallbacks === finalCallbacks) sessionEventCallbacks = null
        return false
      }
    }

    if (!isCurrentWebSocketOperation(operationGeneration)) {
      if (sessionEventCallbacks === finalCallbacks) sessionEventCallbacks = null
      return false
    }
    wsConnected.value = true

    if (!wsManager.sendMessage({ type: 'resume', session_id: sessionId, history_message_id: historyMessageId })) {
      reportError(t('chat.ws_message_send_failed'))
      if (sessionEventCallbacks === finalCallbacks) sessionEventCallbacks = null
      return false
    }
    return true
  }

  const send = async (options) => {
    if (transportMode.value === 'ws') {
      return wsSend(options)
    } else {
      return httpSend(options)
    }
  }

  const setTransportMode = async mode => {
    if (mode === 'ws' && transportMode.value !== 'ws') {
      transportGeneration += 1
      transportMode.value = mode
    } else if (mode === 'http') {
      disconnectWebSocket()
      transportMode.value = mode
    }
  }

  const initWebSocket = async () => {
    if (transportMode.value !== 'ws') return false
    const operationGeneration = transportGeneration
    const token = getToken()
    if (token) {
      try {
        await wsManager.connect(token)
        if (!isCurrentWebSocketOperation(operationGeneration)) return false
        wsConnected.value = true
        return true
      } catch (e) {
        if (!isCurrentWebSocketOperation(operationGeneration)) return false
        console.error('Init WS failed:', e)
        return false
      }
    }
    return false
  }

  const setReconnectHandler = (callback) => {
    reconnectHandler = typeof callback === 'function' ? callback : null
  }

  return {
    transportMode,
    wsConnected,
    disconnectWebSocket,
    httpSend,
    wsSend,
    resumeSession,
    send,
    setTransportMode,
    initWebSocket,
    setReconnectHandler,
    waitForSubmissionAcknowledgement,
    wsManager
  }
}
