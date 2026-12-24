import { computed, nextTick, ref, watch } from 'vue'
import { createContextSummaryTracker } from './contextSummaryTracker.js'
import { createWorkLifecycleTracker } from './workLifecycleTracker.js'
import {
  getAuditConfirmationRecordId,
  parseAuditConfirmationResponse
} from './chatMessageHelpers.js'
import {
  applyAuditConfirmationStatusToMessages,
  applyAuditToolResultsUpdateToMessages
} from './auditConfirmationState.js'
import {
  invalidateLlmRequestInput,
  isMainDialogueRequestMetadata,
  mergeLlmRequestMetadata,
  normalizeLlmRequestMetadata
} from './llmRequestMetadata.js'
import {
  mergeTodoPlan,
  normalizeTodoPlan,
  readTodoPlanFromTransport
} from '../../utils/todoPresentation.js'
import { mergeReplyActivity } from './sessionActivity.js'
import { truncateErrorMessage } from '../../utils/errorMessage.js'
import { filterResponseHistoryToolOutput } from '../../utils/toolOutputVisibility'

export function useChatSessionEvents({
  chatState,
  sessionManager,
  currentSession,
  currentSessionShowToolCalls,
  messageProcessor,
  mergeLatestSessionHistory,
  api,
  notify,
  translate
}) {
  const currentTodoPlan = ref(null)
  const replyActivity = computed(() => currentSession.value?.reply_activity ?? null)
  const skipTodoInitialLoadSessionIds = new Set()
  let todoLoadVersion = 0

  const contextSummaryWorkKeys = ref(new Set())
  const contextSummaryRequestKeys = new Map()
  const contextSummaryTracker = createContextSummaryTracker()
  const llmRequestMetadataBySession = ref(new Map())
  const workLifecycleTracker = createWorkLifecycleTracker()
  const finishedStreamWorks = new Map()

  watch(
    () => sessionManager.currentSessionId.value,
    () => {
      finishedStreamWorks.clear()
    },
    { flush: 'sync' }
  )

  const hasNewerContextRevision = metadata => {
    const session = currentSession.value
    for (const field of ['context_summary_revision', 'context_content_revision']) {
      const currentRevision = session?.[field]
      if (!Number.isInteger(currentRevision) || currentRevision < 0) continue
      const metadataRevision = metadata[field]
      if (!Number.isInteger(metadataRevision) || metadataRevision < currentRevision) return true
    }
    return false
  }

  const applyTodoPlan = (plan, sessionId = sessionManager.currentSessionId.value) => {
    if (!sessionId || sessionId !== sessionManager.currentSessionId.value) return
    currentTodoPlan.value = mergeTodoPlan(currentTodoPlan.value, plan)
  }

  const applyTodoTransportPayload = (payload, sessionId = payload?.session_id || sessionManager.currentSessionId.value) => {
    const plan = readTodoPlanFromTransport(payload)
    if (plan) applyTodoPlan(plan, sessionId)
  }

  const markNewSessionTodoKnownEmpty = (sessionId) => {
    if (sessionId) skipTodoInitialLoadSessionIds.add(sessionId)
  }

  watch(
    () => sessionManager.currentSessionId.value,
    async (sessionId) => {
      const requestVersion = ++todoLoadVersion
      currentTodoPlan.value = null
      if (!sessionId) return
      if (skipTodoInitialLoadSessionIds.delete(sessionId)) {
        currentTodoPlan.value = normalizeTodoPlan(null)
        return
      }
      try {
        const response = await api.sessionTodo(sessionId)
        if (requestVersion !== todoLoadVersion || sessionId !== sessionManager.currentSessionId.value) return
        applyTodoPlan(response.data?.data, sessionId)
      } catch {
        if (requestVersion === todoLoadVersion && sessionId === sessionManager.currentSessionId.value) {
          currentTodoPlan.value = null
        }
      }
    },
    { immediate: true }
  )

  const isContextSummarizing = computed(() => (
    contextSummaryWorkKeys.value.size > 0
    || (
      currentSession.value?.stream_llm_request === false
      && currentSession.value?.is_context_summarizing === true
    )
  ))

  const llmRequestMetadata = computed(() => {
    const sessionId = sessionManager.currentSessionId.value
    if (!sessionId) return null
    const metadata = llmRequestMetadataBySession.value.get(sessionId)
      || normalizeLlmRequestMetadata(currentSession.value?.llm_request_metadata)
    if (!metadata) return null
    if (!isContextSummarizing.value && !hasNewerContextRevision(metadata)) return metadata

    const displayMetadata = {
      ...metadata,
      input_tokens: null,
      input_tokens_source: 'estimated'
    }
    const lastConfirmedContextUsage = displayMetadata.last_confirmed_context_usage
    if (lastConfirmedContextUsage && typeof lastConfirmedContextUsage === 'object') {
      for (const field of ['context_summary_revision', 'context_content_revision']) {
        const currentRevision = currentSession.value?.[field]
        if (!Number.isInteger(currentRevision) || currentRevision < 0) continue
        const confirmedRevision = lastConfirmedContextUsage[field]
        if (!Number.isInteger(confirmedRevision) || confirmedRevision < currentRevision) {
          delete displayMetadata.last_confirmed_context_usage
          break
        }
      }
    }
    return displayMetadata
  })

  const processAiResponse = (response, thinkingId = null, requestId = null) => {
    messageProcessor.processAiResponse(
      chatState.messages,
      filterResponseHistoryToolOutput(response, currentSessionShowToolCalls.value),
      thinkingId,
      requestId
    )
  }

  const applyLifecycleEvent = (updateMessages, event, isCurrentRequestSession) => {
    if (!isCurrentRequestSession()) return
    const currentSessionId = sessionManager.currentSessionId.value
    if (event?.session_id && currentSessionId && event.session_id !== currentSessionId) return

    chatState.messages.value = updateMessages(chatState.messages.value, event)
    void nextTick(() => {
      if (isCurrentRequestSession()) chatState.followOutputToBottom('auto')
    })
  }

  const storeLlmRequestMetadata = (sessionId, metadata) => {
    const nextMetadataBySession = new Map(llmRequestMetadataBySession.value)
    nextMetadataBySession.set(sessionId, metadata)
    llmRequestMetadataBySession.value = nextMetadataBySession
    return metadata
  }

  const cacheLlmRequestMetadata = (sessionId, currentMetadata, metadata) => {
    return storeLlmRequestMetadata(
      sessionId,
      mergeLlmRequestMetadata(currentMetadata, metadata)
    )
  }

  const invalidateCurrentLlmRequestInput = (event) => {
    const sessionId = sessionManager.currentSessionId.value
    if (!sessionId) return

    const currentMetadata = llmRequestMetadataBySession.value.get(sessionId)
      || normalizeLlmRequestMetadata(currentSession.value?.llm_request_metadata)
    if (!currentMetadata) return

    const invalidatedMetadata = invalidateLlmRequestInput(currentMetadata, event)
    storeLlmRequestMetadata(sessionId, invalidatedMetadata)
    const sessionIndex = sessionManager.sessions.value.findIndex(session => session.session_id === sessionId)
    if (sessionIndex !== -1) {
      const nextSession = {
        ...sessionManager.sessions.value[sessionIndex],
        llm_request_metadata: invalidatedMetadata
      }
      for (const field of ['context_summary_revision', 'context_content_revision']) {
        const eventRevision = event?.[field]
        if (!Number.isInteger(eventRevision) || eventRevision < 0) continue
        const currentRevision = nextSession[field]
        if (!Number.isInteger(currentRevision) || currentRevision < 0 || eventRevision > currentRevision) {
          nextSession[field] = eventRevision
        }
      }
      sessionManager.sessions.value[sessionIndex] = nextSession
    }
  }

  watch(
    () => [
      sessionManager.currentSessionId.value,
      currentSession.value?.stream_llm_request === false
        && currentSession.value?.is_context_summarizing === true
    ],
    ([sessionId, isSummarizing], previousValue) => {
      if (!sessionId || !isSummarizing) return
      const [previousSessionId, wasSummarizing] = previousValue || []
      if (sessionId !== previousSessionId || !wasSummarizing) {
        invalidateCurrentLlmRequestInput({})
      }
    },
    { immediate: true, flush: 'sync' }
  )

  const updateLlmRequestMetadata = (event, isCurrentRequestSession) => {
    if (!isCurrentRequestSession()) return
    const currentSessionId = sessionManager.currentSessionId.value
    const sessionId = event?.session_id || currentSessionId
    if (!sessionId || sessionId !== currentSessionId) return

    const metadata = normalizeLlmRequestMetadata(event)
    if (!metadata) return
    if (!isMainDialogueRequestMetadata(metadata)) return

    const sessionIndex = sessionManager.sessions.value.findIndex(session => session.session_id === sessionId)
    const currentMetadata = llmRequestMetadataBySession.value.get(sessionId)
      || normalizeLlmRequestMetadata(sessionManager.sessions.value[sessionIndex]?.llm_request_metadata)

    const nextMetadata = cacheLlmRequestMetadata(sessionId, currentMetadata, metadata)

    if (sessionIndex !== -1) {
      sessionManager.sessions.value[sessionIndex] = {
        ...sessionManager.sessions.value[sessionIndex],
        llm_request_metadata: nextMetadata
      }
    }
  }

  watch(
    () => [sessionManager.currentSessionId.value, currentSession.value?.llm_request_metadata],
    ([sessionId, persistedMetadata]) => {
      if (!sessionId) return
      const metadata = normalizeLlmRequestMetadata(persistedMetadata)
      if (!metadata || !isMainDialogueRequestMetadata(metadata)) return

      const currentMetadata = llmRequestMetadataBySession.value.get(sessionId)
      let metadataToCache = metadata
      const isSamePersistedRequest = (
        Number.isInteger(currentMetadata?.work_sequence_no)
        && currentMetadata.work_sequence_no > 0
        && currentMetadata.work_sequence_no === metadata.work_sequence_no
        && (currentMetadata.event_sequence_no ?? 0) === (metadata.event_sequence_no ?? 0)
      )
      if (
        currentMetadata?.input_tokens_source === 'estimated'
        && currentMetadata?.last_confirmed_context_usage
        && metadata.input_tokens_source === 'provider'
        && isSamePersistedRequest
      ) {
        metadataToCache = {
          ...metadata,
          input_tokens: null,
          input_tokens_source: 'estimated'
        }
      }

      // 完整会话刷新需要同步断线期间产生的累计用量。
      cacheLlmRequestMetadata(
        sessionId,
        currentMetadata,
        metadataToCache
      )
    },
    { immediate: true, flush: 'sync' }
  )

  const refreshSessionLoadingState = () => {
    void sessionManager.refreshSessionLoadingState()
  }

  const applyReplyActivity = (event, isCurrentRequestSession) => {
    if (!isCurrentRequestSession()) return false
    const currentSessionId = sessionManager.currentSessionId.value
    if (event?.session_id && currentSessionId && event.session_id !== currentSessionId) return false

    const activity = event?.reply_activity
    if (!activity || typeof activity !== 'object' || workLifecycleTracker.isWorkTerminal(activity.work_id)) return false

    const sessionIndex = sessionManager.sessions.value.findIndex(session => session.session_id === currentSessionId)
    if (sessionIndex === -1) return false

    const session = sessionManager.sessions.value[sessionIndex]
    const current = session.reply_activity
    // 子代理进入确认后，会话查询可能更新同一挂起事件的阶段。
    if (
      current
      && current.work_id === activity.work_id
      && current.work_sequence_no === activity.work_sequence_no
      && typeof activity.event_sequence_no === 'number'
      && current.event_sequence_no === activity.event_sequence_no
    ) return current.phase === activity.phase

    const mergedActivity = mergeReplyActivity(current, activity)
    if (mergedActivity === current) return false

    sessionManager.markLiveReplyActivity(currentSessionId)
    sessionManager.sessions.value[sessionIndex] = {
      ...session,
      reply_activity: mergedActivity,
      is_reply_running: true
    }
    return true
  }

  const finishReplyActivity = (event, isCurrentRequestSession) => {
    if (!isCurrentRequestSession()) return
    const currentSessionId = sessionManager.currentSessionId.value
    if (!currentSessionId || (event?.session_id && event.session_id !== currentSessionId)) return

    const workId = event?.work_id
    if (workId === undefined || workId === null || workId === '') return
    if (!workLifecycleTracker.isWorkTerminal(workId)) return

    const sessionIndex = sessionManager.sessions.value.findIndex(session => session.session_id === currentSessionId)
    if (sessionIndex === -1) return

    const session = sessionManager.sessions.value[sessionIndex]
    if (session?.reply_activity?.work_id !== workId) return

    sessionManager.markLiveReplyActivity(currentSessionId)
    sessionManager.sessions.value[sessionIndex] = {
      ...session,
      reply_activity: {
        ...session.reply_activity,
        phase: null,
        finished: true
      }
    }
  }

  const recordFinishedStreamWork = (event, isCurrentRequestSession) => {
    if (!isCurrentRequestSession()) return
    const currentSessionId = sessionManager.currentSessionId.value
    if (!currentSessionId || (event?.session_id && event.session_id !== currentSessionId)) return
    if (!workLifecycleTracker.isWorkTerminal(event?.work_id)) return

    finishedStreamWorks.set(event.work_id, {
      ...event,
      session_id: currentSessionId,
      work_sequence_no: event?.work_sequence_no ?? event?.response?.work_sequence_no
    })
  }

  const createLifecycleCallbacks = isCurrentRequestSession => ({
    onWorkEvent: event => {
      if (!isCurrentRequestSession()) return false
      const currentSessionId = sessionManager.currentSessionId.value
      if (event?.session_id && currentSessionId && event.session_id !== currentSessionId) return false
      return workLifecycleTracker.observeWorkEvent(event)
    },
    onInputAccepted: () => {
      refreshSessionLoadingState()
    },
    onInputQueued: event => {
      refreshSessionLoadingState()
      applyLifecycleEvent(workLifecycleTracker.markInputQueued, event, isCurrentRequestSession)
    },
    onInputDequeued: event => applyLifecycleEvent(workLifecycleTracker.markInputsDequeued, event, isCurrentRequestSession),
    onAgentLoopStart: event => applyLifecycleEvent(workLifecycleTracker.startAgentLoop, event, isCurrentRequestSession),
    onAgentLoopOutput: event => {
      // 跨过一次实际绘制，确保 agent_loop_start 创建的 thinking 已显示一帧。
      requestAnimationFrame(() => requestAnimationFrame(() => {
        applyLifecycleEvent(workLifecycleTracker.stopAgentLoop, event, isCurrentRequestSession)
      }))
    },
    onLlmRequestMetadata: event => updateLlmRequestMetadata(event, isCurrentRequestSession),
    onReplyActivity: event => applyReplyActivity(event, isCurrentRequestSession),
    onTodoUpdate: event => {
      if (isCurrentRequestSession()) applyTodoTransportPayload(event)
    },
    onWorkSuspended: event => {
      if (event?.reply_activity) applyReplyActivity(event, isCurrentRequestSession)
      refreshSessionLoadingState()
      applyLifecycleEvent(workLifecycleTracker.suspendWorkLifecycle, event, isCurrentRequestSession)
      if (
        isCurrentRequestSession()
        && (!event?.session_id || event.session_id === sessionManager.currentSessionId.value)
      ) {
        contextSummaryTracker.endContextSummaryWork(
          contextSummaryWorkKeys.value,
          contextSummaryRequestKeys,
          event,
          event.request_id
        )
      }
    },
    onWorkFinished: event => {
      refreshSessionLoadingState()
      applyLifecycleEvent(workLifecycleTracker.finishWorkLifecycle, event, isCurrentRequestSession)
      recordFinishedStreamWork(event, isCurrentRequestSession)
      finishReplyActivity(event, isCurrentRequestSession)
      if (
        isCurrentRequestSession()
        && (!event?.session_id || event.session_id === sessionManager.currentSessionId.value)
      ) {
        contextSummaryTracker.endContextSummaryWork(
          contextSummaryWorkKeys.value,
          contextSummaryRequestKeys,
          event,
          event.request_id
        )
        for (const requestId of [
          event.request_id,
          ...(Array.isArray(event.request_ids) ? event.request_ids : [])
        ]) {
          if (requestId === undefined || requestId === null || requestId === '') continue
          contextSummaryTracker.clearContextSummaryRequest(
            contextSummaryWorkKeys.value,
            contextSummaryRequestKeys,
            requestId
          )
        }
      }
    }
  })

  const finishRequestLifecycle = (requestId, isCurrentRequestSession) => {
    if (!requestId) return
    applyLifecycleEvent(
      workLifecycleTracker.finishWorkLifecycle,
      { request_ids: [requestId] },
      isCurrentRequestSession
    )
  }

  const getCompletedWorkId = (data) => data?.work_id ?? data?.response?.work_id

  const shouldProcessCompletedWork = (data) => {
    if (!workLifecycleTracker.observeWorkEvent(data)) return false
    const workId = getCompletedWorkId(data)
    return !workLifecycleTracker.isWorkTerminal(workId)
      || workLifecycleTracker.isAcceptedTerminalEvent(data)
  }

  const createStreamCallbacks = ({
    isCurrentSession,
    requestId = null,
    deferLoadingUntilResumeComplete = false
  }) => {
    const resolveRequestId = (eventRequestId, data) => (
      eventRequestId ?? data?.request_id ?? requestId
    )

    const isCurrentStreamEvent = (event) => (
      isCurrentSession()
      && (!event?.session_id || event.session_id === sessionManager.currentSessionId.value)
    )

    const syncHistory = (event = null) => {
      if (!isCurrentStreamEvent(event)) return
      const sessionId = event?.session_id || sessionManager.currentSessionId.value
      if (!sessionId) return
      const finishedEvents = new Map()
      for (const [workId, finishedEvent] of finishedStreamWorks) {
        if (finishedEvent.session_id !== sessionId) continue
        finishedEvents.set(workId, finishedEvent)
      }
      void mergeLatestSessionHistory(sessionId).then(merged => {
        if (!merged || !isCurrentSession() || sessionId !== sessionManager.currentSessionId.value) return
        for (const [workId, finishedEvent] of finishedEvents) {
          if (finishedStreamWorks.get(workId) !== finishedEvent) continue
          messageProcessor.finishStreamWork(chatState.messages, finishedEvent)
          finishedStreamWorks.delete(workId)
        }
      }).catch(err => {
        console.error('WebSocket stream history merge failed:', err)
      })
    }

    const processStreamTurnEnd = (data, resolvedRequestId) => {
      if (!currentSessionShowToolCalls.value && data?.message_type !== 'text') return
      messageProcessor.processStreamTurnEnd(chatState.messages, data, resolvedRequestId)
    }

    const setLoading = (value) => {
      if (!isCurrentSession()) return
      if (!value && chatState.messages.value.some(message => message.role === 'thinking')) return
      chatState.loading.value = value
    }

    const callbacks = {
      ...createLifecycleCallbacks(isCurrentSession),
      deferLoadingUntilResumeComplete,
      onContextSummaryStart: data => {
        if (
          !isCurrentStreamEvent(data)
          || contextSummaryTracker.shouldIgnoreExternalSessionEvent(data, sessionManager.currentSessionId.value)
          || workLifecycleTracker.isWorkTerminal(data.work_id)
        ) return

        if (data.reply_activity && !applyReplyActivity(data, isCurrentSession)) return
        invalidateCurrentLlmRequestInput(data)
        contextSummaryTracker.startContextSummaryWork(
          contextSummaryWorkKeys.value,
          contextSummaryRequestKeys,
          data,
          resolveRequestId(data.request_id, data)
        )
      },
      onContextSummaryEnd: data => {
        if (
          !isCurrentStreamEvent(data)
          || contextSummaryTracker.shouldIgnoreExternalSessionEvent(data, sessionManager.currentSessionId.value)
        ) return
        applyReplyActivity(data, isCurrentSession)
        invalidateCurrentLlmRequestInput(data)
        contextSummaryTracker.endContextSummaryWork(
          contextSummaryWorkKeys.value,
          contextSummaryRequestKeys,
          data,
          resolveRequestId(data.request_id, data)
        )
      },
      onStreamStart: data => {
        if (!isCurrentStreamEvent(data)) return
        messageProcessor.processStreamStart(chatState.messages, data)
      },
      onFragmentsRetracted: data => {
        if (!isCurrentStreamEvent(data)) return
        messageProcessor.processStreamFragmentsRetraction(chatState.messages, data)
      },
      onResponseSaved: data => {
        if (!isCurrentStreamEvent(data)) return
        messageProcessor.processStreamResponseSaved(chatState.messages, data)
      },
      onReasoning: (text, turn, responseId, requestIdParam, workId, eventId, streamEvent) => {
        if (
          !isCurrentSession()
          || workLifecycleTracker.isWorkTerminal(workId)
          || !currentSessionShowToolCalls.value
        ) return
        messageProcessor.processStreamReasoning(
          chatState.messages,
          text,
          turn,
          responseId,
          resolveRequestId(requestIdParam),
          workId,
          eventId,
          streamEvent
        )
      },
      onContent: (text, turn, _thinkingId, finishReason, responseId, requestIdParam, workId, eventId, streamEvent) => {
        if (
          !isCurrentSession()
          || workLifecycleTracker.isWorkTerminal(workId)
          || !currentSessionShowToolCalls.value
        ) return
        messageProcessor.processStreamContent(
          chatState.messages,
          text,
          turn,
          null,
          finishReason,
          responseId,
          resolveRequestId(requestIdParam),
          workId,
          eventId,
          streamEvent
        )
      },
      onResponseRetracted: (data, requestIdParam) => {
        if (!isCurrentStreamEvent(data)) return
        messageProcessor.processStreamResponseRetraction(
          chatState.messages,
          data,
          resolveRequestId(requestIdParam, data)
        )
      },
      onToolStart: (toolCall, _thinkingId, responseId, requestIdParam, workId) => {
        if (
          !isCurrentSession()
          || workLifecycleTracker.isWorkTerminal(workId)
          || !currentSessionShowToolCalls.value
        ) return
        messageProcessor.processStreamToolStart(
          chatState.messages,
          toolCall,
          null,
          responseId,
          resolveRequestId(requestIdParam),
          workId
        )
      },
      onToolEnd: (toolEnd, responseId, requestIdParam, workId) => {
        if (
          !isCurrentSession()
          || workLifecycleTracker.isWorkTerminal(workId)
          || !currentSessionShowToolCalls.value
        ) return
        messageProcessor.processStreamToolEnd(
          chatState.messages,
          toolEnd,
          responseId,
          resolveRequestId(requestIdParam),
          workId
        )
      },
      onComplete: (data, _thinkingId, requestIdParam, eventType) => {
        const resolvedRequestId = resolveRequestId(requestIdParam, data)
        if (eventType !== 'turn_end') {
          contextSummaryTracker.clearContextSummaryRequest(
            contextSummaryWorkKeys.value,
            contextSummaryRequestKeys,
            resolvedRequestId
          )
        }
        if (!isCurrentStreamEvent(data)) return

        if (eventType === 'turn_end') {
          if (!workLifecycleTracker.shouldProcessTurnEnd(data?.work_id)) return
          processStreamTurnEnd(data, resolvedRequestId)
          if (data?.work_id && data?.response_id) {
            applyLifecycleEvent(workLifecycleTracker.stopAgentLoop, data, isCurrentSession)
          }
          return
        }

        const completedResponse = data?.response || data
        const completedMetadata = data?.llm_request_metadata || completedResponse?.llm_request_metadata
        if (completedMetadata) {
          updateLlmRequestMetadata({
            ...completedMetadata,
            session_id: completedMetadata.session_id
              || data?.session_id
              || sessionManager.currentSessionId.value
          }, isCurrentSession)
        }
        if (!shouldProcessCompletedWork(data)) return

        const finalResponse = {
          ...completedResponse,
          ...(completedResponse?.work_id == null && data?.work_id != null ? { work_id: data.work_id } : {}),
          ...(completedResponse?.response_id == null && data?.response_id != null ? { response_id: data.response_id } : {}),
          ...(completedResponse?.message_id == null && data?.message_id != null ? { message_id: data.message_id } : {}),
          ...(completedResponse?.files == null && data?.files != null ? { files: data.files } : {})
        }
        const auditConfirmation = parseAuditConfirmationResponse(finalResponse)
        if (auditConfirmation) {
          const auditRecordId = String(auditConfirmation.audit_record_id || '')
          const existingIndex = chatState.messages.value.findIndex(
            message => getAuditConfirmationRecordId(message) === auditRecordId
          )
          if (existingIndex === -1) {
            processAiResponse(finalResponse, null, resolvedRequestId)
          } else {
            const existingMessage = chatState.messages.value[existingIndex]
            chatState.messages.value[existingIndex] = {
              ...existingMessage,
              type: 'audit_confirmation',
              content: JSON.stringify(auditConfirmation),
              request_id: existingMessage.request_id || resolvedRequestId
            }
          }
          if (!deferLoadingUntilResumeComplete) setLoading(false)
          return
        }

        processAiResponse(finalResponse, null, resolvedRequestId)
      },
      onError: (errorMessage, _thinkingId, requestIdParam, errorData = {}) => {
        const resolvedRequestId = resolveRequestId(requestIdParam, errorData)
        contextSummaryTracker.clearContextSummaryRequest(
          contextSummaryWorkKeys.value,
          contextSummaryRequestKeys,
          resolvedRequestId
        )
        if (!isCurrentStreamEvent(errorData)) return

        const shouldProcess = shouldProcessCompletedWork(errorData)
        if (shouldProcess) {
          const resolvedErrorMessage = errorMessage || translate('chat.stream_error')
          const inserted = messageProcessor.processStreamError(
            chatState.messages,
            resolvedErrorMessage,
            null,
            resolvedRequestId,
            errorData.work_id,
            errorData.event_id,
            errorData.message_id
          )
          if (inserted) notify.error(resolvedErrorMessage)
        }
        syncHistory(errorData)
      },
      onProactiveReply: data => {
        if (!isCurrentStreamEvent(data)) return
        if (
          data.llm_request_metadata
          && (data.llm_request_metadata.request_purpose || !data.source || data.source === 'foreground')
        ) {
          // 独立工作只更新会话累计用量，不覆盖主对话上下文。
          const metadata = ['scheduled_task', 'agent_work'].includes(data.source)
            ? Object.fromEntries(Object.entries(data.llm_request_metadata).filter(([field]) => [
              'request_purpose',
              'total_input_tokens',
              'total_cached_tokens',
              'total_output_tokens',
              'cache_hit_rate'
            ].includes(field)))
            : data.llm_request_metadata
          updateLlmRequestMetadata({
            ...metadata,
            session_id: data.session_id || sessionManager.currentSessionId.value
          }, isCurrentSession)
        }
        syncHistory(data)
      },
      onProactiveReplyError: data => {
        if (!isCurrentStreamEvent(data)) return

        if (shouldProcessCompletedWork(data)) {
          const errorMessage = truncateErrorMessage(
            data?.content || data?.message || 'Background proactive reply failed'
          )
          const inserted = messageProcessor.processStreamError(
            chatState.messages,
            errorMessage,
            null,
            data?.request_id ?? null,
            data?.work_id,
            data?.event_id,
            data?.message_id
          )
          if (inserted) notify.error(errorMessage)
        }
        syncHistory(data)
      },
      onResumeComplete: data => {
        if (!isCurrentStreamEvent(data)) return
        refreshSessionLoadingState()
        syncHistory(data)
      },
      onAuditConfirmationStatus: applyAuditConfirmationStatus,
      onAuditToolResultsUpdate: applyAuditToolResultsUpdate,
      onToolResultsUpdate: applyAuditToolResultsUpdate,
      setLoading
    }

    return callbacks
  }

  const applyAuditConfirmationStatus = (data) => {
    if (contextSummaryTracker.shouldIgnoreExternalSessionEvent(data, sessionManager.currentSessionId.value)) return
    if (!data || data.session_id && data.session_id !== sessionManager.currentSessionId.value) return
    const result = applyAuditConfirmationStatusToMessages(chatState.messages.value, data)
    if (result.updated) {
      chatState.messages.value = result.messages
    } else {
      void mergeLatestSessionHistory(data.session_id || sessionManager.currentSessionId.value).catch(err => {
        console.error('Audit confirmation history merge failed:', err)
      })
    }

    if (Array.isArray(data.tool_results) || data.tool_result) {
      applyAuditToolResultsUpdate({
        ...data,
        messages: Array.isArray(data.tool_results) ? data.tool_results : [data.tool_result]
      }, { skipSequenceGuard: true })
    }
  }

  const applyAuditToolResultsUpdate = (data, { skipSequenceGuard = false } = {}) => {
    if (!skipSequenceGuard && contextSummaryTracker.shouldIgnoreExternalSessionEvent(data, sessionManager.currentSessionId.value)) return
    if (!data || data.session_id && data.session_id !== sessionManager.currentSessionId.value) return
    const result = applyAuditToolResultsUpdateToMessages(
      chatState.messages.value,
      data,
      currentSessionShowToolCalls.value
    )
    if (result.updated) {
      chatState.messages.value = result.messages
    }

    refreshSessionLoadingState()
    void mergeLatestSessionHistory(data.session_id || sessionManager.currentSessionId.value).catch(err => {
      console.error('Audit tool result history merge failed:', err)
    })
  }

  const applyNonStreamSessionEvents = (response) => {
    const events = Array.isArray(response?.session_events) ? response.session_events : []
    for (const event of events) {
      if (event?.type === 'audit_confirmation_status') {
        applyAuditConfirmationStatus(event)
      } else if (event?.type === 'audit_tool_results_update' || event?.type === 'tool_results_update') {
        applyAuditToolResultsUpdate(event)
      } else if (event?.type === 'todo_update') {
        applyTodoTransportPayload(event)
      }
    }
  }

  return {
    currentTodoPlan,
    applyTodoTransportPayload,
    markNewSessionTodoKnownEmpty,
    contextSummaryWorkKeys,
    contextSummaryRequestKeys,
    contextSummaryTracker,
    workLifecycleTracker,
    isContextSummarizing,
    llmRequestMetadata,
    replyActivity,
    invalidateCurrentLlmRequestInput,
    processAiResponse,
    createStreamCallbacks,
    finishRequestLifecycle,
    shouldProcessCompletedWork,
    refreshSessionLoadingState,
    applyAuditConfirmationStatus,
    applyAuditToolResultsUpdate,
    applyNonStreamSessionEvents,
    updateLlmRequestMetadata
  }
}
