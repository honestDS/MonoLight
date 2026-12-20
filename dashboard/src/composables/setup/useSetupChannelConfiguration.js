import { computed, onScopeDispose, ref, shallowRef, watch } from 'vue'
import { truncateErrorMessage } from '../../utils/errorMessage.js'
import { createChannelTestManager } from '../../utils/channelTestManager.js'
import { normalizeHttpProxy } from '../../utils/channelHttpProxy.js'
import {
  applyOpenRouterModelMetadata,
  getOpenRouterModelMatches,
  getOpenRouterReasoningEfforts,
} from '../../utils/channelModelMetadata.js'
import {
  SETUP_SERVICES,
  buildSetupRequest,
  createSetupModel,
  validateSetupApiKey,
  validateSetupBaseUrl,
  validateSetupContextWindow,
  validateSetupHttpProxy,
  validateSetupMaxTokens,
  validateSetupModelId,
  validateSetupPassword,
  validateSetupPasswordConfirmation,
  validateSetupProtocol,
  validateSetupUsername,
} from '../../utils/setupForm.js'

export function useSetupChannelConfiguration({ form, t, setupApi, openRouterApi }) {
  const adminFormRef = ref()
  const channelFormRef = ref()
  const modelFormRef = ref()
  const services = SETUP_SERVICES
  const serviceId = ref(services[0].id)
  const service = computed(() => services.find(item => item.id === serviceId.value))
  const isCustomService = computed(() => serviceId.value === 'custom')
  const detectedModels = ref([])
  const detectingModels = ref(false)
  const modelsError = ref('')
  const modelsErrorDetail = ref('')
  const metadataLoading = ref(false)
  const metadataReady = ref(false)
  const metadataError = ref('')
  const metadataErrorDetail = ref('')
  const manualParameters = ref(false)
  const connectionTesting = ref(false)
  const connectionError = ref('')
  const connectionErrorDetail = ref('')
  const channelTestManager = createChannelTestManager()
  const connectionKey = 'setup-connection'
  let modelsVersion = 0
  let connectionVersion = 0
  let metadataVersion = 0
  let metadataPromise = null
  const modelDirectory = shallowRef(null)
  let modelDirectoryPromise = null
  let disposed = false

  const selectedModel = computed({
    get: () => form.channel.model_ids[0]?.model_id || '',
    set: value => {
      const modelId = typeof value === 'string' ? value.trim() : ''
      if (modelId === selectedModel.value) return
      const protocol = form.channel.model_ids[0]?.protocol || service.value.protocol
      const model = createSetupModel(service.value, modelId)
      model.protocol = protocol
      form.channel.model_ids = [model]
    },
  })

  const reasoningEffortOptions = computed(() => {
    const matches = getOpenRouterModelMatches(modelDirectory.value, selectedModel.value)
    if (matches.length !== 1) return []
    return getOpenRouterReasoningEfforts(matches[0])
  })

  const manualReasoningEffort = computed({
    get: () => {
      if (Object.prototype.hasOwnProperty.call(form.profile, 'reasoning_effort')) return form.profile.reasoning_effort || ''
      return form.channel.model_ids[0]?.reasoning_efforts?.[0] || ''
    },
    set: value => {
      const entry = form.channel.model_ids[0]
      if (!entry) return
      const effort = typeof value === 'string' ? value.trim() : ''
      form.profile.reasoning_effort = effort || null
      const efforts = reasoningEffortOptions.value
      if (efforts.length) {
        entry.reasoning_efforts = [...efforts]
        return
      }
      entry.reasoning_efforts = effort ? [effort] : []
    },
  })

  const modelOptions = computed(() => [...new Set([
    service.value.model_id,
    ...detectedModels.value,
  ].filter(Boolean))])
  const isRecommendedModel = computed(() => Boolean(
    service.value.model_id && service.value.model_id === selectedModel.value
  ))

  const _validator = validator => (_rule, value, callback) => {
    const error = validator(value)
    if (error) {
      callback(new Error(t('setup.' + error.key, error.params)))
      return
    }
    callback()
  }

  const _proxyValidator = (_rule, value, callback) => {
    const error = validateSetupHttpProxy(value)
    if (error) {
      callback(new Error(t('channels.http_proxy_format_error')))
      return
    }
    callback()
  }

  const adminRules = {
    username: [{ validator: _validator(validateSetupUsername), trigger: 'blur' }],
    password: [{ validator: _validator(validateSetupPassword), trigger: 'blur' }],
    password_confirm: [{
      validator: _validator(value => validateSetupPasswordConfirmation(value, form.admin.password)),
      trigger: 'blur',
    }],
  }

  const channelRules = {
    base_url: [{ validator: _validator(validateSetupBaseUrl), trigger: 'blur' }],
    api_key: [{ validator: _validator(validateSetupApiKey), trigger: 'blur' }],
    http_proxy: [{ validator: _proxyValidator, trigger: 'blur' }],
    'model_ids.0.protocol': [{ validator: _validator(validateSetupProtocol), trigger: 'change' }],
  }

  const modelRules = {
    model_id: [{ validator: _validator(validateSetupModelId), trigger: 'blur' }],
    protocol: [{ validator: _validator(validateSetupProtocol), trigger: 'change' }],
    context_window_k: [{
      validator: _validator(value => {
        if (!manualParameters.value) return null
        return validateSetupContextWindow(value)
      }),
      trigger: ['blur', 'change'],
    }],
    max_tokens: [{
      validator: _validator(value => {
        if (!manualParameters.value) return null
        return validateSetupMaxTokens(value, form.channel.model_ids[0]?.context_window_k)
      }),
      trigger: ['blur', 'change'],
    }],
  }

  function _resetModels() {
    modelsVersion += 1
    detectedModels.value = []
    detectingModels.value = false
    modelsError.value = ''
    modelsErrorDetail.value = ''
  }

  function _resetConnection() {
    connectionVersion += 1
    channelTestManager.cancel(connectionKey)
    connectionTesting.value = false
    connectionError.value = ''
    connectionErrorDetail.value = ''
  }

  function _resetChannelRequests() {
    _resetModels()
    _resetConnection()
  }

  function _resetMetadata() {
    metadataVersion += 1
    metadataPromise = null
    metadataLoading.value = false
    metadataReady.value = false
    metadataError.value = ''
    metadataErrorDetail.value = ''
  }

  function setManualParameters(enabled) {
    const next = Boolean(enabled)
    if (disposed || next === manualParameters.value || (next && !isCustomService.value)) return

    _resetConnection()
    _resetMetadata()
    manualParameters.value = next
    modelFormRef.value?.clearValidate?.()
    if (!next) {
      delete form.profile.reasoning_effort
      void ensureModelMetadata()
    }
  }

  function cancelPendingRequests() {
    _resetChannelRequests()
    _resetMetadata()
  }

  function _getModelDirectory() {
    if (modelDirectory.value) return Promise.resolve(modelDirectory.value)
    if (modelDirectoryPromise) return modelDirectoryPromise

    modelDirectoryPromise = (async () => {
      const res = await openRouterApi.models()
      const models = res?.data?.data
      if (!Array.isArray(models) || !models.length || !models.every(model => (
        model && typeof model === 'object' && !Array.isArray(model) &&
        typeof model.id === 'string' && model.id.trim()
      ))) throw new Error(t('channels.model_metadata_invalid_response'))
      if (!disposed) modelDirectory.value = models
      return models
    })().finally(() => {
      modelDirectoryPromise = null
    })
    return modelDirectoryPromise
  }

  function _isCurrentMetadataRequest(snapshot) {
    const entry = form.channel.model_ids[0]
    return !disposed && !manualParameters.value && snapshot.version === metadataVersion && snapshot.serviceId === serviceId.value &&
      snapshot.entry === entry && snapshot.modelId === entry?.model_id && snapshot.protocol === entry?.protocol
  }

  function ensureModelMetadata() {
    if (disposed) return Promise.resolve(false)
    if (manualParameters.value) return Promise.resolve(true)
    if (metadataReady.value) return Promise.resolve(true)
    if (metadataPromise) return metadataPromise
    if (metadataError.value) return Promise.resolve(false)

    const entry = form.channel.model_ids[0]
    const modelId = entry?.model_id
    if (typeof modelId !== 'string' || !modelId.trim()) return Promise.resolve(false)

    const snapshot = {
      version: metadataVersion,
      serviceId: serviceId.value,
      entry,
      modelId,
      protocol: entry.protocol,
    }
    const task = (async () => {
      try {
        const models = await _getModelDirectory()
        if (!_isCurrentMetadataRequest(snapshot)) return false

        const matches = getOpenRouterModelMatches(models, modelId)
        if (matches.length !== 1 && isCustomService.value) {
          setManualParameters(true)
          return true
        }
        if (!matches.length) throw new Error(t('channels.model_metadata_not_found', { model: modelId }))
        if (matches.length > 1) {
          throw new Error(t('channels.model_metadata_ambiguous', { models: matches.map(model => model.id).join(', ') }))
        }

        const candidate = createSetupModel(service.value, modelId)
        candidate.protocol = snapshot.protocol
        const { fields } = applyOpenRouterModelMetadata(candidate, matches[0])
        if (!fields.includes('context_window_k') && isCustomService.value) {
          setManualParameters(true)
          return true
        }
        if (!fields.includes('context_window_k')) throw new Error(t('channels.model_metadata_no_mappable_fields'))
        candidate.reasoning_efforts = getOpenRouterReasoningEfforts(matches[0])
        if (!_isCurrentMetadataRequest(snapshot)) return false
        Object.assign(entry, candidate)
        metadataReady.value = true
        return true
      } catch (error) {
        if (!_isCurrentMetadataRequest(snapshot)) return false
        let messageKey = 'setup.metadata_failed'
        if (isCustomService.value) messageKey = 'setup.metadata_failed_custom'
        metadataError.value = t(messageKey)
        metadataErrorDetail.value = truncateErrorMessage(error?.message || '')
        return false
      } finally {
        if (_isCurrentMetadataRequest(snapshot)) {
          metadataPromise = null
          metadataLoading.value = false
        }
      }
    })()
    metadataPromise = task
    metadataLoading.value = true
    return task
  }

  function retryModelMetadata() {
    if (disposed) return Promise.resolve(false)
    if (manualParameters.value) return Promise.resolve(false)
    if (metadataLoading.value && metadataPromise) return metadataPromise
    modelDirectory.value = null
    _resetMetadata()
    return ensureModelMetadata()
  }

  function selectService(id) {
    if (id === serviceId.value) return
    const nextService = services.find(item => item.id === id)
    if (!nextService) return

    cancelPendingRequests()
    form.channel.api_key = ''
    form.channel.http_proxy = ''
    serviceId.value = id
    form.channel.name = nextService.name
    form.channel.base_url = nextService.base_url
    form.channel.model_ids = [createSetupModel(nextService)]
  }

  function _errorDetail(error) {
    return truncateErrorMessage(error?.response?.data?.message || error?.message || '')
  }

  async function _validateForm(formRef) {
    if (!formRef?.value) return false
    try {
      return Boolean(await formRef.value.validate())
    } catch {
      return false
    }
  }

  async function validateStep(index) {
    if (index === 0) return _validateForm(adminFormRef)
    if (index === 1) return true
    if (index === 2) return _validateForm(channelFormRef)
    if (index === 3) return _validateForm(modelFormRef)
    return false
  }

  async function detectModelList() {
    if (detectingModels.value) return false
    const validationVersion = modelsVersion
    if (!await validateStep(2)) return false
    if (validationVersion !== modelsVersion || detectingModels.value) return false

    const version = ++modelsVersion
    detectingModels.value = true
    detectedModels.value = []
    modelsError.value = ''
    modelsErrorDetail.value = ''
    try {
      const res = await setupApi.models({
        base_url: form.channel.base_url.trim(),
        api_key: form.channel.api_key,
        http_proxy: normalizeHttpProxy(form.channel.http_proxy) || null,
      })
      if (version !== modelsVersion) return false
      const models = res.data?.data?.models
      const ids = []
      if (Array.isArray(models)) {
        ids.push(...models.filter(model => (
          model && typeof model === 'object' && !Array.isArray(model) &&
          typeof model.id === 'string' && model.id.trim()
        )).map(model => model.id.trim()))
      }
      detectedModels.value = [...new Set(ids)]
      if (detectedModels.value.length === 0) {
        modelsError.value = t('setup.models_unavailable')
        modelsErrorDetail.value = truncateErrorMessage(res.data?.message || '')
        return false
      }
      return true
    } catch (error) {
      if (version !== modelsVersion) return false
      modelsError.value = t('setup.models_unavailable')
      modelsErrorDetail.value = _errorDetail(error)
      return false
    } finally {
      if (version === modelsVersion) detectingModels.value = false
    }
  }

  async function testConnection() {
    if (connectionTesting.value) return false
    const validationVersion = connectionVersion
    if (!await validateStep(2)) return false
    if (!await validateStep(3)) return false
    if (validationVersion !== connectionVersion || connectionTesting.value) return false
    if (!await ensureModelMetadata()) return false
    if (validationVersion !== connectionVersion || connectionTesting.value) return false

    connectionVersion += 1
    channelTestManager.cancel(connectionKey)
    const token = channelTestManager.begin(connectionKey)
    if (!token) return false
    connectionTesting.value = true
    connectionError.value = ''
    connectionErrorDetail.value = ''
    try {
      const { channel, profile } = buildSetupRequest(form)
      const model = channel.model_ids[0]
      let reasoningEffort = model.reasoning_efforts[0] ?? null
      if (Object.prototype.hasOwnProperty.call(profile, 'reasoning_effort')) reasoningEffort = profile.reasoning_effort
      const res = await setupApi.testChat({
        base_url: channel.base_url,
        api_key: channel.api_key,
        http_proxy: channel.http_proxy,
        model_id: model.model_id,
        protocol: model.protocol,
        temperature: model.temperature,
        top_p: model.top_p,
        max_tokens: model.max_tokens,
        advanced_settings: model.advanced_settings,
        reasoning_effort: reasoningEffort,
        test_mode: 'stream',
        prompt: t('setup.connection_test_prompt'),
      }, { signal: token.signal })
      if (!channelTestManager.isCurrent(token)) return false
      const reply = res.data?.data?.reply
      if (typeof reply !== 'string' || !reply.trim()) {
        connectionError.value = t('setup.connection_failed')
        connectionErrorDetail.value = truncateErrorMessage(res.data?.message || '')
        return false
      }
      return true
    } catch (error) {
      if (!channelTestManager.isCurrent(token)) return false
      connectionError.value = t('setup.connection_failed')
      connectionErrorDetail.value = _errorDetail(error)
      return false
    } finally {
      if (channelTestManager.isCurrent(token)) {
        channelTestManager.finish(token)
        connectionTesting.value = false
      }
    }
  }

  watch(
    () => [form.channel.base_url, form.channel.api_key, form.channel.http_proxy],
    _resetChannelRequests,
    { flush: 'sync' },
  )
  watch(
    () => form.channel.model_ids[0],
    _resetConnection,
    { deep: true, flush: 'sync' },
  )
  watch(
    () => [serviceId.value, form.channel.model_ids[0], form.channel.model_ids[0]?.model_id, form.channel.model_ids[0]?.protocol],
    () => {
      _resetMetadata()
      delete form.profile.reasoning_effort
      manualParameters.value = false
      const modelId = form.channel.model_ids[0]?.model_id
      if (typeof modelId !== 'string' || !modelId.trim()) return
      void ensureModelMetadata()
    },
    { immediate: true, flush: 'sync' },
  )

  onScopeDispose(() => {
    disposed = true
    cancelPendingRequests()
  })

  return {
    adminFormRef, channelFormRef, modelFormRef,
    adminRules, channelRules, modelRules,
    services, serviceId, service, isCustomService,
    selectedModel, modelOptions, isRecommendedModel, manualParameters, manualReasoningEffort, reasoningEffortOptions,
    detectedModels, detectingModels, modelsError, modelsErrorDetail,
    metadataLoading, metadataReady, metadataError, metadataErrorDetail,
    connectionTesting, connectionError, connectionErrorDetail,
    selectService, detectModelList, testConnection, validateStep, cancelPendingRequests,
    ensureModelMetadata, retryModelMetadata, setManualParameters,
  }
}
