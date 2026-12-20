import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import vm from 'node:vm'
import {
  computed,
  effectScope,
  nextTick,
  reactive,
  ref,
  watch,
} from 'vue'
import * as modelMetadata from '../../../src/utils/channelModelMetadata.js'
import * as setupForm from '../../../src/utils/setupForm.js'
import { useSetupChannelConfiguration } from '../../../src/composables/setup/useSetupChannelConfiguration.js'
import {
  HOME_PATH,
  LOGIN_PATH,
  normalizeSetupError,
  refreshSetupStatus,
  setupStatusState,
} from '../../../src/router/setupGuard.js'

const setupViewSource = readFileSync(new URL('../../../src/views/SetupView.vue', import.meta.url), 'utf8')
const setupViewScriptMatch = setupViewSource.match(/<script\s+setup(?:\s[^>]*)?>([\s\S]*?)<\/script>/)
if (!setupViewScriptMatch) throw new Error('SetupView.vue script setup was not found')

const stripImports = sourceText => {
  const keptLines = []
  let inImport = false

  for (const line of sourceText.split('\n')) {
    if (!inImport && /^\s*import\b/.test(line)) {
      inImport = !/\bfrom\s+["'][^"']+["']\s*;?\s*$/.test(line)
      continue
    }
    if (inImport) {
      if (/\bfrom\s+["'][^"']+["']\s*;?\s*$/.test(line)) inImport = false
      continue
    }
    keptLines.push(line)
  }

  return keptLines.join('\n')
}

const createDeferred = () => {
  let resolve
  let reject
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

const normalize = value => JSON.parse(JSON.stringify(value))

const translate = (key, params = {}) => String(key).replace(
  /\{(\w+)\}/g,
  (_match, name) => String(params[name] ?? ''),
)

const createStorage = () => {
  const values = new Map()
  return {
    getItem: key => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, String(value)),
    removeItem: key => values.delete(key),
  }
}

const createValidationForm = (model, rules, onValidate) => ({
  async validate() {
    const currentModel = typeof model === 'function' ? model() : model
    const validations = Object.entries(rules).flatMap(([path, fieldRules]) => (
      fieldRules.map(rule => new Promise((resolve, reject) => {
          const value = path.split('.').reduce((current, key) => current?.[key], currentModel)
          rule.validator(rule, value, error => {
            onValidate?.(path, !error)
            if (error) return reject(error)
            resolve()
          })
      }))
    ))
    await Promise.all(validations)
    return true
  },
})

const flush = async () => {
  for (let index = 0; index < 8; index += 1) {
    await nextTick()
    await Promise.resolve()
  }
}

const createHarness = t => {
  const storage = createStorage()
  const mountedCallbacks = []
  const beforeUnmountCallbacks = []
  const apiState = {
    modelListRequests: [],
    modelDirectoryRequests: [],
    connectionRequests: [],
    completionRequests: [],
    modelListStarted: createDeferred(),
    connectionStarted: createDeferred(),
    completionStarted: createDeferred(),
  }

  const setupApi = {
    status: async () => ({ data: { data: { required: true } } }),
    models: payload => {
      const request = { payload: normalize(payload), deferred: createDeferred() }
      apiState.modelListRequests.push(request)
      apiState.modelListStarted.resolve(request)
      return request.deferred.promise
    },
    testChat: (payload, config = {}) => {
      const request = { payload, config, deferred: createDeferred() }
      apiState.connectionRequests.push(request)
      apiState.connectionStarted.resolve(request)
      return request.deferred.promise
    },
    complete: payload => {
      const request = { payload, deferred: createDeferred() }
      apiState.completionRequests.push(request)
      apiState.completionStarted.resolve(request)
      return request.deferred.promise
    },
  }

  const openRouterApi = {
    models: () => {
      const request = { deferred: createDeferred() }
      apiState.modelDirectoryRequests.push(request)
      return request.deferred.promise
    },
  }

  const router = {
    replacements: [],
    replace(location) {
      this.replacements.push(location)
      return Promise.resolve()
    },
  }

  setupStatusState.setReady(true)
  const context = vm.createContext({
    computed,
    reactive,
    ref,
    nextTick,
    watch,
    onMounted: callback => mountedCallbacks.push(callback),
    onBeforeUnmount: callback => beforeUnmountCallbacks.push(callback),
    useRouter: () => router,
    useI18n: () => ({ t: translate }),
    localStorage: storage,
    openRouterApi,
    setupApi,
    useSetupChannelConfiguration,
    ...modelMetadata,
    ...setupForm,
    HOME_PATH,
    LOGIN_PATH,
    normalizeSetupError,
    refreshSetupStatus,
    setupStatusState,
  })

  const scope = effectScope()
  let module
  scope.run(() => {
    vm.runInContext(
      `${stripImports(setupViewScriptMatch[1])}
globalThis.__module = {
  activeStep,
  form,
  adminFormRef,
  channelFormRef,
  handleChannelValidation,
  modelFormRef,
  adminRules,
  channelRules,
  modelRules,
  services,
  serviceId,
  service,
  selectedModel,
  modelOptions,
  isCustomService,
  manualParameters,
  manualReasoningEffort,
  reasoningEffortOptions,
  detectingModels,
  modelsError,
  modelsErrorDetail,
  metadataLoading,
  metadataReady,
  metadataError,
  metadataErrorDetail,
  connectionTesting,
  connectionError,
  nextLabel,
  busy,
  toggleManualParameters,
  manualParametersToggleRef,
  useAutomaticParameters,
  manualParametersExpanded,
  disclosureExpanded,
  handleServiceChange,
  nextStep,
  previousStep,
  manualModel,
  detectModelList,
  testConnection,
  validateStep,
  cancelPendingRequests,
  retryModelMetadata,
  setManualParameters
}
`,
      context,
      { filename: 'SetupView.vue?script-setup' },
    )
    module = context.__module
  })

  module.adminFormRef.value = createValidationForm(module.form.admin, module.adminRules)
  module.channelFormRef.value = createValidationForm(
    module.form.channel,
    module.channelRules,
    module.handleChannelValidation,
  )
  module.modelFormRef.value = createValidationForm(() => module.form.channel.model_ids[0], module.modelRules)

  for (const callback of mountedCallbacks) callback()

  const harness = {
    apiState,
    module,
    router,
    storage,
    async flush() {
      await flush()
    },
    unmounted: false,
    unmount() {
      if (this.unmounted) return
      this.unmounted = true
      for (const callback of beforeUnmountCallbacks.splice(0)) callback()
      scope.stop()
    },
  }

  t.after(() => harness.unmount())
  return harness
}

test('completes the single-model setup flow after a successful connection check', async t => {
  const harness = createHarness(t)
  const { apiState, module } = harness

  assert.equal(module.activeStep.value, 0)
  assert.equal(module.form.admin.username, 'admin')
  assert.equal(module.serviceId.value, 'deepseek')
  assert.equal(module.service.value.name, 'DeepSeek')
  assert.equal(module.selectedModel.value, 'deepseek-flash')
  assert.equal(module.form.channel.model_ids.length, 1)
  assert.equal(module.form.channel.model_ids[0].protocol, 'DEEPSEEK')
  assert.equal(apiState.modelDirectoryRequests.length, 1)

  module.form.admin.password = 'valid-password-123'
  module.form.admin.password_confirm = 'valid-password-123'
  await module.nextStep()
  assert.equal(module.activeStep.value, 1)

  await module.nextStep()
  assert.equal(module.activeStep.value, 2)

  module.form.channel.api_key = 'valid-api-key'
  const modelListStep = module.nextStep()
  const modelListRequest = await apiState.modelListStarted.promise
  assert.deepEqual(modelListRequest.payload, {
    base_url: 'https://api.deepseek.com',
    api_key: 'valid-api-key',
    http_proxy: null,
  })
  modelListRequest.deferred.resolve({ data: { data: { models: [{ id: 'deepseek-flash' }] } } })
  await modelListStep
  assert.equal(module.activeStep.value, 3)
  assert.equal(apiState.modelListRequests.length, 1)
  assert.equal(module.form.channel.model_ids.length, 1)

  const directoryRequest = apiState.modelDirectoryRequests[0]
  directoryRequest.deferred.resolve({
    data: {
      data: [{
        id: '~deepseek/deepseek-flash-latest',
        context_length: 65536,
        reasoning: { supported_efforts: ['high', 'low'] },
      }],
    },
  })
  await harness.flush()

  assert.equal(module.metadataReady.value, true)
  assert.equal(module.metadataLoading.value, false)
  assert.equal(module.form.channel.model_ids[0].context_window_k, 65)
  assert.deepEqual(normalize(module.reasoningEffortOptions.value), ['high', 'low'])
  assert.equal(module.manualReasoningEffort.value, 'high')

  const submission = module.nextStep()
  const connectionRequest = await apiState.connectionStarted.promise
  assert.equal(apiState.completionRequests.length, 0)
  assert.equal(connectionRequest.payload.model_id, 'deepseek-flash')
  assert.equal(connectionRequest.payload.protocol, 'DEEPSEEK')
  assert.equal(connectionRequest.payload.reasoning_effort, 'high')
  assert.equal(connectionRequest.payload.test_mode, 'stream')

  await module.nextStep()
  assert.equal(apiState.connectionRequests.length, 1)
  assert.equal(apiState.completionRequests.length, 0)

  connectionRequest.deferred.resolve({ data: { data: { reply: 'Connection verified.' } } })
  const completionRequest = await apiState.completionStarted.promise
  assert.equal(apiState.completionRequests.length, 1)
  const payload = normalize(completionRequest.payload)
  assert.equal(payload.admin.username, 'admin')
  assert.equal(payload.admin.password, 'valid-password-123')
  assert.equal(payload.channel.name, 'DeepSeek')
  assert.equal(payload.channel.api_key, 'valid-api-key')
  assert.equal(payload.channel.model_ids.length, 1)
  assert.equal(payload.channel.model_ids[0].model_id, 'deepseek-flash')
  assert.equal(payload.channel.model_ids[0].protocol, 'DEEPSEEK')
  assert.deepEqual(payload.channel.model_ids[0].reasoning_efforts, ['high', 'low'])

  await module.nextStep()
  assert.equal(apiState.completionRequests.length, 1)

  completionRequest.deferred.resolve({
    data: {
      data: {
        access_token: 'setup-access-token',
        token_type: 'bearer',
        profile_id: 1,
        channel_id: 2,
      },
    },
  })
  await submission

  assert.equal(harness.storage.getItem('token'), 'setup-access-token')
  assert.equal(module.form.admin.password, '')
  assert.equal(module.form.admin.password_confirm, '')
  assert.equal(module.form.channel.api_key, '')
  assert.equal(setupStatusState.getSnapshot().phase, 'ready')
  assert.equal(setupStatusState.getSnapshot().required, false)
  assert.deepEqual(normalize(harness.router.replacements), [
    { path: HOME_PATH, query: { setup: '1' } },
  ])
})

test('retries model metadata before connecting after the directory request fails', async t => {
  const harness = createHarness(t)
  const { apiState, module } = harness

  module.form.admin.password = 'valid-password-123'
  module.form.admin.password_confirm = 'valid-password-123'
  module.form.channel.api_key = 'valid-api-key'
  module.activeStep.value = 3

  assert.equal(apiState.modelDirectoryRequests.length, 1)
  apiState.modelDirectoryRequests[0].deferred.reject(new Error('directory unavailable'))
  await harness.flush()

  assert.equal(module.metadataError.value, 'setup.metadata_failed')
  assert.equal(module.metadataLoading.value, false)
  assert.equal(module.nextLabel.value, 'setup.metadata_retry')

  const retryStep = module.nextStep()
  assert.equal(apiState.modelDirectoryRequests.length, 2)
  await module.nextStep()
  assert.equal(apiState.modelDirectoryRequests.length, 2)
  assert.equal(apiState.modelListRequests.length, 0)
  assert.equal(apiState.connectionRequests.length, 0)
  assert.equal(apiState.completionRequests.length, 0)

  apiState.modelDirectoryRequests[1].deferred.resolve({
    data: {
      data: [{
        id: '~deepseek/deepseek-flash-latest',
        context_length: 65536,
        reasoning: { supported_efforts: ['high', 'low'] },
      }],
    },
  })
  await retryStep
  await harness.flush()

  assert.equal(module.metadataReady.value, true)
  assert.equal(module.metadataLoading.value, false)
  assert.equal(module.nextLabel.value, 'setup.connect_and_start')
  assert.equal(apiState.connectionRequests.length, 0)
  assert.equal(apiState.completionRequests.length, 0)

  const connectionAttempt = module.nextStep()
  const connectionRequest = await apiState.connectionStarted.promise
  assert.equal(apiState.connectionRequests.length, 1)
  assert.equal(apiState.completionRequests.length, 0)

  connectionRequest.deferred.resolve({ data: { data: { reply: '' } } })
  await connectionAttempt

  assert.equal(module.connectionError.value, 'setup.connection_failed')
  assert.equal(apiState.completionRequests.length, 0)
})

test('connects and saves a custom model alias with manual parameters', async t => {
  const harness = createHarness(t)
  const { apiState, module } = harness

  module.form.admin.password = 'valid-password-123'
  module.form.admin.password_confirm = 'valid-password-123'
  await module.nextStep()
  assert.equal(module.activeStep.value, 1)

  module.handleServiceChange('custom')
  module.form.channel.base_url = 'https://api.example.test/v1'
  module.form.channel.api_key = 'valid-api-key'
  module.selectedModel.value = 'codex-auto-review'
  assert.equal(apiState.modelDirectoryRequests.length, 1)

  await module.nextStep()
  assert.equal(module.activeStep.value, 2)
  await module.manualModel()
  assert.equal(module.activeStep.value, 3)

  apiState.modelDirectoryRequests[0].deferred.resolve({
    data: {
      data: [{ id: '~openai/gpt-4.1-mini' }],
    },
  })
  await harness.flush()

  assert.equal(module.manualParameters.value, true)
  assert.equal(module.manualParametersExpanded.value, true)
  const model = module.form.channel.model_ids[0]
  assert.equal(model.model_id, 'codex-auto-review')
  assert.equal(model.temperature, 0.7)
  assert.equal(model.top_p, 1)

  model.context_window_k = 32
  model.max_tokens = 1024
  model.temperature = 0.4
  model.top_p = 0.8
  model.image_understanding = true
  module.manualReasoningEffort.value = 'custom-review'

  module.toggleManualParameters()
  assert.equal(module.manualParameters.value, true)
  assert.equal(module.manualParametersExpanded.value, false)
  assert.equal(model.context_window_k, 32)
  assert.equal(model.max_tokens, 1024)
  assert.equal(module.manualReasoningEffort.value, 'custom-review')
  module.toggleManualParameters()
  assert.equal(module.manualParameters.value, true)
  assert.equal(module.manualParametersExpanded.value, true)
  assert.equal(model.temperature, 0.4)
  assert.equal(model.top_p, 0.8)
  assert.equal(model.image_understanding, true)

  const submission = module.nextStep()
  const connectionRequest = await apiState.connectionStarted.promise
  assert.equal(apiState.completionRequests.length, 0)
  assert.equal(connectionRequest.payload.model_id, 'codex-auto-review')
  assert.equal(connectionRequest.payload.protocol, 'OPENAI')
  assert.equal(connectionRequest.payload.temperature, 0.4)
  assert.equal(connectionRequest.payload.top_p, 0.8)
  assert.equal(connectionRequest.payload.max_tokens, 1024)
  assert.equal(connectionRequest.payload.reasoning_effort, 'custom-review')

  connectionRequest.deferred.resolve({ data: { data: { reply: 'Connection verified.' } } })
  const completionRequest = await apiState.completionStarted.promise
  assert.equal(apiState.completionRequests.length, 1)
  const savedModel = normalize(completionRequest.payload.channel.model_ids[0])
  assert.equal(savedModel.model_id, 'codex-auto-review')
  assert.equal(savedModel.protocol, connectionRequest.payload.protocol)
  assert.equal(savedModel.context_window_k, 32)
  assert.equal(savedModel.max_tokens, connectionRequest.payload.max_tokens)
  assert.equal(savedModel.temperature, connectionRequest.payload.temperature)
  assert.equal(savedModel.top_p, connectionRequest.payload.top_p)
  assert.deepEqual(savedModel.reasoning_efforts, [connectionRequest.payload.reasoning_effort])
  assert.equal(savedModel.image_understanding, true)

  completionRequest.deferred.resolve({
    data: {
      data: {
        access_token: 'setup-access-token',
        token_type: 'bearer',
        profile_id: 1,
        channel_id: 2,
      },
    },
  })
  await submission

  assert.equal(harness.storage.getItem('token'), 'setup-access-token')
})

test('expands connection options when the proxy fails channel validation', async t => {
  const harness = createHarness(t)
  const { apiState, module } = harness

  module.handleServiceChange('custom')
  module.form.channel.base_url = 'https://api.example.test/v1'
  module.form.channel.api_key = 'valid-api-key'
  module.form.channel.http_proxy = 'socks5://proxy:1080'
  module.activeStep.value = 2
  module.disclosureExpanded.connectionOptions = false

  await module.nextStep()

  assert.equal(module.disclosureExpanded.connectionOptions, true)
  assert.equal(apiState.modelListRequests.length, 0)
  assert.equal(module.form.channel.http_proxy, 'socks5://proxy:1080')

  module.form.channel.http_proxy = 'http://proxy.example.test:8080'
  assert.equal(await module.validateStep(2), true)
})

test('blocks setup and expands manual parameters when the context window is too small', async t => {
  const harness = createHarness(t)
  const { apiState, module } = harness

  module.form.admin.password = 'valid-password-123'
  module.form.admin.password_confirm = 'valid-password-123'
  module.handleServiceChange('custom')
  module.selectedModel.value = 'custom-alias'
  module.form.channel.base_url = 'https://api.example.test/v1'
  module.form.channel.api_key = 'valid-api-key'
  module.activeStep.value = 3

  module.toggleManualParameters()
  assert.equal(module.manualParameters.value, true)
  assert.equal(module.manualParametersExpanded.value, true)

  apiState.modelDirectoryRequests[0].deferred.resolve({
    data: {
      data: [{ id: 'different-model', context_length: 8192 }],
    },
  })
  await harness.flush()

  const model = module.form.channel.model_ids[0]
  model.context_window_k = 1
  model.max_tokens = 744
  module.toggleManualParameters()
  assert.equal(module.manualParametersExpanded.value, false)
  module.disclosureExpanded.optionalParameters = false
  assert.equal(module.disclosureExpanded.optionalParameters, false)

  await module.nextStep()

  assert.equal(module.activeStep.value, 3)
  assert.equal(module.manualParametersExpanded.value, true)
  assert.equal(module.disclosureExpanded.optionalParameters, true)
  assert.equal(apiState.connectionRequests.length, 0)
  assert.equal(apiState.completionRequests.length, 0)

  model.max_tokens = 743
  assert.equal(await module.validateStep(3), true)
})

test('目录响应晚到不会覆盖用户已切换的手动参数', async t => {
  const harness = createHarness(t)
  const { apiState, module } = harness
  const directoryRequest = apiState.modelDirectoryRequests[0]
  const initialEntry = module.form.channel.model_ids[0]

  assert.ok(directoryRequest)
  module.handleServiceChange('custom')
  module.selectedModel.value = 'manual-model'
  const entry = module.form.channel.model_ids[0]

  assert.notStrictEqual(entry, initialEntry)
  assert.equal(entry.model_id, 'manual-model')
  assert.equal(apiState.modelDirectoryRequests.length, 1)

  module.toggleManualParameters()
  assert.equal(module.manualParameters.value, true)
  assert.equal(module.manualParametersExpanded.value, true)
  entry.context_window_k = 24
  entry.max_tokens = 2048
  module.manualReasoningEffort.value = 'manual-review'

  directoryRequest.deferred.resolve({
    data: {
      data: [{
        id: 'manual-model',
        context_length: 131072,
        reasoning: { supported_efforts: ['high', 'low'] },
      }],
    },
  })
  await harness.flush()

  assert.strictEqual(module.form.channel.model_ids[0], entry)
  assert.equal(module.metadataLoading.value, false)
  assert.equal(module.manualParameters.value, true)
  assert.equal(module.manualParametersExpanded.value, true)
  assert.equal(entry.context_window_k, 24)
  assert.equal(entry.max_tokens, 2048)
  assert.equal(module.manualReasoningEffort.value, 'manual-review')
  assert.deepEqual(normalize(entry.reasoning_efforts), ['manual-review'])
})

test('匹配目录的自定义模型手动选择思考等级后仍保留完整真实候选', async t => {
  const harness = createHarness(t)
  const { apiState, module } = harness
  const directoryRequest = apiState.modelDirectoryRequests[0]

  module.handleServiceChange('custom')
  module.selectedModel.value = 'provider/reasoning-model'
  assert.equal(apiState.modelDirectoryRequests.length, 1)

  directoryRequest.deferred.resolve({
    data: {
      data: [{
        id: 'provider/reasoning-model',
        context_length: 64000,
        reasoning: { supported_efforts: ['high', 'medium', 'low'] },
      }],
    },
  })
  await harness.flush()

  assert.equal(module.metadataReady.value, true)
  assert.equal(module.form.channel.model_ids[0].context_window_k, 64)
  assert.deepEqual(normalize(module.reasoningEffortOptions.value), ['high', 'medium', 'low'])

  module.toggleManualParameters()
  assert.equal(module.manualParameters.value, true)
  assert.equal(module.manualParametersExpanded.value, true)

  module.manualReasoningEffort.value = 'low'
  assert.equal(module.manualReasoningEffort.value, 'low')
  assert.deepEqual(normalize(module.reasoningEffortOptions.value), ['high', 'medium', 'low'])

  module.manualReasoningEffort.value = 'medium'
  assert.equal(module.manualReasoningEffort.value, 'medium')
  assert.deepEqual(normalize(module.reasoningEffortOptions.value), ['high', 'medium', 'low'])

  module.manualReasoningEffort.value = ''
  assert.equal(module.manualReasoningEffort.value, '')
  assert.deepEqual(normalize(module.reasoningEffortOptions.value), ['high', 'medium', 'low'])
})

for (const { label, selectedEffort, expectedEffort } of [
  { label: 'low', selectedEffort: 'low', expectedEffort: 'low' },
  { label: 'cleared', selectedEffort: '', expectedEffort: null },
]) {
  test(`页面提交 ${label} 默认思考等级并保留完整真实候选`, async t => {
    const harness = createHarness(t)
    const { apiState, module } = harness

    module.form.admin.username = 'admin'
    module.form.admin.password = 'valid-password-123'
    module.form.admin.password_confirm = 'valid-password-123'
    module.handleServiceChange('custom')
    module.form.channel.base_url = 'https://api.example.test/v1'
    module.form.channel.api_key = 'valid-api-key'
    module.selectedModel.value = 'provider/reasoning-model'

    const directoryRequest = apiState.modelDirectoryRequests[0]
    assert.ok(directoryRequest)
    directoryRequest.deferred.resolve({
      data: {
        data: [{
          id: 'provider/reasoning-model',
          context_length: 64000,
          reasoning: { supported_efforts: ['high', 'medium', 'low'] },
        }],
      },
    })
    await harness.flush()

    assert.equal(module.metadataReady.value, true)
    assert.equal(module.form.channel.model_ids[0].context_window_k, 64)
    assert.deepEqual(normalize(module.reasoningEffortOptions.value), ['high', 'medium', 'low'])

    module.toggleManualParameters()
    assert.equal(module.manualParameters.value, true)
    module.manualReasoningEffort.value = selectedEffort
    assert.equal(module.manualReasoningEffort.value, selectedEffort)
    assert.deepEqual(normalize(module.reasoningEffortOptions.value), ['high', 'medium', 'low'])
    module.activeStep.value = 3

    const submission = module.nextStep()
    const connectionRequest = await apiState.connectionStarted.promise
    assert.equal(connectionRequest.payload.reasoning_effort, expectedEffort)
    assert.equal(apiState.completionRequests.length, 0)

    connectionRequest.deferred.resolve({ data: { data: { reply: 'Connection verified.' } } })
    const completionRequest = await apiState.completionStarted.promise
    const payload = normalize(completionRequest.payload)
    assert.equal(payload.profile.reasoning_effort, expectedEffort)
    assert.deepEqual(payload.channel.model_ids[0].reasoning_efforts, ['high', 'medium', 'low'])

    completionRequest.deferred.resolve({
      data: {
        data: {
          access_token: 'setup-access-token',
          token_type: 'bearer',
          profile_id: 1,
          channel_id: 2,
        },
      },
    })
    await submission

    assert.equal(harness.storage.getItem('token'), 'setup-access-token')
  })
}

test('切回自动参数后恢复手动参数入口焦点并保留默认候选', async t => {
  const harness = createHarness(t)
  const { apiState, module } = harness
  const directoryRequest = apiState.modelDirectoryRequests[0]

  module.handleServiceChange('custom')
  module.selectedModel.value = 'provider/reasoning-model'
  directoryRequest.deferred.resolve({
    data: {
      data: [{
        id: 'provider/reasoning-model',
        context_length: 64000,
        reasoning: { supported_efforts: ['high', 'medium', 'low'] },
      }],
    },
  })
  await harness.flush()

  module.toggleManualParameters()
  assert.equal(module.manualParameters.value, true)
  assert.equal(module.manualParametersExpanded.value, true)

  let focusCalls = 0
  module.manualParametersToggleRef.value = { $el: { focus() { focusCalls += 1 } } }
  await module.useAutomaticParameters()

  assert.equal(module.manualParameters.value, false)
  assert.equal(module.manualParametersExpanded.value, false)
  assert.equal(focusCalls, 1)
  assert.deepEqual(normalize(module.reasoningEffortOptions.value), ['high', 'medium', 'low'])
})
