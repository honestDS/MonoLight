import assert from 'node:assert/strict'
import test from 'node:test'
import { createI18n } from 'vue-i18n'

import { defaultModelEntry } from '../../../src/constants/index.js'
import zhsetup from '../../../src/i18n/locales/zh/setup.js'
import ensetup from '../../../src/i18n/locales/en/setup.js'
import {
  buildSetupRequest,
  createSetupModel,
  SETUP_SERVICES,
  validateSetupContextWindow,
  validateSetupMaxTokens,
  validateSetupProtocol
} from '../../../src/utils/setupForm.js'
import {
  getModelProtocolLabel,
  SETUP_PROTOCOLS
} from '../../../src/utils/channelModelMetadata.js'

const chatProtocols = [
  'OPENAI',
  'OPENAI_RESPONSES',
  'DEEPSEEK',
  'DEEPSEEK_RESPONSES'
]

const createModel = (overrides = {}) => ({
  ...defaultModelEntry(),
  ...overrides
})

test('creates independent default models for all setup services', () => {
  const models = SETUP_SERVICES.map(service => createSetupModel(service))

  assert.deepEqual(models.map(({ model_id, protocol }) => ({ model_id, protocol })), [
    { model_id: 'deepseek-flash', protocol: 'DEEPSEEK' },
    { model_id: 'gpt-4o-mini', protocol: 'OPENAI' },
    { model_id: '', protocol: 'OPENAI' }
  ])

  for (const model of models) {
    assert.deepEqual(
      {
        context_window_k: model.context_window_k,
        max_tokens: model.max_tokens,
        temperature: model.temperature,
        top_p: model.top_p
      },
      {
        context_window_k: 64,
        max_tokens: 0,
        temperature: 0.7,
        top_p: 1
      }
    )
  }

  for (let index = 0; index < models.length; index += 1) {
    for (let otherIndex = index + 1; otherIndex < models.length; otherIndex += 1) {
      assert.notStrictEqual(models[index].reasoning_efforts, models[otherIndex].reasoning_efforts)
      assert.notStrictEqual(models[index].advanced_settings, models[otherIndex].advanced_settings)
    }
  }

  models[0].reasoning_efforts.push('low')
  models[0].advanced_settings.source = 'deepseek'
  assert.deepEqual(models[1].reasoning_efforts, [])
  assert.deepEqual(models[1].advanced_settings, {})
  assert.deepEqual(models[2].reasoning_efforts, [])
  assert.deepEqual(models[2].advanced_settings, {})
})

test('preserves an explicit setup model id and its service protocol', () => {
  const service = SETUP_SERVICES[0]
  const model = createSetupModel(service, 'custom-model-name')

  assert.equal(model.model_id, 'custom-model-name')
  assert.equal(model.protocol, service.protocol)
})

test('uses the Chinese DeepSeek pricing page', () => {
  const deepseekService = SETUP_SERVICES.find(service => service.id === 'deepseek')

  assert.equal(deepseekService.pricing_url, 'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/')
})

test('builds an independent complete request for each configured model', () => {
  const first = createModel({
    model_id: '  model-a  ',
    protocol: 'OPENAI_RESPONSES',
    image_understanding: true,
    audio_understanding: true,
    video_understanding: false,
    context_window_k: 128,
    temperature: 0.15,
    top_p: 0.82,
    reasoning_efforts: ['low', 'high'],
    reasoning_effort: 'legacy-a',
    max_tokens: 4096,
    description: 'first model description',
    advanced_settings: { budget: 900, headers: { source: 'first' } },
    usage: 'CHAT',
    embedding_dimensions: 1536,
    embedding_timeout: 30,
    is_enabled: false,
    size: '1024x1024',
    quality: 'hd'
  })
  const second = createModel({
    model_id: ' model-b ',
    protocol: 'OPENAI',
    image_understanding: false,
    audio_understanding: false,
    video_understanding: true,
    context_window_k: 64,
    temperature: 0.65,
    top_p: 0.97,
    reasoning_efforts: ['medium', 'xhigh'],
    reasoning_effort: 'legacy-b',
    max_tokens: 2048,
    description: 'second model description',
    advanced_settings: { cache: false },
    usage: 'IMAGE_GENERATION',
    embedding_dimensions: 768,
    rerank_timeout: 15,
    size: '512x512',
    quality: 'standard'
  })
  const form = {
    admin: {
      username: '  admin-user  ',
      password: ' pass word '
    },
    channel: {
      name: '  Main channel  ',
      base_url: ' https://example.test/v1  ',
      api_key: '  key with spaces  ',
      http_proxy: ' http://proxy.test:8080/ ',
      model_id: 'flat-model-should-not-be-used',
      model_ids: [first, second]
    },
    profile: { name: '  Main profile  ' },
    ui_only: true
  }
  const before = structuredClone(form)

  const request = buildSetupRequest(form)

  assert.deepEqual(request.admin, {
    username: 'admin-user',
    password: ' pass word '
  })
  assert.equal(request.channel.name, 'Main channel')
  assert.equal(request.channel.base_url, 'https://example.test/v1')
  assert.equal(request.channel.api_key, '  key with spaces  ')
  assert.equal(request.channel.http_proxy, 'http://proxy.test:8080/')
  assert.deepEqual(request.profile, { name: 'Main profile' })
  assert.deepEqual(request.channel.model_ids, [
    {
      model_id: 'model-a',
      protocol: 'OPENAI_RESPONSES',
      image_understanding: true,
      audio_understanding: true,
      video_understanding: false,
      context_window_k: 128,
      temperature: 0.15,
      top_p: 0.82,
      reasoning_efforts: ['low', 'high'],
      max_tokens: 4096,
      description: 'first model description',
      advanced_settings: { budget: 900, headers: { source: 'first' } }
    },
    {
      model_id: 'model-b',
      protocol: 'OPENAI',
      image_understanding: false,
      audio_understanding: false,
      video_understanding: true,
      context_window_k: 64,
      temperature: 0.65,
      top_p: 0.97,
      reasoning_efforts: ['medium', 'xhigh'],
      max_tokens: 2048,
      description: 'second model description',
      advanced_settings: { cache: false }
    }
  ])

  const serializedKeys = [
    'model_id',
    'protocol',
    'image_understanding',
    'audio_understanding',
    'video_understanding',
    'context_window_k',
    'temperature',
    'top_p',
    'reasoning_efforts',
    'max_tokens',
    'description',
    'advanced_settings'
  ]
  for (const model of request.channel.model_ids) {
    assert.deepEqual(Object.keys(model).sort(), [...serializedKeys].sort())
    assert.equal(Object.hasOwn(model, 'reasoning_effort'), false)
    assert.equal(Object.hasOwn(model, 'size'), false)
    assert.equal(Object.hasOwn(model, 'quality'), false)
  }
  assert.notStrictEqual(request.channel.model_ids[0].advanced_settings, first.advanced_settings)
  assert.notStrictEqual(request.channel.model_ids[1].advanced_settings, second.advanced_settings)
  assert.deepEqual(form, before)
  assert.deepEqual(buildSetupRequest(form), request)
  assert.deepEqual(form, before)
})

test('preserves the profile reasoning effort without narrowing channel candidates', () => {
  const reasoningEfforts = ['high', 'medium', 'low']
  const cases = [
    {
      profile: { name: 'Main profile' },
      expectedProfile: { name: 'Main profile' }
    },
    {
      profile: { name: 'Main profile', reasoning_effort: 'low' },
      expectedProfile: { name: 'Main profile', reasoning_effort: 'low' }
    },
    {
      profile: { name: 'Main profile', reasoning_effort: null },
      expectedProfile: { name: 'Main profile', reasoning_effort: null }
    }
  ]

  for (const { profile, expectedProfile } of cases) {
    const form = {
      channel: {
        model_ids: [createModel({ reasoning_efforts: reasoningEfforts })]
      },
      profile
    }
    const before = structuredClone(form)
    const request = buildSetupRequest(form)

    assert.deepEqual(request.profile, expectedProfile)
    assert.deepEqual(request.channel.model_ids[0].reasoning_efforts, reasoningEfforts)
    assert.deepEqual(form, before)
  }
})

test('returns no models when model_ids is missing, non-array, or empty', () => {
  const cases = [
    ['missing', { model_id: 'flat-model' }],
    ['null', { model_ids: null, model_id: 'flat-model' }],
    ['object', { model_ids: { model_id: 'flat-model' } }],
    ['string', { model_ids: 'flat-model' }],
    ['empty', { model_ids: [] }]
  ]

  for (const [name, channel] of cases) {
    assert.deepEqual(
      buildSetupRequest({ channel }).channel.model_ids,
      [],
      `${name} model_ids should not fall back to flat fields`
    )
  }
})

test('accepts each supported chat protocol during setup validation', () => {
  for (const protocol of chatProtocols) {
    assert.equal(validateSetupProtocol(protocol), null)
  }
})

test('validates setup context windows as safe positive K values', () => {
  assert.equal(validateSetupContextWindow(1), null)
  assert.equal(validateSetupContextWindow(9_007_199_254_740), null)

  for (const value of [
    0,
    -1,
    1.5,
    '',
    null,
    '1',
    Infinity,
    -Infinity,
    Number.MAX_SAFE_INTEGER,
    Number.MAX_SAFE_INTEGER + 1
  ]) {
    assert.deepEqual(validateSetupContextWindow(value), {
      key: 'context_window_invalid',
      params: {}
    })
  }
})

test('validates setup max tokens against valid context windows', () => {
  assert.equal(validateSetupMaxTokens(0, 1), null)
  assert.equal(validateSetupMaxTokens(1, 1), null)
  assert.equal(validateSetupMaxTokens(743, 1), null)
  assert.deepEqual(validateSetupMaxTokens(744, 1), {
    key: 'max_tokens_exceeds_context',
    params: { max: 744 }
  })

  for (const value of [-1, 1.5, '', null, '1', Infinity, -Infinity, Number.MAX_SAFE_INTEGER + 1]) {
    assert.deepEqual(validateSetupMaxTokens(value, 1), {
      key: 'max_tokens_invalid',
      params: {}
    })
  }
})

test('renders the exclusive setup max tokens limit in Chinese and English', () => {
  const i18n = createI18n({
    legacy: false,
    locale: 'zh',
    messages: { zh: { setup: zhsetup }, en: { setup: ensetup } }
  })
  const { key, params } = validateSetupMaxTokens(744, 1)

  for (const [locale, expected] of [
    ['zh', '最大输出 Token 必须小于 744'],
    ['en', 'Maximum output tokens must be less than 744']
  ]) {
    i18n.global.locale.value = locale
    const rendered = i18n.global.t(`setup.${key}`, params)

    assert.strictEqual(rendered, expected)
    assert.doesNotMatch(rendered, /\{[^{}]*\}/)
  }
})

test('does not duplicate max token errors when the context window is invalid', () => {
  for (const contextWindowK of [0, -1, 1.5, '', null, '1', Infinity, Number.MAX_SAFE_INTEGER]) {
    assert.equal(validateSetupMaxTokens(0, contextWindowK), null)
  }
})

test('serializes setup protocols unchanged without mutating the form', () => {
  const form = {
    channel: {
      model_ids: chatProtocols.map(protocol => ({
        model_id: protocol,
        protocol
      }))
    }
  }
  const before = structuredClone(form)

  const request = buildSetupRequest(form)

  assert.deepEqual(request.channel.model_ids.map(model => model.protocol), chatProtocols)
  assert.deepEqual(form, before)
})

test('exposes only immutable chat setup protocols', () => {
  assert.deepEqual(SETUP_PROTOCOLS, chatProtocols)
  assert.equal(Object.isFrozen(SETUP_PROTOCOLS), true)
  for (const protocol of ['OPENAI_EMBEDDING', 'OPENAI_IMAGE', 'COHERE_RERANK']) {
    assert.equal(SETUP_PROTOCOLS.includes(protocol), false)
  }
  assert.throws(() => SETUP_PROTOCOLS.push('OPENAI_IMAGE'), TypeError)
  assert.deepEqual(SETUP_PROTOCOLS, chatProtocols)
})

test('returns labels for every supported model protocol', () => {
  const labels = [
    ['OPENAI', 'openai-completions'],
    ['OPENAI_RESPONSES', 'openai-responses'],
    ['DEEPSEEK', 'deepseek-completions'],
    ['DEEPSEEK_RESPONSES', 'deepseek-responses'],
    ['OPENAI_EMBEDDING', 'openai-embedding'],
    ['OPENAI_IMAGE', 'openai-image'],
    ['COHERE_RERANK', 'cohere-rerank']
  ]

  for (const [protocol, label] of labels) {
    assert.equal(getModelProtocolLabel(protocol), label)
  }
})

test('returns unknown and empty protocol values unchanged', () => {
  for (const value of ['UNKNOWN_PROTOCOL', null, undefined, '']) {
    assert.strictEqual(getModelProtocolLabel(value), value)
  }
})

test('returns the required validation error for an unsupported protocol', () => {
  assert.deepEqual(validateSetupProtocol('OPENAI_IMAGE'), {
    key: 'required',
    params: {}
  })
})
