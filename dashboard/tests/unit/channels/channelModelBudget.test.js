import test from 'node:test'
import assert from 'node:assert/strict'
import { createI18n } from 'vue-i18n'

import enChannels from '../../../src/i18n/locales/en/channels.js'
import zhChannels from '../../../src/i18n/locales/zh/channels.js'
import { applyOpenRouterModelMetadata } from '../../../src/utils/channelModelMetadata.js'
import { defaultModelEntry } from '../../../src/constants/index.js'

test('keeps the default output limit for a one-kilotoken context', () => {
  const entry = defaultModelEntry()
  const result = applyOpenRouterModelMetadata(entry, { context_length: 1000 })

  assert.equal(entry.context_window_k, 1)
  assert.equal(entry.max_tokens, 0)
  assert.equal(result.fields.includes('context_window_k'), true)
  assert.equal(result.fields.includes('max_tokens'), false)
})

test('prefers top-provider context length when deriving the adjusted budget', () => {
  const entry = defaultModelEntry()
  entry.max_tokens = 20480
  const result = applyOpenRouterModelMetadata(entry, {
    context_length: 128000,
    top_provider: { context_length: 12000 }
  })

  assert.equal(entry.context_window_k, 12)
  assert.equal(entry.max_tokens, 11743)
  assert.equal(result.fields.includes('max_tokens'), true)
})

test('keeps legal custom output limits when metadata reduces the context', () => {
  for (const maxTokens of [128, 512, 0]) {
    const entry = defaultModelEntry()
    entry.max_tokens = maxTokens

    const result = applyOpenRouterModelMetadata(entry, { context_length: 1000 })

    assert.equal(entry.context_window_k, 1)
    assert.equal(entry.max_tokens, maxTokens)
    assert.equal(result.fields.includes('max_tokens'), false)
  }
})

test('preserves invalid max_tokens values during metadata budget detection', () => {
  const invalidMaxTokens = [
    -1,
    1.5,
    '20480',
    NaN,
    Infinity,
    -Infinity,
    Number.MAX_SAFE_INTEGER + 1,
    true,
    false
  ]

  for (const maxTokens of invalidMaxTokens) {
    const entry = defaultModelEntry()
    entry.max_tokens = maxTokens
    const result = applyOpenRouterModelMetadata(entry, { context_length: 1000 })

    assert.equal(entry.context_window_k, 1)
    assert.equal(result.fields.includes('context_window_k'), true)
    assert.equal(result.fields.includes('max_tokens'), false)
    assert.equal(entry.max_tokens, maxTokens)
  }
})

test('uses the default output limit when max_tokens is missing or null', () => {
  const entries = [defaultModelEntry(), defaultModelEntry()]
  delete entries[0].max_tokens
  entries[1].max_tokens = null

  for (const [entry, expected] of [[entries[0], undefined], [entries[1], null]]) {
    const result = applyOpenRouterModelMetadata(entry, { context_length: 1000 })

    assert.equal(entry.context_window_k, 1)
    assert.equal(entry.max_tokens, expected)
    assert.equal(result.fields.includes('max_tokens'), false)
  }
  assert.equal(Object.hasOwn(entries[0], 'max_tokens'), false)
})

test('leaves the existing context and output limit when metadata has no valid context', () => {
  const invalidMetadata = [
    {},
    { context_length: 0 },
    { context_length: NaN },
    { context_length: Infinity },
    { context_length: '1000' }
  ]

  for (const model of invalidMetadata) {
    const entry = defaultModelEntry()
    entry.context_window_k = 12
    entry.max_tokens = 512

    const result = applyOpenRouterModelMetadata(entry, model)

    assert.equal(entry.context_window_k, 12)
    assert.equal(entry.max_tokens, 512)
    assert.equal(result.fields.includes('context_window_k'), false)
    assert.equal(result.fields.includes('max_tokens'), false)
  }
})

test('does not adjust max_tokens for non-chat entries', () => {
  const entry = defaultModelEntry()
  entry.usage = 'EMBEDDING'

  const result = applyOpenRouterModelMetadata(entry, { context_length: 1000 })

  assert.equal(entry.context_window_k, 1)
  assert.equal(entry.max_tokens, 0)
  assert.equal(result.fields.includes('context_window_k'), true)
  assert.equal(result.fields.includes('max_tokens'), false)
})

test('adjusts a one-kilotoken budget with exactly zero remaining capacity', () => {
  const entry = defaultModelEntry()
  entry.max_tokens = 744

  const result = applyOpenRouterModelMetadata(entry, { context_length: 1000 })

  assert.equal(entry.context_window_k, 1)
  assert.equal(entry.max_tokens, 743)
  assert.equal(result.fields.includes('max_tokens'), true)
})

test('does not report or lower max_tokens on a repeated metadata application', () => {
  const entry = defaultModelEntry()
  entry.max_tokens = 20480
  const model = { context_length: 1000 }

  const first = applyOpenRouterModelMetadata(entry, model)
  const second = applyOpenRouterModelMetadata(entry, model)

  assert.equal(first.fields.includes('max_tokens'), true)
  assert.equal(second.fields.includes('max_tokens'), false)
  assert.equal(entry.max_tokens, 743)
})

test('preserves unrelated model entry settings during budget adjustment', () => {
  const entry = defaultModelEntry()
  entry.max_tokens = 20480
  entry.model_id = 'model-to-keep'
  entry.temperature = 0.15
  entry.advanced_settings = { custom_headers: { 'x-model': 'keep' } }
  entry.reasoning_efforts = ['manual']
  entry.description = 'Existing description'

  const result = applyOpenRouterModelMetadata(entry, { context_length: 1000 })

  assert.equal(result.fields.includes('max_tokens'), true)
  assert.equal(entry.max_tokens, 743)
  assert.equal(entry.model_id, 'model-to-keep')
  assert.equal(entry.temperature, 0.15)
  assert.deepEqual(entry.advanced_settings, { custom_headers: { 'x-model': 'keep' } })
  assert.deepEqual(entry.reasoning_efforts, ['manual'])
  assert.equal(entry.description, 'Existing description')
})

test('renders the automatic budget adjustment message in Chinese and English', () => {
  const entry = defaultModelEntry()
  entry.max_tokens = 20480
  applyOpenRouterModelMetadata(entry, { context_length: 1000 })
  const expectedByLocale = {
    zh: {
      context: '1 千 Token',
      output: '743 个输出 Token',
      foreignText: /[A-Za-z]/
    },
    en: {
      context: '1 thousand tokens',
      output: '743 tokens',
      foreignText: /[\u4e00-\u9fff]/
    }
  }
  const i18n = createI18n({
    legacy: false,
    locale: 'zh',
    fallbackLocale: 'en',
    messages: { zh: zhChannels, en: enChannels },
    missingWarn: false,
    fallbackWarn: false
  })

  for (const locale of ['zh', 'en']) {
    i18n.global.locale.value = locale
    const rendered = i18n.global.t('model_metadata_max_tokens_adjusted', {
      context_window_k: entry.context_window_k,
      max_tokens: entry.max_tokens
    })
    const languageText = locale === 'zh' ? rendered.replace(/\bToken\b/g, '') : rendered

    assert.ok(rendered.includes(expectedByLocale[locale].context))
    assert.ok(rendered.includes(expectedByLocale[locale].output))
    assert.doesNotMatch(languageText, expectedByLocale[locale].foreignText)
    assert.doesNotMatch(rendered, /\{[^{}]*\}/)
  }
})

test('renders the max_tokens hint in Chinese and English', t => {
  const consoleError = t.mock.method(console, 'error', () => {})
  const consoleWarn = t.mock.method(console, 'warn', () => {})
  const i18n = createI18n({
    legacy: false,
    locale: 'zh',
    fallbackLocale: 'en',
    messages: { zh: zhChannels, en: enChannels },
    missingWarn: false,
    fallbackWarn: false
  })

  const expectations = [
    ['zh', /保持 0/, /服务商要求填写/],
    ['en', /leave this at 0/, /provider asks for a number/]
  ]
  for (const [locale, zeroGuidance, providerGuidance] of expectations) {
    i18n.global.locale.value = locale
    const rendered = i18n.global.t('max_tokens_hint')

    assert.match(rendered, zeroGuidance)
    assert.match(rendered, providerGuidance)
    assert.doesNotMatch(rendered, /\{[^{}]*\}/)
  }

  assert.equal(consoleError.mock.callCount(), 0)
  assert.equal(consoleWarn.mock.callCount(), 0)
})

test('renders HTTP proxy format errors without compiler errors', t => {
  const consoleError = t.mock.method(console, 'error', () => {})
  const i18n = createI18n({
    legacy: false,
    locale: 'zh',
    fallbackLocale: 'en',
    messages: { zh: zhChannels, en: enChannels },
    missingWarn: false,
    fallbackWarn: false
  })

  for (const locale of ['zh', 'en']) {
    i18n.global.locale.value = locale
    const rendered = i18n.global.t('http_proxy_format_error')

    assert.ok(rendered.includes('http://username:password@host:port'))
    assert.ok(rendered.includes('http://host:port'))
    assert.doesNotMatch(rendered, /\{'@'\}/)
  }

  assert.equal(consoleError.mock.callCount(), 0)
})
