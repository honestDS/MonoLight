import { defaultModelEntry } from '../constants/index.js'
import { CONTEXT_WINDOW_TOKENS_PER_K, CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS } from '../constants/channelModel.js'
import { isValidHttpProxy, normalizeHttpProxy } from './channelHttpProxy.js'
import { SETUP_PROTOCOLS, getModelReasoningEfforts } from './channelModelMetadata.js'

export const SETUP_SERVICES = Object.freeze([
  Object.freeze({
    id: 'deepseek',
    labelKey: 'setup.service_deepseek',
    descriptionKey: 'setup.service_deepseek_hint',
    name: 'DeepSeek',
    base_url: 'https://api.deepseek.com',
    protocol: 'DEEPSEEK',
    model_id: 'deepseek-flash',
    key_url: 'https://platform.deepseek.com/api_keys',
    pricing_url: 'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/'
  }),
  Object.freeze({
    id: 'openai',
    labelKey: 'setup.service_openai',
    descriptionKey: 'setup.service_openai_hint',
    name: 'OpenAI',
    base_url: 'https://api.openai.com/v1',
    protocol: 'OPENAI',
    model_id: 'gpt-4o-mini',
    key_url: 'https://platform.openai.com/api-keys',
    pricing_url: 'https://openai.com/api/pricing/'
  }),
  Object.freeze({
    id: 'custom',
    labelKey: 'setup.service_custom',
    descriptionKey: 'setup.service_custom_hint',
    name: 'default',
    base_url: '',
    protocol: 'OPENAI',
    model_id: '',
    key_url: '',
    pricing_url: ''
  })
])

export function createSetupModel(service, modelId = service.model_id) {
  return {
    ...defaultModelEntry(),
    model_id: modelId,
    protocol: service.protocol,
    context_window_k: 64,
    max_tokens: 4096
  }
}

function stringValue(value) {
  return typeof value === 'string' ? value : ''
}

function trimmedString(value) {
  return stringValue(value).trim()
}

function validationError(key, params = {}) {
  return { key, params }
}

function isPlainObject(value) {
  if (!value || typeof value !== 'object') {
    return false
  }

  const prototype = Object.getPrototypeOf(value)
  return prototype === Object.prototype || prototype === null
}

export function unicodeLength(value) {
  return Array.from(stringValue(value)).length
}

export function utf8ByteLength(value) {
  return new TextEncoder().encode(stringValue(value)).length
}

export function validateSetupUsername(value) {
  const username = stringValue(value)

  if (!username) {
    return validationError('required')
  }

  const length = unicodeLength(username)
  if (length < 3 || length > 50) {
    return validationError('username_length')
  }

  if (!/^[A-Za-z0-9_-]+$/.test(username)) {
    return validationError('username_format')
  }

  return null
}

export function validateSetupPassword(value) {
  const password = stringValue(value)

  if (!password) {
    return validationError('required')
  }

  const length = unicodeLength(password)
  if (length < 8 || length > 72) {
    return validationError('password_length')
  }

  if (utf8ByteLength(password) > 72) {
    return validationError('password_bytes')
  }

  return null
}

export function validateSetupPasswordConfirmation(value, password) {
  const confirmation = stringValue(value)

  if (!confirmation) {
    return validationError('required')
  }

  if (confirmation !== password) {
    return validationError('password_mismatch')
  }

  return null
}

export function validateSetupName(value) {
  const name = trimmedString(value)

  if (!name) {
    return validationError('required')
  }

  if (unicodeLength(name) > 100) {
    return validationError('max_length', { max: 100 })
  }

  return null
}

export function validateSetupBaseUrl(value) {
  const baseUrl = trimmedString(value)

  if (!baseUrl) {
    return validationError('required')
  }

  if (unicodeLength(baseUrl) > 2048) {
    return validationError('max_length', { max: 2048 })
  }

  if (!baseUrl.startsWith('http://') && !baseUrl.startsWith('https://')) {
    return validationError('url_format')
  }

  return null
}

export function validateSetupHttpProxy(value) {
  if (!isValidHttpProxy(value)) {
    return validationError('proxy_format')
  }

  return null
}

export function validateSetupApiKey(value) {
  if (typeof value !== 'string' || !value || !value.trim()) {
    return validationError('required')
  }

  return null
}

export function validateSetupModelId(value) {
  const modelId = trimmedString(value)

  if (!modelId) {
    return validationError('required')
  }

  if (unicodeLength(modelId) > 255) {
    return validationError('max_length', { max: 255 })
  }

  return null
}

export function validateSetupProtocol(value) {
  if (!SETUP_PROTOCOLS.includes(value)) {
    return validationError('required')
  }

  return null
}

export function validateSetupContextWindow(value) {
  if (!Number.isSafeInteger(value) || value < 1) {
    return validationError('context_window_invalid')
  }

  if (!Number.isSafeInteger(value * CONTEXT_WINDOW_TOKENS_PER_K)) {
    return validationError('context_window_invalid')
  }

  return null
}

export function validateSetupMaxTokens(value, contextWindowK) {
  if (!Number.isSafeInteger(value) || value < 0) {
    return validationError('max_tokens_invalid')
  }

  if (validateSetupContextWindow(contextWindowK)) {
    return null
  }

  const maxAllowed = contextWindowK * CONTEXT_WINDOW_TOKENS_PER_K - CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS - 1
  if (value > maxAllowed) {
    return validationError('max_tokens_exceeds_context', { max: maxAllowed })
  }

  return null
}

function serializeSetupModel(model) {
  const source = model && typeof model === 'object' ? model : {}

  return {
    model_id: trimmedString(source.model_id),
    protocol: stringValue(source.protocol),
    image_understanding: Boolean(source.image_understanding),
    audio_understanding: Boolean(source.audio_understanding),
    video_understanding: Boolean(source.video_understanding),
    context_window_k: source.context_window_k,
    temperature: source.temperature,
    top_p: source.top_p,
    reasoning_efforts: getModelReasoningEfforts(source),
    max_tokens: source.max_tokens,
    description: stringValue(source.description),
    advanced_settings: isPlainObject(source.advanced_settings)
      ? { ...source.advanced_settings }
      : {}
  }
}

export function buildSetupRequest(form) {
  const source = form && typeof form === 'object' ? form : {}
  const admin = source.admin && typeof source.admin === 'object' ? source.admin : {}
  const channel = source.channel && typeof source.channel === 'object' ? source.channel : {}
  const profile = source.profile && typeof source.profile === 'object' ? source.profile : {}
  const profileRequest = {
    name: trimmedString(profile.name)
  }

  if (Object.prototype.hasOwnProperty.call(profile, 'reasoning_effort')) {
    profileRequest.reasoning_effort = profile.reasoning_effort
  }

  return {
    admin: {
      username: trimmedString(admin.username),
      password: stringValue(admin.password)
    },
    channel: {
      name: trimmedString(channel.name),
      base_url: trimmedString(channel.base_url),
      api_key: stringValue(channel.api_key),
      http_proxy: normalizeHttpProxy(channel.http_proxy) || null,
      model_ids: Array.isArray(channel.model_ids)
        ? channel.model_ids.map(serializeSetupModel)
        : []
    },
    profile: profileRequest
  }
}

export function readSetupTokenData(response) {
  const data = response?.data?.data

  if (
    typeof data?.access_token !== 'string' ||
    !data.access_token ||
    typeof data.token_type !== 'string' ||
    !data.token_type ||
    !Number.isInteger(data.profile_id) ||
    data.profile_id <= 0 ||
    !Number.isInteger(data.channel_id) ||
    data.channel_id <= 0
  ) {
    return null
  }

  return {
    access_token: data.access_token,
    token_type: data.token_type,
    profile_id: data.profile_id,
    channel_id: data.channel_id
  }
}
