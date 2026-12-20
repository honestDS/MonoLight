import {
  CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS,
  CONTEXT_WINDOW_TOKENS_PER_K,
  DEFAULT_CHAT_MAX_TOKENS,
} from '../constants/channelModel.js'

const MODEL_PROTOCOL_DEFINITIONS = Object.freeze([
  Object.freeze({ value: 'OPENAI', label: 'openai-completions', usage: 'CHAT' }),
  Object.freeze({ value: 'OPENAI_RESPONSES', label: 'openai-responses', usage: 'CHAT' }),
  Object.freeze({ value: 'DEEPSEEK', label: 'deepseek-completions', usage: 'CHAT' }),
  Object.freeze({ value: 'DEEPSEEK_RESPONSES', label: 'deepseek-responses', usage: 'CHAT' }),
  Object.freeze({ value: 'OPENAI_EMBEDDING', label: 'openai-embedding', usage: 'EMBEDDING' }),
  Object.freeze({ value: 'OPENAI_IMAGE', label: 'openai-image', usage: 'IMAGE_GENERATION' }),
  Object.freeze({ value: 'COHERE_RERANK', label: 'cohere-rerank', usage: 'RERANK' }),
])

export const SETUP_PROTOCOLS = Object.freeze(
  MODEL_PROTOCOL_DEFINITIONS.filter(protocol => protocol.usage === 'CHAT').map(protocol => protocol.value),
)

export function getModelProtocolLabel(value) {
  return MODEL_PROTOCOL_DEFINITIONS.find(protocol => protocol.value === value)?.label || value
}

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function _normalizeOpenRouterModelId(value) {
  return value.replace(/^~/, '').replace(/-latest$/, '')
}

function withoutProviderPrefix(value) {
  const separatorIndex = value.indexOf('/')
  return separatorIndex === -1 ? value : value.slice(separatorIndex + 1)
}

function _getOpenRouterModelVariant(value) {
  const separatorIndex = value.indexOf(':')
  return separatorIndex === -1 ? '' : value.slice(separatorIndex)
}

/**
 * Prefers full IDs and uses aliases only for lookup, preserving provider and
 * variant boundaries.
 */
export function getOpenRouterModelMatches(models, modelId) {
  if (!Array.isArray(models) || typeof modelId !== 'string' || !modelId.trim()) {
    return []
  }

  const requestedId = modelId.trim()
  const requestedVariant = _getOpenRouterModelVariant(requestedId)
  const _collectMatches = predicate => {
    const matches = []
    const seenIds = new Set()

    for (const model of models) {
      if (!isObject(model) || typeof model.id !== 'string' || !model.id.trim()) {
        continue
      }

      if (!predicate(model) || seenIds.has(model.id)) {
        continue
      }

      seenIds.add(model.id)
      matches.push(model)
    }

    return matches
  }

  let matches = _collectMatches(model => model.id === requestedId)
  if (matches.length > 0) {
    return matches
  }

  matches = _collectMatches(
    model =>
      typeof model.canonical_slug === 'string' &&
      model.canonical_slug === requestedId &&
      _getOpenRouterModelVariant(model.id) === requestedVariant,
  )
  if (matches.length > 0) {
    return matches
  }

  const normalizedRequestedId = _normalizeOpenRouterModelId(requestedId)
  if (!normalizedRequestedId) {
    return []
  }

  const requestedHasProvider = normalizedRequestedId.includes('/')
  matches = _collectMatches(model => {
    const normalizedModelId = _normalizeOpenRouterModelId(model.id)
    if (normalizedModelId === normalizedRequestedId) {
      return true
    }

    if (requestedHasProvider) {
      return false
    }

    return withoutProviderPrefix(normalizedModelId) === normalizedRequestedId
  })
  if (matches.length > 0) {
    return matches
  }

  if (requestedHasProvider) {
    return []
  }

  return _collectMatches(
    model =>
      typeof model.canonical_slug === 'string' &&
      withoutProviderPrefix(model.canonical_slug) === requestedId &&
      _getOpenRouterModelVariant(model.id) === requestedVariant,
  )
}

export function toPositiveInteger(value) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    return null
  }

  return Math.floor(value)
}

function getContextLength(model) {
  const topProviderLength = toPositiveInteger(model.top_provider?.context_length)
  if (topProviderLength !== null) {
    return topProviderLength
  }

  return toPositiveInteger(model.context_length)
}

export function normalizeReasoningEfforts(values) {
  if (!Array.isArray(values)) {
    return []
  }

  const seen = new Set()
  return values.reduce((efforts, value) => {
    if (typeof value !== 'string') {
      return efforts
    }

    const normalizedValue = value.trim()
    if (!normalizedValue || seen.has(normalizedValue)) {
      return efforts
    }

    seen.add(normalizedValue)
    efforts.push(normalizedValue)
    return efforts
  }, [])
}

export function getModelReasoningEfforts(entry) {
  if (!isObject(entry)) {
    return []
  }

  if (Array.isArray(entry.reasoning_efforts)) {
    return normalizeReasoningEfforts(entry.reasoning_efforts)
  }

  if (Object.prototype.hasOwnProperty.call(entry, 'reasoning_efforts')) {
    return []
  }

  return normalizeReasoningEfforts([entry.reasoning_effort])
}

export function getOpenRouterReasoningEfforts(model) {
  if (!isObject(model) || !isObject(model.reasoning) || !Array.isArray(model.reasoning.supported_efforts)) {
    return []
  }

  return normalizeReasoningEfforts(model.reasoning.supported_efforts)
}

export function applyOpenRouterModelMetadata(entry, model) {
  if (!isObject(entry) || !isObject(model)) {
    return { fields: [], model: entry }
  }

  const fields = []
  const contextLength = getContextLength(model)

  if (contextLength !== null) {
    entry.context_window_k = Math.max(1, Math.floor(contextLength / CONTEXT_WINDOW_TOKENS_PER_K))
    fields.push('context_window_k')

    const contextTokens = entry.context_window_k * CONTEXT_WINDOW_TOKENS_PER_K
    const maxAllowedTokens = contextTokens - CONTEXT_REQUEST_SAFETY_MARGIN_TOKENS - 1
    const effectiveMaxTokens = entry.max_tokens ?? DEFAULT_CHAT_MAX_TOKENS
    if (
      (entry.usage === undefined || entry.usage === 'CHAT') &&
      Number.isSafeInteger(contextTokens) &&
      Number.isSafeInteger(effectiveMaxTokens) &&
      effectiveMaxTokens > maxAllowedTokens
    ) {
      entry.max_tokens = maxAllowedTokens
      fields.push('max_tokens')
    }
  }

  const inputModalities = model.architecture?.input_modalities
  if (Array.isArray(inputModalities)) {
    const normalizedInputModalities = inputModalities
      .filter(modality => typeof modality === 'string')
      .map(modality => modality.trim().toLowerCase())

    entry.image_understanding = normalizedInputModalities.includes('image')
    entry.audio_understanding = normalizedInputModalities.includes('audio')
    entry.video_understanding = normalizedInputModalities.includes('video')
    fields.push('image_understanding', 'audio_understanding', 'video_understanding')
  }

  const description = typeof model.description === 'string' ? model.description.trim() : ''
  if ((typeof entry.description !== 'string' || !entry.description.trim()) && description) {
    entry.description = description
    fields.push('description')
  }

  if (Array.isArray(model.reasoning?.supported_efforts)) {
    const reasoningEfforts = getOpenRouterReasoningEfforts(model)
    entry.reasoning_efforts = normalizeReasoningEfforts([
      ...getModelReasoningEfforts(entry),
      ...reasoningEfforts,
    ])

    if (reasoningEfforts.length > 0) {
      fields.push('reasoning_efforts')
    }
  }

  return { fields, model }
}
