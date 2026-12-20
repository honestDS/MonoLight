import assert from 'node:assert/strict'
import test from 'node:test'

import { defaultProfileConfigs } from '../../../src/constants/index.js'
import { validateOrganizationSettings } from '../../../src/utils/memoryManagement.js'


test('memory precheck defaults to enabled in new profiles', () => {
  assert.equal(defaultProfileConfigs().memory.precheck_enabled, true)
})

for (const [maxTokens, expected] of [
  [0, null],
  [null, null],
  [undefined, null],
  [12800, null],
  [20480, null],
  [12799, 'organization_max_tokens_too_small'],
  [-1, 'organization_model_limits_invalid'],
  [1.5, 'organization_model_limits_invalid'],
  [true, 'organization_model_limits_invalid'],
  [NaN, 'organization_model_limits_invalid'],
  [Infinity, 'organization_model_limits_invalid']
]) {
  test(`organization model validation with max_tokens=${maxTokens}`, () => {
    const form = {
      auto_organize_enabled: true,
      organization_channel_id: 1,
      organization_model_id: 'm'
    }
    const model = {
      usage: 'CHAT',
      context_window_k: 64,
      channel_id: 1,
      model_id: 'm',
      max_tokens: maxTokens
    }

    assert.equal(validateOrganizationSettings(form, model, 12800), expected)
  })
}

for (const [contextWindowK, requiredOutputTokens, expected] of [
  [1, 744, null],
  [1, 745, 'organization_context_too_small'],
  [2, 1280, null]
]) {
  test(`organization context validation with context_window_k=${contextWindowK} and requiredOutputTokens=${requiredOutputTokens}`, () => {
    const form = {
      auto_organize_enabled: true,
      organization_channel_id: 1,
      organization_model_id: 'm'
    }
    const model = {
      usage: 'CHAT',
      context_window_k: contextWindowK,
      channel_id: 1,
      model_id: 'm',
      max_tokens: 0
    }

    assert.equal(validateOrganizationSettings(form, model, requiredOutputTokens), expected)
  })
}
