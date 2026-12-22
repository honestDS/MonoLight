import test from 'node:test'
import assert from 'node:assert/strict'

import { getOpenRouterModelMatches } from '../../../src/utils/channelModelMetadata.js'

test('prefers a full model ID over another model canonical slug', () => {
  const canonicalMatch = { id: 'vendor/gpt-4o', canonical_slug: 'openai/gpt-4o' }
  const exactMatch = { id: 'openai/gpt-4o', canonical_slug: 'other/model' }

  assert.deepEqual(
    getOpenRouterModelMatches([canonicalMatch, exactMatch], 'openai/gpt-4o'),
    [exactMatch]
  )
})

test('matches canonical slugs without mixing tee or free variants', () => {
  const baseModel = { id: 'provider/model', canonical_slug: 'official/model' }
  const teeModel = { id: 'provider/model:tee', canonical_slug: 'official/model' }
  const freeModel = { id: 'provider/model:free', canonical_slug: 'official/model' }

  assert.deepEqual(
    getOpenRouterModelMatches([baseModel, teeModel, freeModel], 'official/model'),
    [baseModel]
  )
})

test('normalizes a leading tilde and trailing latest suffix for short-name lookup', () => {
  const flashModel = { id: '~deepseek/deepseek-flash-latest' }

  assert.deepEqual(getOpenRouterModelMatches([flashModel], 'deepseek-flash'), [flashModel])
})

test('keeps provider-qualified lookup scoped while returning all short-name provider matches', () => {
  const providerAModel = { id: '~provider-a/shared-latest' }
  const providerBModel = { id: '~provider-b/shared-latest' }
  const models = [providerAModel, providerBModel]

  assert.deepEqual(getOpenRouterModelMatches(models, 'provider-a/shared'), [providerAModel])
  assert.deepEqual(getOpenRouterModelMatches(models, 'shared'), [providerAModel, providerBModel])
})

test('preserves version and variant differences and deduplicates repeated IDs', () => {
  const v1Model = { id: 'provider/model-v1' }
  const v2Model = { id: 'provider/model-v2' }
  const duplicateV2Model = { id: 'provider/model-v2' }
  const freeV2Model = { id: 'provider/model-v2:free' }
  const teeV2Model = { id: 'provider/model-v2:tee' }

  assert.deepEqual(
    getOpenRouterModelMatches(
      [v1Model, v2Model, duplicateV2Model, freeV2Model, teeV2Model],
      'model-v2'
    ),
    [v2Model]
  )
})

test('returns no matches for empty requests and malformed catalog entries without throwing', () => {
  const malformedModels = [
    null,
    undefined,
    [],
    'provider/model',
    {},
    { id: '' },
    { id: '   ' },
    { id: 123 },
    { id: null },
    { canonical_slug: 'valid/model' }
  ]

  assert.deepEqual(getOpenRouterModelMatches(malformedModels, 'valid/model'), [])
  assert.deepEqual(getOpenRouterModelMatches(null, 'model'), [])
  assert.deepEqual(getOpenRouterModelMatches([], '   '), [])
  assert.deepEqual(getOpenRouterModelMatches(malformedModels, null), [])
})

test('does not modify the catalog array or its entries', () => {
  const model = Object.freeze({
    id: 'provider/model-v1',
    canonical_slug: 'official/model-v1',
    metadata: Object.freeze({ source: 'catalog' })
  })
  const otherModel = Object.freeze({ id: 'provider/model-v2', canonical_slug: 'official/model-v2' })
  const models = Object.freeze([model, otherModel])
  const snapshot = models.map(entry => ({
    id: entry.id,
    canonical_slug: entry.canonical_slug,
    ...(entry.metadata ? { metadata: { ...entry.metadata } } : {})
  }))

  assert.deepEqual(getOpenRouterModelMatches(models, 'model-v1'), [model])
  assert.deepEqual(models, [model, otherModel])
  assert.deepEqual(
    models.map(entry => ({
      id: entry.id,
      canonical_slug: entry.canonical_slug,
      ...(entry.metadata ? { metadata: { ...entry.metadata } } : {})
    })),
    snapshot
  )
})
