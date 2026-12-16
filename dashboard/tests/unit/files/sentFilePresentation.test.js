import assert from 'node:assert/strict'
import test from 'node:test'

import { getSentFilePresentation, splitSentFileName } from '../../../src/utils/sentFilePresentation.js'

test('splits a filename while preserving its original extension', () => {
  assert.deepEqual(splitSentFileName('project.final.DOCX'), {
    baseName: 'project.final',
    extension: '.DOCX'
  })
})

test('keeps hidden, extensionless, and trailing-dot names intact', () => {
  assert.deepEqual(splitSentFileName('.env'), { baseName: '.env', extension: '' })
  assert.deepEqual(splitSentFileName('README'), { baseName: 'README', extension: '' })
  assert.deepEqual(splitSentFileName('draft.'), { baseName: 'draft.', extension: '' })
  assert.deepEqual(splitSentFileName(null), { baseName: '', extension: '' })
})

test('identifies common office document types without case sensitivity', () => {
  const cases = [
    ['report.docx', 'word', 'W'],
    ['budget.XLSX', 'spreadsheet', 'X'],
    ['slides.pptx', 'presentation', 'P'],
    ['paper.pdf', 'pdf', 'PDF']
  ]

  for (const [fileName, type, label] of cases) {
    assert.deepEqual(getSentFilePresentation(fileName), {
      ...splitSentFileName(fileName),
      type,
      label
    })
  }
})

test('identifies common archive, source, text, audio, and video file types', () => {
  const cases = [
    ['backup.tar.gz', 'archive', 'ARC'],
    ['main.ts', 'code', '</>'],
    ['notes.md', 'text', 'TXT'],
    ['voice.mp3', 'audio', 'AUDIO'],
    ['demo.mp4', 'video', 'VIDEO']
  ]

  for (const [fileName, type, label] of cases) {
    const presentation = getSentFilePresentation(fileName)
    assert.equal(presentation.type, type)
    assert.equal(presentation.label, label)
  }
})

test('uses the generic file type for unknown extensions', () => {
  assert.deepEqual(getSentFilePresentation('data.unknown'), {
    baseName: 'data',
    extension: '.unknown',
    type: 'generic',
    label: ''
  })
})
