import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import vm from 'node:vm'
import test from 'node:test'

import { computed, nextTick, reactive, ref, watch } from 'vue'

import { createFileDownloadCache } from '../../../src/utils/fileDownloads.js'

const source = readFileSync(
  new URL('../../../src/composables/chat/useChatMessageFiles.js', import.meta.url),
  'utf8'
)

const stripModuleSyntax = sourceText => sourceText
  .replace(/^import[^\n]*\n?/gm, '')
  .replace(/^export\s+/gm, '')

const loadUseChatMessageFiles = ({ fileApi, URL, document, ElMessage, onUnmounted }) => {
  const context = vm.createContext({
    computed,
    createFileDownloadCache,
    document,
    ElMessage,
    fileApi,
    onUnmounted,
    reactive,
    ref,
    URL,
    watch
  })
  vm.runInContext(
    `${stripModuleSyntax(source)}\nglobalThis.__module = { useChatMessageFiles }`,
    context,
    { filename: 'useChatMessageFiles.js' }
  )
  return context.__module.useChatMessageFiles
}

const createDeferred = () => {
  let resolve
  const promise = new Promise(resolvePromise => { resolve = resolvePromise })
  return { promise, resolve }
}

const flushVue = async () => {
  await nextTick()
  await Promise.resolve()
  await nextTick()
  await Promise.resolve()
}

test('coordinates typed reference attachments with authenticated file caching', async () => {
  const makeDownloadUrl = (path, sessionId) => (
    `https://dashboard.example.test/api/download?path=${encodeURIComponent(path)}&session_id=${encodeURIComponent(sessionId)}`
  )
  const getDownloadUrlCalls = []
  const fetchCalls = []
  const downloadQueue = []
  const createdUrls = []
  const revokedUrls = []
  const downloads = []
  const errors = []
  const unmountedCallbacks = []
  const fileApi = {
    getDownloadUrl: (path, sessionId) => {
      getDownloadUrlCalls.push([path, sessionId])
      return makeDownloadUrl(path, sessionId)
    },
    fetchDownloadBlob: url => {
      fetchCalls.push(url)
      const response = createDeferred()
      downloadQueue.push({ url, response })
      return response.promise
    },
    resolveDownloadUrl: url => url || '#'
  }
  const URL = {
    createObjectURL: blob => {
      const objectUrl = `blob:${blob.id}`
      createdUrls.push(objectUrl)
      return objectUrl
    },
    revokeObjectURL: objectUrl => revokedUrls.push(objectUrl)
  }
  const document = {
    createElement: () => {
      const anchor = {
        href: '',
        download: '',
        style: {},
        click: () => downloads.push({ href: anchor.href, download: anchor.download }),
        remove: () => {}
      }
      return anchor
    },
    body: { appendChild: () => {} }
  }
  const ElMessage = { error: message => errors.push(message) }
  const resolveDownload = (url, id) => {
    const index = downloadQueue.findIndex(request => request.url === url)
    assert.notEqual(index, -1)
    const [request] = downloadQueue.splice(index, 1)
    request.response.resolve({ id })
  }
  const initialQuote = { attachments: [{ type: 'image', path: 'shared.png' }] }
  const props = reactive({
    currentSessionId: 'session-a',
    messages: [{ attachments: [], message_references: [{ quoted_messages: [initialQuote] }] }]
  })
  const quote = props.messages[0].message_references[0].quoted_messages[0]
  const useChatMessageFiles = loadUseChatMessageFiles({
    fileApi,
    URL,
    document,
    ElMessage,
    onUnmounted: callback => unmountedCallbacks.push(callback)
  })
  const files = useChatMessageFiles({ props, t: key => key, getMessageFiles: () => [] })
  const sharedUrl = makeDownloadUrl('shared.png', 'session-a')

  assert.deepEqual(fetchCalls, [sharedUrl])
  assert.deepEqual(getDownloadUrlCalls[0], ['shared.png', 'session-a'])
  resolveDownload(sharedUrl, 'shared-a')
  await flushVue()
  assert.deepEqual(files.getReferenceImageUrls(quote), ['blob:shared-a'])

  const secondUrl = makeDownloadUrl('second.png', 'session-a')
  quote.attachments.push({ type: 'image', path: 'second.png' })
  await flushVue()
  assert.deepEqual(fetchCalls, [sharedUrl, secondUrl])
  resolveDownload(secondUrl, 'second-a')
  await flushVue()
  assert.deepEqual(files.getReferenceImageUrls(quote), ['blob:shared-a', 'blob:second-a'])

  props.messages[0].attachments.push('shared.png')
  await flushVue()
  assert.deepEqual(fetchCalls, [sharedUrl, secondUrl])
  assert.deepEqual(files.getReferenceImageUrls(quote), ['blob:shared-a', 'blob:second-a'])

  const reportUrl = makeDownloadUrl('report.png', 'session-a')
  quote.attachments.push({ type: 'file', path: 'report.png' })
  await flushVue()
  assert.deepEqual(fetchCalls, [sharedUrl, secondUrl])
  const download = files.handleFileDownload(reportUrl, 'report.png')
  assert.deepEqual(fetchCalls, [sharedUrl, secondUrl, reportUrl])
  resolveDownload(reportUrl, 'report-a')
  await download
  assert.deepEqual(downloads, [{ href: 'blob:report-a', download: 'report.png' }])
  assert.equal(files.getFileObjectUrl(reportUrl), 'blob:report-a')

  const lateUrl = makeDownloadUrl('late.png', 'session-a')
  quote.attachments.push({ type: 'image', path: 'late.png' })
  await flushVue()
  assert.deepEqual(fetchCalls, [sharedUrl, secondUrl, reportUrl, lateUrl])

  props.currentSessionId = 'session-b'
  await flushVue()
  assert.deepEqual(revokedUrls, ['blob:shared-a', 'blob:second-a', 'blob:report-a'])
  assert.deepEqual(files.getReferenceImageUrls(quote), [])

  const sharedBUrl = makeDownloadUrl('shared.png', 'session-b')
  const secondBUrl = makeDownloadUrl('second.png', 'session-b')
  const lateBUrl = makeDownloadUrl('late.png', 'session-b')
  assert.deepEqual(fetchCalls, [
    sharedUrl,
    secondUrl,
    reportUrl,
    lateUrl,
    sharedBUrl,
    secondBUrl,
    lateBUrl
  ])
  resolveDownload(lateUrl, 'late-a')
  await flushVue()
  assert.deepEqual(files.getReferenceImageUrls(quote), [])

  resolveDownload(sharedBUrl, 'shared-b')
  resolveDownload(secondBUrl, 'second-b')
  resolveDownload(lateBUrl, 'late-b')
  await flushVue()
  assert.deepEqual(files.getReferenceImageUrls(quote), ['blob:shared-b', 'blob:second-b', 'blob:late-b'])

  assert.equal(unmountedCallbacks.length, 1)
  unmountedCallbacks[0]()
  assert.deepEqual(revokedUrls, [
    'blob:shared-a',
    'blob:second-a',
    'blob:report-a',
    'blob:shared-b',
    'blob:second-b',
    'blob:late-b'
  ])
  assert.deepEqual(files.getReferenceImageUrls(quote), [])
  assert.deepEqual(createdUrls, [
    'blob:shared-a',
    'blob:second-a',
    'blob:report-a',
    'blob:shared-b',
    'blob:second-b',
    'blob:late-b'
  ])
  assert.deepEqual(errors, [])
})
