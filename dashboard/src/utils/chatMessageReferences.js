const _IMAGE_EXTENSIONS = new Set(['png', 'jpg', 'jpeg', 'gif', 'webp'])

const _getArray = value => {
  if (!Array.isArray(value)) return []
  return value
}

const _getQuotedContent = (text) => {
  if (typeof text === 'string') return text
  if (!Array.isArray(text)) return ''

  const textParts = []
  for (const part of text) {
    if (!part || typeof part !== 'object') continue
    if (part.type !== 'text' || typeof part.text !== 'string') continue
    textParts.push(part.text)
  }
  return textParts.join('\n')
}

const _getContentParts = (message, text) => {
  if (Array.isArray(message?.content)) return message.content
  if (Array.isArray(text)) return text
  return []
}

const _collectAttachmentPaths = (message, text) => {
  const paths = []
  const seen = new Set()
  const _addPath = (path) => {
    if (typeof path !== 'string' || !path || seen.has(path)) return
    seen.add(path)
    paths.push(path)
  }

  for (const path of _getArray(message?.attachments)) _addPath(path)
  for (const part of _getContentParts(message, text)) {
    if (!part || typeof part !== 'object') continue
    if (part.type !== 'file' && part.type !== 'audio') continue
    _addPath(part.path)
  }
  return paths
}

const _getAttachmentType = (message, path) => {
  const declaredType = message?.attachment_types?.[path]
  if (declaredType === 'image' || declaredType === 'file') return declaredType

  const extension = path.split('.').pop().toLowerCase()
  if (_IMAGE_EXTENSIONS.has(extension)) return 'image'
  return 'file'
}

const _collectFileNames = (files) => {
  const names = []
  for (const file of _getArray(files)) {
    if (!file || typeof file !== 'object') continue
    if (typeof file.name !== 'string' || !file.name.trim()) continue
    names.push(file.name)
  }
  return names
}

export const buildQuotedMessage = (message, text = message?.content, files = []) => {
  if (message?.role !== 'user' && message?.role !== 'assistant') return null

  const messageType = message?.type
  if (messageType !== undefined && messageType !== null && messageType !== '' && messageType !== 'text' && messageType !== 'tool_group') return null

  const content = _getQuotedContent(text)
  const attachments = []
  for (const path of _collectAttachmentPaths(message, text)) {
    attachments.push({ type: _getAttachmentType(message, path), path })
  }

  const fileNames = _collectFileNames(files)
  let title = null
  if (fileNames.length > 0) title = fileNames.join(', ')
  if (!content.trim() && attachments.length === 0 && !title) return null

  return {
    role: message.role,
    content,
    title,
    attachments
  }
}

export const cloneQuotedMessage = (quote) => {
  if (quote === null || quote === undefined) return null

  const attachments = []
  for (const attachment of _getArray(quote.attachments)) {
    if (!attachment || typeof attachment !== 'object') continue
    attachments.push({ type: attachment.type, path: attachment.path })
  }

  return {
    role: quote.role,
    content: quote.content,
    title: quote.title,
    attachments
  }
}

export const getReferenceFilename = (path) => {
  if (typeof path !== 'string' || !path) return ''

  const name = path.split(/[\/\\]/).pop()
  let filename = name
  if (name.length > 9 && name[8] === '_') filename = name.substring(9)
  return filename
}

export const isMessageContextTarget = (event) => {
  const surface = event.target?.closest?.('.content, .message-references, .message-attachment-item')
  if (!surface) return false
  return Boolean(event.currentTarget?.contains?.(surface))
}
