const fileTypeLabels = {
  word: 'W',
  spreadsheet: 'X',
  presentation: 'P',
  pdf: 'PDF',
  archive: 'ARC',
  code: '</>',
  text: 'TXT',
  audio: 'AUDIO',
  video: 'VIDEO'
}

const fileExtensionsByType = {
  word: ['.doc', '.docx', '.odt', '.rtf'],
  spreadsheet: ['.csv', '.ods', '.xls', '.xlsb', '.xlsm', '.xlsx'],
  presentation: ['.odp', '.ppt', '.pptm', '.pptx'],
  pdf: ['.pdf'],
  archive: ['.7z', '.bz2', '.gz', '.rar', '.tar', '.tgz', '.xz', '.zip'],
  code: ['.c', '.cc', '.cpp', '.css', '.go', '.html', '.java', '.js', '.json', '.py', '.rs', '.sh', '.ts', '.tsx', '.vue', '.xml', '.yaml', '.yml'],
  text: ['.log', '.md', '.txt']
}

export const splitSentFileName = (fileName) => {
  const normalizedName = typeof fileName === 'string' ? fileName : ''
  const dotIndex = normalizedName.lastIndexOf('.')
  if (dotIndex <= 0 || dotIndex === normalizedName.length - 1) {
    return { baseName: normalizedName, extension: '' }
  }

  return {
    baseName: normalizedName.slice(0, dotIndex),
    extension: normalizedName.slice(dotIndex)
  }
}

export const getSentFilePresentation = (fileName) => {
  const nameParts = splitSentFileName(fileName)
  const normalizedExtension = nameParts.extension.toLowerCase()
  let type = 'generic'

  for (const [candidateType, extensions] of Object.entries(fileExtensionsByType)) {
    if (extensions.includes(normalizedExtension)) {
      type = candidateType
      break
    }
  }

  if (type === 'generic' && ['.aac', '.flac', '.m4a', '.mp3', '.ogg', '.wav'].includes(normalizedExtension)) {
    type = 'audio'
  }
  if (type === 'generic' && ['.avi', '.mkv', '.mov', '.mp4', '.webm'].includes(normalizedExtension)) {
    type = 'video'
  }

  return {
    ...nameParts,
    type,
    label: fileTypeLabels[type] || ''
  }
}
