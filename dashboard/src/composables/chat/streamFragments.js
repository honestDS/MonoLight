const isMissing = value => value === undefined || value === null

function messageKind(message) {
  if (message.role === 'reasoning') return 'reasoning'
  if (message.role === 'assistant') return 'assistant'
  return ''
}

function hasDbId(message) {
  return !isMissing(message.db_id)
}

function matchesResponse(message, event) {
  if (message.work_id !== event.work_id) return false
  if (message.response_id !== event.response_id) return false
  if (isMissing(message.execution_id)) return true
  return message.execution_id === event.execution_id
}

function objectToolBody(value) {
  if (!value) return null
  if (Array.isArray(value)) return null
  if (typeof value !== 'object') return null
  if (!Object.prototype.hasOwnProperty.call(value, 'tool_calls')) return null
  return value
}

function toolBody(value) {
  if (typeof value !== 'string') return objectToolBody(value)
  try {
    return objectToolBody(JSON.parse(value))
  } catch {
    return null
  }
}

function textValue(value) {
  if (typeof value === 'string') return value
  return ''
}

function contentText(message) {
  const body = toolBody(message.content)
  if (body) return textValue(body.content)
  return textValue(message.content)
}

function replaceContent(message, content) {
  const body = toolBody(message.content)
  if (!body) return { ...message, content }
  const nextBody = { ...body, content }
  if (typeof message.content === 'string') return { ...message, content: JSON.stringify(nextBody) }
  return { ...message, content: nextBody }
}

function hasTools(message) {
  const body = toolBody(message.content)
  if (Array.isArray(message.tool_calls)) return message.tool_calls.length > 0
  if (message.tool_calls) return true
  if (!body) return false
  if (Array.isArray(body.tool_calls)) return body.tool_calls.length > 0
  return Boolean(body.tool_calls)
}

function hasPayload(message) {
  if (contentText(message)) return true
  if (textValue(message.reasoning_content)) return true
  return hasTools(message)
}

function trackerKey(event) {
  return JSON.stringify([event.work_id, event.execution_id, event.response_id])
}

function fragmentIds(event) {
  if (Array.isArray(event.fragment_ids)) return event.fragment_ids
  return []
}

function inFinishedRange(sequence, limit) {
  if (isMissing(limit)) return true
  if (isMissing(sequence)) return true
  return sequence <= limit
}

export function createStreamFragmentTracker() {
  const responses = new Map()
  const savedResponses = new Map()
  const works = new Map()

  function createEntry(messages, event) {
    const matching = messages.filter(
      (message) =>
        messageKind(message) &&
        !hasDbId(message) &&
        matchesResponse(message, event)
    )
    const assistant = matching.find(message => messageKind(message) === 'assistant')
    const reasoning = matching.find(message => messageKind(message) === 'reasoning')
    const reasoningBaseline = reasoning
      ? textValue(reasoning.reasoning_content)
      : textValue(assistant && assistant.reasoning_content)
    return {
      work_id: event.work_id,
      work_sequence_no: event.work_sequence_no,
      execution_id: event.execution_id,
      baseline: {
        content: textValue(assistant && contentText(assistant)),
        reasoning: reasoningBaseline
      },
      fragments: new Map(),
      retracted: new Set()
    }
  }

  function entryFor(messages, event) {
    const key = trackerKey(event)
    let entry = responses.get(key)
    if (!entry) {
      entry = createEntry(messages, event)
      responses.set(key, entry)
    }
    if (isMissing(entry.work_sequence_no)) entry.work_sequence_no = event.work_sequence_no
    return entry
  }

  function joinedText(entry, type) {
    const parts = [entry.baseline[type]]
    for (const fragment of entry.fragments.values()) {
      if (fragment.type !== type) continue
      parts.push(fragment.content)
    }
    return parts.join('')
  }

  function isClosedExecution(event) {
    const work = works.get(event.work_id)
    if (!work) return false
    return work.closed_execution_ids.has(event.execution_id)
  }

  function clearExecutionResponses(workId, executionId) {
    for (const [key, entry] of responses) {
      if (entry.work_id !== workId) continue
      if (entry.execution_id !== executionId) continue
      responses.delete(key)
    }
    for (const [key, identity] of savedResponses) {
      if (identity.work_id !== workId) continue
      if (identity.execution_id !== executionId) continue
      savedResponses.delete(key)
    }
  }

  function start(messages, event) {
    if (event.type !== 'stream_start') return messages
    if (isMissing(event.work_id) || isMissing(event.execution_id)) return messages

    let work = works.get(event.work_id)
    if (!work) {
      work = {
        active_execution_id: event.execution_id,
        work_sequence_no: event.work_sequence_no,
        closed_execution_ids: new Set()
      }
      works.set(event.work_id, work)
      return messages
    }
    if (work.closed_execution_ids.has(event.execution_id)) return messages
    if (work.active_execution_id === event.execution_id && isMissing(work.work_sequence_no)) {
      work.work_sequence_no = event.work_sequence_no
    }
    if (work.active_execution_id === event.execution_id) return messages

    const previousExecutionId = work.active_execution_id
    work.active_execution_id = event.execution_id
    work.work_sequence_no = event.work_sequence_no
    if (isMissing(previousExecutionId)) return messages

    work.closed_execution_ids.add(previousExecutionId)
    clearExecutionResponses(event.work_id, previousExecutionId)
    return messages.filter(message => {
      if (!messageKind(message)) return true
      if (message.work_id !== event.work_id) return true
      if (message.execution_id !== previousExecutionId) return true
      if (!message._stream_pending) return true
      if (hasDbId(message)) return true
      if (hasTools(message)) return true
      return false
    })
  }

  function track(messages, event) {
    if (event.type !== 'content' && event.type !== 'reasoning') return true
    if (isClosedExecution(event)) return false
    if (savedResponses.has(trackerKey(event))) return false
    if (isMissing(event.fragment_id)) return true
    const entry = entryFor(messages, event)
    if (entry.retracted.has(event.fragment_id)) return false
    if (entry.fragments.has(event.fragment_id)) return false
    entry.fragments.set(event.fragment_id, {
      type: event.type,
      content: textValue(event.content)
    })
    return true
  }

  function mark(messages, event) {
    if (isClosedExecution(event)) return messages
    if (savedResponses.has(trackerKey(event))) return messages
    return messages.map(message => {
      if (!messageKind(message)) return message
      if (hasDbId(message)) return message
      if (!matchesResponse(message, event)) return message
      return {
        ...message,
        _stream_pending: true,
        execution_id: event.execution_id,
        work_sequence_no: event.work_sequence_no
      }
    })
  }

  function retract(messages, event) {
    if (event.type !== 'fragments_retracted') return messages
    if (isClosedExecution(event)) return messages
    if (savedResponses.has(trackerKey(event))) return messages
    const entry = entryFor(messages, event)
    for (const id of fragmentIds(event)) {
      entry.retracted.add(id)
      entry.fragments.delete(id)
    }
    const content = joinedText(entry, 'content')
    const reasoning = joinedText(entry, 'reasoning')
    const hasIndependentReasoning = messages.some(
      message => (
        messageKind(message) === 'reasoning'
        && !hasDbId(message)
        && matchesResponse(message, event)
      )
    )
    return messages.flatMap(message => {
      if (!messageKind(message)) return [message]
      if (hasDbId(message)) return [message]
      if (!matchesResponse(message, event)) return [message]
      let next = message
      if (messageKind(message) === 'assistant') {
        next = replaceContent(next, content)
        if (hasIndependentReasoning) delete next.reasoning_content
        if (!hasIndependentReasoning) next.reasoning_content = reasoning
      }
      if (messageKind(message) === 'reasoning') {
        next = { ...next, reasoning_content: reasoning }
      }
      if (!hasPayload(next)) return []
      return [next]
    })
  }

  function confirm(messages, event) {
    if (event.type !== 'response_saved') return messages
    const key = trackerKey(event)
    const entry = responses.get(key)
    const previousIdentity = savedResponses.get(key)
    let workSequenceNo = event.work_sequence_no
    if (isMissing(workSequenceNo) && entry) workSequenceNo = entry.work_sequence_no
    if (isMissing(workSequenceNo) && previousIdentity) {
      workSequenceNo = previousIdentity.work_sequence_no
    }
    responses.delete(key)
    savedResponses.set(key, {
      work_id: event.work_id,
      execution_id: event.execution_id,
      work_sequence_no: workSequenceNo
    })
    return messages.map(message => {
      if (!matchesResponse(message, event)) return message
      if (!Object.prototype.hasOwnProperty.call(message, '_stream_pending')) return message
      const next = { ...message }
      delete next._stream_pending
      return next
    })
  }

  function finish(messages, event) {
    for (const [key, entry] of responses) {
      if (entry.work_id !== event.work_id) continue
      if (!inFinishedRange(entry.work_sequence_no, event.work_sequence_no)) continue
      responses.delete(key)
    }
    for (const [key, identity] of savedResponses) {
      if (identity.work_id !== event.work_id) continue
      if (!inFinishedRange(identity.work_sequence_no, event.work_sequence_no)) continue
      savedResponses.delete(key)
    }

    const work = works.get(event.work_id)
    const finishesWork = work && inFinishedRange(work.work_sequence_no, event.work_sequence_no)
    if (finishesWork && !isMissing(work.active_execution_id)) {
      work.closed_execution_ids.add(work.active_execution_id)
    }
    if (finishesWork) work.active_execution_id = null

    return messages.filter(message => {
      if (message.work_id !== event.work_id) return true
      if (!message._stream_pending) return true
      if (hasDbId(message)) return true
      if (!inFinishedRange(message.work_sequence_no, event.work_sequence_no)) return true
      return false
    })
  }

  function reset() {
    responses.clear()
    savedResponses.clear()
    works.clear()
  }

  return { start, track, mark, retract, confirm, finish, reset }
}
