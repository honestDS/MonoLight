import assert from 'node:assert/strict'
import test from 'node:test'
import { createDeferred, createHarness } from './sessionNavigationHarness.js'

const EXAMPLE = 'Explain this code to me'

test('setup first-chat example is sent once through the composer while the request is pending', async t => {
  const pendingSend = createDeferred()
  const requests = []
  let harness
  harness = await createHarness(t, {
    sessions: [],
    initialRoute: '/?setup=1',
    send: () => {
      requests.push(harness.chat.inputMsg.value)
      harness.chat.inputMsg.value = ''
      return pendingSend.promise
    }
  })
  await harness.flush()

  assert.equal(harness.module.firstChatActive.value, true)
  assert.equal(harness.module.newSessionSettingsPending.value, false)

  const firstSend = harness.module.sendFirstChatExample(EXAMPLE)
  assert.deepEqual(requests, [EXAMPLE])
  assert.equal(harness.chat.inputMsg.value, '')
  assert.equal(harness.module.firstChatExampleSending.value, true)
  assert.equal(harness.module.firstChatExampleDisabled.value, true)

  await harness.module.sendFirstChatExample('A repeated click')
  assert.deepEqual(requests, [EXAMPLE])

  pendingSend.resolve()
  await firstSend
  assert.equal(harness.module.firstChatExampleSending.value, false)
})

test('setup first-chat example preserves drafts and does not send while blocked', async t => {
  const blockedCases = [
    {
      name: 'existing input',
      apply: chat => { chat.inputMsg.value = 'keep this draft' }
    },
    {
      name: 'existing attachments',
      apply: chat => {
        chat.attachments.value = [{ uid: 'existing-file', name: 'notes.txt', path: '/notes.txt' }]
      }
    },
    {
      name: 'loading',
      apply: chat => { chat.loading.value = true }
    },
    {
      name: 'reply running',
      apply: chat => { chat.isReplyRunning.value = true }
    },
    {
      name: 'stopping',
      apply: chat => { chat.isStopping.value = true }
    },
    {
      name: 'read-only session',
      apply: chat => { chat.isCurrentSessionReadOnly.value = true }
    }
  ]

  for (const blockedCase of blockedCases) {
    await t.test(blockedCase.name, async t => {
      const sends = []
      const enqueued = []
      let harness
      harness = await createHarness(t, {
        sessions: [],
        initialRoute: '/?setup=1',
        send: () => {
          sends.push(harness.chat.inputMsg.value)
          harness.chat.inputMsg.value = ''
        }
      })
      await harness.flush()
      blockedCase.apply(harness.chat)
      harness.chat.enqueueMessage = (content, attachments) => {
        enqueued.push({ content, attachments })
      }

      const inputBefore = harness.chat.inputMsg.value
      const attachmentsBefore = [...harness.chat.attachments.value]
      await harness.module.sendFirstChatExample(EXAMPLE)

      assert.deepEqual(sends, [])
      assert.deepEqual(enqueued, [])
      assert.equal(harness.chat.inputMsg.value, inputBefore)
      assert.deepEqual(harness.chat.attachments.value, attachmentsBefore)
      assert.equal(harness.module.firstChatExampleSending.value, false)
    })
  }
})

test('ordinary home does not activate the setup first-chat example', async t => {
  const harness = await createHarness(t, { sessions: [], initialRoute: '/' })
  await harness.flush()

  assert.equal(harness.module.firstChatActive.value, false)
})
