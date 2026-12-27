/**
 * Host unit tests · reference extraction, realtime listener and backfill.
 */

import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { test } from 'node:test'

import {
  INDEX_BATCH_SIZE,
  MAX_EVENTS_PER_SESSION,
  SessionIndexer,
  addReference,
  classifyUserMessageEvent,
  extractFileMentions,
  messageText,
  orderCandidates,
} from '../lib/indexer.js'
import { normalizeMentionPath } from '../lib/knowledge.js'
import { comparisonKey } from '../lib/paths.js'
import { KnowledgeStore } from '../lib/knowledge.js'
import { INDEX_CACHE_VERSION, SidecarStore } from '../lib/sidecar.js'
import { setReadAt, setActivity } from '../lib/unread.js'

async function tempDir(t) {
  const dir = await mkdtemp(path.join(tmpdir(), 'dsm-indexer-'))
  t.after(() => removeDir(dir))
  return dir
}

/**
 * Remove a temp dir, tolerating a debounced sidecar write that is still
 * landing (Windows can surface ENOTEMPTY/EBUSY during a recursive rm).
 * Cleanup is best-effort: it must never fail the suite.
 */
async function removeDir(target) {
  for (let attempt = 0; ; attempt += 1) {
    try {
      await rm(target, { recursive: true, force: true })
      return
    } catch (error) {
      const transient = ['ENOTEMPTY', 'EBUSY', 'EPERM', 'EACCES'].includes(error?.code)
      if (!transient || attempt >= 20) return
      await sleep(25)
    }
  }
}

/** Build a runtime/workspace pair for indexer tests. */
async function fakeWorkspace(t, { home, root } = {}) {
  const base = home ?? (await tempDir(t))
  const workspaceRoot = root ?? path.join(base, 'ws')
  await mkdir(workspaceRoot, { recursive: true })
  const sidecar = new SidecarStore(base)
  const info = {
    key: 'k'.repeat(16),
    root: workspaceRoot,
    canonicalRoot: comparisonKey(workspaceRoot),
    title: 'ws',
  }
  const state = await sidecar.open(info)
  const knowledge = new KnowledgeStore({ root: workspaceRoot, dirName: 'session-map-knowledge' })
  return { info, state, sidecar, kstore: knowledge, sidecarDir: base }
}

/** A runtime stub exposing just what the indexer calls. */
function fakeRuntime(ctx, workspace) {
  return {
    ctx,
    notifyWorkspaceChanged: () => {},
    workspace,
  }
}

function fakeCtx({ on, sessionQuery } = {}) {
  return {
    on: on ?? (() => () => {}),
    get: (name) => (name === 'sessionQuery' ? sessionQuery : undefined),
  }
}

test('extractFileMentions: plain, quoted, separators, punctuation, email', () => {
  assert.deepEqual(extractFileMentions('看看 @session-map-knowledge/a.md 谢谢'), ['session-map-knowledge/a.md'])
  assert.deepEqual(extractFileMentions('@"session-map-knowledge/a b.md" 和 @b.md'), [
    'session-map-knowledge/a b.md',
    'b.md',
  ])
  assert.deepEqual(extractFileMentions('@session-map-knowledge\\win.md'), ['session-map-knowledge\\win.md'])
  assert.deepEqual(extractFileMentions('请读 @a.md, 和 @b.md。'), ['a.md', 'b.md'])
  assert.deepEqual(extractFileMentions('@a.md @a.md'), ['a.md'])
  // An `@` inside another token (email) is not a mention.
  assert.deepEqual(extractFileMentions('mail me at foo@bar.com'), [])
  assert.deepEqual(extractFileMentions('no mentions here'), [])
  assert.deepEqual(extractFileMentions(''), [])
})

test('extractFileMentions: CJK prose prefix boundary (@ glued to a Han character, review P2-18)', () => {
  assert.deepEqual(extractFileMentions('用@session-map-knowledge/x.md 总结'), ['session-map-knowledge/x.md'])
  assert.deepEqual(extractFileMentions('参见（@知识.md）'), ['知识.md'])
  assert.deepEqual(extractFileMentions('请打开@a.md、然后@b.md。'), ['a.md', 'b.md'])
  // ASCII identifier before `@` (email address) is still not a mention.
  assert.deepEqual(extractFileMentions('邮箱 foo@bar.com 和 @real.md'), ['real.md'])
  assert.deepEqual(extractFileMentions('a_b@c.md'), [])
})

test('extractFileMentions: mention glued to CJK sentence punctuation stops at the mark', () => {
  // Real acceptance prompt shape: no space between path and the Chinese comma.
  assert.deepEqual(
    extractFileMentions('请确认你收到了知识文件 @session-map-knowledge/30人30天生存规划水与食物-NU42QVOC.md，并用一句话说明它覆盖的主题。不要调用任何工具或命令，中文回答。'),
    ['session-map-knowledge/30人30天生存规划水与食物-NU42QVOC.md'],
  )
  assert.deepEqual(extractFileMentions('看 @知识.md。还有别的'), ['知识.md'])
  assert.deepEqual(extractFileMentions('看 @知识.md；然后 @其他.md、继续'), ['知识.md', '其他.md'])
  assert.deepEqual(extractFileMentions('quoted @"a b.md"，后文'), ['a b.md'])
})

test('messageText joins only text blocks', () => {
  const message = {
    content: [
      { type: 'text', text: 'hello' },
      { type: 'reasoning', text: 'hidden' },
      { type: 'tool-call', name: 'x' },
      { type: 'text', text: 'world' },
    ],
  }
  assert.equal(messageText(message), 'hello\nworld')
  assert.equal(messageText({ message: { content: [{ type: 'text', text: 'wrapped' }] } }), 'wrapped')
  assert.equal(messageText(null), '')
})

test('classifyUserMessageEvent: session-reference and direct user messages', () => {
  const sessionRef = classifyUserMessageEvent({
    type: 'user/message',
    seq: 4,
    data: {
      id: 'm1',
      role: 'user',
      source: {
        kind: 'session-reference',
        form: 'recall',
        version: 1,
        references: [{ sessionId: 'session-a' }, { sessionId: 'session-b' }, { sessionId: '' }, {}],
      },
      content: [{ type: 'text', text: '@[label](dsh-session:xxx)' }],
    },
  })
  assert.deepEqual(sessionRef, { sessionRefs: ['session-a', 'session-b'], fileMentions: [] })

  const direct = classifyUserMessageEvent({
    type: 'user/message',
    seq: 5,
    data: {
      id: 'm2',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: '请 @session-map-knowledge/k.md 继续' }],
    },
  })
  assert.deepEqual(direct, { sessionRefs: [], fileMentions: ['session-map-knowledge/k.md'] })

  // Non-user sources and non-user events are ignored.
  assert.equal(classifyUserMessageEvent({ type: 'user/message', data: { source: { kind: 'agent-message' } } }), null)
  assert.equal(classifyUserMessageEvent({ type: 'assistant/message', data: {} }), null)
  assert.equal(classifyUserMessageEvent(null), null)
})

test('addReference: dedupes by target and ignores self references', () => {
  const references = {}
  assert.equal(addReference(references, 's1', 'session', 's2', 3), true)
  assert.equal(addReference(references, 's1', 'session', 's2', 5), true)
  assert.equal(addReference(references, 's1', 'session', 's2', 4), false)
  assert.equal(references.s1[0].lastSeq, 5)
  assert.equal(references.s1[0].firstSeenAt > 0, true)

  assert.equal(addReference(references, 's1', 'session', 's1', 6), false)
  assert.equal(references.s1.length, 1)

  assert.equal(addReference(references, '', 'session', 's2', 1), false)
  assert.equal(addReference(references, 's1', 'bogus', 'x', 1), false)
})

test('normalizeMentionPath used by the indexer rejects traversal', () => {
  const root = process.platform === 'win32' ? 'D:\\ws' : '/ws'
  assert.equal(normalizeMentionPath('a/../b.md', root), null)
  assert.equal(normalizeMentionPath('b.md', root), 'b.md')
})

test('orderCandidates: active session + parent/children first, then newest', () => {
  const records = [
    { header: { id: 'old', createdAt: 1 } },
    { header: { id: 'current', createdAt: 2, parentSession: 'parent' } },
    { header: { id: 'parent', createdAt: 3 } },
    { header: { id: 'child', createdAt: 4, parentSession: 'current' } },
    { header: { id: 'new', createdAt: 100 } },
  ]
  const ordered = orderCandidates(records, { priority: 'active', currentSessionId: 'current' })
  const ids = ordered.map((record) => record.header.id)
  assert.deepEqual(ids.slice(0, 3).sort(), ['child', 'current', 'parent'])
  assert.equal(ids[3], 'new')
})

test('SessionIndexer: realtime listener indexes @session and @file references', async (t) => {
  let listener
  const workspace = await fakeWorkspace(t)
  const knowledge = await workspace.kstore.create({
    title: '知识文档',
    markdown: '# 知识文档\n\n内容',
  })
  const sessionQuery = { listSessions: async () => [], readSession: async () => ({ events: [] }) }
  const ctx = fakeCtx({ on: (name, callback) => { listener = callback; return () => {} }, sessionQuery })
  const indexer = new SessionIndexer(fakeRuntime(ctx, workspace))
  indexer.registerWorkspace(workspace)
  indexer.attach()

  const session = { id: 'session-from', header: { id: 'session-from', cwd: workspace.info.root } }
  listener(session, {
    type: 'user/message',
    seq: 10,
    data: { id: 'm1', role: 'user', source: { kind: 'session-reference', references: [{ sessionId: 'session-to' }] }, content: [] },
  })
  // The listener returns before applyClassified finishes its asynchronous work.
  async function waitForReference(kind) {
    for (let attempt = 0; attempt < 200; attempt += 1) {
      const ref = workspace.state.references['session-from']?.find((entry) => entry.targetKind === kind)
      if (ref) return ref
      await sleep(10)
    }
    assert.fail(`Timed out waiting for the ${kind} reference`)
  }
  assert.equal((await waitForReference('session')).targetId, 'session-to')

  listener(session, {
    type: 'user/message',
    seq: 11,
    data: {
      id: 'm2',
      role: 'user',
      source: { kind: 'user' },
      content: [{ type: 'text', text: `请参考 @${knowledge.relPath} 继续` }],
    },
  })
  const knowledgeRef = await waitForReference('knowledge')
  assert.equal(knowledgeRef.targetId, knowledge.id)
  assert.equal(workspace.state.revision > 0, true)

  // Listener must not throw into the session commit path.
  assert.doesNotThrow(() => listener({ id: 'x', header: {} }, { type: 'user/message', data: { source: { kind: 'user' }, content: [{ type: 'text', text: '@a.md' }] } }))
  assert.doesNotThrow(() => listener(undefined, undefined))
  indexer.dispose()
})

test('SessionIndexer: backfill reads sessions, indexes refs and reports progress', async (t) => {
  const root = path.join(await tempDir(t), 'ws')
  await mkdir(root, { recursive: true })
  const home = await tempDir(t)
  const workspace = await fakeWorkspace(t, { home, root })
  const knowledge = await workspace.kstore.create({ title: 'K', markdown: '# K\n\nbody' })

  const records = [
    { header: { id: 'session-1', cwd: root, createdAt: 1 }, live: false, persisted: true },
    { header: { id: 'session-2', cwd: root, createdAt: 2 }, live: true, persisted: false },
    // Different workspace: must be filtered out.
    { header: { id: 'session-other', cwd: path.join(path.dirname(root), 'other'), createdAt: 3 }, live: false, persisted: true },
  ]
  const readSession = async (id) => {
    if (id === 'session-1') {
      return {
        inheritedEventCount: 0,
        events: [
          {
            type: 'user/message',
            seq: 0,
            data: {
              id: 'm1',
              role: 'user',
              source: { kind: 'user' },
              content: [{ type: 'text', text: `@${knowledge.relPath}` }],
            },
          },
        ],
      }
    }
    const events = new Array(MAX_EVENTS_PER_SESSION + 1).fill(null).map((_, index) => ({ type: 'noop/event', seq: index }))
    return { inheritedEventCount: 0, events }
  }
  const sessionQuery = { listSessions: async () => records, readSession }
  const ctx = fakeCtx({ sessionQuery })
  const indexer = new SessionIndexer(fakeRuntime(ctx, workspace))
  indexer.registerWorkspace(workspace)

  const accepted = await indexer.refresh(workspace, { priority: 'active', currentSessionId: 'session-2' })
  assert.equal(accepted.accepted, true)
  assert.equal(accepted.total, 2)
  assert.equal(INDEX_BATCH_SIZE, 20)

  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (workspace.state.index.progress.running === false && workspace.state.index.progress.scanned === 2) break
    await sleep(20)
  }
  assert.equal(workspace.state.index.sessions['session-1'].skipped, undefined)
  assert.equal(workspace.state.index.sessions['session-2'].skipped, true)
  const ref = workspace.state.references['session-1'].find((entry) => entry.targetKind === 'knowledge')
  assert.equal(ref.targetId, knowledge.id)
  indexer.dispose()
})

test('SessionIndexer: inherited events are not attributed to the fork child', async (t) => {
  const root = path.join(await tempDir(t), 'ws')
  await mkdir(root, { recursive: true })
  const workspace = await fakeWorkspace(t, { home: await tempDir(t), root })
  const knowledge = await workspace.kstore.create({ title: 'K', markdown: '# K' })
  const records = [{ header: { id: 'child', cwd: root, createdAt: 1 }, live: false, persisted: true }]
  const readSession = async () => ({
    inheritedEventCount: 1,
    events: [
      {
        type: 'user/message',
        seq: 0,
        data: { id: 'inherited', role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: `@${knowledge.relPath}` }] },
      },
      { type: 'noop/event', seq: 1 },
    ],
  })
  const ctx = fakeCtx({ sessionQuery: { listSessions: async () => records, readSession } })
  const indexer = new SessionIndexer(fakeRuntime(ctx, workspace))
  indexer.registerWorkspace(workspace)
  await indexer.refresh(workspace, {})
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (!workspace.state.index.progress.running) break
    await sleep(10)
  }
  assert.equal(workspace.state.references.child, undefined)
  indexer.dispose()
})

/* ------------------------------------------------------------------------- *
 * Unread activity: backfill + realtime `turn/end` + bounded-growth cleanup
 * (docs/unread-design.md §2)
 * ------------------------------------------------------------------------- */

/** One `turn/end` session event. */
function turnEndEvent(seq, time, kind = 'completed') {
  return { type: 'turn/end', seq, time, data: { turn: 1, reason: { kind } } }
}

/** Wait until the background backfill of one workspace is idle. */
async function waitForIdle(workspace) {
  for (let attempt = 0; attempt < 200; attempt += 1) {
    if (!workspace.state.index.progress.running) return
    await sleep(10)
  }
}

test('SessionIndexer: backfill records the last own turn/end as unread activity', async (t) => {
  const root = path.join(await tempDir(t), 'ws')
  await mkdir(root, { recursive: true })
  const workspace = await fakeWorkspace(t, { home: await tempDir(t), root })
  const records = [
    { header: { id: 'session-turns', cwd: root, createdAt: 2 }, live: false, persisted: true },
    { header: { id: 'session-empty', cwd: root, createdAt: 1 }, live: false, persisted: true },
  ]
  const readSession = async (id) => {
    if (id === 'session-turns') {
      return {
        inheritedEventCount: 0,
        events: [
          turnEndEvent(2, 1000),
          { type: 'user/message', seq: 3, data: { id: 'u2', role: 'user', source: { kind: 'user' }, content: [] } },
          turnEndEvent(4, 2000),
          turnEndEvent(5, 3000, 'cancelled'),
        ],
      }
    }
    return { inheritedEventCount: 0, events: [{ type: 'noop/event', seq: 0 }] }
  }
  const ctx = fakeCtx({ sessionQuery: { listSessions: async () => records, readSession } })
  const indexer = new SessionIndexer(fakeRuntime(ctx, workspace))
  indexer.registerWorkspace(workspace)
  await indexer.refresh(workspace, {})
  await waitForIdle(workspace)

  // The LAST turn/end wins, whatever its reason (the client decides what counts).
  assert.deepEqual(workspace.state.activity['session-turns'], {
    lastTurnEndAt: 3000,
    lastTurnEndSeq: 5,
    lastTurnEndReason: 'cancelled',
  })
  // No own turn/end → no activity entry at all.
  assert.equal(workspace.state.activity['session-empty'], undefined)
  assert.equal(workspace.state.index.version, INDEX_CACHE_VERSION)
  indexer.dispose()
})

test('SessionIndexer: inherited turn/end events are skipped and a stale marker is cleared', async (t) => {
  const root = path.join(await tempDir(t), 'ws')
  await mkdir(root, { recursive: true })
  const workspace = await fakeWorkspace(t, { home: await tempDir(t), root })
  // A stale marker left by an older cache must not survive the re-read.
  workspace.state.activity.child = { lastTurnEndAt: 9000, lastTurnEndSeq: 99, lastTurnEndReason: 'completed' }
  const records = [
    { header: { id: 'child', cwd: root, createdAt: 1 }, live: false, persisted: true },
    { header: { id: 'child-with-own-turn', cwd: root, createdAt: 2 }, live: false, persisted: true },
  ]
  const readSession = async (id) => {
    if (id === 'child') {
      // Only inherited (fork seed) events: none of them belong to this session.
      return {
        inheritedEventCount: 2,
        events: [turnEndEvent(0, 1000), turnEndEvent(1, 2000), { type: 'noop/event', seq: 2 }],
      }
    }
    return {
      inheritedEventCount: 1,
      events: [
        turnEndEvent(0, 1000),
        { type: 'noop/event', seq: 1 },
        turnEndEvent(2, 5000),
      ],
    }
  }
  const ctx = fakeCtx({ sessionQuery: { listSessions: async () => records, readSession } })
  const indexer = new SessionIndexer(fakeRuntime(ctx, workspace))
  indexer.registerWorkspace(workspace)
  await indexer.refresh(workspace, {})
  await waitForIdle(workspace)

  assert.equal(workspace.state.activity.child, undefined)
  assert.deepEqual(workspace.state.activity['child-with-own-turn'], {
    lastTurnEndAt: 5000,
    lastTurnEndSeq: 2,
    lastTurnEndReason: 'completed',
  })
  indexer.dispose()
})

test('SessionIndexer: realtime turn/end updates activity, ignores replays and never throws', async (t) => {
  let listener
  const workspace = await fakeWorkspace(t)
  const ctx = fakeCtx({
    on: (name, callback) => { listener = callback; return () => {} },
    sessionQuery: { listSessions: async () => [], readSession: async () => ({ events: [] }) },
  })
  const indexer = new SessionIndexer(fakeRuntime(ctx, workspace))
  indexer.registerWorkspace(workspace)
  indexer.attach()
  const session = { id: 'session-live', header: { id: 'session-live', cwd: workspace.info.root } }

  listener(session, turnEndEvent(7, 1500))
  assert.deepEqual(workspace.state.activity['session-live'], {
    lastTurnEndAt: 1500,
    lastTurnEndSeq: 7,
    lastTurnEndReason: 'completed',
  })
  assert.equal(workspace.state.revision > 0, true)
  const revisionAfterFirst = workspace.state.revision

  // A replayed/duplicated append is not a state change (no revision churn).
  listener(session, turnEndEvent(7, 1500))
  assert.equal(workspace.state.revision, revisionAfterFirst)

  // An older replayed event can never move the marker backwards.
  listener(session, turnEndEvent(6, 1400))
  assert.equal(workspace.state.activity['session-live'].lastTurnEndSeq, 7)

  // A cancelled turn is still recorded as a fact; the client decides the predicate.
  listener(session, turnEndEvent(8, 1800, 'cancelled'))
  assert.equal(workspace.state.activity['session-live'].lastTurnEndReason, 'cancelled')

  // Observe-only: foreign workspaces, unknown sessions and malformed events are
  // swallowed instead of throwing into the session commit path.
  assert.doesNotThrow(() => listener({ id: 'other', header: { cwd: 'D:\\elsewhere' } }, turnEndEvent(1, 1)))
  assert.doesNotThrow(() => listener(undefined, undefined))
  assert.doesNotThrow(() => listener(session, { type: 'turn/end', seq: 9 }))
  assert.doesNotThrow(() => listener(session, { type: 'turn/end', seq: 10, time: 'nope', data: {} }))
  indexer.dispose()
})

test('SessionIndexer: refresh prunes unread state of sessions missing from the workspace', async (t) => {
  const root = path.join(await tempDir(t), 'ws')
  await mkdir(root, { recursive: true })
  const workspace = await fakeWorkspace(t, { home: await tempDir(t), root })
  // Already indexed, so it is not a backfill candidate: only the cleanup runs.
  workspace.state.index.sessions.kept = { lastSeq: 1, indexedAt: 1 }
  workspace.state.activity = {
    kept: { lastTurnEndAt: 1000, lastTurnEndSeq: 5, lastTurnEndReason: 'completed' },
    gone: { lastTurnEndAt: 2000, lastTurnEndSeq: 9, lastTurnEndReason: 'completed' },
    foreign: { lastTurnEndAt: 3000, lastTurnEndSeq: 9, lastTurnEndReason: 'completed' },
  }
  workspace.state.reads = { kept: 111, gone: 222 }
  const records = [
    { header: { id: 'kept', cwd: root, createdAt: 1 }, live: false, persisted: true },
    // A session of another workspace is not part of this workspace's keep-set.
    { header: { id: 'foreign', cwd: path.join(path.dirname(root), 'other'), createdAt: 2 } },
  ]
  const ctx = fakeCtx({ sessionQuery: { listSessions: async () => records, readSession: async () => ({ events: [] }) } })
  const indexer = new SessionIndexer(fakeRuntime(ctx, workspace))
  indexer.registerWorkspace(workspace)
  const revisionBefore = workspace.state.revision
  await indexer.refresh(workspace, {})
  await waitForIdle(workspace)

  assert.deepEqual(Object.keys(workspace.state.activity), ['kept'])
  assert.deepEqual(workspace.state.reads, { kept: 111 })
  assert.equal(workspace.state.revision > revisionBefore, true)
  indexer.dispose()
})

test('unread helpers: setActivity/setReadAt are monotonic and ignore malformed input', () => {
  const state = { activity: {}, reads: {}, unreadBaselineAt: 0 }
  assert.equal(setActivity(state, 's1', { lastTurnEndAt: 1000, lastTurnEndSeq: 5, lastTurnEndReason: 'completed' }), true)
  assert.equal(setActivity(state, 's1', { lastTurnEndAt: 900, lastTurnEndSeq: 4, lastTurnEndReason: 'completed' }), false)
  assert.equal(setActivity(state, 's1', { lastTurnEndAt: 900, lastTurnEndSeq: 6, lastTurnEndReason: 'completed' }), true)
  assert.equal(state.activity.s1.lastTurnEndSeq, 6)
  // A turn/end without reason.kind is stored honestly as "unknown".
  assert.equal(setActivity(state, 's2', { lastTurnEndAt: 1200, lastTurnEndSeq: 1 }), true)
  assert.equal(state.activity.s2.lastTurnEndReason, 'unknown')
  assert.equal(setActivity(state, '', { lastTurnEndAt: 1 }), false)
  assert.equal(setActivity(state, '__proto__', { lastTurnEndAt: 1 }), false)

  assert.equal(setReadAt(state, 's1', 5000), true)
  assert.equal(setReadAt(state, 's1', 4000), false)
  assert.equal(setReadAt(state, 's1', 6000), true)
  assert.deepEqual(state.reads, { s1: 6000 })
  assert.equal(setReadAt(state, 's1', 0), false)
  assert.equal(setReadAt(state, 's1', 'now'), false)
})

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}
