// Run inside a temporary export of a Taco commit, with its installed dependencies.
import assert from 'node:assert/strict'
import { writeFileSync } from 'node:fs'
import { gzipSync } from 'node:zlib'
import { Transformer } from './harness/node_modules/@napi-rs/image/index.js'
import { open, SimDesktop } from './harness/src/live/index.ts'
import { fromMiMoProvider } from './harness/src/live/inference.ts'

const [revision, output] = process.argv.slice(2)
const cuts = []
let now = 0
let plan

function frame(x, width = 1024, height = 662) {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"
      viewBox="0 0 1024 662"><rect width="1024" height="662" fill="#eee"/>
      <rect x="${x - 30}" y="90" width="60" height="60" fill="#2179ff"/></svg>`
    const jpeg = Transformer.fromSvg(svg).jpegSync(85).toString('base64')
    return { time: now, id: String(now), target: 'Notes#1', width, height, jpeg }
}

const desktop = Object.assign(new SimDesktop(), {
    ordered: true,
    deliveryOnly: true,
    boundary: async () => {},
    beforePost: async () => {
        now += 20
    },
    feedback: async () => {
        now += 33
        return frame(500)
    },
    inspect: async () => {
        now += 60
        return frame(500, 1334, 864)
    },
})

const script = new Map([
    [6, 'request v1 click the blue square once and inspect the next screen\nmove125,120\nclick'],
    [7, 'inspect'],
    [10, 'move750,120'],
])
const adapter = fromMiMoProvider(
    {
        ready: async () => true,
        async generate({ system, liveMessages, limit }) {
            const index = cuts.length
            const expected = script.get(index) ?? '[]'
            cuts.push({
                at_ms: now,
                cut: plan.cut,
                epoch: plan.segment.epoch,
                reason: plan.segment.window.reason,
                task: plan.activeTask,
                delta: plan.delta.map((b) => b.seq),
                fresh_audio_ms: plan.delta.reduce(
                    (n, b) => n + Buffer.byteLength(b.pcm ?? '', 'base64') / 32,
                    0,
                ),
                messages: [{ role: 'system', content: system }, ...liveMessages],
                limit,
                expected,
            })
            if (index === 5) {
                // Two observations arrive while the previous decision is still outstanding.
                now += 40
                h.observation.capture({ text: '', frames: [frame(300)] })
                now += 40
                h.observation.capture({
                    text: 'Click the blue square once and inspect the next screen.',
                    instruction: true,
                    frames: [frame(125)],
                })
            }
            now += 100
            return expected
        },
    },
    true,
)

const inference = {
    ...adapter,
    prefill(p) {
        plan = p
        return adapter.prefill(p)
    },
}
const h = await open({ desktop, inference, clock: () => now })
try {
    for (let i = 0; i < 5; i++) {
        now = (i + 1) * 250
        const pcm = Buffer.alloc(8000)
        for (let j = 0; j < 4000; j++) pcm.writeInt16LE((((j + i) % 40) - 20) * 30, j * 2)
        h.observation.capture({
            text: '',
            frames: [frame(200)],
            audioSegment: 1,
            audioStart: i * 4000,
            pcm: pcm.toString('base64'),
        })
        await h.loop.idle()
    }
    now += 200
    h.observation.capture({ text: '', frames: [frame(480)] })
    await h.loop.idle()
    for (const x of [600, 750]) {
        h.loop.switchAtBoundary()
        now += 200
        desktop.dropAck = x === 750
        const text = desktop.dropAck ? 'Move over the blue square without clicking.' : ''
        h.observation.capture({ text, frames: [frame(x)] })
        await h.loop.idle()
    }
    const events = h.session
        .entries()
        .filter((e) => e.input || e.kind === 'assistant')
        .map((e) => ({
            seq: e.seq,
            at_ms: e.time,
            role: e.input?.role ?? 'assistant',
            result: e.input?.resultOf,
            command_id: e.data?.aid,
        }))
    assert.deepEqual(
        desktop.posts.map((p) => p.type),
        ['computer.move', 'computer.click', 'computer.move'],
    )
    assert.deepEqual(
        cuts.map((c) => c.epoch),
        [...Array(9).fill(1), 2, 3, 3],
    )
    assert.deepEqual(
        cuts.slice(-3).map((c) => c.task),
        [1, 1, 1],
    )
    assert.equal(cuts[6].delta.length, 2)
    assert.deepEqual(
        events.filter((e) => e.result).map((e) => e.result),
        ['request', 'feedback', 'inspect'],
    )
    assert.equal(events.at(-1).role, 'computer')
    // Keep command references stable across regenerations without touching the Harness.
    const ids = new Map()
    const trace = JSON.stringify({ revision, events, cuts }).replace(
        /[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}/gi,
        (id) => {
            if (!ids.has(id))
                ids.set(id, '00000000-0000-4000-8000-' + String(ids.size).padStart(12, '0'))
            return ids.get(id)
        },
    )
    writeFileSync(output, gzipSync(trace), { flag: 'wx', mode: 0o600 })
} finally {
    await h.close()
}
