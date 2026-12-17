// clawed-voice: Claude's local voice in the desktop app and the terminal.
//
// Everything audible happens in voxd, the speech service, over its Unix socket
// ($XDG_RUNTIME_DIR/clawed-voice/voxd.sock, never TCP; the contract is
// src/clawed_voice/service/README.md in the repository). This mod draws:
// - two one-glyph buttons in the prompt footer, after the other mods' (usage-bar's bar,
//   diffs-pane's ◨ ⇩): ◉ starts and ends dictation (■ while Claude speaks: stop), ♪ opens and
//   closes the Voice pane, which takes a tab beside any other mod's pane;
// - a band row above the prompt only while Claude speaks or you dictate, above whatever
//   other mods draw there (last-call's row);
// - the Voice pane: the visualizer (hooks/visualizer.ts), read-aloud, the voice's settings, a Try
//   it box, dictation settings.
// Colors are the theme's own keys only, so dark and light mode both follow the app.
//
// voxd starts on the first connection (systemd socket activation) and exits after 30 idle
// minutes. The mod follows its event stream while it runs, and only checks with systemctl
// (which starts nothing) whether it's running, so an open session never keeps it loaded.
import { atom, read, update } from 'claude-code'
import type { EngineInterface, Register } from 'claude-code'

import type { Look, Place, Settings, Source, VoiceView } from '../types'
import { drawing, quiet, type Drawing, type Segment } from './visualizer'

const PANE = 'clawed-voice'
const TITLE = 'Voice'
const WIDGET_PX = 120 // the ring's size when the pane is minimized to a widget
const UNIT = 'clawed-voice.service'
const POLL_MS = 10_000
const SAMPLE = 'Okay, [i]that[/i] fixed it. [p1] The tests pass now, all forty of them.'

// The voice chosen by ear on 2026-11-29 (research/voice.json), the defaults; Reset puts these back.
const PICKED: Partial<Settings> = {
  rate: 1.0, pitch: -2, glados: 1.0, softness: 0.5, softness_low: true, brightness: true, air: true,
}

const EMPTY: VoiceView = {
  connected: false, state: 'off', sentence: null, index: 0, count: 0, partial: '', paused: false,
  ready: { voice: false, stt: false }, settings: null, sources: [], error: null, lastSentence: '',
}

const view = atom({ plugin: 'clawed-voice', key: 'view' } as const, EMPTY, { shape: 'view-4' })
const isOpen = atom({ plugin: 'clawed-voice', key: 'isOpen' } as const, false)
const trial = atom({ plugin: 'clawed-voice', key: 'trial' } as const, SAMPLE)
const lastAnswer = atom({ plugin: 'clawed-voice', key: 'lastAnswer' } as const, '')
// Where the ◉ and ♪ controls go. The band by default: the footer chip is at most 24ch on the
// desktop, and usage-bar's bar and diffs-pane's buttons already fill it (with these two the
// bar's percent was cut off, 2026-11-29). Kept in $.store, so it holds across sessions.
const place = atom({ plugin: 'clawed-voice', key: 'place' } as const, 'band' as Place)
// The visualizer's look, kept in $.store like place; and which drawing is current (its key: the
// drawings themselves are up to 128 K characters, so they stay in this module, below).
const look = atom({ plugin: 'clawed-voice', key: 'look' } as const, 'spikes' as Look)
const drawn = atom({ plugin: 'clawed-voice', key: 'drawn' } as const, '')
// The pane's Your words row: the word, how to say it, and what the last save did.
const lexWord = atom({ plugin: 'clawed-voice', key: 'lexWord' } as const, '')
const lexSay = atom({ plugin: 'clawed-voice', key: 'lexSay' } as const, '')
const lexNote = atom({ plugin: 'clawed-voice', key: 'lexNote' } as const, '')

// Standard library only, run with -I so nothing in the session's folder is imported.
const PY_PATH =
  'import os; print(os.path.join(os.environ.get("XDG_RUNTIME_DIR") or "/run/user/%d" % os.getuid(), ' +
  '"clawed-voice", "voxd.sock"))'
const PY_EVENTS = [
  'import socket, sys',
  's = socket.socket(socket.AF_UNIX)',
  's.connect(sys.argv[1])',
  's.sendall(b"GET /events HTTP/1.1\\r\\nHost: voxd\\r\\n\\r\\n")',
  'for line in s.makefile("rb"):',
  '    if line.startswith(b"{"):',
  '        sys.stdout.buffer.write(line)',
  '        sys.stdout.flush()',
].join('\n')

// The module's own variables start over on a reload; the stream's child dies with the module.
let sock: string | null = null
let session = ''
let reading = false
let ownStop = false
// The sentences played in the last few seconds and the drawing made from them. A drawing covers
// what's left of them from when it was made, including the tail as the last sound leaves the
// ring, so each new one carries on from the last.
let said: Segment[] = []
let shown: (Drawing & { key: string }) | null = null
// The drawings in the pane, the last on top. A new one loads in a new frame, blank for a moment,
// so it goes over the one before, which stays under it for UNDER_MS. The one underneath keeps its
// place in the desktop's DOM (it only stops being on top), since a frame that moves reloads.
let layers: string[] = []
let redraws = 0
let underTimer: { cancel(): void } | null = null
let restTimer: { cancel(): void } | null = null
// A record of the Voice pane's scroll and focus events and the window each drawing was asked
// for, which voice_info reports: for working out why the pane sticks after a press (seen
// 2026-12-03). Only watches; changes nothing.
const trail: string[] = []
async function noteRender($: EngineInterface, at: string): Promise<void> {
  await note($, `drawn at row ${at}`)
}
async function note($: EngineInterface, line: string): Promise<void> {
  const ms = (await $.clock.now()) % 1_000_000
  trail.push(`${String(ms).padStart(6, '0')} ${line}`)
  if (trail.length > 300) trail.shift()
}
let lastOffset = ''
const UNDER_MS = 1000 // a new frame took up to 600 ms to draw in Chromium 156 with the old echoes

async function socketPath($: EngineInterface): Promise<string> {
  if (sock === null) {
    const r = await $.process.run(['python3', '-I', '-c', PY_PATH])
    sock = r.stdout.trim()
  }
  return sock
}

async function setView($: EngineInterface, fn: (v: VoiceView) => VoiceView): Promise<void> {
  await update($, view, fn)
}

const DOWN = "voxd isn't running. It starts on its own when the socket unit is on: systemctl --user enable --now clawed-voice.socket"

// One request to voxd: { status, data }, or null when it can't be reached (the view says so).
async function call(
  $: EngineInterface,
  method: 'GET' | 'POST',
  path: string,
  body?: unknown,
): Promise<{ status: number; data: any } | null> {
  try {
    const res = await $.http.fetch(`http://voxd${path}`, {
      method,
      socketPath: await socketPath($),
      ...(body === undefined ? {} : { body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } }),
    })
    let data: any = null
    try {
      data = JSON.parse(res.text)
    } catch {
      data = null
    }
    if (res.status >= 400) {
      await setView($, v => ({ ...v, error: data?.error ?? `voxd answered ${res.status}` }))
    } else {
      void follow($)
    }
    return { status: res.status, data }
  } catch {
    await setView($, v => ({ ...v, connected: false, state: 'off', sentence: null, partial: '', error: DOWN }))
    return null
  }
}

function fromStatus(v: VoiceView, s: any): VoiceView {
  if (!s || typeof s !== 'object') return v
  const sp = s.speaking
  return {
    ...v,
    state: s.state === 'speaking' || s.state === 'listening' ? s.state : 'idle',
    sentence: sp ? String(sp.sentence ?? '') : null,
    index: sp ? Number(sp.index ?? 0) : 0,
    count: sp ? Number(sp.count ?? 0) : 0,
    partial: String(s.partial ?? ''),
    paused: !!s.paused,
    ready: { voice: !!s.ready?.voice, stt: !!s.ready?.stt },
    settings: s.settings ?? v.settings,
  }
}

async function remember($: EngineInterface, settings: Settings | null | undefined): Promise<void> {
  if (settings) await $.store.set('settings', settings)
}

// A speaking event's loudness and spectrum, as a segment that started at `at`. An older voxd sent
// only the 20 Hz envelope; that stands in for the loudness.
function segmentOf(ev: any, at: number): Segment {
  const nums = (xs: unknown) => (Array.isArray(xs) ? xs.map(Number).filter(x => Number.isFinite(x)) : [])
  let wave = nums(ev.wave)
  let waveHz = Number(ev.wave_hz) || 100
  if (!wave.length) {
    wave = nums(ev.envelope).map(x => Math.round(x * 100))
    waveHz = 20
  }
  const bands = Array.isArray(ev.bands) ? ev.bands.filter(Array.isArray).map(nums) : []
  return { at, seconds: Math.max(0, Number(ev.seconds) || 0), wave, waveHz, bands, bandsHz: Number(ev.bands_hz) || 20 }
}

// A timer, or nothing where the host has none (the test kit).
function after($: EngineInterface, ms: number, fn: () => void): { cancel(): void } | null {
  try {
    return $.clock.after(Math.max(1, Math.round(ms)), fn)
  } catch {
    return null
  }
}

// Puts `source` on top of the pane's drawings and redraws the pane.
async function show($: EngineInterface, lk: Look, source: string): Promise<void> {
  const top = layers[layers.length - 1] ?? quiet(lk).source
  if (top === source) return
  layers = [top, source]
  underTimer?.cancel()
  underTimer = after($, UNDER_MS, () => {
    layers = layers.slice(-1)
    void update($, drawn, () => String(++redraws))
  })
  await update($, drawn, () => String(++redraws))
}

// Makes the drawing for what's been said, from now on, shows it, and puts the still one back
// once it's over (drawn again after that, a finished drawing would play from the start).
async function redraw($: EngineInterface): Promise<void> {
  const now = await $.clock.now()
  const lk = await read($, look)
  said = said.filter(s => s.at + s.seconds * 1000 > now - 5000)
  const d = drawing(lk, said, now)
  const key = String(now)
  shown = d.until > now ? { ...d, key } : null
  restTimer?.cancel()
  restTimer = null
  if (shown) {
    restTimer = after($, d.until - now + 50, () => {
      if (shown?.key !== key) return
      shown = null
      void show($, lk, quiet(lk).source)
    })
  }
  await show($, lk, shown ? shown.source : quiet(lk).source)
}

// Playback stopped: what was never played comes out of the segments, and what was keeps going
// around the ring and leaves.
// The part of a segment played by `at` (ms), and the part still to play.
function played(s: Segment, at: number): Segment {
  const secs = Math.max(0, Math.min(s.seconds, (at - s.at) / 1000))
  return { ...s, seconds: secs, wave: s.wave.slice(0, Math.floor(secs * s.waveHz)), bands: s.bands.slice(0, Math.floor(secs * s.bandsHz)) }
}
function unplayed(s: Segment, at: number, from: number): Segment | null {
  const secs = Math.max(0, (at - s.at) / 1000)
  if (secs >= s.seconds) return null
  return {
    ...s, at: from, seconds: s.seconds - secs,
    wave: s.wave.slice(Math.floor(secs * s.waveHz)), bands: s.bands.slice(Math.floor(secs * s.bandsHz)),
  }
}

// Playback stopped: what was never played comes out of the segments, and what was keeps going
// around the ring and leaves.
async function cut($: EngineInterface): Promise<void> {
  const now = await $.clock.now()
  said = said.map(s => played(s, now))
  held = []
  await redraw($)
}

// Paused: the ring lets what was played leave, as on Stop, and keeps the rest; on resume the rest
// starts again from then, entering the ring as new sound (voxd holds the sentence where it was).
let held: Segment[] = []
let heldAt = 0
async function hold($: EngineInterface): Promise<void> {
  const now = await $.clock.now()
  held = said.map(s => unplayed(s, now, now)).filter((s): s is Segment => s !== null)
  heldAt = now
  said = said.map(s => played(s, now))
  await redraw($)
}
async function unhold($: EngineInterface): Promise<void> {
  if (!held.length) return
  const now = await $.clock.now()
  said = [...said, ...held.map(s => ({ ...s, at: s.at - heldAt + now }))]
  held = []
  await redraw($)
}

async function onEvent($: EngineInterface, ev: any): Promise<void> {
  switch (ev.type) {
    case 'hello':
      await setView($, v => ({ ...fromStatus(v, ev.status), connected: true, error: null }))
      await remember($, ev.status?.settings)
      return
    case 'speaking': {
      const sentence = String(ev.sentence ?? '')
      held = []
      said.push(segmentOf(ev, await $.clock.now()))
      await redraw($)
      await setView($, v => ({
        ...v, state: 'speaking', paused: false, sentence, index: ev.index ?? 0, count: ev.count ?? 0, lastSentence: sentence,
      }))
      return
    }
    case 'paused':
      await hold($)
      await setView($, v => ({ ...v, paused: true }))
      return
    case 'resumed':
      await unhold($)
      await setView($, v => ({ ...v, paused: false }))
      return
    case 'stopped':
    case 'spoken':
    case 'cancelled':
      if (ev.type === 'stopped') await cut($)
      await setView($, v => (v.state === 'listening' && ev.type !== 'cancelled' ? v : { ...v, state: 'idle', paused: false, sentence: null, partial: '' }))
      return
    case 'listening':
      await setView($, v => ({ ...v, state: 'listening', sentence: null, partial: '' }))
      return
    case 'partial':
      await setView($, v => ({ ...v, partial: String(ev.text ?? '') }))
      return
    case 'transcript':
      await setView($, v => ({ ...v, state: 'idle', partial: '' }))
      // a take this mod stopped is delivered from /listen/stop's answer; this is one ended
      // elsewhere (the global shortcut) for this session
      if (!ownStop && ev.session === session) await deliver($, String(ev.text ?? ''))
      return
    case 'settings':
      await setView($, v => ({ ...v, settings: ev.settings }))
      await remember($, ev.settings)
      return
    case 'error':
      await setView($, v => ({ ...v, error: String(ev.message ?? 'voxd reported an error') }))
      $.ui.toast(`Voice: ${ev.message}`, { timeoutMs: 8000 })
      return
  }
}

// Follows voxd's event stream until it ends (voxd stopped or exited idle). Runs once at a time.
async function follow($: EngineInterface): Promise<void> {
  if (reading) return
  reading = true
  try {
    const path = await socketPath($)
    let buf = ''
    for await (const chunk of $.process.spawn({ argv: ['python3', '-I', '-c', PY_EVENTS, path] })) {
      if (chunk.stream !== 'stdout') continue
      buf += chunk.text
      let nl = buf.indexOf('\n')
      while (nl >= 0) {
        const line = buf.slice(0, nl)
        buf = buf.slice(nl + 1)
        if (line.startsWith('{')) {
          try {
            await onEvent($, JSON.parse(line))
          } catch {
            // one bad line doesn't end the stream
          }
        }
        nl = buf.indexOf('\n')
      }
    }
  } catch {
    // couldn't start, or voxd hung up
  } finally {
    reading = false
    // voxd still up (a stream that dropped): keep what's shown, and the next poll reconnects
    const up = await isUp($)
    await setView($, v => (up ? { ...v, connected: false } : { ...v, connected: false, state: 'off', sentence: null, partial: '' }))
  }
}

// Whether voxd runs, asked of systemd, which starts nothing (a connection to the socket would).
async function isUp($: EngineInterface): Promise<boolean> {
  const r = await $.process.run(['systemctl', '--user', 'is-active', UNIT]).catch(() => null)
  return !!r && /^(active|activating|reloading)/.test(r.stdout.trim())
}

// Connects to the stream when voxd is running, without starting it.
async function poll($: EngineInterface): Promise<void> {
  if (!reading && (await isUp($))) void follow($)
}

async function deliver($: EngineInterface, text: string): Promise<void> {
  const said = text.trim()
  if (!said) {
    $.ui.toast("Voice: didn't catch anything", { timeoutMs: 4000 })
    return
  }
  const v = await read($, view)
  if (v.settings?.after === 'send') {
    void $.prompt.submit({ text: said, asUser: true })
    return
  }
  const box = await $.prompt.read()
  const before = box.text.slice(0, box.cursor)
  const pad = before && !/\s$/.test(before) ? ' ' : ''
  await $.prompt.fill({ text: pad + said, mode: 'insert' })
}

async function talk($: EngineInterface): Promise<void> {
  await call($, 'POST', '/listen/start', { session })
}

async function finish($: EngineInterface): Promise<void> {
  ownStop = true
  try {
    const r = await call($, 'POST', '/listen/stop', {})
    if (r && r.status < 400) await deliver($, String(r.data?.text ?? ''))
  } finally {
    ownStop = false
  }
}

async function cancel($: EngineInterface): Promise<void> {
  await call($, 'POST', '/listen/cancel', {})
}

async function stop($: EngineInterface): Promise<void> {
  await call($, 'POST', '/stop', {})
}

// Pause holds the sentence where it is (voxd stops its player mid-word) and Resume goes on from there.
async function pauseOrResume($: EngineInterface, paused: boolean): Promise<void> {
  await call($, 'POST', paused ? '/resume' : '/pause', {})
}

// 'read': a reply the person asked to hear, which voxd cleans of Markdown and never mutes.
// Doesn't wait for voxd's answer: a voxd that has to start first holds /speak until the voice
// has loaded (15 s on 2026-12-03), longer than a press may take (10 s).
async function say($: EngineInterface, text: string, source: 'test' | 'reply' | 'read'): Promise<void> {
  if (!text.trim()) return
  void call($, 'POST', '/speak', { text, source, session })
}

async function change($: EngineInterface, changes: Partial<Settings>): Promise<void> {
  const r = await call($, 'POST', '/settings', changes)
  if (r && r.status < 400 && r.data) {
    await setView($, v => ({ ...v, settings: r.data, error: null }))
    await remember($, r.data)
  }
}

async function refresh($: EngineInterface): Promise<void> {
  const s = await call($, 'GET', '/status')
  if (s && s.status < 400) await setView($, v => ({ ...fromStatus(v, s.data), error: null }))
  const d = await call($, 'GET', '/devices')
  if (d && d.status < 400 && Array.isArray(d.data?.sources)) {
    await setView($, v => ({ ...v, sources: d.data.sources as Source[] }))
  }
}

async function setPlace($: EngineInterface, where: Place): Promise<void> {
  await update($, place, () => where)
  await $.store.set('place', where)
}

async function setLook($: EngineInterface, to: Look): Promise<void> {
  await update($, look, () => to)
  await $.store.set('look', to)
  await redraw($)
}

// Saves a word to the person's own lexicon through voxd, which converts the respelling.
async function teach($: EngineInterface, word: string, say: string): Promise<void> {
  if (!word.trim() || !say.trim()) {
    await update($, lexNote, () => 'Type the word and how to say it, like sis-temm-DEE, or letters.')
    return
  }
  const r = await call($, 'POST', '/lexicon', { word: word.trim(), say: say.trim() })
  if (r && r.status < 400) {
    await update($, lexNote, () => `Saved ${r.data.word} as ${r.data.say}. The voice uses it from the next sentence.`)
    await update($, lexSay, () => '')
  } else if (r) {
    await update($, lexNote, () => String(r.data?.error ?? 'voxd refused it'))
  }
}

// Since 2.1.335 the desktop opens its side panel by itself only when the count of plugin panes
// goes from none to one, or for a pane seated "full": with the Diffs pane already open behind a
// closed panel, a plain open showed nothing (read in ion-dist.asar and tried in the app,
// 2026-12-07). So the open asks for "full" and then, at once, for the ordinary seat: the panel
// comes up with this tab shown, docked beside the chat, and a screen recording of the click had
// no frame of the full seat. An open the person didn't ask for can't take "full" (the engine's
// rule), so there it's a plain open.
async function openPane($: EngineInterface): Promise<string | null> {
  await $.ui.open({ id: PANE, title: TITLE, placement: 'full' })
  const opened = await $.ui.open({ id: PANE, title: TITLE })
  await update($, isOpen, () => opened.isPlaced)
  void refresh($)
  return opened.isPlaced ? null : opened.reason
}

// The mod's own ui.close hook doesn't hear a close the mod itself makes, so this sets the flag.
async function closePane($: EngineInterface): Promise<void> {
  await $.ui.close({ id: PANE })
  await update($, isOpen, () => false)
}

// The Voice button: closes the pane only while it's the tab the side panel shows; open behind
// another tab (Diffs), a press brings it forward instead.
async function togglePane($: EngineInterface): Promise<unknown> {
  const me = (await $.ui.panes()).find(pane => pane.id === PANE)
  return me?.isShown ? closePane($) : openPane($)
}

const num = (x: number, digits = 2) => x.toFixed(digits)
const range = (from: number, to: number, step: number) =>
  Array.from({ length: Math.round((to - from) / step) + 1 }, (_, i) => +(from + i * step).toFixed(2))

export const register: Register = on => {
  on('session.start', async ($, e, next) => {
    const started = await next(e)
    session = await $.session.id()
    await $.command.register({
      name: 'vox',
      description: 'Voice: opens the Voice pane; /vox talk, done, stop, read (the last reply aloud), close; /vox footer or band moves the controls',
    })
    await $.tool.register({
      name: 'voice_info',
      description:
        "Reports the clawed-voice mod's state (what it knows of voxd, whether the Voice pane is open, the panes). " +
        'press: "talk", "done", "cancel", "stop", "pane", "read" presses that control first. For checking the mod while developing it.',
      inputSchema: { type: 'object', properties: { press: { type: 'string' } } },
      isDeferred: true,
    })
    const saved = await $.store.get('place')
    if (saved === 'footer' || saved === 'band') await update($, place, () => saved)
    const seen = await $.store.get('look')
    if (seen === 'spikes' || seen === 'spectrum') await update($, look, () => seen)
    void poll($)
    $.clock.every(POLL_MS, () => poll($))
    return started
  })

  on('command.run', { command: 'vox' }, async ($, e) => {
    const arg = e.args.trim().toLowerCase()
    if (arg === 'footer' || arg === 'band') {
      await setPlace($, arg)
      return { text: arg === 'footer' ? 'Voice controls moved to the footer.' : 'Voice controls moved above the prompt.' }
    }
    if (arg === 'close') {
      await closePane($)
      return { text: 'Voice pane closed.' }
    }
    if (arg === 'talk') {
      await talk($)
      return { text: 'Listening. /vox done to finish.' }
    }
    if (arg === 'done') {
      await finish($)
      return { text: 'Done listening.' }
    }
    if (arg === 'stop') {
      await stop($)
      return { text: 'Stopped.' }
    }
    if (arg === 'read') {
      const said = await read($, lastAnswer)
      if (!said) return { text: 'No reply to read yet.' }
      await say($, said, 'read')
      return { text: 'Reading the last reply.' }
    }
    const why = await openPane($)
    return { text: why === null ? 'Voice pane opened.' : `The Voice pane didn't open: ${why}` }
  }).catch(($, e, next) => next(e))

  // Tell voxd this is the session in use, so the global shortcut's transcript lands here.
  on('prompt.submit', async ($, e, next) => {
    const v = await read($, view)
    if (v.connected) void call($, 'POST', '/session', { session })
    return next(e)
  }).catch(($, e, next) => next(e))

  on('turn.complete', async ($, e, next) => {
    const done = await next(e)
    if (e.agentId === undefined && e.reason === 'answer' && e.answer.trim()) {
      await update($, lastAnswer, () => e.answer)
      const v = await read($, view)
      const s = (v.settings ?? ((await $.store.get('settings')) as Settings | undefined)) || null
      if (s?.read_aloud === 'all') await say($, e.answer, 'reply')
    }
    return done
  })

  on('ui.close', { id: PANE }, async ($, e, next) => {
    const closed = await next(e)
    await update($, isOpen, () => false)
    return closed
  }).catch(($, e, next) => next(e))

  on('tool.call', { tool: 'mcp__clawed-voice__voice_info' }, async ($, e) => {
    const press = String((e as { press?: unknown }).press ?? '')
    const actions: Record<string, () => Promise<unknown>> = {
      talk: () => talk($), done: () => finish($), cancel: () => cancel($), stop: () => stop($),
      pane: () => togglePane($),
      read: async () => say($, await read($, lastAnswer), 'read'),
    }
    if (actions[press]) await actions[press]()
    await $.clock.sleep(300)
    return {
      result: JSON.stringify(
        { session, sock, reading, view: await read($, view), isOpen: await read($, isOpen), panes: await $.ui.panes(), trail },
        null,
        1,
      ),
    }
  }).catch(($, e, next) => next(e))

  // The scroll and focus log (trail, above): each hook passes the event on unchanged.
  on('ui.scroll', { component: 'Pane', requestId: PANE }, async ($, e, next) => {
    const r = await next(e)
    await note($, `scroll ${e.origin.kind} by ${e.by} to ${e.offset} (rows ${e.bodyRows} of ${e.contentRows}): ${r.deny ?? 'moved'}`)
    return r
  }).catch(($, e, next) => next(e))
  on('ui.focus', { component: 'Pane', requestId: PANE }, async ($, e, next) => {
    const r = await next(e)
    await note($, `focus ${e.origin.kind} ${e.element ?? '(none)'}: ${r.deny ?? 'moved'}`)
    return r
  }).catch(($, e, next) => next(e))

  // With the controls in the footer: ◉ and ♪ after whatever else the chip holds. Glyph labels
  // only: the desktop draws a Button's label and the chip is at most 24ch wide.
  on('ui.render', { component: 'SessionMode' }, async ($, e, next) => {
    if ((await read($, place)) !== 'footer') return next(e)
    const beneath = await next(e)
    const v = await read($, view)
    const open = await read($, isOpen)
    const { Box, Button } = $.ui.resolve(e)
    const speaking = v.state === 'speaking'
    const listening = v.state === 'listening'
    return (
      <Box flexDirection="row">
        {beneath}
        <Button
          key="voice-talk"
          label={speaking ? '■' : '◉'}
          plain
          dimColor={!speaking && !listening}
          onPress={() => (speaking ? stop($) : listening ? finish($) : talk($))}
        />
        <Button key="voice-pane" label="♪" plain dimColor={!open} onPress={() => togglePane($)} />
      </Box>
    )
  })

  // The band, above the other mods' rows: one row while Claude speaks or you dictate, and with
  // the controls placed here, a slim row of them the rest of the time. The buttons come right
  // after the label, so they stay put while the sentence or transcript beside them changes.
  on('ui.render', { component: 'AbovePrompt' }, async ($, e, next) => {
    const below = await next(e)
    const v = await read($, view)
    if (e.props.hasSurvey) return below
    const { Box, Button, Text } = $.ui.resolve(e)
    if (v.state !== 'speaking' && v.state !== 'listening') {
      if ((await read($, place)) !== 'band') return below
      const open = await read($, isOpen)
      const answer = await read($, lastAnswer)
      // Speak it at the left edge, Voice in the middle, Talk at the right edge (chosen
      // 2026-12-03): three equal columns of the band's width in cells, which the surface gives
      // again whenever the window or its zoom changes.
      const columns = e.props.bodyColumns
      const third = Math.max(1, Math.floor(columns / 3))
      return (
        <Box flexDirection="column">
          <Box flexDirection="row" width={columns}>
            <Box flexDirection="row" width={third} justifyContent="flex-start">
              <Text color={answer ? 'claude' : 'inactive'}>▶ </Text>
              <Button key="voice-band-read" label="Speak it" plain dimColor onPress={() => say($, answer, 'read')} />
            </Box>
            <Box flexDirection="row" width={columns - 2 * third} justifyContent="center">
              <Text color={open ? 'claude' : 'inactive'}>♪ </Text>
              <Button key="voice-band-pane" label="Voice" plain dimColor={!open} onPress={() => togglePane($)} />
            </Box>
            <Box flexDirection="row" width={third} justifyContent="flex-end">
              <Text color="claude">◉ </Text>
              <Button key="voice-band-talk" label="Talk" plain dimColor onPress={() => talk($)} />
            </Box>
          </Box>
          {below}
        </Box>
      )
    }
    const row =
      v.state === 'speaking' ? (
        <Box flexDirection="row" width={e.props.bodyColumns} columnGap={1} overflow="hidden">
          <Box flexShrink={0} flexDirection="row">
            <Text color="claude">♪ </Text>
            <Text dimColor>{v.paused ? 'paused' : v.count > 1 ? `${v.index + 1}/${v.count}` : 'speaking'}</Text>
          </Box>
          <Box flexShrink={0} flexDirection="row" columnGap={1} alignItems="center">
            <Box backgroundColor="claude" paddingX={1}>
              <Button key="voice-band-stop" label="Stop" plain onPress={() => stop($)} />
            </Box>
            <Box paddingX={1}>
              <Button key="voice-band-pause" label={v.paused ? 'Resume' : 'Pause'} plain onPress={() => pauseOrResume($, v.paused)} />
            </Box>
            {/* voxd stops speaking when a take starts, so this cuts Claude off and listens */}
            <Box paddingX={1}>
              <Button key="voice-band-barge" label="Talk" plain dimColor onPress={() => talk($)} />
            </Box>
          </Box>
          <Box flexShrink={1} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end">{v.sentence ?? ''}</Text>
          </Box>
        </Box>
      ) : (
        <Box flexDirection="row" width={e.props.bodyColumns} columnGap={1} overflow="hidden">
          <Box flexShrink={0} flexDirection="row">
            <Text color="error">● </Text>
            <Text dimColor>listening</Text>
          </Box>
          <Box flexShrink={0} flexDirection="row" columnGap={1} alignItems="center">
            <Box backgroundColor="claude" paddingX={1}>
              <Button key="voice-band-done" label="Done" plain onPress={() => finish($)} />
            </Box>
            <Box paddingX={1}>
              <Button key="voice-band-cancel" label="Cancel" plain dimColor onPress={() => cancel($)} />
            </Box>
          </Box>
          <Box flexShrink={1} minWidth={0} overflow="hidden">
            <Text italic={!v.partial} dimColor={!v.partial} wrap="truncate-start">
              {v.partial || 'say something'}
            </Text>
          </Box>
        </Box>
      )
    return (
      <Box flexDirection="column">
        {row}
        {below}
      </Box>
    )
  })

  on('ui.render', { component: 'Pane', requestId: PANE }, async ($, e) => {
    const v = await read($, view)
    const text = await read($, trial)
    const answer = await read($, lastAnswer)
    const where = await read($, place)
    const word = await read($, lexWord)
    const sayIt = await read($, lexSay)
    const note = await read($, lexNote)
    const at = `${e.props.scroll.offset} of ${e.props.scroll.bodyRows}`
    if (at !== lastOffset) {
      lastOffset = at
      void noteRender($, at)
    }
    const lk = await read($, look)
    await read($, drawn) // a new drawing redraws the pane
    // exactly the layers, so a frame is never dropped and brought back (it would start over)
    const pictures = layers.length ? layers : [quiet(lk).source]
    const els = $.ui.resolve(e)
    const { Box, Button, Text } = els
    const s = v.settings
    // A label column, then the control in a column of its own that wraps inside itself, with
    // its note under it, so every row lines up however wide its chips are.
    const row = (label: string, control: unknown, note?: string) => (
      <Box flexDirection="row" columnGap={1} alignItems="flex-start" marginBottom={0.5}>
        <Box width={17} flexShrink={0}>
          <Text>{label}</Text>
        </Box>
        <Box flexDirection="column" flexShrink={1} minWidth={0}>
          {control as any}
          {note && (
            <Box paddingX={1}>
              <Text dimColor wrap="wrap">
                {note}
              </Text>
            </Box>
          )}
        </Box>
      </Box>
    )
    const heading = (t: string) => (
      <Box marginTop={1}>
        <Text bold color="claude">
          {t}
        </Text>
      </Box>
    )
    // The desktop draws Buttons and Selects as its own neutral controls and drops any color
    // given to what's inside a Button; a Box's background keeps it (probed 2026-11-29). So a
    // choice is a row of plain Buttons, the current one on the theme's orange.
    const chip = (key: string, label: string, isOn: boolean, press: () => unknown) =>
      isOn ? (
        <Box key={`${key}-box`} backgroundColor="claude" paddingX={1}>
          <Button key={key} plain label={label} onPress={() => undefined} />
        </Box>
      ) : (
        <Box key={`${key}-box`} paddingX={1}>
          <Button key={key} plain dimColor label={label} onPress={press} />
        </Box>
      )
    const chips = (key: string, options: { value: string; label: string }[], current: string, pick: (x: string) => unknown) => (
      <Box flexDirection="row" flexWrap="wrap" flexShrink={1} minWidth={0}>
        {options.map(o => chip(`${key}-${o.value}`, o.label, o.value === current, () => pick(o.value)))}
      </Box>
    )
    const onOff = (key: 'softness_low' | 'brightness' | 'air') =>
      s &&
      chips(
        `voice-${key}`,
        [
          { value: 'on', label: 'On' },
          { value: 'off', label: 'Off' },
        ],
        s[key] ? 'on' : 'off',
        x => change($, { [key]: x === 'on' }),
      )

    const state =
      v.state === 'off'
        ? 'not running'
        : !v.ready.voice
          ? 'loading the voice'
          : v.state === 'speaking'
            ? `speaking ${v.index + 1}/${v.count}`
            : v.state

    const status = (
      <Box flexDirection="column">
        <Box flexDirection="row" columnGap={2} flexWrap="wrap">
          <Text color={v.state === 'off' ? 'inactive' : v.ready.voice ? 'success' : 'warning'}>●</Text>
          <Text>{`voxd: ${state}`}</Text>
          {v.state !== 'off' && (
            <Text dimColor>{`voice ${v.ready.voice ? 'ready' : 'loading'} · dictation ${v.ready.stt ? 'ready' : 'loading'}`}</Text>
          )}
          <Button key="voice-refresh" label={v.state === 'off' ? 'Start' : 'Refresh'} plain dimColor onPress={() => refresh($)} />
        </Box>
        {v.error && (
          <Text color="error" wrap="wrap">
            {v.error}
          </Text>
        )}
      </Box>
    )

    // The visualizer, on top, and the sentence being said under it.
    const said = v.state === 'speaking' ? v.sentence ?? '' : v.lastSentence
    // The alt is fixed: it becomes the frame's title, and a frame whose title changes is a new
    // frame, which would start its animation over.
    const ring = (px: number) =>
      'Svg' in els && (
        <Box position="relative">
          {pictures.length > 1 && (
            <Box position="absolute" top={0} left={0}>
              <els.Svg source={pictures[0]!} alt="Claude's voice" width={px} height={px} isInteractive />
            </Box>
          )}
          <Box position="relative">
            <els.Svg source={pictures[pictures.length - 1]!} alt="Claude's voice" width={px} height={px} isInteractive />
          </Box>
        </Box>
      )
    const visual = (
      <Box flexDirection="column" alignItems="center" rowGap={0} marginBottom={1}>
        {ring(240)}
        {said && (
          <Text wrap="wrap" dimColor={v.state !== 'speaking'}>
            {said}
          </Text>
        )}
      </Box>
    )

    // Minimized to a widget on the desktop: the ring and what she's saying, nothing to press,
    // since clicks may not reach a widget (the Pane props' doc, 2.1.335).
    if (e.props.placement === 'widget') {
      return (
        <Box flexDirection="column" alignItems="center">
          {ring(WIDGET_PX)}
          {v.state === 'speaking' && said && <Text wrap="wrap">{said}</Text>}
        </Box>
      )
    }

    if (!s) {
      return (
        <Box flexDirection="column" rowGap={1}>
          {visual}
          {status}
          <Text dimColor wrap="wrap">
            The settings show once voxd answers. Start loads the voice (about half a minute the first time, then it
            stays loaded until 30 minutes go by with nothing said).
          </Text>
        </Box>
      )
    }

    // The phone app draws no Input yet: there the pane is the status and buttons.
    if (!('Input' in els)) {
      return (
        <Box flexDirection="column" rowGap={1}>
          {visual}
          {status}
          <Box flexDirection="row" columnGap={2} flexWrap="wrap">
            <Button key="voice-read-last" label="Read the last reply" dimColor={!answer} onPress={() => say($, answer, 'read')} />
            <Button key="voice-stop" label="Stop" dimColor={v.state !== 'speaking'} onPress={() => stop($)} />
          </Box>
          <Text dimColor wrap="wrap">
            The voice's settings are in the Voice pane on the computer.
          </Text>
        </Box>
      )
    }
    const { Input } = els

    const sysMic = v.sources.find(src => src.isDefault)
    const mics: { value: string; label: string }[] = [
      { value: 'default', label: sysMic ? `System default (${sysMic.name})` : 'System default' },
      ...v.sources.map(src => ({ value: src.id, label: src.name })),
    ]
    if (!mics.some(m => m.value === s.mic)) mics.push({ value: s.mic, label: s.mic })

    const def = (isDefault: boolean) => (isDefault ? ' (default)' : '')
    const pct = (x: number) => `${Math.round(x * 100)}%`
    const rateStep = (by: number) => {
      const next = +(s.rate + by).toFixed(2)
      return next >= 0.75 - 1e-9 && next <= 1.25 + 1e-9 ? () => change($, { rate: next }) : null
    }
    const down = rateStep(-0.05)
    const up = rateStep(0.05)
    const rate = (
      <Box flexDirection="row" alignItems="center">
        <Box paddingX={1}>
          <Button key="voice-rate-down" plain dimColor label="−" onPress={() => down?.()} />
        </Box>
        <Box backgroundColor="claude" paddingX={1}>
          <Text>{`${num(s.rate)}×${def(Math.abs(s.rate - 1) < 1e-9)}`}</Text>
        </Box>
        <Box paddingX={1}>
          <Button key="voice-rate-up" plain dimColor label="+" onPress={() => up?.()} />
        </Box>
      </Box>
    )

    return (
      <Box flexDirection="column" rowGap={0}>
        {visual}
        {status}

        {heading('Reading aloud')}
        {row(
          'Read aloud',
          chips(
            'voice-read-aloud',
            [
              { value: 'off', label: 'Off' },
              { value: 'speak', label: 'When Claude calls speak' },
              { value: 'all', label: 'Every reply' },
            ],
            s.read_aloud,
            x => change($, { read_aloud: x as Settings['read_aloud'] }),
          ),
        )}
        {row(
          'Last reply',
          <Box paddingX={1}>
            <Button key="voice-read-last" label="Read it aloud" plain dimColor={!answer} onPress={() => say($, answer, 'read')} />
          </Box>,
        )}

        {heading('Controls')}
        {row(
          'Talk and Voice',
          chips(
            'voice-place',
            [
              { value: 'band', label: 'A row above the prompt' },
              { value: 'footer', label: 'In the footer, as ◉ ♪' },
            ],
            where,
            x => setPlace($, x as Place),
          ),
          'the footer is shared with usage-bar and diffs-pane',
        )}
        {row(
          'Visualizer',
          chips(
            'voice-look',
            [
              { value: 'spikes', label: `Spikes${def(true)}` },
              { value: 'spectrum', label: 'Spectrum' },
            ],
            lk,
            x => setLook($, x as Look),
          ),
          lk === 'spikes' ? 'the low end\'s loudness running around the ring' : '60 bands, low to high clockwise from the top',
        )}

        {heading('Voice')}
        {row('Rate', rate)}
        {row(
          'Pitch',
          chips(
            'voice-pitch',
            range(-5, 2, 1).map(x => ({ value: String(x), label: `${x < 0 ? '−' : x > 0 ? '+' : ''}${Math.abs(x)}${def(x === -2)}` })),
            String(s.pitch),
            x => change($, { pitch: Number(x) }),
          ),
          'semitones; 0 is her own pitch',
        )}
        {row(
          'GLaDOS pass',
          chips(
            'voice-glados',
            range(0, 1, 0.25).map(x => ({ value: num(x), label: `${x === 0 ? 'Off' : x === 1 ? 'Full' : pct(x)}${def(x === 1)}` })),
            num(s.glados),
            x => change($, { glados: Number(x) }),
          ),
          'pitch held on her notes',
        )}
        {row(
          'Softness',
          chips(
            'voice-softness',
            range(0, 1, 0.25).map(x => ({ value: num(x), label: `${x === 0 ? 'Off' : pct(x)}${def(x === 0.5)}` })),
            num(s.softness),
            x => change($, { softness: Number(x) }),
          ),
          'a softer voice blended in',
        )}
        {row('Lower softness', onOff('softness_low'), '7 semitones down')}
        {row('Brightness', onOff('brightness'), 'a brighter EQ')}
        {row('Air', onOff('air'), "Kokoro's band above 7 kHz")}
        {row(
          '',
          <Box paddingX={1}>
            <Button key="voice-reset" label="Reset to the defaults" plain dimColor onPress={() => change($, PICKED)} />
          </Box>,
        )}

        {heading('Try it')}
        <Input
          key="voice-trial"
          value={text}
          rows={2}
          submitLabel="Say it"
          onInput={x => update($, trial, () => x)}
          onSubmit={x => say($, x, 'test')}
        />
        <Box flexDirection="row" columnGap={2} flexWrap="wrap">
          <Button key="voice-stop" label="Stop" plain dimColor={v.state !== 'speaking'} onPress={() => stop($)} />
          <Button key="voice-sample" label="Sample text" plain dimColor onPress={() => update($, trial, () => SAMPLE)} />
        </Box>
        <Text dimColor wrap="wrap">
          {'[i]word[/i] stresses a word: longer, a little higher and louder. [p1] [p2] [p3] pause about a quarter, half and most of a second.'}
        </Text>

        {heading('Your words')}
        <Text dimColor wrap="wrap">
          Teach the voice a word: how you'd spell it out loud, the stressed part in capitals (sis-temm-DEE), or
          letters to spell it. Saved to your own lexicon, never shipped.
        </Text>
        <Box flexDirection="row" columnGap={1} flexWrap="wrap">
          <Box width={20} flexShrink={0}>
            <Input
              key="voice-lex-word"
              value={word}
              placeholder="word"
              onInput={x => update($, lexWord, () => x)}
              onSubmit={x => update($, lexWord, () => x)}
            />
          </Box>
          <Box flexGrow={1} minWidth={20}>
            <Input
              key="voice-lex-say"
              value={sayIt}
              placeholder="say it like"
              submitLabel="Save"
              onInput={x => update($, lexSay, () => x)}
              onSubmit={x => teach($, word, x)}
            />
          </Box>
        </Box>
        {note && (
          <Box flexDirection="row" columnGap={2} flexWrap="wrap">
            <Text dimColor wrap="wrap">
              {note}
            </Text>
            {word.trim() && (
              <Button key="voice-lex-hear" label="Hear it" plain dimColor onPress={() => say($, word.trim(), 'test')} />
            )}
            {word.trim() && note.startsWith('Saved') && (
              <Button
                key="voice-lex-undo"
                label="Undo"
                plain
                dimColor
                onPress={async () => {
                  await call($, 'POST', '/lexicon', { word: word.trim(), remove: true })
                  await update($, lexNote, () => `Took ${word.trim()} out of your lexicon.`)
                }}
              />
            )}
          </Box>
        )}

        {heading('Dictation')}
        {row('Microphone', chips('voice-mic', mics, s.mic, x => change($, { mic: x })))}
        {row(
          'After dictation',
          chips(
            'voice-after',
            [
              { value: 'fill', label: 'Put it in the prompt to check' },
              { value: 'send', label: 'Send it' },
            ],
            s.after,
            x => change($, { after: x as Settings['after'] }),
          ),
        )}
        <Text dimColor wrap="wrap">
          ◉ Talk starts and ends a take; Done and Cancel show above the prompt while you talk. For a global shortcut,
          bind voxctl toggle (src/clawed_voice/service/voxctl.py) in System Settings.
        </Text>
      </Box>
    )
  })
}
