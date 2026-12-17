// The clawed-voice mod against a pretend voxd: every request is answered here (http.fetch), the
// event stream is a list of lines (process.spawn), and the socket path comes from process.run.
// Each check has a negative control.
import { expect, test } from 'claude-code/testing'

// the test runner has it; the mod's own types carry no DOM or Node
declare function setTimeout(fn: (value?: unknown) => void, ms: number): unknown
import { drawing, echoTimes, pieces, quiet, spectrumPlan, spikeHeight, spikePlan, type Segment } from '../hooks/visualizer'

const SETTINGS = {
  rate: 1.0, pitch: -2, glados: 1.0, softness: 0.5, softness_low: true, brightness: true, air: true,
  read_aloud: 'speak', talk: 'tap', after: 'fill', mic: 'default',
}
const IDLE = { state: 'idle', speaking: null, listening: false, partial: '', settings: SETTINGS, ready: { voice: true, stt: true }, queue: 0 }

type Req = { method: string; path: string; body: any }

// Wires the pretend voxd into `on`; returns the requests it saw. `answers` maps "METHOD /path"
// to a body or a function of the request body; `lines` are the event stream's lines.
type Opts = {
  answers?: Record<string, unknown>
  extra?: unknown[] | ((seen: Req[]) => unknown[])
  settings?: Record<string, unknown>
  stored?: Record<string, unknown>
}
const FOOTER = { place: 'footer' }

function voxd(on: any, { answers = {}, extra = [], settings = {}, stored = {} }: Opts = {}) {
  const seen: Req[] = []
  // like voxd, it keeps its settings, and each new stream starts with hello and the status
  const cur: Record<string, unknown> = { ...SETTINGS, ...settings }
  // systemctl says voxd is up, so the stream ending after its lines keeps what it said
  on('process.run', (_: unknown, e: any) => ({
    value: { exitCode: 0, stdout: e.argv[0] === 'systemctl' ? 'active\n' : '/run/user/1000/clawed-voice/voxd.sock\n', stderr: '' },
  }))
  on('process.spawn', async function* () {
    const more = typeof extra === 'function' ? extra(seen) : extra
    for (const line of [{ type: 'hello', status: { ...IDLE, settings: { ...cur } } }, ...more]) {
      yield { stream: 'stdout', text: JSON.stringify(line) + '\n' }
    }
    return { value: { code: 0, signal: null } }
  })
  on('http.fetch', async (_: unknown, e: any) => {
    const path = new URL(e.url).pathname
    const init = e.init
    const body = init?.body ? JSON.parse(init.body) : undefined
    seen.push({ method: init?.method ?? 'GET', path, body })
    const key = `${init?.method ?? 'GET'} ${path}`
    if (key === 'POST /settings') Object.assign(cur, body)
    const fallback: Record<string, unknown> = { 'GET /status': { ...IDLE, settings: { ...cur } }, 'GET /devices': { sources: [] }, 'POST /settings': { ...cur } }
    const a = key in answers ? answers[key] : fallback[key] ?? { ok: true }
    const out = await (typeof a === 'function' ? a(body) : a)
    return { value: { status: 200, ok: true, headers: {}, text: JSON.stringify(out) } }
  })
  on('session.start', (_: unknown, e: any) => ({ cwd: e.cwd }))
  on('session.id', () => ({ value: 's' }))
  const store = new Map<string, unknown>(Object.entries(stored))
  on('store.get', (_: unknown, e: any) => ({ value: store.get(e.key ?? e) }))
  on('store.set', (_: unknown, e: any) => {
    store.set(e.key, e.value)
    seen.push({ method: 'STORE', path: e.key, body: e.value })
    return { value: undefined }
  })
  on('clock.now', () => ({ value: 1_000_000 }))
  on('command.register', () => ({ value: { command: 'vox' } }))
  on('tool.register', () => ({ value: { tool: 'voice_info' } }))
  // the engine's pane list: an open shows the pane's tab, a close drops it
  const panes = new Map<string, { id: string; title: string; isShown: boolean; isFocused: boolean; isPlaced: boolean }>()
  on('ui.open', (_: unknown, e: any) => {
    seen.push({ method: 'OPEN', path: e.id, body: e })
    panes.set(e.id, { id: e.id, title: e.title ?? e.id, isShown: true, isFocused: false, isPlaced: true })
    return { value: { isPlaced: true } }
  })
  on('ui.close', (_: unknown, e: any) => {
    seen.push({ method: 'CLOSE', path: e.id, body: e })
    panes.delete(e.id)
    return { value: undefined }
  })
  on('ui.panes', () => ({ value: [...panes.values()] }))
  return Object.assign(seen, { panes })
}

const site = (surface: 'desktop' | 'terminal', component: string, props: Record<string, unknown>, requestId?: string) => ({
  plugin: 'clawed-voice', surface, component, props, ...(requestId ? { requestId } : {}),
}) as any

const SCROLL = { offset: 0, bodyRows: 20 }
const BAND = { hasSurvey: false, isCollapsed: false, isWorking: false, maxRows: 10, bodyColumns: 80, scroll: SCROLL, view: {} }
const PANE_PROPS = { title: 'Voice', isFocused: false, bodyColumns: 60, placement: 'dock', scroll: { offset: 0, bodyRows: 60 }, view: {} }

for (const surface of ['desktop', 'terminal'] as const) {
  test(`${surface}: the footer buttons sit after the other mods' and open the pane`, async ($, on) => {
    voxd(on, { stored: FOOTER })
    // what other mods put in the chip, standing for usage-bar and diffs-pane
    on('ui.render', ($: any, e: any) => {
      const { Text } = $.ui.resolve(e)
      return <Text>OTHER</Text>
    })
    await $.session.start({ cwd: '/', surface, isInteractive: true })
    const ui = await $.ui.mount(site(surface, 'SessionMode', { modes: [] }))
    expect((await ui.find({ type: 'Text', text: /OTHER/ }))?.text).toBe('OTHER')
    const pane = await ui.find({ type: 'Button', key: 'voice-pane' })
    // negative control: the pane button is dim while the pane is closed
    expect(pane?.props.dimColor).toBe(true)
    await ui.press({ key: 'voice-pane' })
    expect((await ui.find({ type: 'Button', key: 'voice-pane' }))?.props.dimColor).toBe(false)
    expect((await ui.find({ type: 'Button', key: 'voice-talk' }))?.props.label).toBe('◉')
    await ui.unmount()
  })

  test(`${surface}: the band shows the sentence while speaking, nothing when idle`, async ($, on) => {
    const seen = voxd(on, { extra: [{ type: 'speaking', id: 'a', index: 1, count: 3, sentence: 'the second one' }], stored: FOOTER })
    await $.session.start({ cwd: '/', surface, isInteractive: true })
    const chip = await $.ui.mount(site(surface, 'SessionMode', { modes: [] }))
    await chip.press({ key: 'voice-pane' })            // any request starts the event stream
    const band = await $.ui.mount(site(surface, 'AbovePrompt', BAND))
    expect((await band.find({ type: 'Text', text: /second one/ }))?.text).toBe('the second one')
    expect((await band.find({ type: 'Text', text: /2\/3/ }))?.text).toBe('2/3')
    expect(await band.find({ type: 'Button', key: 'voice-band-stop' })).toBeTruthy()
    expect((await chip.find({ type: 'Button', key: 'voice-talk' }))?.props.label).toBe('■')
    // Talk while she speaks starts a take (voxd stops the speech itself)
    await band.press({ key: 'voice-band-barge' })
    expect(seen.map(r => r.path)).toContain('/listen/start')
    await band.unmount()
    await chip.unmount()
  })

  test(`${surface}: idle with the controls in the footer, the band is left to the other mods`, async ($, on) => {
    voxd(on, { stored: FOOTER })
    on('ui.render', ($: any, e: any) => {
      const { Text } = $.ui.resolve(e)
      return <Text>BELOW</Text>
    })
    await $.session.start({ cwd: '/', surface, isInteractive: true })
    const band = await $.ui.mount(site(surface, 'AbovePrompt', BAND))
    expect((await band.find({ type: 'Text', text: /BELOW/ }))?.text).toBe('BELOW')
    expect(await band.find({ type: 'Button', key: 'voice-band-stop' })).toBeFalsy()
    expect(await band.find({ type: 'Button', key: 'voice-band-done' })).toBeFalsy()
    expect(await band.find({ type: 'Button', key: 'voice-band-talk' })).toBeFalsy()
    await band.unmount()
  })

  test(`${surface}: by default the controls are a band row, and the footer is left alone`, async ($, on) => {
    voxd(on)
    on('ui.render', ($: any, e: any) => {
      const { Text } = $.ui.resolve(e)
      return <Text>OTHER</Text>
    })
    await $.session.start({ cwd: '/', surface, isInteractive: true })
    const chip = await $.ui.mount(site(surface, 'SessionMode', { modes: [] }))
    expect((await chip.find({ type: 'Text', text: /OTHER/ }))?.text).toBe('OTHER')
    expect(await chip.find({ type: 'Button', key: 'voice-talk' })).toBeFalsy()
    const band = await $.ui.mount(site(surface, 'AbovePrompt', BAND))
    expect(await band.find({ type: 'Button', key: 'voice-band-talk' })).toBeTruthy()
    // Speak it at the left, Voice in the middle, Talk at the right: three columns of the band's width
    const keys = (await band.findAll({ type: 'Button' })).map(b => b.props.key)
    expect(keys.filter(k => String(k).startsWith('voice-band-'))).toEqual(['voice-band-read', 'voice-band-pane', 'voice-band-talk'])
    const boxes = (await band.findAll({ type: 'Box' })).map(b => b.props)
    expect(boxes.filter(p => p.justifyContent).map(p => [p.justifyContent, p.width])).toEqual([
      ['flex-start', 26], ['center', 28], ['flex-end', 26], // BAND's 80 columns
    ])
    // negative control: the pane button is dim until the pane opens
    expect((await band.find({ type: 'Button', key: 'voice-band-pane' }))?.props.dimColor).toBe(true)
    await band.press({ key: 'voice-band-pane' })
    expect((await band.find({ type: 'Button', key: 'voice-band-pane' }))?.props.dimColor).toBe(false)
    expect((await band.find({ type: 'Text', text: /OTHER/ }))?.text).toBe('OTHER')
    await band.unmount()
    await chip.unmount()
  })
}

test('dictation: ◉ starts a take, ◉ again ends it and the words go into the prompt', async ($, on) => {
  // listening only once a take was started, as voxd would say
  const seen = voxd(on, {
    answers: { 'POST /listen/stop': { text: 'fix the flaky test' } },
    extra: reqs =>
      reqs.some(r => r.path === '/listen/start') && !reqs.some(r => r.path === '/listen/stop')
        ? [{ type: 'listening', session: 's' }, { type: 'partial', text: 'fix the' }]
        : [],
    stored: FOOTER,
  })
  const filled: any[] = []
  on('prompt.read', () => ({ value: { text: 'Please', cursor: 6 } }))
  on('prompt.fill', (_: unknown, e: any) => {
    filled.push(e)
    return { isFilled: true }
  })
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const chip = await $.ui.mount(site('desktop', 'SessionMode', { modes: [] }))
  await chip.press({ key: 'voice-talk' })
  expect(seen.map(r => `${r.method} ${r.path}`)).toContain('POST /listen/start')
  // negative control: nothing is filled while the take runs
  expect(filled.length).toBe(0)
  const band = await $.ui.mount(site('desktop', 'AbovePrompt', BAND))
  expect((await band.find({ type: 'Text', text: /fix the/ }))?.text).toBe('fix the')
  await chip.press({ key: 'voice-talk' })
  expect(seen.map(r => `${r.method} ${r.path}`)).toContain('POST /listen/stop')
  expect(filled).toEqual([expect.objectContaining({ text: ' fix the flaky test', mode: 'insert' })])
  await band.unmount()
  await chip.unmount()
})

test('the pane changes settings through voxd, its chips and the rate stepper', async ($, on) => {
  const seen = voxd(on, { stored: FOOTER })
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const chip = await $.ui.mount(site('desktop', 'SessionMode', { modes: [] }))
  await chip.press({ key: 'voice-pane' })
  const pane = await $.ui.mount(site('desktop', 'Pane', PANE_PROPS, 'clawed-voice'))
  const posts = () => seen.filter(r => r.path === '/settings').map(r => r.body)
  expect((await pane.find({ type: 'Text', text: /×/ }))?.text).toBe('1.00× (default)')
  // negative controls: nothing is sent until a control is pressed, and the current chip sends nothing
  expect(posts().length).toBe(0)
  await pane.press({ key: 'voice-brightness-on' })
  expect(posts().length).toBe(0)
  await pane.press({ key: 'voice-rate-down' })
  expect(posts()).toEqual([{ rate: 0.95 }])
  expect((await pane.find({ type: 'Text', text: /×/ }))?.text).toBe('0.95×')
  await pane.press({ key: 'voice-brightness-off' })
  expect(posts()[1]).toEqual({ brightness: false })
  await pane.press({ key: 'voice-pitch--4' })
  expect(posts()[2]).toEqual({ pitch: -4 })
  await pane.unmount()
  await chip.unmount()
})

test('the defaults are marked "(default)", and nothing says "picked"', async ($, on) => {
  voxd(on, { stored: FOOTER })
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const chip = await $.ui.mount(site('desktop', 'SessionMode', { modes: [] }))
  await chip.press({ key: 'voice-pane' })
  const pane = await $.ui.mount(site('desktop', 'Pane', PANE_PROPS, 'clawed-voice'))
  expect((await pane.find({ type: 'Button', key: 'voice-pitch--2' }))?.props.label).toBe('−2 (default)')
  expect((await pane.find({ type: 'Button', key: 'voice-glados-1.00' }))?.props.label).toBe('Full (default)')
  expect((await pane.find({ type: 'Button', key: 'voice-softness-0.50' }))?.props.label).toBe('50% (default)')
  // negative control: an option that isn't the default carries no mark
  expect((await pane.find({ type: 'Button', key: 'voice-pitch--1' }))?.props.label).toBe('−1')
  expect(await pane.find({ type: 'Button', text: /picked/ })).toBeFalsy()
  expect(await pane.find({ type: 'Text', text: /picked/ })).toBeFalsy()
  await pane.unmount()
  await chip.unmount()
})

test('the pane\'s sections run Reading aloud, Controls, Voice, Try it, Your words, Dictation', async ($, on) => {
  voxd(on, { stored: FOOTER })
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const chip = await $.ui.mount(site('desktop', 'SessionMode', { modes: [] }))
  await chip.press({ key: 'voice-pane' })
  const pane = await $.ui.mount(site('desktop', 'Pane', PANE_PROPS, 'clawed-voice'))
  const headings = (await pane.findAll({ type: 'Text' }))
    .filter(t => t.props.bold === true && t.props.color === 'claude')
    .map(t => t.text)
  expect(headings).toEqual(['Reading aloud', 'Controls', 'Voice', 'Try it', 'Your words', 'Dictation'])
  await pane.unmount()
  await chip.unmount()
})

test('minimized to a widget, the pane is a small ring and the sentence, with nothing to press', async ($, on) => {
  voxd(on, { extra: [{ type: 'speaking', id: 'a', index: 0, count: 1, sentence: 'a short one' }], stored: FOOTER })
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const chip = await $.ui.mount(site('desktop', 'SessionMode', { modes: [] }))
  await chip.press({ key: 'voice-pane' })
  const widget = await $.ui.mount(site('desktop', 'Pane', { ...PANE_PROPS, placement: 'widget', anchoredEdges: ['bottom', 'right'] }, 'clawed-voice'))
  expect((await widget.find({ type: 'Svg' }))?.props.width).toBe(120)
  expect((await widget.find({ type: 'Text', text: /short one/ }))?.text).toBe('a short one')
  expect(await widget.findAll({ type: 'Button' })).toHaveLength(0)
  expect(await widget.find({ type: 'Text', text: /Reading aloud/ })).toBeFalsy()
  await widget.unmount()
  // negative control: docked, the same pane has the big ring, its buttons and its settings
  const docked = await $.ui.mount(site('desktop', 'Pane', PANE_PROPS, 'clawed-voice'))
  expect((await docked.find({ type: 'Svg' }))?.props.width).toBe(240)
  expect((await docked.findAll({ type: 'Button' })).length).toBeGreaterThan(10)
  expect((await docked.find({ type: 'Text', text: /Reading aloud/ }))?.text).toBe('Reading aloud')
  await docked.unmount()
  await chip.unmount()
})

test('the Voice button opens the pane full then docked, and closes it only while its tab is shown', async ($, on) => {
  const seen = voxd(on)
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const band = await $.ui.mount(site('desktop', 'AbovePrompt', BAND))
  const opens = () => seen.filter(r => r.method === 'OPEN').map(r => r.body.placement ?? 'dock')
  const closes = () => seen.filter(r => r.method === 'CLOSE').length
  // full first, so the desktop brings its side panel up; then the ordinary seat at once
  await band.press({ key: 'voice-band-pane' })
  expect(opens()).toEqual(['full', 'dock'])
  // open behind another tab: a press brings it forward and closes nothing
  seen.panes.get('clawed-voice')!.isShown = false
  await band.press({ key: 'voice-band-pane' })
  expect(opens()).toEqual(['full', 'dock', 'full', 'dock'])
  expect(closes()).toBe(0)
  // negative control: its tab shown, a press closes it
  await band.press({ key: 'voice-band-pane' })
  expect(closes()).toBe(1)
  expect(opens()).toHaveLength(4)
  await band.unmount()
})

test('Speak it in the band reads the last reply, as a reply the person asked for', async ($, on) => {
  const seen = voxd(on)
  on('turn.complete', () => ({ text: '' }))
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const band = await $.ui.mount(site('desktop', 'AbovePrompt', BAND))
  // negative control: with no reply yet, Speak it sends nothing
  await band.press({ key: 'voice-band-read' })
  expect(seen.filter(r => r.path === '/speak').length).toBe(0)
  await $.turn.complete({ answer: 'Fixed the **flaky** test.', durationMs: 1, isAborted: false, turnId: 't', reason: 'answer' } as any)
  await band.press({ key: 'voice-band-read' })
  expect(seen.filter(r => r.path === '/speak').map(r => r.body)).toEqual([
    expect.objectContaining({ text: 'Fixed the **flaky** test.', source: 'read' }),
  ])
  await band.unmount()
})

test("Speak it returns at once, even while voxd holds /speak to load the voice", async ($, on) => {
  const never = () => new Promise(() => undefined)
  const seen = voxd(on, { answers: { 'POST /speak': never, 'POST /stop': never } })
  on('turn.complete', () => ({ text: '' }))
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const band = await $.ui.mount(site('desktop', 'AbovePrompt', BAND))
  await $.turn.complete({ answer: 'A long reply.', durationMs: 1, isAborted: false, turnId: 't', reason: 'answer' } as any)
  const within = (p: Promise<unknown>) =>
    Promise.race([p.then(() => 'returned'), new Promise(r => setTimeout(() => r('still waiting'), 1500))])
  expect(await within(band.press({ key: 'voice-band-read' }))).toBe('returned')
  expect(seen.filter(r => r.path === '/speak').length).toBe(1)
  // negative control: Stop does wait for its answer, and with none it's still waiting
  const pane = await $.ui.mount(site('desktop', 'Pane', PANE_PROPS, 'clawed-voice'))
  expect(await within(pane.press({ key: 'voice-stop' }))).toBe('still waiting')
})

for (const [mode, spoken] of [['all', true], ['speak', false]] as const) {
  test(`read aloud "${mode}": a finished reply is ${spoken ? '' : 'not '}sent to voxd`, async ($, on) => {
    const seen = voxd(on, { settings: { read_aloud: mode }, stored: FOOTER })
    on('turn.complete', () => ({ text: '' }))
    await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
    const chip = await $.ui.mount(site('desktop', 'SessionMode', { modes: [] }))
    await chip.press({ key: 'voice-pane' })
    await $.turn.complete({ answer: 'All **done**.', durationMs: 1, isAborted: false, turnId: 't', reason: 'answer' } as any)
    const speaks = seen.filter(r => r.path === '/speak')
    expect(speaks.length).toBe(spoken ? 1 : 0)
    if (spoken) expect(speaks[0]?.body).toEqual(expect.objectContaining({ text: 'All **done**.', source: 'reply' }))
    await chip.unmount()
  })
}

test('Your words: a word and its respelling go to voxd, and the pane says what it saved', async ($, on) => {
  const seen = voxd(on, {
    stored: FOOTER,
    answers: { 'POST /lexicon': (b: any) => ({ word: b.word, phones: 'V AA1 K S D IY0', say: 'VAHKS-dee' }) },
  })
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const chip = await $.ui.mount(site('desktop', 'SessionMode', { modes: [] }))
  await chip.press({ key: 'voice-pane' })
  const pane = await $.ui.mount(site('desktop', 'Pane', PANE_PROPS, 'clawed-voice'))
  // negative control: with no word typed, nothing goes to voxd and the pane says what's missing
  await (pane as any).input({ key: 'voice-lex-say', text: 'VOKS-dee' })
  expect(seen.filter(r => r.path === '/lexicon').length).toBe(0)
  expect((await pane.find({ type: 'Text', text: /Type the word/ }))).toBeTruthy()
  await (pane as any).input({ key: 'voice-lex-word', text: 'voxd', kind: 'change' })
  await (pane as any).input({ key: 'voice-lex-say', text: 'VOKS-dee' })
  expect(seen.filter(r => r.path === '/lexicon').map(r => r.body)).toEqual([{ word: 'voxd', say: 'VOKS-dee' }])
  expect((await pane.find({ type: 'Text', text: /Saved voxd as VAHKS-dee/ }))).toBeTruthy()
  await pane.unmount()
  await chip.unmount()
})

// A sentence of `seconds` whose loudness swings like speech (syllables about 5 a second) and whose
// spectrum has one band loud throughout and a second loud one moving across bands 20 to 29, as
// voxd would send it.
function speech(at: number, seconds: number, band = 10): Segment {
  const wave = Array.from({ length: Math.round(seconds * 100) }, (_, i) => Math.round(50 + 45 * Math.sin(i / 3.1) * Math.sin(i / 17)))
  const bands = Array.from({ length: Math.round(seconds * 20) }, (_, i) =>
    Array.from({ length: 60 }, (_, b) => (b === band || b === 20 + (i % 10) ? 90 : 5)),
  )
  return { at, seconds, wave, waveHz: 100, bands, bandsHz: 20 }
}
const heights = (plan: NonNullable<ReturnType<typeof spikePlan>>, t: number, ps = pieces()) => ps.map(p => spikeHeight(plan, p, t))

test('the visualizer draws a sentence as it plays and the still ring when quiet', async ($, on) => {
  const seg = speech(0, 1.2)
  const ev = { type: 'speaking', id: 'a', index: 0, count: 1, sentence: 'Hello there.', seconds: 1.2, wave: seg.wave, wave_hz: 100, bands: seg.bands, bands_hz: 20 }
  const seen = voxd(on, { stored: FOOTER, extra: [ev, { type: 'spoken', id: 'a' }] })
  await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
  const chip = await $.ui.mount(site('desktop', 'SessionMode', { modes: [] }))
  await chip.press({ key: 'voice-pane' })
  const pane = await $.ui.mount(site('desktop', 'Pane', PANE_PROPS, 'clawed-voice'))
  // the top drawing is the last one; under it, for a moment, the one it replaced (the still ring)
  const top = async () => String((await pane.findAll({ type: 'Svg' })).at(-1)?.props.source ?? '')
  const source = await top()
  expect(source).toContain('#D97757')
  expect(source).toContain('@keyframes w{')
  expect(source.match(/href="#T"/g)?.length).toBe(72) // 72 tips and 72 dips
  expect(source.match(/href="#D"/g)?.length).toBe(72)
  // the echoes: one every 280 ms while there's sound, each one static path of the shape then
  const sent = source.match(/<path class="eo"/g)?.length ?? 0
  expect(sent).toBeGreaterThan(3)
  expect(source.match(/<path class="eo"[^>]* d="M[^"]*Z"/g)?.length).toBe(sent)
  // the sentence has ended ('spoken'), but its drawing stays on top while its last sound leaves the
  // ring, over the still ring it replaced; every frame has the same alt (it's the frame's title,
  // and a frame whose title changes is rebuilt, starting its animation over)
  const svgs = await pane.findAll({ type: 'Svg' })
  expect(svgs.map(x => x.props.source)).toEqual([quiet('spikes').source, source])
  expect(svgs.map(x => x.props.alt)).toEqual(["Claude's voice", "Claude's voice"])
  expect((await pane.find({ type: 'Text', text: /Hello there\./ }))?.text).toBe('Hello there.')
  // the look is a setting, kept in the store; the spectrum animates bars instead
  await pane.press({ key: 'voice-look-spectrum' })
  const spectrum = await top()
  // the spikes drawing that was on top stays under the spectrum, so neither frame starts over
  expect((await pane.findAll({ type: 'Svg' })).map(x => x.props.source)).toEqual([source, spectrum])
  expect(spectrum).toContain('@keyframes s{')
  expect(spectrum.match(/<rect class="b"/g)?.length).toBe(60)
  expect(spectrum.match(/<path class="eo"/g)?.length ?? 0).toBeGreaterThan(3)
  expect(spectrum).not.toContain('<animate') // no SMIL: the desktop's frame never ran it
  expect(seen.filter(r => r.method === 'STORE' && r.path === 'look').map(r => r.body)).toEqual(['spectrum'])
  expect(seen.some(r => r.path === '/settings')).toBe(false) // a look of the pane's own, not voxd's
  await pane.unmount()
  await chip.unmount()
  // negative control: the still drawings have no animation at all
  expect(quiet('spikes').source).not.toContain('@keyframes')
  expect(quiet('spikes').source).not.toContain('animation')
  expect(quiet('spikes').source).not.toContain('class="eo"')
  expect(quiet('spectrum').source).not.toContain('@keyframes')
})

const PAUSE_SEG = speech(0, 1.2)
const PAUSE_SPEAKING = { type: 'speaking', id: 'a', index: 0, count: 2, sentence: 'One.', seconds: 1.2, wave: PAUSE_SEG.wave, wave_hz: 100, bands: PAUSE_SEG.bands, bands_hz: 20 }
for (const [name, events, label, path] of [
  ['speaking', [PAUSE_SPEAKING], 'Pause', '/pause'],
  ['paused', [PAUSE_SPEAKING, { type: 'paused' }], 'Resume', '/resume'],
  ['resumed', [PAUSE_SPEAKING, { type: 'paused' }, { type: 'resumed' }], 'Pause', '/pause'],
] as const) {
  test(`${name}: the band's ${label} button sends ${path}, and the ring ${label === 'Pause' ? 'plays' : 'holds'}`, async ($, on) => {
    const seen = voxd(on, { stored: FOOTER, extra: [...events] })
    await $.session.start({ cwd: '/', surface: 'desktop', isInteractive: true })
    const band = await $.ui.mount(site('desktop', 'AbovePrompt', BAND))
    expect((await band.find({ key: 'voice-band-pause' }))?.props.label).toBe(label)
    await band.press({ key: 'voice-band-pause' })
    expect(seen.filter(r => r.method === 'POST' && (r.path === '/pause' || r.path === '/resume')).map(r => r.path)).toEqual([path])
    const chip = await $.ui.mount(site('desktop', 'SessionMode', { modes: [] }))
    await chip.press({ key: 'voice-pane' })
    const pane = await $.ui.mount(site('desktop', 'Pane', PANE_PROPS, 'clawed-voice'))
    const top = String((await pane.findAll({ type: 'Svg' })).at(-1)?.props.source ?? '')
    // paused at once (the test's clock doesn't move), nothing was played yet, so the ring is
    // still; resumed, the whole sentence is ahead again. Negative control: the first, never paused.
    expect(top.includes('@keyframes w{')).toBe(label === 'Pause')
    await pane.unmount()
    await chip.unmount()
    await band.unmount()
  })
}

test('spikes: the ring has no seam at the top, where the newest and oldest sound meet', () => {
  const plan = spikePlan([speech(0, 3)], 0)!
  const ps = pieces()
  // pieces go clockwise from the top: the last one (a dip just left of the top) sits next to the first
  const seam = (hs: number[]) => Math.abs(hs[hs.length - 1]! - hs[0]!)
  // the biggest step between neighbors anywhere else on the ring at that moment
  const steepest = (hs: number[]) => Math.max(...hs.slice(1).map((h, i) => Math.abs(h - hs[i]!)))
  let withIt = 0
  let without = 0
  for (let t = 0.6; t < 2.9; t += 0.05) {
    const hs = heights(plan, t, ps)
    withIt = Math.max(withIt, seam(hs) / steepest(hs))
    // negative control: the same ring with no crossfade
    const bare = heights(plan, t, ps.map(p => ({ ...p, share: undefined })))
    without = Math.max(without, seam(bare) / steepest(bare))
  }
  expect(withIt).toBeLessThan(1.1) // the top is no steeper than the ring's own steepest step
  expect(without).toBeGreaterThan(2) // with no crossfade it's at least twice as steep
  // silence is the still ring
  expect(spikePlan([{ ...speech(0, 1), wave: new Array(100).fill(0) }], 0)).toBe(null)
})

test('a drawing made when the next sentence starts carries on from the last one', () => {
  const one = speech(0, 1.0)
  const two = speech(1300, 1.0) // 300 ms after the first ends, so the first is still going around
  const first = spikePlan([one], 0)!
  const second = spikePlan([one, two], 1300)!
  const before = heights(first, 1.3)
  const after = heights(second, 0)
  const gap = Math.max(...before.map((h, i) => Math.abs(h - after[i]!)))
  expect(gap).toBeLessThan(0.02)
  // negative control: a drawing that forgot the first sentence starts from rest instead
  const forgot = heights(spikePlan([two], 1300)!, 0)
  expect(Math.max(...before.map((h, i) => Math.abs(h - forgot[i]!)))).toBeGreaterThan(0.2)
  // the spectrum carries its slow fall over too
  const late = spectrumPlan([{ ...one, bands: one.bands }], 1100)! // 100 ms after the sound stopped
  const at = Math.round(late.back * late.fps) // the frame for `now`: the plan starts `back` earlier
  expect(late.widths[10]![at]).toBeGreaterThan(12) // 0.9 fallen three frames: 0.9 × 0.743³ = 0.37, width 16
  expect(late.widths[30]![at]).toBeLessThan(8)
  expect(spectrumPlan([one], 3000)).toBe(null) // negative control: long after, nothing is left
})

test('echoes go out on one clock grid, so the next drawing has the same ones in flight', () => {
  const one = speech(0, 1.0)
  const a = echoTimes(spikePlan([one], 1000)!)
  const b = echoTimes(spikePlan([one], 1300)!)
  // the echoes sent before 1.3 s that are still on their way out then (0.84 s each)
  const inFlight = a.filter(t => t > 1.3 - 0.84 && t <= 1.3)
  expect(inFlight.length).toBeGreaterThan(0)
  for (const t of inFlight) expect(b).toContain(t)
  for (const t of [...a, ...b]) expect(Math.abs(t / 0.28 - Math.round(t / 0.28))).toBeLessThan(1e-9)
  // negative controls: none left once the last has faded, and none from a silent sentence
  expect(echoTimes(spikePlan([one], 2000)!)).toEqual([])   // the last went out at 0.84 s and faded by 1.68
  expect(spikePlan([{ ...one, wave: new Array(100).fill(0) }], 1000)).toBe(null)
})

test('drawings stay under the desktop cap, and their CSS never has a "<" in it', () => {
  for (const look of ['spikes', 'spectrum'] as const) {
    const short = drawing(look, [speech(0, 5)], 0).source
    const long = drawing(look, [speech(0, 90)], 0).source
    expect(long.length).toBeLessThan(128_001)
    expect(short.length).toBeLessThan(128_001)
    // negative control: the long one had to be thinned to fit, the short one didn't
    // keyframe stops a second
    // keyframe stops a second: the loudness's for the spikes, the bars' for the spectrum
    const stops = (src: string) =>
      look === 'spikes' ? src.match(/%\{--ld:/g)?.length ?? 0 : (src.match(/%\{--/g)?.length ?? 0) - (src.match(/%\{--ld:/g)?.length ?? 0)
    const density = (src: string, seconds: number) => stops(src) / seconds
    expect(density(long, 90)).toBeLessThan(density(short, 5) / 1.9)
    const css = short.match(/<style>([^]*?)<\/style>/)?.[1] ?? ''
    expect(css.length).toBeGreaterThan(10)
    expect(css.includes('<')).toBe(false)
  }
  expect(quiet('spikes').source).toContain("'\\3c number>'")
})
