// The Voice pane's visualizer, in two looks. Each drawing is one SVG document that animates itself
// in the desktop's sandboxed SVG frame, where no script runs. Facts it rests on, read from Claude
// Desktop 4.23118.0's renderer (ion-dist.asar) on 2026-12-02:
// - the markup goes through DOMPurify's SVG profile plus animate, set and use, so <style>, mask,
//   filter, animate and the style, class and transform attributes survive, and href only as "#id";
// - the frame's CSP allows inline styles;
// - the pane keeps a frame whose document is unchanged across redraws (it matches frames with
//   isEqualNode), so an animation runs on as long as the source string stays the same;
// - the source is capped at 131072 characters (SvgProps.source), checked after the desktop adds a
//   font-family and a color to the root, so drawings stay under BUDGET.
// And one found by testing in Chromium 156: inside an inline <svg>, a "<" in <style> text is read
// as markup (DOMPurify would then drop the whole block), so CSS here never contains one; the
// property syntax is written '\3c number>'.
//
// spikes (the default): a coral circle ringed by SPIKES uniform rounded spikes at half height. The
// last WINDOW_S of the voice's low-end loudness runs around it: the newest sound enters just left
// of the top and moves counterclockwise, and each spike's tip and the dip after it grow toward
// full height where it's loud. Where the window's ends meet at the top, the oldest sound runs on
// for CROSS_DEG more and fades out while the newest fades in, so the ring has no seam. Every spike
// plays the same loudness curve, only later the further it is from where sound enters, so the
// curve is written once as CSS keyframes of a registered property (--e) and each tip and dip gets
// its own animation-delay: the document grows with the sentence's length, not length times spikes.
// The tips are drawn over the circle and the dips are cut out of it through a mask, so the pieces
// never leave hairline seams between them.
//
// spectrum: a coral circle whose edge pushes out over BANDS arcs, low to high clockwise from the
// top, each by its band's level, rising at once and falling slowly: one bar per band, its length
// a registered property (--a to --7) that a single keyframes list animates for all 60, and a
// blur-then-threshold filter melts the bars into one rounded edge. It was SMIL bars first; in the
// desktop (Electron 44, Chromium 152) the SMIL never moved past its first frame, while the same
// document animated in Chromium 156 and the spikes' CSS ran in the desktop (seen 2026-12-03), so
// both looks are CSS.
//
// Both looks send echoes outward (chosen 2026-12-03): every ECHO_EVERY_S the shape as it is
// then is sent out as a thin line, growing ECHO_OUT past the circle (30% of its width) over
// ECHO_LIFE_S and fading on the way, fainter the quieter the voice was then; in silence there are
// none. Each echo is one static path: its shape is worked out here, from the same model the
// pane's CSS follows (spikeHeight, the spectrum plan), and CSS only scales and fades it. The echoes
// were <use> copies of the shape's pieces at first, frozen with paused animations, and a frame with
// a dozen of them took 400-600 ms to draw its first frame in Chromium 156 (one without, under
// 50 ms), long enough to leave the pane blank between sentences (seen 2026-12-03). Echoes go
// out on a fixed clock grid, so the drawing made for the next sentence has the same ones in flight.
//
// Each drawing covers what's left of what has been said from `now` on, including the tail after
// the last sound leaves, from every sentence it's given, so a drawing made at the start of the
// next sentence (or when the look changes) carries on from where the last one was.

export const CORAL = '#D97757'
export type Look = 'spikes' | 'spectrum'

// One played sentence: when it started (ms on $.clock), its loudness and spectrum from voxd.
export type Segment = {
  at: number
  seconds: number
  wave: readonly number[] // 0 to 100, waveHz times a second
  waveHz: number
  bands: readonly (readonly number[])[] // each BANDS numbers 0 to 100, bandsHz times a second
  bandsHz: number
}

// The SVG source and the time (ms on $.clock) it's at rest again; drawn after that it would play
// over from the start, so the pane draws the quiet one instead.
export type Drawing = { source: string; until: number }

const BUDGET = 128_000
const VIEW = 148 // room for the echoes: R + ECHO_OUT + the bars' reach is 145.6
const R = 70
const H = 28

// One echo every 280 ms, moving out at 50 units a second: 42 units (30% of the circle's width)
// in 0.84 s (chosen 2026-12-03)
const ECHO_EVERY_S = 0.28
const ECHO_OUT = 0.3 * 2 * R
const ECHO_LIFE_S = ECHO_OUT / 50
const ECHO_OPACITY = 0.55 // as it's sent, at full loudness; it fades to nothing on the way out
const ECHO_SCALE = (R + ECHO_OUT) / R // the circle's edge moves ECHO_OUT out
// A spike's echo is the smooth line along the spikes' rise and fall: each spike's height spread as
// a raised cosine BUMP_DEG to each side (about five spikes), the highest at each angle, at
// ECHO_POINTS points. The spikes' own outlines made a jagged halo (seen 2026-12-03).
const BUMP_DEG = 12
const ECHO_POINTS = 36

const SPIKES = 72
const REST = 0.5
const WINDOW_S = 0.5
const CROSS_DEG = 45
const OVER_S = (WINDOW_S * CROSS_DEG) / 360
const BACK_S = WINDOW_S + OVER_S // the furthest back any piece of the ring looks
// ...and any piece of an echo still on its way out: a drawing's keyframes start this far before it
// does, so the echoes in flight when it starts have the frames they froze
const LOOK_S = BACK_S + ECHO_LIFE_S

const BANDS = 60
const BAR = 1.2 * H
const DECAY_30 = 0.82 // a band's fall per 1/30 s, as in the mockups
const TAIL_S = 0.8 // by then a band has fallen under 1%

const num = (x: number, digits: number) => {
  const s = x.toFixed(digits).replace(/\.?0+$/, '')
  return s.replace(/^(-?)0\./, '$1.') || '0'
}

function open(extra = ''): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${-VIEW} ${-VIEW} ${2 * VIEW} ${2 * VIEW}" width="${2 * VIEW}" height="${2 * VIEW}"${extra}>`
}

// ---- spikes ----

// One tip (sign 1) or dip (-1) at full height, in a frame whose origin is the circle's edge at the
// piece's middle, x pointing out: the curve r = R + sign*H*cos(2π φ / period) across the half
// period it spans, closed 3 px past the circle on the other side (into the circle for a tip, out
// of it for a dip, which cuts the circle away). Scaling x by a gives the piece at height a.
function piece(sign: 1 | -1): string {
  const period = 360 / SPIKES
  const half = period / 4
  const pts: string[] = []
  const steps = 16
  for (let i = 0; i <= steps; i++) {
    const phi = -half + (2 * half * i) / steps
    const r = R + sign * H * Math.cos((2 * Math.PI * phi) / period)
    const a = (phi * Math.PI) / 180
    pts.push(`${num(r * Math.cos(a) - R, 2)},${num(r * Math.sin(a), 2)}`)
  }
  const y0 = pts[0]!.split(',')[1]
  const y1 = pts[steps]!.split(',')[1]
  return `M${pts.join('L')}L${-3 * sign},${y1}L${-3 * sign},${y0}Z`
}

// A spike piece: its angle (degrees clockwise from the top), whether it's a tip, how far back it
// looks (seconds), and in the crossfade the newest sound's share and how far back the oldest is.
export type Piece = { deg: number; tip: boolean; age: number; share?: number; age2?: number }

export function pieces(): Piece[] {
  const out: Piece[] = []
  for (let k = 0; k < SPIKES; k++) {
    for (const tip of [true, false]) {
      const turn = (k + (tip ? 0 : 0.5)) / SPIKES
      const age = WINDOW_S * (1 - turn) // the top's tip is the oldest; just left of the top, the newest
      const p: Piece = { deg: 360 * turn, tip, age }
      if (age < OVER_S) {
        const x = age / OVER_S
        p.share = x * x * (3 - 2 * x)
        p.age2 = age + WINDOW_S
      }
      out.push(p)
    }
  }
  return out
}

// The loudness (0 to 100) on a grid of `hz` from `from` (seconds on $.clock / 1000) for `count`
// steps, from the segments; silence between and around them.
function waveGrid(history: readonly Segment[], from: number, hz: number, count: number): number[] {
  const out = new Array<number>(count).fill(0)
  for (const seg of history) {
    const at = seg.at / 1000
    for (let i = 0; i < count; i++) {
      const p = (from + i / hz - at) * seg.waveHz
      if (p < 0 || p > seg.wave.length - 1) continue
      const j = Math.floor(p)
      const f = p - j
      const v = (seg.wave[j] ?? 0) * (1 - f) + (seg.wave[Math.min(j + 1, seg.wave.length - 1)] ?? 0) * f
      out[i] = Math.max(out[i]!, v)
    }
  }
  return out
}

// What the spikes' CSS will do, for the drawing and for tests: the loudness keyframes (0 to 100,
// hz a second, the first at `now` minus LOOK_S) and how long they run.
export type SpikePlan = { values: number[]; hz: number; seconds: number; until: number; now: number }

export function spikePlan(history: readonly Segment[], now: number, hz = 100): SpikePlan | null {
  const ends = history.map(s => s.at / 1000 + s.seconds)
  if (!ends.length) return null
  const start = now / 1000 - LOOK_S
  const end = Math.max(...ends) + LOOK_S + 0.05 // by then the last sound has left the furthest echo
  if (end <= now / 1000) return null
  const count = Math.max(2, Math.ceil((end - start) * hz) + 1)
  const values = waveGrid(history, start, hz, count).map(Math.round)
  if (!values.some(v => v > 0)) return null
  return { values, hz, seconds: (count - 1) / hz, until: Math.ceil(end * 1000), now: now / 1000 }
}

// A spike's height (REST to 1) `t` seconds after `now`, as the CSS will compute it: for tests and
// the Chromium check.
export function spikeHeight(plan: SpikePlan, p: Piece, t: number): number {
  const at = (back: number) => {
    const pos = (t - back + LOOK_S) * plan.hz
    if (pos <= 0) return plan.values[0]!
    if (pos >= plan.values.length - 1) return plan.values[plan.values.length - 1]!
    const j = Math.floor(pos)
    return plan.values[j]! + (plan.values[j + 1]! - plan.values[j]!) * (pos - j)
  }
  const e = p.share === undefined ? at(p.age) : p.share * at(p.age) + (1 - p.share) * at(p.age2!)
  return REST + ((1 - REST) / 100) * e
}

// Keyframes for --ld, leaving out the middle of every run of equal values (linear between the rest).
function keyframes(values: number[]): string {
  const last = values.length - 1
  const stops: string[] = []
  for (let i = 0; i <= last; i++) {
    if (i > 0 && i < last && values[i] === values[i - 1] && values[i] === values[i + 1]) continue
    stops.push(`${num((100 * i) / last, 3)}%{--ld:${values[i]}}`)
  }
  return `@keyframes w{${stops.join('')}}`
}

// The loudness keyframes (`w`, of --ld) and each piece's delay (--dl).
function loudnessCss(plan: SpikePlan): string[] {
  return [keyframes(plan.values), `.s{animation:w ${num(plan.seconds, 3)}s linear both;animation-delay:var(--dl)}`]
}

// The echoes' rules: a line that grows from the shape's size and fades over ECHO_LIFE_S, unseen
// before and after (no fill-mode, so the class's opacity 0 holds then).
const ECHO_CSS = [
  `.eo{fill:none;stroke:${CORAL};stroke-width:1.4px;vector-effect:non-scaling-stroke;opacity:0;` +
    `transform-box:view-box;transform-origin:0 0;animation:out ${num(ECHO_LIFE_S, 3)}s linear}`,
  `@keyframes out{from{opacity:1;transform:scale(1)}to{opacity:0;transform:scale(${num(ECHO_SCALE, 4)})}}`,
]
const STILL_CSS = '@media (prefers-reduced-motion:reduce){.s,.k,.eo{animation:none}}'

const filterBox = `filterUnits="userSpaceOnUse" x="${-VIEW}" y="${-VIEW}" width="${2 * VIEW}" height="${2 * VIEW}" color-interpolation-filters="sRGB"`

// A closed smooth curve through points at these radii, evenly around from `startDeg` (clockwise
// from the top): Catmull-Rom, written with S commands, since each segment's first control point is
// the mirror of the last one's second.
function ringPath(radii: readonly number[], startDeg = 0): string {
  const n = radii.length
  const pts = radii.map((r, i) => {
    const a = ((startDeg + (360 * i) / n) * Math.PI) / 180
    return [r * Math.sin(a), -r * Math.cos(a)] as const
  })
  const p = (i: number) => pts[((i % n) + n) % n]!
  const xy = (x: number, y: number) => `${num(x, 1)} ${num(y, 1)}`
  const c2 = (i: number) => xy(p(i + 1)[0] - (p(i + 2)[0] - p(i)[0]) / 6, p(i + 1)[1] - (p(i + 2)[1] - p(i)[1]) / 6)
  const c1 = (i: number) => xy(p(i)[0] + (p(i + 1)[0] - p(i - 1)[0]) / 6, p(i)[1] + (p(i + 1)[1] - p(i - 1)[1]) / 6)
  const out = [`M${xy(...p(0))}C${c1(0)} ${c2(0)} ${xy(...p(1))}`]
  for (let i = 1; i < n; i++) out.push(`S${c2(i)} ${xy(...p(i + 1))}`)
  return out.join('') + 'Z'
}

// The spikes' line at `t` seconds after the plan's `now`: their heights as the CSS shows them then.
export function spikeEchoRadii(plan: SpikePlan, t: number): number[] {
  const tips = pieces().filter(p => p.tip)
  const heights = tips.map(p => spikeHeight(plan, p, t))
  return Array.from({ length: ECHO_POINTS }, (_, j) => {
    const at = (360 * j) / ECHO_POINTS
    let reach = 0
    tips.forEach((p, k) => {
      const d = Math.abs(((at - p.deg + 540) % 360) - 180)
      if (d < BUMP_DEG) reach = Math.max(reach, heights[k]! * (0.5 + 0.5 * Math.cos((Math.PI * d) / BUMP_DEG)))
    })
    return R + H * reach
  })
}

// When echoes go out: every ECHO_EVERY_S on the clock (seconds, so each drawing agrees), from those
// still in flight at `loud.now` to the last sound, leaving out moments too quiet to show.
export function echoTimes(loud: SpikePlan): number[] {
  const last = loud.until / 1000 - LOOK_S
  const out: number[] = []
  for (let n = Math.ceil((loud.now - ECHO_LIFE_S) / ECHO_EVERY_S); n * ECHO_EVERY_S <= last; n++) {
    const at = n * ECHO_EVERY_S
    if (at - loud.now <= -ECHO_LIFE_S) continue
    const i = Math.round((at - loud.now + LOOK_S) * loud.hz)
    if ((loud.values[Math.min(Math.max(i, 0), loud.values.length - 1)] ?? 0) >= 3) out.push(at)
  }
  return out
}

// The echoes: one path each, `shapeAt(t)` the radii (and the angle of the first) at `t` seconds
// after now, its line as bright as the voice was loud then; a negative delay for one in flight.
function echoes(loud: SpikePlan, shapeAt: (t: number) => { radii: number[]; startDeg: number }): string {
  return echoTimes(loud).map(at => {
    const rel = at - loud.now
    const i = Math.min(Math.max(Math.round((rel + LOOK_S) * loud.hz), 0), loud.values.length - 1)
    const { radii, startDeg } = shapeAt(rel)
    return `<path class="eo" style="animation-delay:${num(rel, 3)}s;stroke-opacity:${num((ECHO_OPACITY * loud.values[i]!) / 100, 3)}" ` +
      `d="${ringPath(radii, startDeg)}"/>`
  }).join('')
}

function spikesSvg(plan: SpikePlan | null, withEchoes = true): string {
  const scale = (e: string) => `scale(calc(${REST} + ${num((1 - REST) / 100, 4)}*${e}),1)`
  const d = (age: number) => `--dl:${num(age - LOOK_S, 4)}s`
  const css = [
    "@property --ld{syntax:'\\3c number>';inherits:true;initial-value:0}",
    "@property --lf{syntax:'\\3c number>';inherits:true;initial-value:0}",
    '.l,.y{transform-box:view-box;transform-origin:0 0}',
    `.t{transform:rotate(var(--rt)) translate(${R}px)}`,
    `.l{transform:${scale('var(--ld)')}}`,
    '.z{--lf:var(--ld)}',
    `.y{transform:${scale('(var(--wt)*var(--ld) + (1 - var(--wt))*var(--lf))')}}`,
    ...(plan ? [...loudnessCss(plan), ...ECHO_CSS, STILL_CSS] : []),
  ].join('')
  const a = plan ? ' s' : ''
  const tips: string[] = []
  const dips: string[] = []
  for (const p of pieces()) {
    const deg = num(p.deg - 90, 2)
    // In the crossfade, the outer group plays the oldest sound and the piece inside the newest
    // (.z, .y).
    const outer = (zone: boolean) => {
      const cls = [p.tip ? 't' : '', zone ? `z${a}` : ''].filter(Boolean).join(' ')
      const style = [p.tip ? `--rt:${deg}deg` : '', zone && plan ? d(p.age2!) : ''].filter(Boolean).join(';')
      return `<g${cls ? ` class="${cls}"` : ''}${p.tip ? '' : ` transform="rotate(${deg})translate(${R})"`}${style ? ` style="${style}"` : ''}>`
    }
    const use = (href: string) =>
      p.share === undefined
        ? `${outer(false)}<use href="${href}" class="l${a}"${plan ? ` style="${d(p.age)}"` : ''}/></g>`
        : `${outer(true)}<use href="${href}" class="y${a}" style="--wt:${num(p.share, 4)}${plan ? `;${d(p.age)}` : ''}"/></g>`
    ;(p.tip ? tips : dips).push(use(p.tip ? '#T' : '#D'))
  }
  return (
    open() +
    `<style>${css}</style>` +
    `<defs><path id="T" d="${piece(1)}"/><path id="D" d="${piece(-1)}"/></defs>` +
    `<mask id="m" maskUnits="userSpaceOnUse" x="${-VIEW}" y="${-VIEW}" width="${2 * VIEW}" height="${2 * VIEW}">` +
    `<rect x="${-VIEW}" y="${-VIEW}" width="${2 * VIEW}" height="${2 * VIEW}" fill="#fff"/><g fill="#000">${dips.join('')}</g></mask>` +
    `<g fill="${CORAL}">${plan && withEchoes ? echoes(plan, t => ({ radii: spikeEchoRadii(plan, t), startDeg: 0 })) : ''}` +
    `<circle r="${R}" mask="url(#m)"/>${tips.join('')}</g></svg>`
  )
}

// ---- spectrum ----

// The bars' widths (whole user units, 4 when quiet) a frame at a time from LOOK_S before `now`
// (`back`, so the echoes have their past), with the rise and fall applied, and the fall carried
// over from what was said before that.
export type SpectrumPlan = { widths: number[][]; fps: number; seconds: number; until: number; back: number }

export function spectrumPlan(history: readonly Segment[], now: number): SpectrumPlan | null {
  const withBands = history.filter(s => s.bands.length > 0)
  if (!withBands.length) return null
  const fps = withBands[withBands.length - 1]!.bandsHz || 20
  const end = Math.max(...withBands.map(s => s.at / 1000 + s.seconds)) + TAIL_S + ECHO_LIFE_S
  if (end <= now / 1000) return null
  const t0 = now / 1000 - LOOK_S
  const fall = DECAY_30 ** (30 / fps)
  const raw = (t: number, b: number) => {
    let v = 0
    for (const s of withBands) {
      const j = Math.floor((t - s.at / 1000) * s.bandsHz)
      if (j >= 0 && j < s.bands.length) v = Math.max(v, (s.bands[j]![b] ?? 0) / 100)
    }
    return v
  }
  const level = new Array<number>(BANDS).fill(0)
  const step = (t: number) => {
    for (let b = 0; b < BANDS; b++) level[b] = Math.max(raw(t, b), level[b]! * fall)
  }
  for (let t = t0 - 1; t < t0 - 0.5 / fps; t += 1 / fps) step(t) // the fall so far
  const count = Math.max(2, Math.ceil((end - t0) * fps) + 1)
  const widths: number[][] = Array.from({ length: BANDS }, () => [])
  for (let i = 0; i < count; i++) {
    step(t0 + i / fps)
    for (let b = 0; b < BANDS; b++) widths[b]!.push(4 + Math.round(BAR * level[b]!))
  }
  return { widths, fps, seconds: (count - 1) / fps, until: Math.ceil(end * 1000), back: LOOK_S }
}

// Keeps every k-th frame (the highest of each group, so peaks stay) until the drawing fits.
function thin(plan: SpectrumPlan, k: number): SpectrumPlan {
  if (k <= 1) return plan
  const widths = plan.widths.map(row => {
    const out: number[] = []
    for (let i = 0; i < row.length; i += k) out.push(Math.max(...row.slice(i, i + k)))
    return out
  })
  const count = widths[0]!.length
  return { ...plan, widths, fps: plan.fps / k, seconds: (count - 1) / (plan.fps / k) }
}

// The bars' property names: one character each, to keep the keyframes short. Every other custom
// property here has two or more (--ld, --dl, --rt...), so none collides with these: a registered
// --r (a number) had made "--r:-85deg" invalid and dropped every bar's rotation.
const NAMES = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01234567'

// One keyframes list for all the bars; a bar's value is left out of a stop in the middle of a run
// of equal values (CSS then runs straight through between the stops that have it).
function bandKeyframes(widths: number[][]): string {
  const last = widths[0]!.length - 1
  const stops: string[] = []
  for (let i = 0; i <= last; i++) {
    const parts: string[] = []
    for (let b = 0; b < BANDS; b++) {
      const w = widths[b]!
      if (i > 0 && i < last && w[i] === w[i - 1] && w[i] === w[i + 1]) continue
      parts.push(`--${NAMES[b]}:${w[i]}`)
    }
    if (parts.length) stops.push(`${num((100 * i) / last, 3)}%{${parts.join(';')}}`)
  }
  return `@keyframes s{${stops.join('')}}`
}

// The spectrum's line at `t` seconds after now: each pair of bands' reach (the higher), out from
// the circle as the bars stand then.
export function spectrumEchoRadii(plan: SpectrumPlan, t: number): number[] {
  const i = Math.min(Math.max(Math.round((t + plan.back) * plan.fps), 0), plan.widths[0]!.length - 1)
  return Array.from({ length: BANDS / 2 }, (_, m) => R - 4 + Math.max(plan.widths[2 * m]![i]!, plan.widths[2 * m + 1]![i]!))
}

function spectrumSvg(plan: SpectrumPlan | null, loud: SpikePlan | null): string {
  if (!plan) return open() + `<circle r="${R}" fill="${CORAL}"/></svg>`
  const height = 11 // wide enough that bars touch at full reach (2π·104/60 ≈ 10.9)
  const css = [
    ...Array.from(NAMES, n => `@property --${n}{syntax:'\\3c number>';inherits:true;initial-value:4}`),
    '.b{transform-box:view-box;transform-origin:0 0}',
    `.u{transform:rotate(var(--rt)) translate(${R - 4}px)}`,
    bandKeyframes(plan.widths),
    `.k{animation:s ${num(plan.seconds, 3)}s linear both;animation-delay:${num(-plan.back, 4)}s}`,
    ...(loud ? ECHO_CSS : []),
    STILL_CSS,
  ].join('')
  const bars = Array.from(NAMES, (n, b) =>
    `<g class="u" style="--rt:${num(((b + 0.5) * 360) / BANDS - 90, 2)}deg">` +
    `<rect class="b" y="${-height / 2}" height="${height}" width="1" style="transform:scale(var(--${n}),1)"/></g>`,
  )
  const goo = '<feGaussianBlur stdDeviation="4"/><feColorMatrix values="1 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 19 -9"/>'
  return (
    open() +
    `<style>${css}</style>` +
    `<defs><filter id="g" ${filterBox}>${goo}</filter></defs>` +
    `<g fill="${CORAL}">${loud ? echoes(loud, t => ({ radii: spectrumEchoRadii(plan, t), startDeg: 6 })) : ''}` +
    `<g filter="url(#g)" class="k"><circle r="${R}"/>${bars.join('')}</g></g></svg>`
  )
}

// ---- both ----

// The drawing from `now` (ms on $.clock) on, for what has been said; the quiet ring when nothing's
// left to show.
export function drawing(look: Look, history: readonly Segment[], now: number): Drawing {
  if (look === 'spectrum') {
    const plan = spectrumPlan(history, now)
    // the echoes fade with the low end's loudness, at a coarser rate here to leave the bars room
    const loud = plan ? spikePlan(history, now, 25) : null
    let source = spectrumSvg(plan, loud)
    for (let k = 2; plan && source.length > BUDGET; k++) {
      source = spectrumSvg(thin(plan, k), k > 2 ? null : loud)
    }
    return { source, until: Math.max(plan?.until ?? now, loud?.until ?? now) }
  }
  for (const hz of [100, 50, 25, 12.5, 6.25]) {
    const plan = spikePlan(history, now, hz)
    for (const withEchoes of [true, false]) {
      const source = spikesSvg(plan, withEchoes)
      if (source.length <= BUDGET || !plan) return { source, until: plan?.until ?? now }
    }
  }
  return quiet(look)
}

const QUIET: Partial<Record<Look, Drawing>> = {}

// The still drawing: the ring at rest, or the plain circle. The same string every time, so the pane
// keeps its frame.
export function quiet(look: Look): Drawing {
  return (QUIET[look] ??= { source: look === 'spectrum' ? spectrumSvg(null, null) : spikesSvg(null), until: 0 })
}
