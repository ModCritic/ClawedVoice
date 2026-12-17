// voxd's settings (service/README.md in the clawed-voice repository).
export type Settings = {
  rate: number
  pitch: number
  glados: number
  softness: number
  softness_low: boolean
  brightness: boolean
  air: boolean
  read_aloud: 'off' | 'speak' | 'all'
  talk: 'tap' | 'hold'
  after: 'fill' | 'send'
  mic: string
}

// Where the ◉ Talk and ♪ Voice controls go.
export type Place = 'footer' | 'band'

// The Voice pane visualizer's look (hooks/visualizer.ts).
export type Look = 'spikes' | 'spectrum'

export type Source = { id: string; name: string; isDefault: boolean }

// What the mod knows of voxd, from its event stream and its answers.
export type VoiceView = {
  // The event stream is open.
  connected: boolean
  // 'off': voxd isn't running (or the mod hasn't reached it yet).
  state: 'off' | 'idle' | 'speaking' | 'listening'
  // While speaking: the sentence playing (its words), from 1 of count.
  sentence: string | null
  index: number
  count: number
  // While speaking: voxd holds the sentence where it is (the band's Pause; Resume goes on).
  paused: boolean
  // While listening: the transcript so far.
  partial: string
  ready: { voice: boolean; stt: boolean }
  settings: Settings | null
  sources: Source[]
  // The last thing that went wrong, shown in the pane until the next success.
  error: string | null
  // The last sentence said, shown under the visualizer (dim once it's over).
  lastSentence: string
}

declare module 'claude-code' {
  interface PluginState {
    'clawed-voice': {
      view: Shaped<VoiceView>
      // The Voice pane is open, for the footer's ♪ button.
      isOpen: boolean
      // The pane's Try it box.
      trial: string
      // The last main-loop answer of this session, for Read aloud.
      lastAnswer: string
      place: Place
      look: Look
      // Which visualizer drawing is current: its key (the drawing stays in the module).
      drawn: string
      // The pane's Your words row.
      lexWord: string
      lexSay: string
      lexNote: string
    }
  }
}
