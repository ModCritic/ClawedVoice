# voxd: the speech service

One process per user. It loads the voice once (research/voice.json's chain: PyTorch Kokoro,
kNN-VC with the song, the GLaDOS pass) and Parakeet for dictation, and answers HTTP/1.1 over a
Unix socket, never TCP:

    $XDG_RUNTIME_DIR/clawed-voice/voxd.sock

Everything else talks to it there: the Claude mod (`$.http.fetch` with `socketPath`, and
`voxctl events` through `$.process.spawn` for the event stream), the MCP shim (Claude's `speak`
tool), and `voxctl` (a KDE shortcut, scripts). Bodies are JSON (`Content-Type:
application/json`); every answer is JSON except `/events`.

## Endpoints

| Method and path | Body | Answer |
|---|---|---|
| `GET /status` | | `{state, speaking, listening, partial, settings, ready, queue, last_crash}` (below) |
| `POST /speak` | `{text, mode?, source?, session?}` | `{id, sentences, est_seconds, dropped_tags}`, plus `muted: true` (and `id` null) when read-aloud is off for that source |
| `POST /stop` | `{}` | `{stopped}`: true if anything was playing or queued |
| `POST /pause` | `{}` | `{paused}`: true if it held something that was playing or queued; the playing sentence stops mid-word (its player gets SIGSTOP) and no next sentence starts |
| `POST /resume` | `{}` | `{resumed}`: true if it was paused; the sentence goes on from where it stopped |
| `POST /render` | `{text, source?}` | the whole text rendered with the current settings, as `audio/wav`; nothing plays |
| `GET /lexicon` | | `{words: [{word, phones, say}]}`: the person's own lexicon |
| `POST /lexicon` | `{word, say}` or `{word, remove: true}` | `{word, phones, say}` or `{word, removed}`; `say` is a respelling ("JAY-sun", stress in capitals) or "letters" |
| `POST /listen/start` | `{session?}` | `{ok: true}`; stops any speech first (barge-in) |
| `POST /listen/stop` | `{}` | `{text}`: the final transcript, `""` if nothing was heard |
| `POST /listen/cancel` | `{}` | `{ok: true}`; nothing is transcribed |
| `POST /session` | `{session}` | `{ok: true}`: this session is the one in use (for the shortcut) |
| `GET /settings` | | the settings object |
| `POST /settings` | any subset of the settings | the whole settings object after the change |
| `GET /devices` | | `{sources: [{id, name, isDefault}]}`: PipeWire inputs |
| `GET /events` | | newline-delimited JSON, one event per line, until the client hangs up |

- `mode`: `"queue"` (default) adds after whatever is playing; `"replace"` stops it first.
- `source`: `"mcp"` (Claude's speak tool), `"reply"` (a whole reply read aloud on its own, with
  read-aloud set to every reply), `"read"` (a reply the person asked to hear: Speak it, Read it
  aloud, `/vox read`), `"test"` (the settings pane's Try it), `"cli"`. `"reply"` and `"read"` text
  is cleaned of Markdown first.
- `session`: the Claude Code session id of the mod that asked, so a transcript goes back to it.
  `voxctl toggle` sends none: the last session that posted `/session` or `/listen/start` gets it.
- `dropped_tags`: markup tags the front end didn't know and left out (`[b]`, say).
- Muting: with `read_aloud` `"off"`, `"mcp"` text is not spoken; `"reply"` text is spoken only with
  `"all"`. `"read"`, `"test"` and `"cli"` always play.
- Timing: each sentence renders in about 1.3 s plus a third of its own length (6 cores,
  2026-11-29), one after another while the one before plays. On the GPU (`CLAWED_VOICE_DEVICE=gpu` in
  the unit) about a quarter of that. When a short first sentence comes
  before a longer one, the first waits up to 1 s so the second is ready when it ends.

`state` is `"idle"`, `"speaking"` or `"listening"`. `speaking` is null or `{id, index, count,
sentence}` (index from 0; `sentence` is the sentence as written when the split lines up, else its words). `listening` is a bool, the
same as `state == "listening"`. `partial` is the live transcript while listening, else `""`. `ready` is
`{voice: bool, stt: bool}`, false while a model loads. `queue` is how many speak requests wait.
`last_crash` is null, or how the voxd before this one ended when that wasn't an idle exit or a stop:
`{result, code, status, at, phase, device, message}`, where `result`, `code` and `status` are
systemd's `SERVICE_RESULT`, `EXIT_CODE` and `EXIT_STATUS` (say `core-dump`, `dumped`, `ABRT`), `at` the
Unix time, `phase` what it was doing (`loading dictation`, `loading the voice`, `running`) and
`message` a sentence for people. The unit's `ExecStopPost` runs `voxd.py --after-exit` to save it; the
next voxd reads it once. When the last voxd died loading the voice on the GPU (not from running out
of memory), this one loads it on the CPU and says so in `message`; the one after tries the GPU again.
The MCP tool reports `message` when voxd hangs up mid-request.

## Events (`GET /events`)

The answer has no length and no chunking: it is close-delimited (`Connection: close`), one JSON
object per line, flushed per line. voxd subscribes the client before it writes `hello`, so a client
that reads `hello` and then posts `/speak` sees every event of that request. Each line has a `type`:

- `{"type":"hello","status":{...}}`: first line, the same object as `GET /status`.
- `{"type":"speaking","id","index","count","sentence","envelope","seconds","wave","wave_hz","bands","bands_hz"}`:
  a sentence starts playing; `seconds` is its length. For the Voice pane's visualizer: `envelope` is
  its loudness 20 times a second (0 at -45 dBFS or under, 1 at -10 or over); `wave` the loudness of
  its low end (under about 300 Hz) `wave_hz` (100) times a second, whole numbers 0 to 100, scaled to
  the sentence's own peaks; `bands` its spectrum `bands_hz` (20) times a second, each a list of 60
  whole numbers 0 to 100, log-spaced bands from 80 Hz to 10 kHz (raw, with no rise or fall smoothing).
- `{"type":"spoken","id"}`: a speak request finished playing.
- `{"type":"stopped"}`: playback was stopped (stop, barge-in or replace).
- `{"type":"paused"}` and `{"type":"resumed"}`: playback was held and went on. `GET /status` has
  `paused` too; Stop ends a paused queue like any other.
- `{"type":"listening","session"}`: capture started.
- `{"type":"partial","text"}`: the transcript so far, about once a second while listening.
- `{"type":"transcript","text","session"}`: the final transcript; `session` is who asked.
- `{"type":"cancelled"}`: listening was cancelled.
- `{"type":"settings","settings":{...}}`: the settings changed.
- `{"type":"error","message","id"?}`: something failed (a model didn't load, the mic is missing);
  `id` is set when it was a sentence of that speak request that failed to render. After a crash,
  `last_crash`'s message comes as one of these (no `id`) once the voice is ready.
- `{"type":"ping"}`: every 15 s, so a client can tell the stream is alive.

## Settings

Kept in `~/.config/clawed-voice/settings.json`; defaults are the voice chosen by ear on 2026-11-29.

| Key | Default | Meaning |
|---|---|---|
| `rate` | `1.0` | Kokoro's speed, 0.75 to 1.25 |
| `pitch` | `-2` | whole semitones, -5 to 2, applied by the GLaDOS pass |
| `glados` | `1.0` | the GLaDOS pass's strength, 0 to 1 |
| `softness` | `0.5` | how much of the soft voice goes into each blended frame (kNN-VC alpha), 0 to 1 |
| `softness_low` | `true` | the soft voice moved down 7 semitones |
| `brightness` | `true` | the brightness EQ |
| `air` | `true` | Kokoro's band above 7 kHz |
| `read_aloud` | `"speak"` | `"off"`, `"speak"` (only when Claude calls speak), `"all"` (every reply) |
| `talk` | `"tap"` | the mic button: `"tap"` to start and stop, `"hold"` |
| `after` | `"fill"` | after dictation: `"fill"` the prompt for review, or `"send"` it |
| `mic` | `"default"` | a PipeWire source id from `/devices`, or `"default"` |

Unknown keys and out-of-range values are refused with status 400 and `{error}`. A settings file
with the names used before 2026-12-02 (`singer`, `song_down`, `song_eq`) is read with the new ones.

## Lexicons

The front end reads CMUdict, `data/lexicon_extra.txt`, then ahead of them `data/lexicon_tech.txt`,
`data/lexicon_override.txt` and the person's own `~/.config/clawed-voice/lexicon.txt` (the last wins;
`CLAWED_VOICE_LEXICON` moves it). The tech and personal ones apply in any case, ahead of the acronym
rule. voxd loads them again before the next sentence when any of them changes.

## Files

- `voxd.py`: the service (run with the Kokoro bundle's Python; see the unit file).
- `stt_worker.py`: Parakeet through sherpa-onnx, in the Parakeet bundle's Python, as voxd's child.
- `voxctl.py`: the command-line client (standard library only).
- `../clean.py`: `for_speech(markdown)`, which voxd runs on `"reply"` text: code, URLs, tables and
  Markdown markers go, and each paragraph, heading or list item becomes a sentence with a blank
  line after it (a paragraph's pause).
- `mcp_shim.py`: the MCP server Claude Code runs per session (standard library only).
- `units/clawed-voice.socket`, `units/clawed-voice.service`: systemd user units, installed by
  `install.py`; the service has no network
  (`RestrictAddressFamilies=AF_UNIX`, `PrivateNetwork=yes`) and exits after 30 idle minutes.
