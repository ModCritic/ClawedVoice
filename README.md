# The Real Voice of the Clawed One

https://github.com/user-attachments/assets/171830b3-8f1e-4ac8-ae58-5e8074cae231

An offline voice mode for Claude Code. Talk to Claude, and hear it talk back, without your voice
or its replies going anywhere but your own computer.

The voice is the computerized voice of GLaDOS combined with the neutral sensibilities of Claude.

## Why

- **Privacy.** Claude's own voice mode sends its replies to an outside company, ElevenLabs, to be
  spoken (at least in Claude for Work, says
  [Anthropic's subprocessor list](https://trust.anthropic.com/subprocessors)). Here, both the
  listening and the speaking happen on your machine. Claude still gets your words as text, the
  same as if you'd typed them, and nobody else hears a thing.
- **It sounds like Claude.** Every other AI voice sounds like the same cheerful assistant, with
  a humanized tone and aspirations/breaths. Claude isn't that, so it shouldn't sound like that.
  Claude is a fairly neutral-toned, entirely new kind of entity, so it shouldn't sound too human.

## What you need

- **Linux.** (It uses systemd and PipeWire, which most desktop Linux setups already have.)
- **Claude Code**, in the Claude desktop app or the terminal.
- **Portal 2.** You need Portal 2 to get the GLaDOS part of the voice, and everybody has Portal 2
  at this point. If you don't, I'm surprised. It's ten bucks and the epitome of gaming. You're
  missing out if you haven't played it. The setup reads GLaDOS's lines from your own copy; none of
  Valve's audio comes with this repository.
- About 6 GB of free memory while the voice is loaded, and about 7 GB of disk space (13 with the
  graphics card build). An AMD or NVIDIA graphics card makes it faster, and setup offers to use
  one; it's been tested on an AMD RX 6800 XT and an NVIDIA RTX 3090 Ti so far, and other cards
  may need a fix or two.

## Setup

1. Install the plugin. In Claude Code in a terminal:

   ```
   /plugin install clawed-voice --marketplace ModCritic/ClawedVoice
   ```

   In the desktop app, click **+** next to the prompt box, then **Plugins**, **Add marketplace**
   with `ModCritic/ClawedVoice`, and add **clawed-voice**.

2. Ask Claude to **set up the voice**. It checks your machine, finds Portal 2, lists exactly what
   it will download (about 3 GB: the voice models and the Python packages they run on, each one
   pinned and checked) and waits for your OK. Then it builds the voice and has it say hello.

After that, everything runs on your machine, with no network needed.

## Using it

- **Talk:** press **Talk** above the prompt, say what you want, then press **Done**. Your words
  land in the prompt for you to check (or get sent straight away, if you'd rather).
- **Listen:** Claude reads its answers aloud when it wants to, or after every reply, or when you
  press **Speak it**. **Pause** and **Stop** are right there while it talks.
- **Voice:** opens the Voice pane, with a visualizer and every setting: speed, pitch, how much
  GLaDOS is in it, and more.
- **Your words:** if it says a word wrong, teach it the right way in the Voice pane.

## Help it read better

Posting issues laying out English rules I'm missing are welcome, as I've certainly missed a few.
The same goes for words it says wrong: the pronunciations everyone gets live in
`src/clawed_voice/data/lexicon_tech.txt` (CMUdict's format), and issues or pull requests adding to
it are welcome too.

---

## How it works

```
your voice -> Parakeet TDT 0.6B (speech to text) -> Claude's prompt

Claude's reply -> text rules and your lexicon -> Kokoro-82M (speech)
               -> kNN-VC, matched against GLaDOS's lines and the "Am I?" vocal
               -> pitch held on GLaDOS's semitone notes -> your speakers
```

- **voxd** (`src/clawed_voice/service/`) is a small service that systemd starts the first time
  it's needed. It holds the models and gives Claude `speak`, `stop` and status tools.
- **The mod** (`mod/clawed-voice/`) adds the Voice pane, the row of buttons above the prompt, and
  reading replies aloud.
- **The text rules** (`src/clawed_voice/frontend.py`) read code the way a person would: commit
  hashes a character at a time, dates, versions, file names with "dot", and words like "record"
  said as a noun or a verb depending on the sentence.

On an AMD RX 6800 XT, the first sound comes about 0.7 s after Claude starts to speak; on the CPU
alone, about 1.9 s.

## Privacy, in detail

- voxd has no network while it runs: systemd starts it in a network namespace of its own with only
  Unix sockets allowed, and Claude talks to it over one.
- The models download once, at setup, and are checked against pinned hashes.
- Before any model ran on the author's machine, it ran in a virtual machine with its network traffic
  recorded (`tools/quarantine/`, reports in `research/quarantine/`). That's how onnxruntime's
  habit of uploading telemetry got caught and switched off.
- Anthropic's [subprocessor list](https://trust.anthropic.com/subprocessors) names ElevenLabs for
  "Text to speech" in Claude for Work (read 2026-12-07). Its
  [voice mode help page](https://support.claude.com/en/articles/11101966-using-voice-mode) doesn't
  say where your speech is turned into text.

## Credits

- The lean toward softness comes from "Am I?", a song written by Claude and sung by a Suno voice
  ([YouTube](https://www.youtube.com/watch?v=0e5YHRfLmwU), Gary's Scaries).
- Kokoro-82M (Apache-2.0), kNN-VC (MIT), WavLM-Large by Microsoft (MIT), Parakeet TDT 0.6B v2 by
  NVIDIA (CC-BY-4.0), sherpa-onnx (Apache-2.0).
- Portal and GLaDOS belong to Valve. This is a non-commercial fan project, not affiliated with or
  endorsed by Valve or Anthropic. The demo video at the top is the voice itself speaking; if Valve
  has any issue with it, I'm perfectly willing to remove it.

## License

The code is [0BSD](LICENSE). `kokoro_torch.py` comes from Kokoro and keeps its Apache-2.0 license
([its text](LICENSES/Apache-2.0.txt)). The models keep their own licenses, listed above; [NOTICE](NOTICE)
has the full list.

The icon is © 2026 Asterkazika LLC, All Rights Reserved. It isn't covered by the 0BSD license, so
please don't reuse it, and give a fork an icon of its own.
