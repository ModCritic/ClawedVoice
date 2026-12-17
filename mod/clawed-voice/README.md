# clawed-voice

Claude's local voice in Claude Code and the Claude desktop app. The mod talks to voxd, the speech
service from The Real Voice of the Clawed One, over its Unix socket; nothing goes over a network.

Install it, then ask Claude to "set up the voice" (the `setup-voice` skill that comes with it builds
the voice from your copy of Portal 2):

```
/plugin install clawed-voice --marketplace ModCritic/ClawedVoice
```

- A row above the prompt holds ◉ Talk (start and end dictation), ♪ Voice (the Voice pane) and ▶ Speak
  it (the last reply aloud). `/vox footer` moves ◉ and ♪ into the prompt footer instead, beside the
  other mods' buttons; the footer is 24 characters wide, so the row is the default.
- The Voice pane: read-aloud, rate, pitch, the GLaDOS pass, softness, brightness and air
  band, Try it, Your words (teach the voice a word: "sis-temm-DEE", or letters), where the controls
  go, the microphone, and what happens after dictation.
- While Claude speaks or you dictate, the row shows the sentence (♪ 2/3, Stop, Talk) or the live
  transcript (Done, Cancel). Talk while Claude speaks cuts it off and listens.
- `/vox` opens the pane; `/vox talk`, `done`, `stop`, `read`, `close`, `footer`, `band`.

It needs voxd running (`systemctl --user enable --now clawed-voice.socket`) and `python3` on the
PATH for the event stream. Colors are the theme's own (Claude's orange on chips the desktop draws
as boxes; its own buttons and dropdowns take no color), so it follows dark and light mode.
