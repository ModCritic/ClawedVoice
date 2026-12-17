---
name: setup-voice
description: Set up The Real Voice of the Clawed One on this machine. Builds the GLaDOS-based voice from the user's own copy of Portal 2, installs the voice service (voxd) as a systemd user service, and registers the `voice` MCP server. Use when the user asks to set up, install, update, repair or uninstall the Clawed Voice, or when the Voice pane says it can't reach voxd.
---

# Set up the voice

The plugin holds only the Voice pane and this skill. The voice itself (voxd, the setup script, the
models) comes from the plugin's repository, which setup copies into a folder of its own so plugin
updates never move it:

- `VOICE` is `~/.local/share/clawed-voice`. Everything setup makes goes there, and nothing of
  Valve's ever leaves it.
- `REPO` is `$VOICE/repo`, the copy of the repository that voxd and the MCP server run from.

Do the steps in order. Say what each one found before going to the next, in plain words: most
people running this aren't developers.

## 1. Check the machine

Change nothing in this step. Check, and report what's missing:

- Linux, with a systemd user session: `systemctl --user is-system-running` prints `running` or
  `degraded`.
- Sound through PipeWire or PulseAudio: `pactl info` names a server.
- `ffmpeg -version`, `uv --version`, `unshare --version` and `python3 --version` (3.10 or newer).
- About 7 GB free where `VOICE` goes (`df -h ~/.local/share`), and about 6 GB of free memory while
  the voice runs (`free -g`).

For anything missing, find the distribution in `/etc/os-release` and give the user the command
that installs it, in its own code block. Never run a command that needs `sudo` yourself; ask the
user to run it and tell you when it's done. `uv` installs without sudo, but from the internet:
ask before running its installer.

## 2. Find the repository to copy

This skill's base directory is named where the skill loaded; the plugin's root is two folders up
from it. The repository is the first of these that holds `src/clawed_voice/setup_voice.py`:

1. two folders above the plugin's root (someone running the plugin from a clone of the repo);
2. `~/.claude/plugins/marketplaces/clawed-voice` (the marketplace's copy, after
   `/plugin install clawed-voice --marketplace ModCritic/ClawedVoice`).

If neither holds it, stop and say so.

## 3. Ask before downloading

List what setup downloads, and wait for a clear yes:

- the voice's own Python and its packages, PyTorch's CPU build among them, from
  download.pytorch.org and pypi.org (about 0.9 GB once installed);
- the models and their code, each pinned to a commit and checked against its SHA-256 (about
  2.2 GB): Kokoro-82M (Hugging Face, GitHub), kNN-VC with WavLM-Large and its HiFi-GAN (GitHub),
  Parakeet TDT 0.6B v2 for dictation (Hugging Face);
- the "Am I?" vocal files from this repository's release `song-files-1` (113 MB).

All told, setup uses about 6 GB in `VOICE` (the voice's Python, models and her lines).

Then see whether there's a graphics card the voice can use; this reads `/sys` and downloads nothing:

```bash
python3 "<the repository from step 2>/src/clawed_voice/setup_voice.py" --only gpu
```

If it found an AMD or NVIDIA card, offer the GPU build too, as its own yes or no: about 3 GB more to download (the size is in
its output) and about 6 GB on disk once installed, from download.pytorch.org and pypi.org for NVIDIA, or
download.pytorch.org and repo.amd.com for AMD. The first sound comes in under a second instead of
about 2. Say plainly that it has been tested on two cards, an AMD RX 6800 XT and an NVIDIA GeForce
RTX 3090 Ti; other AMD chips are untested, and for them the download is checked by size only, since
AMD publishes no hashes. If the build doesn't work on the card, setup throws it away and the
voice stays on the CPU.

Nothing else is downloaded, and the voice runs with no network at all once it's set up.

## 4. Copy the repository

If `REPO` already exists, this is an update: say so, and ask before replacing it. Then:

```bash
mkdir -p ~/.local/share/clawed-voice
rm -rf ~/.local/share/clawed-voice/repo.new
cp -a "<the repository from step 2>" ~/.local/share/clawed-voice/repo.new
rm -rf ~/.local/share/clawed-voice/repo
mv ~/.local/share/clawed-voice/repo.new ~/.local/share/clawed-voice/repo
```

## 5. Run setup

```bash
python3 ~/.local/share/clawed-voice/repo/src/clawed_voice/setup_voice.py
```

Add `--gpu` if the user said yes to the GPU build. Run it in the background; the downloads and building the voice take a while. It prints a line as
each stage finishes. Pass on the important lines as they come. If Portal 2 isn't in Steam's
usual places, it stops at once and asks for `--portal2 <folder>`: ask the user where the game is.

Every stage skips what's already done, so after a failure, fix the cause and run the same command
again. `--only <stage>` runs single stages; the stage list is at the top of `setup_voice.py`.

The last stages install voxd's systemd units, register the `voice` MCP server with
`claude mcp add`, and, with `--gpu`, install and check the GPU build. If setup says another MCP
server named `voice` is already registered, ask the user before removing it. If the GPU check
fails, pass on its last line: the voice still works, on the CPU.

## 6. Hear it

```bash
python3 ~/.local/share/clawed-voice/repo/src/clawed_voice/service/voxctl.py speak "Hello. The voice is set up, and it runs entirely on this machine."
```

The first time, voxd loads its models before it speaks, which can take a minute. Ask the user
whether they heard it. If not, read `journalctl --user -u clawed-voice.service -n 60` and
`voxctl.py status`.

Then tell them: the `voice` tools usually reach Claude right away (they did in the same session on
the NVIDIA test, 2026-12-16), or else in a new session; and the Voice button below the prompt opens
the pane with the voice's settings.

## Updating

After the plugin updates (`claude plugin update clawed-voice@clawed-voice`, then a restart of
Claude), do steps 4 to 6 again. Then run
`systemctl --user stop clawed-voice.service`, so the next use starts the new code.

## Uninstalling

Ask before each deletion, and say what it removes. The user may want things moved somewhere
instead of deleted; do that if they ask. First the voice itself:

```bash
systemctl --user disable --now clawed-voice.socket
systemctl --user stop clawed-voice.service
rm ~/.config/systemd/user/clawed-voice.socket ~/.config/systemd/user/clawed-voice.service
systemctl --user daemon-reload
rm -rf "$XDG_RUNTIME_DIR/clawed-voice"
claude mcp remove voice -s user
rm -rf ~/.local/share/clawed-voice
```

The runtime folder holds voxd's socket and state, and nothing of the user's: voxd deletes each
dictation recording once it's transcribed. `~/.local/share/clawed-voice` is about 6 GB, or 11 GB
with the GPU build. `~/.config/clawed-voice` holds the user's settings and their own
pronunciations; keep it unless they ask.

Then ask about uv's leftovers, which other projects may share:

- The Python 3.12 that setup's env stage had uv download, if the machine had none:
  `uv python list --only-installed` shows it; `uv python uninstall 3.12` removes it. Only if no
  other project uses it; ask.
- uv's download cache, which kept the voice's packages (about 6 GB on the NVIDIA test):
  `uv cache clean` empties all of it, for every project; `uv cache prune` removes only what nothing
  uses.

Last, the plugin and its marketplace:

```bash
claude plugin uninstall clawed-voice@clawed-voice
claude plugin marketplace remove clawed-voice
```

Claude Code may keep a marked-orphaned copy under `~/.claude/plugins/cache/clawed-voice` and a few
mentions in `~/.claude.json` (pane records, skill use); they load and run nothing, and Claude Code
manages them.

## Never

- Send the user's audio, recordings or files anywhere.
- Copy, commit, upload or paste anything from Portal 2 or `VOICE/source`: the lines are Valve's,
  and they stay on this machine.
- Change the user's Claude settings beyond what setup's `mcp` stage does.
