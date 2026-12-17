#!/usr/bin/env python3
"""Fail if anything private is about to enter the repository.

Usage:
  tools/leak_check.py            check every file git tracks or would add (the working tree)
  tools/leak_check.py --staged   check only what is staged for the next commit (pre-commit hook)

Private means: any audio, Valve game files and caption text, model weights and arrays, large
binaries, and text copied from the private corpus (GLaDOS's dialogue, the song's words, the
YouTube captions, the game's caption file). The last check needs the private corpus on this
machine; where it is missing (a fresh clone, CI) that check is skipped and says so.

Standard library only, so the hook runs with any python3.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                           text=True, check=True).stdout.strip())

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aif", ".aiff", ".wma",
             ".webm", ".mka"}
BLOCKED_EXT = {".vpk", ".vcd", ".onnx", ".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".npy",
               ".npz", ".pkl"}
BLOCKED_NAME = re.compile(r"^(closecaption|subtitles)_", re.I)
BINARY_LIMIT = 512 * 1024
NGRAM = 8
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Where private text lives. Paths are relative to the repo root unless absolute.
PRIVATE_TEXT_GLOBS = [
    "corpus/**/*.words.tsv",
    "corpus/**/*.description",
    "corpus/**/*.vtt",
    "corpus/*.tsv",
    "corpus/**/closecaption_english.txt",
    "corpus/**/subtitles_english.txt",
]
PRIVATE_TEXT_DIRS = [Path.home() / ".local/share/clawed-voice/source"]


def game_caption_files():
    """The English caption files of the Portal 2 install setup finds in Steam's libraries, wherever
    the game sits; the globs above only cover copies inside the repository."""
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from clawed_voice.setup_voice import find_portal2
    except ImportError:
        return []
    game = find_portal2()
    if game is None:
        return []
    return [*Path(game).glob("*/resource/closecaption_english.txt"), *Path(game).glob("*/resource/subtitles_english.txt")]


def sniff(data):
    """Name the kind of private binary the bytes start with, or None."""
    head = data[:16]
    if head[:4] == b"RIFF" and head[8:12] in (b"WAVE", b"AVI "):
        return "RIFF audio"
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "MP3 audio"
    if head[:4] in (b"fLaC", b"OggS", b"GGUF"):
        return head[:4].decode() + " data"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "AIFF audio"
    if head[4:8] == b"ftyp":
        return "MP4/M4A media"
    if head[:4] == b"\x1aE\xdf\xa3":
        return "Matroska/WebM media"
    if head[:4] == b"\x34\x12\xaa\x55":
        return "Valve VPK archive"
    if head[:6] == b"\x93NUMPY":
        return "NumPy array"
    return None


def candidates(staged):
    if staged:
        out = subprocess.run(["git", "diff", "--cached", "--name-only", "-z",
                              "--diff-filter=ACMRT"], cwd=ROOT, capture_output=True, check=True)
    else:
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others",
                              "--exclude-standard"], cwd=ROOT, capture_output=True, check=True)
    return [p for p in out.stdout.decode().split("\0") if p]


def read(path, staged):
    if staged:
        return subprocess.run(["git", "show", f":{path}"], cwd=ROOT, capture_output=True,
                              check=True).stdout
    return (ROOT / path).read_bytes()


def decode_text(raw):
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def private_ngrams():
    """8-word sequences from the private corpus, as a set of tuples, plus the files read."""
    files = set()
    for g in PRIVATE_TEXT_GLOBS:
        files.update(ROOT.glob(g))
    files.update(game_caption_files())
    for d in PRIVATE_TEXT_DIRS:
        if d.is_dir():
            files.update(d.glob("**/closecaption_english.txt"))
            files.update(d.glob("**/subtitles_english.txt"))
    grams = set()
    for f in sorted(files):
        text = decode_text(f.read_bytes())
        if f.name.endswith(".words.tsv"):
            text = " ".join(line.split("\t", 2)[-1] for line in text.splitlines())
        text = re.sub(r"<[^>]*>", " ", text)  # caption tags such as <clr:255,0,0>
        words = WORD.findall(text.lower())
        grams.update(tuple(words[i:i + NGRAM]) for i in range(len(words) - NGRAM + 1))
    return grams, sorted(files)


def main(argv):
    staged = "--staged" in argv
    paths = candidates(staged)
    grams, sources = private_ngrams()
    problems = []
    for p in paths:
        name = os.path.basename(p)
        ext = os.path.splitext(name)[1].lower()
        if p.startswith(("corpus/", "accuracychecking/")):
            problems.append((p, "inside a private folder"))
            continue
        if ext in AUDIO_EXT:
            problems.append((p, "audio file extension"))
            continue
        if ext in BLOCKED_EXT or BLOCKED_NAME.match(name):
            problems.append((p, "game file, caption file or model/array file"))
            continue
        try:
            raw = read(p, staged)
        except (OSError, subprocess.CalledProcessError):
            continue  # deleted in the working tree; nothing to add
        kind = sniff(raw)
        if kind:
            problems.append((p, f"contents are {kind}"))
            continue
        if b"\0" in raw[:8192]:
            if len(raw) > BINARY_LIMIT:
                problems.append((p, f"binary file over {BINARY_LIMIT // 1024} KB"))
            continue
        if grams:
            for n, line in enumerate(decode_text(raw).splitlines(), 1):
                words = WORD.findall(line.lower())
                hit = next((tuple(words[i:i + NGRAM]) for i in range(len(words) - NGRAM + 1)
                            if tuple(words[i:i + NGRAM]) in grams), None)
                if hit:
                    problems.append((f"{p}:{n}", f"8 words in a row from the private corpus "
                                                 f"(starting \"{' '.join(hit[:3])} ...\")"))
    mode = "staged files" if staged else "files git tracks or would add"
    if not grams:
        print("leak_check: no private corpus text on this machine; the copied-text check was "
              "skipped.")
    else:
        print(f"leak_check: compared against {len(grams)} word sequences from "
              f"{len(sources)} private text files.")
    if problems:
        print(f"leak_check: FAILED, {len(problems)} problem(s) in {len(paths)} {mode}:")
        for where, why in problems:
            print(f"  {where}: {why}")
        return 1
    print(f"leak_check: passed, {len(paths)} {mode} checked.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
