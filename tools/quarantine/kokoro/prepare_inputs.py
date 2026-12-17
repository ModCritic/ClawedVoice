"""Inputs for the Kokoro + kNN-VC quarantine run, made on the host with the engine's own front end.

Usage: .venv/bin/python -I -W ignore tools/quarantine/kokoro/prepare_inputs.py <script.md> <kokoro tokenizer.json> <source dir> <out dir> <line id> ...

Writes <out dir>/lines.json: for each line, its phrases as Kokoro token ids (our phonemes through
src/clawed_voice/misaki.py, so Kokoro's own espeak-backed text pipeline is never used) with the
pause after each; and <out dir>/ref/*.wav: her unflagged Peer Review lines (lossless) at 16 kHz
mono, the reference set kNN-VC matches against. The lines and her audio are private, and the
bundle they go into stays outside the repo.
"""
import csv
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
from clawed_voice import misaki  # noqa: E402
from clawed_voice.engine import Voice  # noqa: E402


def main(script, tokenizer, source, out, *line_ids):
    vocab = json.load(open(tokenizer))["model"]["vocab"]
    lines = {m.group(1): m.group(2) for m in re.finditer(r"^\| ([A-E]\d\d[a-c]?) \| (.+?) \|$", open(script).read(), flags=re.M)}
    fe = Voice().frontend
    os.makedirs(os.path.join(out, "ref"), exist_ok=True)
    data = {}
    for lid in line_ids:
        parts = misaki.text(fe, lines[lid])
        data[lid] = [{"phonemes": p, "ids": misaki.tokens(p, vocab), "pause_ms": ms} for p, ms in parts]
        assert all(len(x["ids"]) <= 510 for x in data[lid])
    with open(os.path.join(out, "lines.json"), "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    flagged = {r["file"] for r in csv.DictReader(open(os.path.join(source, "flags.tsv")), delimiter="\t")
               if r["pack"] == "portal2_dlc1" and r["flags"]}
    n = 0
    wav_dir = os.path.join(source, "wav", "portal2_dlc1")
    for name in sorted(os.listdir(wav_dir)):
        if name.endswith(".wav") and name not in flagged:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(wav_dir, name), "-ac", "1", "-ar", "16000",
                            "-sample_fmt", "s16", os.path.join(out, "ref", name)], check=True)
            n += 1
    print(f"{len(data)} lines, {sum(len(v) for v in data.values())} phrases; {n} reference lines")


if __name__ == "__main__":
    main(*sys.argv[1:])
