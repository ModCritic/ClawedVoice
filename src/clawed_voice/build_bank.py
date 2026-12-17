"""Build the unit bank from aligned lines.

Usage: python -m clawed_voice.build_bank <TextGrid folder> <source folder> <bank folder> [--workers N] [--prefs-only]

<TextGrid folder> holds MFA's output, one <pack>__<name>.TextGrid per line; <source folder> holds
the extracted lines at wav/<pack>/<name>.wav (the game's own files, analyzed at their own sample
rate, not the 16 kHz copies the aligner used). Writes
  <bank>/lines/<pack>__<name>.npz   each line's coded WORLD analysis
  <bank>/units.npz, <bank>/meta.json   the unit index
  <bank>/prefer.json                 her usual pronunciation of words CMUdict lists several ways
Resumable: a line whose analysis exists is skipped, and each analysis is written under a temporary
name and renamed, so a killed run never leaves a half-written file.
"""
import argparse
import glob
import json
import os
import subprocess
import time
from multiprocessing import Pool

import numpy as np

from . import textgrid
from .bank import FRAME_MS, MCEP_DIM, code_line, units_for_line

WORD_POS = ["inside", "across", "edge"]


def _decode(path):
    sr = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                             "stream=sample_rate", "-of", "csv=p=0", path],
                            check=True, capture_output=True, text=True).stdout.strip())
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-f", "f64le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float64).copy(), sr


def _analyze(job):
    name, wav, out = job
    if os.path.exists(out):
        return name, "kept"
    x, sr = _decode(wav)
    tmp = out + ".partial.npz"
    np.savez(tmp, **code_line(x, sr))
    os.replace(tmp, out)
    return name, "analyzed"


def write_prefs(textgrids, bank):
    """prefer.json: for words CMUdict lists several ways, the one she said most (frontend)."""
    from .frontend import count_variants, load_lexicon, preferred_variants
    counts = count_variants(sorted(glob.glob(os.path.join(textgrids, "*.TextGrid"))))
    prefs = preferred_variants(counts, load_lexicon())
    os.makedirs(bank, exist_ok=True)
    with open(os.path.join(bank, "prefer.json"), "w") as f:
        json.dump(prefs, f, indent=0, sort_keys=True)
    print(f"prefer.json: {len(prefs)} words where her usual pronunciation isn't CMUdict's first")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("textgrids")
    ap.add_argument("source")
    ap.add_argument("bank")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prefs-only", action="store_true",
                    help="only (re)write prefer.json, her preferred pronunciations")
    a = ap.parse_args(argv)
    write_prefs(a.textgrids, a.bank)
    if a.prefs_only:
        return
    lines_dir = os.path.join(a.bank, "lines")
    os.makedirs(lines_dir, exist_ok=True)
    names = sorted(os.path.basename(p)[:-9] for p in glob.glob(os.path.join(a.textgrids, "*.TextGrid")))
    jobs = []
    for n in names:
        pack, stem = n.split("__", 1)
        jobs.append((n, os.path.join(a.source, "wav", pack, stem + ".wav"), os.path.join(lines_dir, n + ".npz")))
    t0 = time.time()
    done = {"kept": 0, "analyzed": 0}
    with Pool(a.workers) as pool:
        for i, (_, how) in enumerate(pool.imap_unordered(_analyze, jobs), 1):
            done[how] += 1
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} lines, {time.time() - t0:.0f} s", flush=True)
    print(f"lines: {done['analyzed']} analyzed, {done['kept']} already there, {time.time() - t0:.0f} s", flush=True)

    phone_ids, cols = {}, {k: [] for k in ("line", "left", "right", "start", "join", "end", "word_pos",
                                            "phrase_pos", "note", "edge_start", "edge_join", "edge_end")}
    for li, n in enumerate(names):
        tg = textgrid.read(os.path.join(a.textgrids, n + ".TextGrid"))
        z = np.load(os.path.join(lines_dir, n + ".npz"))
        mcep = z["mcep"]

        def frame(t):
            return mcep[min(max(int(round(t * 1000 / FRAME_MS)), 0), len(mcep) - 1)]
        for u in units_for_line(n, tg.get("phones", []), tg.get("words", []), z["f0"]):
            cols["line"].append(li)
            cols["left"].append(phone_ids.setdefault(u.left, len(phone_ids)))
            cols["right"].append(phone_ids.setdefault(u.right, len(phone_ids)))
            for k in ("start", "join", "end", "phrase_pos", "note"):
                cols[k].append(getattr(u, k))
            cols["word_pos"].append(WORD_POS.index(u.word_pos))
            cols["edge_start"].append(frame(u.start))
            cols["edge_join"].append(frame(u.join))
            cols["edge_end"].append(frame(u.end))
    arrays = {k: np.asarray(v, dtype=np.float32 if k.startswith(("start", "join", "end", "phrase", "note", "edge"))
                            else np.int32) for k, v in cols.items()}
    np.savez(os.path.join(a.bank, "units.npz"), **arrays)
    meta = {"lines": names, "phones": sorted(phone_ids, key=phone_ids.get), "word_pos": WORD_POS,
            "mcep_dim": MCEP_DIM, "frame_ms": FRAME_MS, "units": len(cols["line"]),
            "built": time.strftime("%Y-%m-%d %H:%M")}
    with open(os.path.join(a.bank, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"units: {meta['units']} from {len(names)} lines, {len(phone_ids)} phone labels")


if __name__ == "__main__":
    main()
