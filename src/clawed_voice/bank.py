"""The unit bank: every phone pair in her aligned recordings, indexed for the unit picker.

Built once on each user's machine from their own game files and never shipped. Two layers:

- Line analyses: WORLD parameters for each aligned line, stored once (pitch track, the spectral
  envelope coded as MCEP_DIM mel-cepstral coefficients per 5 ms frame, aperiodicity coded in
  bands). Units point into these instead of holding copies.
- The unit index: one row per phone pair, from the middle of the first phone to the middle of the
  second (a diphone), with what the picker scores on: the phones with stress, where the pair sits
  in its word and phrase, the held note it sits on, and the spectra at both edges for join costs.
"""
from dataclasses import dataclass

import numpy as np
import pyworld as pw

from .world_path import FRAME_MS, analyze

MCEP_DIM = 60
SILENCE = {"", "sil", "sp"}
EDGE_SIL_S = 0.06  # how much of a neighboring silence a unit at a phrase edge keeps


def code_line(x, sr):
    """WORLD analysis of one line, compressed: f0 (Hz), mel-cepstrum, band aperiodicity."""
    a = analyze(x, sr)
    return {"f0": a.f0.astype(np.float32),
            "mcep": pw.code_spectral_envelope(a.sp, sr, MCEP_DIM).astype(np.float32),
            "bap": pw.code_aperiodicity(a.ap, sr).astype(np.float32),
            "sr": np.int32(sr), "n_samples": np.int64(a.n_samples)}


def decode_envelope(mcep, sr, fft_size):
    return pw.decode_spectral_envelope(np.ascontiguousarray(mcep, dtype=np.float64), sr, fft_size)


@dataclass
class Unit:
    line: str
    left: str           # phone with stress digit, or "sil"
    right: str
    start: float        # seconds in the line: middle of the left phone
    join: float         # the boundary between the two phones
    end: float          # middle of the right phone
    word_pos: str       # where the join falls: "inside" a word, "across" two words, or "edge" of a phrase
    phrase_pos: float   # 0 at the start of the stretch of speech, 1 at its end
    note: float         # median pitch over the unit's voiced frames, in MIDI semitones; nan if unvoiced


def _word_index(t, words):
    for i, (a, b, lab) in enumerate(words):
        if a <= t < b and lab not in SILENCE:
            return i
    return -1


def units_for_line(line, phones, words, f0):
    """Every phone pair in one aligned line. phones and words are (start, end, label) lists from
    the TextGrid; f0 is the line's pitch track at FRAME_MS. Pairs touching spoken noise (spn, a
    word the dictionary lacked) are left out."""
    units = []
    runs, run = [], []
    for p in phones:
        if p[2] in SILENCE:
            if run:
                runs.append(run)
            run = []
        else:
            run.append(p)
    if run:
        runs.append(run)
    for run in runs:
        r0, r1 = run[0][0], run[-1][1]
        seq = [(r0 - EDGE_SIL_S * 2, r0, "sil")] + run + [(r1, r1 + EDGE_SIL_S * 2, "sil")]
        for (a0, a1, a), (b0, b1, b) in zip(seq, seq[1:]):
            if "spn" in (a, b):
                continue
            start, join, end = (a0 + a1) / 2, a1, (b0 + b1) / 2
            if a == "sil" or b == "sil":
                pos = "edge"
            else:
                pos = "inside" if _word_index(a0, words) == _word_index(b0, words) else "across"
            i0, i1 = int(start * 1000 / FRAME_MS), int(end * 1000 / FRAME_MS) + 1
            v = f0[max(i0, 0): i1]
            v = v[v > 0]
            note = float(np.median(69 + 12 * np.log2(v / 440.0))) if len(v) else float("nan")
            units.append(Unit(line, a, b, start, join, end, pos,
                              (join - r0) / max(r1 - r0, 1e-9), note))
    return units
