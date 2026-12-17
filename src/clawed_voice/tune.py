"""The GLaDOS pass: hold the converted voice's pitch on her semitone notes, the way Valve processed
her lines, without moving it up or rebuilding the sound.

Valve's Portal developer commentary, as the Valve Developer Community wiki quotes it, describes the
lines as edited with "pitch constrained, pitch modulation suppressed, and the formant moved up"
(read 2026-11-18). Measured on her lines: 61% of voiced frames within 15 cents of a semitone on
the A440 grid (30% for natural speech), held notes about 110 ms long, glides between them at about
26 ms per semitone. The formants come through kNN-VC on their own, since it builds the voice from
her frames. The pitch doesn't: averaging four neighbors and blending in the song leaves it at
chance on the grid (22-33%).

So: WORLD's pitch track of the finished audio, held notes from it (snap.hold: a note moves only
after the pitch has been 0.6 semitone away for 30 ms), glides between notes (engine.glide_notes),
and TD-PSOLA moving each pitch period of the original audio by the ratio to its note. No
transposition (+5 semitones sounded younger) and no WORLD re-synthesis (it sounded bit-crushed in
the snapped renders of 2026-11-27). strength < 1 moves the pitch only that part of the way, which
also leaves that much of the wobble.
"""
import numpy as np

from .engine import glide_notes
from .psola import pitch_marks, psola
from .snap import _runs, hold, hz_midi
from .world_path import FRAME_MS, analyze


def note_track(f0):
    """Per 5 ms frame: the held note (float MIDI, glides included), nan where unvoiced."""
    f0 = np.asarray(f0, dtype=np.float64)
    voiced = f0 > 0
    notes = np.full(len(f0), np.nan)
    s = hz_midi(np.where(voiced, f0, 1.0))
    for a, b in _runs(voiced):
        if b - a >= 2:
            notes[a:b] = glide_notes(hold(s[a:b]))
    return notes


def tune(x, sr, strength=1.0, semitones=0):
    """x with its pitch held on semitone notes, moved by a whole number of semitones (so the notes
    stay on the grid; PSOLA keeps the formants where they are). Returns (audio, f0 before, notes)."""
    assert float(semitones).is_integer(), "a whole number of semitones keeps the notes on the grid"
    x = np.asarray(x, dtype=np.float64)
    f0 = analyze(x, sr).f0
    notes = note_track(f0)
    marks, voiced = pitch_marks(x, sr, f0, FRAME_MS)
    hop = sr * FRAME_MS / 1000.0
    frame = np.clip((marks / hop).astype(int), 0, len(f0) - 1)
    have = f0[frame]
    want = notes[frame]
    ok = voiced & (have > 0) & ~np.isnan(want)
    factor = np.ones(len(marks))
    factor[ok] = 2 ** ((strength * (want[ok] - hz_midi(have[ok])) + semitones) / 12)
    return psola(x, marks, voiced, pitch_factor=factor), f0, notes
