"""Snap a natural voice's pitch to held semitone notes in her register, then give it her character.

For the neural route (2026-11-27). Kokoro speaks with human timing and intonation, but its
pitch slides. GLaDOS holds each note on the A440 semitone grid and jumps between notes (61% of
her frames sit within 15 cents of a semitone). This keeps the
shape of the source's contour and turns it into her kind of pitch:
1. take the WORLD pitch track of the source (or a given contour on the same 5 ms frames);
2. move it so its median sits on her plateau median, MIDI 51, and scale its p5-p95 spread to
   hers, 11 semitones (MIDI 47-58);
3. hold the current note until the smoothed pitch has stayed more than HOLD_ST away from it for
   HOLD_MS, then jump to the nearest semitone; a wobble smaller than that stays on one note;
4. glide between notes at her 26 ms per semitone (engine.glide_notes);
5. render with world_path.render and the chosen character (VOICE: +5 semitones, 6 dB low cut).
"""
import numpy as np

from .engine import glide_notes, midi_hz
from .world_path import FRAME_MS, VOICE, analyze, render

HER_MEDIAN = 51.0
HER_SPREAD = 11.0          # p5 to p95 of her plateau notes, in semitones
HOLD_ST = 0.6
HOLD_MS = 30.0
SMOOTH_MS = 35.0


def hz_midi(f):
    return 69 + 12 * np.log2(np.asarray(f, dtype=np.float64) / 440.0)


def _runs(mask):
    """(start, stop) of each run of True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _median_smooth(s, frames):
    half = frames // 2
    return np.array([np.median(s[max(i - half, 0): i + half + 1]) for i in range(len(s))])


def hold(s, hold_st=HOLD_ST, hold_frames=None):
    """Held semitone notes from one voiced run's pitch (float MIDI per frame). A departure that
    lasts hold_frames starts a new note where the departure began; a shorter one, even at the
    end of the run, doesn't. Each note is then the rounded median of all the frames it covers,
    so an onset scoop or a glide in progress doesn't pick it, and neighbors that round to the
    same semitone merge."""
    hold_frames = hold_frames or max(int(round(HOLD_MS / FRAME_MS)), 1)
    s = _median_smooth(s, max(int(round(SMOOTH_MS / FRAME_MS)), 1))
    starts = [0]
    note = np.median(s[:hold_frames])
    for i in range(len(s)):
        if abs(s[i] - note) > hold_st:
            j = i
            while j < len(s) and abs(s[j] - note) > hold_st and j - i < hold_frames:
                j += 1
            if j - i >= hold_frames:
                starts.append(i)
                note = np.median(s[i:j])
    bounds = starts + [len(s)]
    out = np.empty(len(s))
    for a, b in zip(bounds[:-1], bounds[1:]):
        out[a:b] = np.round(np.median(s[a:b]))
    return out


def snap_notes(f0, median=HER_MEDIAN, spread=HER_SPREAD):
    """Per-frame notes (float MIDI with glides) from an f0 track in Hz; nan where f0 is 0."""
    f0 = np.asarray(f0, dtype=np.float64)
    voiced = f0 > 0
    notes = np.full(len(f0), np.nan)
    if not voiced.any():
        return notes
    s = hz_midi(np.where(voiced, f0, 1.0))
    p5, p50, p95 = np.percentile(s[voiced], [5, 50, 95])
    scale = spread / (p95 - p5) if spread and p95 - p5 > 1e-6 else 1.0
    s = median + (s - p50) * scale
    for a, b in _runs(voiced):
        notes[a:b] = glide_notes(hold(s[a:b]))
    return notes


def render_snapped(x, sr, contour=None, character=VOICE, median=HER_MEDIAN, spread=HER_SPREAD):
    """x rendered with snapped pitch. contour, if given, is an f0 track (Hz, 5 ms frames, from the
    same timeline) whose shape the notes follow instead of x's own; x's voicing still decides
    which frames are voiced, and a voiced frame the contour has no pitch for takes the nearest
    note. Returns (audio, analysis, notes)."""
    a = analyze(x, sr)
    src = a.f0 if contour is None else np.resize(np.asarray(contour, dtype=np.float64), len(a.f0))
    if contour is not None and len(contour) < len(a.f0):
        src[len(contour):] = 0
    notes = snap_notes(src, median, spread)
    voiced = a.f0 > 0
    known = np.flatnonzero(~np.isnan(notes))
    if len(known):
        nearest = known[np.clip(np.searchsorted(known, np.arange(len(notes))), 0, len(known) - 1)]
        prev = known[np.clip(np.searchsorted(known, np.arange(len(notes))) - 1, 0, len(known) - 1)]
        pick = np.where(np.abs(prev - np.arange(len(notes))) < np.abs(nearest - np.arange(len(notes))), prev, nearest)
        filled = np.where(np.isnan(notes), notes[pick], notes)
    else:
        filled = np.full(len(notes), HER_MEDIAN)
    f0 = np.where(voiced, midi_hz(filled), 0.0)
    return render(a, character, f0=f0), a, np.where(voiced, filled, np.nan)
