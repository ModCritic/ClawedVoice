"""Pitch snap for the neural route, each check with a negative control."""
import numpy as np

from clawed_voice import snap
from clawed_voice.engine import midi_hz
from clawed_voice.world_path import Character, analyze

FRAMES = 200  # 1 s of 5 ms frames


def on_grid(s, cents=15):
    s = np.asarray(s)[~np.isnan(s)]
    return np.mean(np.abs(s - np.round(s)) * 100 <= cents)


def test_a_slide_becomes_held_notes():
    f0 = midi_hz(np.linspace(55, 61, FRAMES))           # a smooth 6-semitone slide
    notes = snap.snap_notes(f0, spread=None)
    held = np.diff(notes) == 0
    assert held.mean() > 0.6                            # mostly flat plateaus...
    assert on_grid(notes) > 0.6                         # ...on semitones
    # negative control: the slide itself is neither held nor on the grid
    s = snap.hz_midi(f0)
    assert (np.diff(s) == 0).mean() == 0 and on_grid(s) < 0.4


def test_median_moves_to_her_register_and_spread_to_hers():
    f0 = midi_hz(57 + 11 * np.sin(np.linspace(0, 6 * np.pi, FRAMES)))   # +-11 st around MIDI 57
    notes = snap.snap_notes(f0)
    assert abs(np.median(notes) - snap.HER_MEDIAN) <= 1
    p5, p95 = np.percentile(notes, [5, 95])
    assert 9 <= p95 - p5 <= 13
    # negative control: without the spread scaling, the 22-semitone source spread stays wide
    wide = snap.snap_notes(f0, spread=None)
    assert np.percentile(wide, 95) - np.percentile(wide, 5) > 18


def test_small_wobble_holds_one_note():
    s = 57.3 + 0.4 * np.sin(np.linspace(0, 20 * np.pi, FRAMES))         # vibrato reaching 57.7
    assert len(set(snap.hold(s))) == 1
    # negative controls: plain rounding flips to 58 at each peak, and so does a tighter hold
    assert len(set(np.round(s))) > 1
    assert len(set(snap.hold(s, hold_st=0.1, hold_frames=2))) > 1


def test_short_blip_keeps_the_note():
    s = np.full(FRAMES, 57.0)
    s[100:103] = 60                                       # 15 ms excursion, under HOLD_MS
    assert set(snap.hold(s)) == {57.0}
    s[100:120] = 60                                       # negative control: 100 ms moves it
    assert 60.0 in set(snap.hold(s))


def test_unvoiced_frames_stay_unvoiced():
    f0 = midi_hz(np.full(FRAMES, 57.0))
    f0[80:120] = 0
    notes = snap.snap_notes(f0, spread=None)
    assert np.isnan(notes[80:120]).all() and not np.isnan(notes[:80]).any()


def _sweep(sr=24000, lo=55.0, hi=61.0, seconds=1.0):
    """A harmonic tone (20 harmonics) whose pitch slides from MIDI lo to hi."""
    t = np.arange(int(sr * seconds)) / sr
    phase = 2 * np.pi * np.cumsum(midi_hz(np.linspace(lo, hi, len(t)))) / sr
    return sum(np.sin(k * phase) / k for k in range(1, 21)) * 0.1, sr


def test_rendered_pitch_lands_on_the_grid():
    x, sr = _sweep()
    y, _, notes = snap.render_snapped(x, sr, character=Character(pitch_semitones=5))
    out = analyze(y, sr).f0
    s = snap.hz_midi(out[out > 0])
    inner = s[len(s) // 10: -len(s) // 10]                # skip the onsets
    assert on_grid(inner) > 0.6
    assert abs(np.median(inner) - (snap.HER_MEDIAN + 5)) <= 1.5
    # negative control: the source sweep isn't on the grid
    src = analyze(x, sr).f0
    s0 = snap.hz_midi(src[src > 0])
    assert on_grid(s0[len(s0) // 10: -len(s0) // 10]) < 0.45


def test_contour_from_another_track():
    x, sr = _sweep(lo=57, hi=57.01)                       # a flat tone...
    f0_len = len(analyze(x, sr).f0)
    contour = midi_hz(np.linspace(50, 62, f0_len))        # ...told to follow a 12-semitone slide
    _, _, notes = snap.render_snapped(x, sr, contour=contour, spread=None)
    v = notes[~np.isnan(notes)]
    assert len(set(v.round(3))) > 5
    # negative control: following its own flat pitch gives one note
    _, _, own = snap.render_snapped(x, sr, spread=None)
    w = own[~np.isnan(own)]
    assert len(set(w[5:-5].round(3))) == 1
