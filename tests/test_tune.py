"""The GLaDOS pass, each check with a negative control."""
import numpy as np

from clawed_voice import snap, tune
from clawed_voice.engine import midi_hz
from clawed_voice.world_path import analyze

SR = 24000


def sweep(lo=55.3, hi=58.7, seconds=1.2, wobble=0.0):
    """A harmonic tone sliding from MIDI lo to hi, optionally with a 5 Hz vibrato in semitones."""
    t = np.arange(int(SR * seconds)) / SR
    s = np.linspace(lo, hi, len(t)) + wobble * np.sin(2 * np.pi * 5 * t)
    phase = 2 * np.pi * np.cumsum(midi_hz(s)) / SR
    return sum(np.sin(k * phase) / k for k in range(1, 16)) * 0.1


def grid_share(x, cents=15):
    f0 = analyze(x, SR).f0
    s = snap.hz_midi(f0[f0 > 0])
    s = s[len(s) // 10: -len(s) // 10]
    return np.mean(np.abs(s - np.round(s)) * 100 <= cents), np.median(s)


def test_the_pitch_lands_on_the_grid_without_moving():
    x = sweep()
    y, _, _ = tune.tune(x, SR)
    share, med = grid_share(y)
    share0, med0 = grid_share(x)
    assert share > 0.6 and share0 < 0.45
    assert abs(med - med0) < 0.6                   # held at its own pitch, not transposed
    assert len(y) == len(x)                       # the timing doesn't change


def test_strength_zero_changes_nothing():
    x = sweep()
    y, _, _ = tune.tune(x, SR, strength=0.0)
    edge = SR // 100                              # past PSOLA's last pitch mark the tail isn't rebuilt exactly
    assert np.allclose(y[:-edge], x[:-edge], atol=1e-9)
    # negative control: full strength does change it
    y1, _, _ = tune.tune(x, SR, strength=1.0)
    assert not np.allclose(y1[:-edge], x[:-edge], atol=1e-3)


def test_wobble_is_flattened():
    x = sweep(lo=57.3, hi=57.3, wobble=0.35)       # a held note with vibrato
    y, _, _ = tune.tune(x, SR)
    def spread(z):
        f0 = analyze(z, SR).f0
        s = snap.hz_midi(f0[f0 > 0])
        return np.std(s[len(s) // 10: -len(s) // 10])
    assert spread(y) < 0.5 * spread(x)


def test_a_whole_semitone_offset_moves_it_and_stays_on_the_grid():
    x = sweep()
    y0, _, _ = tune.tune(x, SR)
    y2, _, _ = tune.tune(x, SR, semitones=-2)
    share0, med0 = grid_share(y0)
    share2, med2 = grid_share(y2)
    assert abs((med2 - med0) + 2) < 0.3 and share2 > 0.6
    # negative control: without the offset the median stays where the tuned one is
    assert abs(med0 - grid_share(tune.tune(x, SR, semitones=0)[0])[1]) < 0.05
