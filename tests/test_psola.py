"""TD-PSOLA on a synthetic vowel with a noise burst in the middle.

Each check comes with a negative control showing the check can fail: the pitch measurement tells
140 Hz from 176 Hz, and the round-trip test rejects a signal that was changed slightly.
"""
import numpy as np

from clawed_voice.psola import pitch_marks, psola
from synth import FP_MS, F0, SR, measured_f0, middle_of_first_vowel, synthetic_voice


def snr_db(ref, out):
    return 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - out) ** 2))


def test_marks_follow_the_pitch():
    x, f0 = synthetic_voice()
    marks, voiced = pitch_marks(x, SR, f0, FP_MS)
    spacing = np.diff(marks[voiced][:20])
    assert np.all(np.abs(spacing - SR / F0) <= 2)
    assert (~voiced).sum() > 30  # the noise burst got 5 ms marks


def test_pitch_measurement_can_tell_the_difference():
    x, _ = synthetic_voice()
    got = measured_f0(middle_of_first_vowel(x))
    assert abs(got / F0 - 1) < 0.01
    assert abs(got / (F0 * 2 ** (4 / 12)) - 1) > 0.05  # negative control


def test_unchanged_round_trip_gives_back_the_input():
    x, f0 = synthetic_voice()
    marks, voiced = pitch_marks(x, SR, f0, FP_MS)
    y = psola(x, marks, voiced)
    inner = slice(int(0.05 * SR), len(x) - int(0.05 * SR))
    assert snr_db(x[inner], y[inner]) > 60
    # Negative control: a 2% pitch change must fail the same test.
    z = psola(x, marks, voiced, pitch_factor=1.02)
    assert snr_db(x[inner], z[inner]) < 20


def test_pitch_up_four_semitones_keeps_length():
    x, f0 = synthetic_voice()
    marks, voiced = pitch_marks(x, SR, f0, FP_MS)
    factor = 2 ** (4 / 12)
    y = psola(x, marks, voiced, pitch_factor=factor)
    assert len(y) == len(x)
    assert abs(measured_f0(middle_of_first_vowel(y)) / (F0 * factor) - 1) < 0.01


def test_time_stretch_keeps_pitch():
    x, f0 = synthetic_voice()
    marks, voiced = pitch_marks(x, SR, f0, FP_MS)
    y = psola(x, marks, voiced, time_factor=1.5)
    assert len(y) == round(len(x) * 1.5)
    assert abs(measured_f0(middle_of_first_vowel(y, 1.5)) / F0 - 1) < 0.01
