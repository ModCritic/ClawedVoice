"""The WORLD path's character controls on a synthetic vowel, each with a negative control."""
import numpy as np

from clawed_voice.world_path import (CANDIDATES, VOICE, Character, analyze, high_shelf_gain,
                                     low_shelf_gain, render)
from synth import SR, F0, band_balance_db, measured_f0, middle_of_first_vowel, synthetic_voice


def test_shelf_math():
    g = 20 * np.log10(low_shelf_gain(np.array([30.0, 5000.0]), SR, -10.0))
    assert abs(g[0] + 10) < 0.5   # full cut well below the corner
    assert abs(g[1]) < 0.3        # nothing well above it
    flat = 20 * np.log10(low_shelf_gain(np.array([30.0, 5000.0]), SR, 0.0))
    assert np.allclose(flat, 0, atol=1e-9)  # negative control: 0 dB changes nothing


def test_high_shelf_math():
    g = 20 * np.log10(high_shelf_gain(np.array([100.0, 7500.0]), SR, 6.0))
    assert abs(g[0]) < 0.3        # nothing well below the corner
    assert abs(g[1] - 6) < 1.0    # close to the full lift near the top of the band
    flat = 20 * np.log10(high_shelf_gain(np.array([100.0, 7500.0]), SR, 0.0))
    assert np.allclose(flat, 0, atol=1e-9)  # negative control: 0 dB changes nothing


def test_presence_lifts_the_top():
    x, _ = synthetic_voice()
    a = analyze(x, SR)
    mid = middle_of_first_vowel
    plain = band_balance_db(mid(render(a)), lo=(2500, 5000), hi=(300, 1000))
    bright = band_balance_db(mid(render(a, Character(presence_db=6))), lo=(2500, 5000), hi=(300, 1000))
    assert bright - plain > 3     # at least half the nominal lift over 2.5-5 kHz
    assert Character(presence_db=6).name == "p+0_low0_pres6"
    assert VOICE.name == "p+5_low6"  # negative control: no presence, no suffix


def test_pitch_shift():
    x, _ = synthetic_voice()
    a = analyze(x, SR)
    base = measured_f0(middle_of_first_vowel(render(a)))
    assert abs(base / F0 - 1) < 0.015
    up = measured_f0(middle_of_first_vowel(render(a, Character(pitch_semitones=3))))
    assert abs(up / (base * 2 ** (3 / 12)) - 1) < 0.015
    assert abs(up / base - 1) > 0.1  # negative control: the shift is measurable


def test_low_cut_lowers_the_low_band():
    x, _ = synthetic_voice()
    a = analyze(x, SR)
    plain = band_balance_db(middle_of_first_vowel(render(a)))
    cut = band_balance_db(middle_of_first_vowel(render(a, Character(low_cut_db=10))))
    again = band_balance_db(middle_of_first_vowel(render(a)))
    assert plain - cut > 5        # at least half the nominal cut over the 50-300 Hz band
    assert abs(plain - again) < 0.01  # negative control: rendering twice changes nothing


def test_candidates_are_the_six_choices():
    names = [c.name for c in CANDIDATES]
    assert names == ["p+3_low0", "p+3_low6", "p+3_low10", "p+5_low0", "p+5_low6", "p+5_low10"]


def test_the_chosen_voice_is_one_of_them():
    assert VOICE.name == "p+5_low6"
    assert VOICE in CANDIDATES
