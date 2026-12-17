"""Synthetic test signals shared by the tests, and the measurements they check with."""
import numpy as np
from scipy.signal import lfilter

SR = 16000
F0 = 140.0
FP_MS = 5.0


def resonator(x, freq, bw):
    r = np.exp(-np.pi * bw / SR)
    a = [1, -2 * r * np.cos(2 * np.pi * freq / SR), r * r]
    return lfilter([1 - r], a, x)


def synthetic_voice():
    """0.6 s vowel at 140 Hz, 0.2 s of noise, 0.6 s vowel again; returns signal and f0 track."""
    n_v = int(0.6 * SR)
    pulses = np.zeros(n_v)
    pulses[:: int(round(SR / F0))] = 1.0
    vowel = resonator(resonator(pulses, 700, 90), 1200, 110)
    vowel /= np.abs(vowel).max()
    noise = np.random.default_rng(0).normal(0, 0.1, int(0.2 * SR))
    x = np.concatenate([vowel, noise, vowel])
    frames = int(len(x) / (SR * FP_MS / 1000)) + 1
    t = np.arange(frames) * FP_MS / 1000
    f0 = np.where((t < 0.6) | (t >= 0.8), F0, 0.0)
    return x, f0


def measured_f0(x):
    """Pitch of a steady voiced stretch by autocorrelation, searched over 80-400 Hz."""
    x = x - x.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    lo, hi = int(SR / 400), int(SR / 80)
    return SR / (lo + int(np.argmax(ac[lo:hi])))


def middle_of_first_vowel(y, scale=1.0):
    return y[int(0.15 * SR * scale): int(0.45 * SR * scale)]


def band_balance_db(x, lo=(50, 300), hi=(1000, 3000)):
    """Energy in the low band over energy in the mid band, dB."""
    s = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return 10 * np.log10(s[(f >= lo[0]) & (f < lo[1])].sum() / s[(f >= hi[0]) & (f < hi[1])].sum())
