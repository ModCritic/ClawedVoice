"""Brightness for the converted voice: a presence bell, an EQ matched to a reference's spectrum,
and the band above the converter's ceiling borrowed from the source.

kNN-VC renders at 16 kHz, so nothing above 8 kHz survives, and the WORLD re-synthesis of the
snapped versions (snap.py) sounded crunchy. Everything here is a fixed filter applied to the
finished waveform in the frequency domain (one FFT of the whole utterance, zero phase, so no part
of the signal moves in time), numpy only:
- bell(): a peaking EQ around 3.5 kHz, where the song's vocal measured about 4 dB brighter than
  her speech (2026-11-21). A bell rather than a shelf, since a shelf keeps rising into 6-8 kHz,
  where the vocoder's own buzz and every /s/ sit.
- match_curve(): the difference between two long-term average spectra, smoothed to third
  octaves, leveled at 1-2.5 kHz, applied only between 1.5 and 7 kHz (below that the song's sung
  pitch decides the spectrum, above it the separation's cymbal bleed does), capped at +-4 dB.
- air_splice(): the source's band above about 7 kHz (Kokoro renders at 24 kHz), lined up with the
  converted audio by cross-correlating the 4-7 kHz envelopes both have, scaled to meet the
  converted band at the seam, and added through complementary zero-phase crossover masks.
"""
import numpy as np

PAD_S = 0.1


def _apply(x, sr, gain):
    """x filtered by gain(freqs) (linear amplitude), zero phase."""
    pad = int(PAD_S * sr)
    xp = np.pad(np.asarray(x, dtype=np.float64), pad)
    spec = np.fft.rfft(xp)
    freqs = np.fft.rfftfreq(len(xp), 1 / sr)
    return np.fft.irfft(spec * gain(freqs), len(xp))[pad: pad + len(x)]


def bell_gain(freqs, sr, center_hz, gain_db, q=1.0):
    """Amplitude response of the audio EQ cookbook's peaking filter."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * center_hz / sr
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a])
    d = np.array([1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a])
    z = np.exp(-1j * 2 * np.pi * np.asarray(freqs) / sr)
    return np.abs(np.polyval(b[::-1], z) / np.polyval(d[::-1], z))


def bell(x, sr, gain_db, center_hz=3500.0, q=1.0):
    return _apply(x, sr, lambda f: bell_gain(f, sr, center_hz, gain_db, q))


def ltas_db(x, sr, n_fft=1024, mask=None):
    """Long-term average spectrum (dB per FFT bin) over 50%-overlapping Hann frames; mask, if
    given, keeps only frames whose center sample it marks True."""
    x = np.asarray(x, dtype=np.float64)
    hop = n_fft // 2
    win = np.hanning(n_fft)
    starts = range(0, max(len(x) - n_fft, 0) + 1, hop)
    power, used = np.zeros(n_fft // 2 + 1), 0
    for s in starts:
        if mask is not None and not mask[min(s + n_fft // 2, len(mask) - 1)]:
            continue
        power += np.abs(np.fft.rfft(x[s:s + n_fft] * win)) ** 2
        used += 1
    return np.fft.rfftfreq(n_fft, 1 / sr), 10 * np.log10(power / max(used, 1) + 1e-20)


def third_octave(freqs, db):
    """Each bin averaged (in power) over the third octave centered on it."""
    out = np.empty_like(db)
    p = 10 ** (db / 10)
    for i, f in enumerate(freqs):
        sel = (freqs >= f * 2 ** (-1 / 6)) & (freqs <= f * 2 ** (1 / 6)) if f > 0 else freqs == 0
        out[i] = 10 * np.log10(p[sel].mean())
    return out


def match_curve(freqs, have_db, want_db, lo_hz=1500.0, hi_hz=7000.0, cap_db=4.0, anchor=(1000.0, 2500.0)):
    """Gain in dB per frequency that moves `have` toward `want`: smoothed, leveled so the average
    difference over `anchor` is 0 (a change of balance, not of level), capped, and faded to 0 over
    half an octave outside [lo_hz, hi_hz]. The default anchor is the core of speech, so the curve
    lifts or cuts what sits above it; anchoring over the whole band instead turned the song's
    4-5 kHz peak into a 4 dB cut at 1.5-3 kHz (2026-11-27)."""
    diff = third_octave(freqs, want_db) - third_octave(freqs, have_db)
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    ref = (freqs >= anchor[0]) & (freqs <= anchor[1])
    diff = np.clip(diff - diff[ref].mean(), -cap_db, cap_db)
    lf = np.log2(np.maximum(freqs, 1.0))
    fade = np.clip(np.minimum(lf - (np.log2(lo_hz) - 0.5), (np.log2(hi_hz) + 0.5) - lf) / 0.5, 0, 1)
    fade[band] = 1.0
    return diff * (0.5 - 0.5 * np.cos(np.pi * fade))


def apply_curve(x, sr, curve_freqs, curve_db):
    return _apply(x, sr, lambda f: 10 ** (np.interp(f, curve_freqs, curve_db) / 20))


def resample_fft(x, sr_in, sr_out):
    """Band-limited resampling by zero-padding or cutting the spectrum."""
    n_out = int(round(len(x) * sr_out / sr_in))
    spec = np.fft.rfft(np.asarray(x, dtype=np.float64))
    m = n_out // 2 + 1
    spec = np.concatenate([spec, np.zeros(max(m - len(spec), 0))])[:m]
    return np.fft.irfft(spec, n_out) * (n_out / len(x))


def _band(x, sr, lo, hi):
    return _apply(x, sr, lambda f: ((f >= lo) & (f <= hi)).astype(float))


def lag_samples(a, b, sr, lo=4000.0, hi=7000.0, max_ms=40.0):
    """Samples by which b runs late against a, from their lo-hi band envelopes (5 ms smoothing):
    the lag within max_ms where the envelopes' cross-correlation peaks. One FFT gives every lag's
    score; it was one np.dot per lag (about 1,900 per sentence), and with another job on every core
    OpenBLAS's thread pool made those 5-10 s. Same lags as that loop
    (tests/test_tone.py)."""
    def env(x):
        e = np.abs(_band(x, sr, lo, hi))
        k = max(int(0.005 * sr), 1)
        return np.convolve(e, np.ones(k) / k, mode="same")
    ea, eb = env(a), env(b)
    n = min(len(ea), len(eb))
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    m = int(max_ms / 1000 * sr)
    size = 1 << (2 * n + m).bit_length()       # room for every lag up to m without wrapping around
    corr = np.fft.irfft(np.conj(np.fft.rfft(ea, size)) * np.fft.rfft(eb, size), size)
    lags = np.arange(-m, m + 1)
    score = corr[lags % size]
    score[np.abs(lags) >= n] = 0.0             # no overlap: the loop's empty dot product
    return int(lags[int(np.argmax(score))])


def air_splice(converted, sr_conv, source, sr_src, cross_hz=7000.0, width_hz=1000.0):
    """converted (band-limited at sr_conv / 2) with the source's band above cross_hz added.
    Returns (audio at sr_src, how many ms late the converted audio ran against the source, gain
    applied to the source band)."""
    up = resample_fft(converted, sr_conv, sr_src)
    lag = lag_samples(up, source, sr_src)    # negative when the converted audio runs late
    src = np.roll(np.pad(np.asarray(source, dtype=np.float64), (0, max(len(up) - len(source), 0)))[: len(up)], -lag)
    lo, hi = cross_hz - width_hz / 2, cross_hz + width_hz / 2

    def high_mask(f):
        t = np.clip((f - lo) / (hi - lo), 0, 1)
        return np.sin(0.5 * np.pi * t) ** 2       # with cos^2 below, the two sum to exactly 1

    def low_mask(f):
        return 1.0 - high_mask(f)

    seam = lambda x: np.sqrt(np.mean(_band(x, sr_src, cross_hz - 2000, cross_hz) ** 2)) + 1e-12  # noqa: E731
    gain = seam(up) / seam(src)
    out = _apply(up, sr_src, low_mask) + gain * _apply(src, sr_src, high_mask)
    return out, -1000.0 * lag / sr_src, gain
