"""Brightness filters, each check with a negative control."""
import numpy as np

from clawed_voice import tone

SR = 16000


def level_db(x, f, sr=SR):
    t = np.arange(len(x)) / sr
    return 20 * np.log10(abs(np.dot(x, np.exp(-2j * np.pi * f * t))) * 2 / len(x))


def two_tones(sr=SR, seconds=1.0):
    t = np.arange(int(sr * seconds)) / sr
    return 0.1 * np.sin(2 * np.pi * 500 * t) + 0.1 * np.sin(2 * np.pi * 3500 * t)


def test_bell_lifts_presence_only():
    x = two_tones()
    y = tone.bell(x, SR, 4.0)
    assert abs((level_db(y, 3500) - level_db(x, 3500)) - 4.0) < 0.3
    assert abs(level_db(y, 500) - level_db(x, 500)) < 0.3
    # negative control: a 0 dB bell changes nothing
    assert np.allclose(tone.bell(x, SR, 0.0), x, atol=1e-9)


def test_match_curve_stays_in_band_and_capped():
    freqs = np.fft.rfftfreq(1024, 1 / SR)
    have = np.zeros_like(freqs)
    want = np.where(freqs > 3000, 10.0, 0.0)          # 10 dB brighter above 3 kHz, everywhere
    c = tone.match_curve(freqs, have, want)
    assert np.abs(c).max() <= 4.0 + 1e-9
    assert np.all(np.abs(c[freqs < 1000]) < 1e-9) and np.all(np.abs(c[freqs > 7000 * 2 ** 0.5]) < 1e-9)
    assert c[np.argmin(abs(freqs - 5000))] > c[np.argmin(abs(freqs - 2000))]   # the shape points the right way
    # negative control: without the band limit the 10 dB step would reach 7.5 kHz untouched
    raw = tone.third_octave(freqs, want) - tone.third_octave(freqs, have)
    assert raw[np.argmin(abs(freqs - 7500))] > 9


def test_air_splice_finds_the_lag_and_keeps_the_low_band():
    rng = np.random.default_rng(1)
    sr_src = 24000
    src = np.zeros(sr_src)
    for start in (3000, 9000, 15000):                 # noise bursts, like fricatives
        src[start:start + 1200] = rng.standard_normal(1200) * 0.1
    late = np.roll(src, 288)                           # the converted copy runs 12 ms late
    conv = tone.resample_fft(late, sr_src, SR)
    out, lag_ms, gain = tone.air_splice(conv, SR, src, sr_src)
    assert abs(lag_ms - 12.0) <= 0.5
    up = tone.resample_fft(conv, SR, sr_src)
    low = lambda x: tone._band(x, sr_src, 0, 6000)  # noqa: E731
    rel = lambda a, b: np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2))  # noqa: E731
    assert rel(low(out), low(up)) < 0.01               # below the seam it's the converted audio (-40 dB)
    assert rel(low(up + 0.5 * src), low(up)) > 0.1     # negative control: mixing in the whole source fails that
    # negative control: the converted copy itself has nothing above 8 kHz, the splice does
    hi = lambda x: np.sqrt(np.mean(tone._band(x, sr_src, 8500, 11000) ** 2))  # noqa: E731
    assert hi(up) < hi(out) / 100                     # 40 dB less above 8 kHz without the splice


def lag_by_dot_products(a, b, sr, lo=4000.0, hi=7000.0, max_ms=40.0):
    """tone.lag_samples as it was until 2026-12-03: one np.dot per lag. The reference."""
    def env(x):
        e = np.abs(tone._band(x, sr, lo, hi))
        k = max(int(0.005 * sr), 1)
        return np.convolve(e, np.ones(k) / k, mode="same")
    ea, eb = env(a), env(b)
    n = min(len(ea), len(eb))
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    m = int(max_ms / 1000 * sr)
    lags = np.arange(-m, m + 1)
    score = [np.dot(ea[max(0, -L): n - max(0, L)], eb[max(0, L): n - max(0, -L)]) for L in lags]
    return int(lags[int(np.argmax(score))])


def lag_cases(count=60, sr=24000):
    """(a, b): noise with speech-like loudness changes, b a delayed, noisier, filtered copy;
    delays within +-35 ms, silence too. Mostly 0.3-1.2 s long, plus 0.1 s ones and three of
    5-6 s (the FFT's size grows with the length, so long inputs stay covered). Until 2026-12-10
    it was 120 cases of 0.3-6 s, which took the reference loop 153 s of a 223 s suite."""
    rng = np.random.default_rng(7)
    yield np.zeros(sr), np.zeros(sr)
    for i in range(count):
        secs = 0.1 if i % 15 == 0 else rng.uniform(5.0, 6.0) if i % 20 == 1 else rng.uniform(0.3, 1.2)
        n = int(sr * secs)
        loud = np.repeat(rng.uniform(0.05, 1.0, n // 2400 + 1), 2400)[:n]
        a = rng.standard_normal(n) * loud
        d = int(rng.integers(-int(0.035 * sr), int(0.035 * sr)))
        b = np.roll(a, d) * rng.uniform(0.3, 2.0) + rng.uniform(0.0, 0.5) * rng.standard_normal(n)
        b = tone.apply_curve(b, sr, np.array([0.0, 3000.0, 8000.0]), np.array([0.0, rng.uniform(-6, 6), 0.0]))
        yield a, b[: n - int(rng.integers(0, 200))]


def test_lag_from_one_fft_matches_the_dot_products():
    sr = 24000
    cases = list(lag_cases(sr=sr))
    new = [tone.lag_samples(a, b, sr) for a, b in cases]
    old = [lag_by_dot_products(a, b, sr) for a, b in cases]
    assert new == old
    assert len(set(old)) > 45                      # the cases cover many lags, not one
    assert max(len(a) for a, _ in cases) > 5 * sr  # and some long inputs
    # the control: the same comparison catches a lag that runs the wrong way
    flipped = [tone.lag_samples(b, a, sr) for a, b in cases[1:]]
    assert sum(f != o for f, o in zip(flipped, old[1:])) > 45


def test_lag_of_audio_shorter_than_the_search():
    # the dot-product loop raised ValueError here (its slices wrapped around); one FFT gives a lag
    rng = np.random.default_rng(3)
    a = rng.standard_normal(480)                   # 20 ms at 24 kHz, the search is +-40 ms
    lag = tone.lag_samples(a, np.roll(a, 24), 24000)
    assert -960 <= lag <= 960
