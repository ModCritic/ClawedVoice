"""TD-PSOLA: change the pitch and timing of recorded speech by moving its pitch periods.

Pitch-synchronous overlap-add works on the waveform itself. Each voiced pitch period is cut out
with a window reaching from the previous pitch mark to the next one, and the pieces are laid
back down closer together (higher pitch) or further apart (lower pitch), repeated or skipped to
change the length. The original samples are reused, nothing is re-synthesized from a model,
which suits a voice that should sound like its recordings.

The windows are asymmetric: a rising half-Hann from the previous mark to this one, a falling
half-Hann from this mark to the next. Neighboring halves then sum to exactly 1, so an unchanged
round trip gives back the input.

The caller supplies the pitch track (Hz per frame, 0 where unvoiced); this module does not
estimate pitch.
"""
import numpy as np

UNVOICED_STEP_S = 0.005


def pitch_marks(x, sr, f0, frame_period_ms):
    """Place analysis marks on a signal.

    Voiced stretches get one mark per pitch period, each snapped to the highest sample within a
    quarter period of where the period says it should be (so marks sit on the same point of every
    cycle). Unvoiced stretches get a mark every 5 ms.

    Returns (marks, voiced): sample positions as an int array, and a bool array.
    """
    x = np.asarray(x, float)
    f0 = np.asarray(f0, float)
    hop = sr * frame_period_ms / 1000.0
    n = len(x)

    def f0_at(pos):
        return f0[min(max(int(pos / hop), 0), len(f0) - 1)]

    marks, voiced = [], []
    pos = 0.0
    while pos < n:
        f = f0_at(pos)
        if f > 0:
            period = sr / f
            if voiced and voiced[-1]:
                centre = marks[-1] + period
                lo, hi = centre - 0.25 * period, centre + 0.25 * period
            else:
                lo, hi = pos, pos + period
            lo, hi = max(int(lo), 0), min(int(hi) + 1, n)
            if hi - lo < 2:
                break
            m = lo + int(np.argmax(x[lo:hi]))
            if marks and m <= marks[-1]:
                m = marks[-1] + 1
            marks.append(m)
            voiced.append(True)
            pos = m + period
        else:
            marks.append(int(pos))
            voiced.append(False)
            pos += UNVOICED_STEP_S * sr
    return np.array(marks, dtype=int), np.array(voiced, dtype=bool)


def _half_hann_rise(length):
    k = np.arange(length)
    return 0.5 - 0.5 * np.cos(np.pi * k / length)


def _half_hann_fall(length):
    k = np.arange(length)
    return 0.5 + 0.5 * np.cos(np.pi * k / length)


def psola(x, marks, voiced, pitch_factor=1.0, time_factor=1.0):
    """Re-lay the signal's pitch periods.

    pitch_factor: new pitch over old pitch, either one number or one per mark. Applies to voiced
        marks only; unvoiced stretches keep their spacing.
    time_factor: output length over input length.

    Returns the new signal, round(len(x) * time_factor) samples long.
    """
    x = np.asarray(x, float)
    marks = np.asarray(marks, int)
    voiced = np.asarray(voiced, bool)
    pf = np.broadcast_to(np.asarray(pitch_factor, float), marks.shape)
    if len(marks) < 2:
        return x.copy()
    gaps = np.diff(marks)
    left = np.concatenate([[gaps[0]], gaps])    # samples back to the previous mark
    right = np.concatenate([gaps, [gaps[-1]]])  # samples on to the next mark
    pad = int(max(left.max(), right.max())) + 1
    xp = np.pad(x, pad)
    n_out = int(round(len(x) * time_factor))
    y = np.zeros(n_out + 2 * pad)
    ts = marks[0] * time_factor
    while ts < n_out:
        ta = ts / time_factor
        i = int(np.searchsorted(marks, ta))
        if i >= len(marks):
            i = len(marks) - 1
        elif i > 0 and ta - marks[i - 1] < marks[i] - ta:
            i -= 1
        lft, rgt = int(left[i]), int(right[i])
        c = marks[i] + pad
        seg = xp[c - lft: c + rgt] * np.concatenate([_half_hann_rise(lft), _half_hann_fall(rgt)])
        s = int(round(ts)) + pad - lft
        y[s: s + len(seg)] += seg
        ts += rgt / pf[i] if voiced[i] else rgt
    return y[pad: pad + n_out]
