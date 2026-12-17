"""The WORLD vocoder path: analyze a recording once, then render it at a new pitch and character.

WORLD splits speech into a pitch track, a spectral envelope (the shape of the vocal tract and
any processing on top) and an aperiodicity map (how much of each band is noise). Rendering from
those three lets the pitch move without the strain PSOLA showed at large shifts, which is why
this path was chosen on 2026-11-20.

The character is applied here, not as a filter afterward:
- pitch_semitones raises the pitch track;
- low_cut_db scales the spectral envelope with a low shelf near low_cut_hz, so the heavy low end
  is cut before the waveform is rebuilt.
"""
from dataclasses import dataclass

import numpy as np
import pyworld as pw

FRAME_MS = 5.0


@dataclass(frozen=True)
class Character:
    pitch_semitones: float = 0.0
    low_cut_db: float = 0.0
    low_cut_hz: float = 300.0
    # A lift above presence_hz. The song's vocal measured about 4 dB brighter at 2.5-5 kHz than
    # the chosen voice (2026-11-21); this is the knob for trying that, off by default.
    presence_db: float = 0.0
    presence_hz: float = 2500.0

    @property
    def name(self):
        base = f"p+{self.pitch_semitones:g}_low{self.low_cut_db:g}"
        return base + (f"_pres{self.presence_db:g}" if self.presence_db else "")


# The six compared by ear on 2026-11-20: +3 or +5 semitones, low end cut 0, 6 or 10 dB.
CANDIDATES = tuple(Character(p, c) for p in (3, 5) for c in (0, 6, 10))

# Picked from those by ear (2026-11-20) as "the most balanced, which I think works well for the
# majorly-neutral Claude".
VOICE = Character(pitch_semitones=5, low_cut_db=6)


@dataclass
class Analysis:
    sr: int
    n_samples: int
    f0: np.ndarray
    sp: np.ndarray
    ap: np.ndarray


def analyze(x, sr):
    """Pitch from DIO refined by StoneMask (it agreed with Praat's voicing more often than
    Harvest on her lines), envelope from CheapTrick, aperiodicity from D4C."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    f0, t = pw.dio(x, sr, f0_floor=70.0, f0_ceil=800.0, frame_period=FRAME_MS)
    f0 = pw.stonemask(x, f0, t, sr)
    return Analysis(sr, len(x), f0, pw.cheaptrick(x, f0, t, sr), pw.d4c(x, f0, t, sr))


def _shelf_gain(freqs, sr, gain_db, corner_hz, high):
    """Amplitude response at freqs of the audio EQ cookbook's low or high shelf (slope 1)."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * corner_hz / sr
    alpha = np.sin(w0) / 2 * np.sqrt(2)
    cw = np.cos(w0)
    s = -1 if high else 1  # the high shelf is the low shelf with the sign of the (a - 1) terms flipped
    b = np.array([a * ((a + 1) - s * (a - 1) * cw + 2 * np.sqrt(a) * alpha),
                  s * 2 * a * ((a - 1) - s * (a + 1) * cw),
                  a * ((a + 1) - s * (a - 1) * cw - 2 * np.sqrt(a) * alpha)])
    d = np.array([(a + 1) + s * (a - 1) * cw + 2 * np.sqrt(a) * alpha,
                  -s * 2 * ((a - 1) + s * (a + 1) * cw),
                  (a + 1) + s * (a - 1) * cw - 2 * np.sqrt(a) * alpha])
    z = np.exp(-1j * 2 * np.pi * np.asarray(freqs) / sr)
    return np.abs(np.polyval(b[::-1], z) / np.polyval(d[::-1], z))


def low_shelf_gain(freqs, sr, gain_db, corner_hz=300.0):
    return _shelf_gain(freqs, sr, gain_db, corner_hz, high=False)


def high_shelf_gain(freqs, sr, gain_db, corner_hz=2500.0):
    return _shelf_gain(freqs, sr, gain_db, corner_hz, high=True)


def render(analysis, character=Character(), f0=None):
    """Rebuild the waveform with the character applied. f0, if given, replaces the analyzed
    pitch track (same frame count) before the character's pitch shift."""
    f0 = analysis.f0 if f0 is None else np.asarray(f0, dtype=np.float64)
    f0 = f0 * 2 ** (character.pitch_semitones / 12)
    sp = analysis.sp
    freqs = np.fft.rfftfreq((sp.shape[1] - 1) * 2, 1 / analysis.sr)
    gain = np.ones(len(freqs))
    if character.low_cut_db:
        gain *= low_shelf_gain(freqs, analysis.sr, -character.low_cut_db, character.low_cut_hz)
    if character.presence_db:
        gain *= high_shelf_gain(freqs, analysis.sr, character.presence_db, character.presence_hz)
    sp = sp * (gain ** 2)[None, :]  # the envelope is a power spectrum
    y = pw.synthesize(np.ascontiguousarray(f0), np.ascontiguousarray(sp),
                      np.ascontiguousarray(analysis.ap), analysis.sr, FRAME_MS)
    y = y[: analysis.n_samples]
    return np.pad(y, (0, analysis.n_samples - len(y)))
