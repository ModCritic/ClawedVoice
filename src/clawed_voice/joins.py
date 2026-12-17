"""Join phrases from a neural voice into one line, with pauses only where the text has them.

Kokoro renders each phrase on its own (the front end splits at punctuation), and inside a phrase
it adds pauses of its own after some nouns: "The summary [170 ms] and my memory note", "a path
list [220 ms] that" (measured 2026-11-27 with Parakeet's word times, the silence between words).
The author's own readings of those lines have no gap inside a clause at all (MFA alignment of the
recordings), and Kokoro's pauses there sounded random. So:
- inside a phrase, any silence longer than MAX_INNER_MS is cut down to KEEP_INNER_MS, about a
  stop consonant's closure; shorter silences (the closures themselves) are left alone;
- between phrases, the silence is set so that it measures the front end's pause plus
  MEASURED_EXTRA_MS, the 30-60 ms the engine's renders measured above the silence it adds, which
  put the engine on the author's recorded medians (comma 150 ms, full stop 430). The
  silence Kokoro leaves at a phrase's edges counts toward it.
Numpy only, so it runs under the model bundle's own Python.
"""
import numpy as np

HOP_MS = 10
SILENT_BELOW_DB = 40.0     # under the phrase's speech level (its 90th percentile frame), in dB
MAX_INNER_MS = 110
KEEP_INNER_MS = 60
MEASURED_EXTRA_MS = 45
FADE_MS = 5


def frame_db(x, sr):
    hop = sr * HOP_MS // 1000
    m = len(x) // hop
    if m == 0:
        return np.zeros(0)
    return 20 * np.log10(np.sqrt(np.mean(np.asarray(x[: m * hop], dtype=np.float64).reshape(m, hop) ** 2, 1)) + 1e-9)


def silent_mask(x, sr):
    """Per 10 ms frame: quieter than SILENT_BELOW_DB under the speech level."""
    db = frame_db(x, sr)
    if not len(db):
        return np.zeros(0, dtype=bool)
    return db < np.percentile(db, 90) - SILENT_BELOW_DB


def runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def edge_silence_ms(x, sr):
    """(leading, trailing) silence in ms, by silent_mask."""
    mask = silent_mask(x, sr)
    if not len(mask) or mask.all():
        return len(mask) * HOP_MS, 0
    loud = np.flatnonzero(~mask)
    return int(loud[0]) * HOP_MS, int(len(mask) - 1 - loud[-1]) * HOP_MS


def shorten_inner_pauses(x, sr, max_ms=MAX_INNER_MS, keep_ms=KEEP_INNER_MS):
    """Cut each silence inside x (not touching either end) that is longer than max_ms down to
    keep_ms, taking out its middle with short fades. Returns (audio, list of (at_s, was_ms))."""
    hop = sr * HOP_MS // 1000
    mask = silent_mask(x, sr)
    cuts, found = [], []
    for a, b in runs(mask):
        if a == 0 or b == len(mask):
            continue
        if (b - a) * HOP_MS > max_ms:
            keep = keep_ms * sr // 1000
            s0, s1 = a * hop, b * hop
            mid0 = s0 + keep // 2
            mid1 = s1 - (keep - keep // 2)
            cuts.append((mid0, mid1))
            found.append((round(s0 / sr, 3), (b - a) * HOP_MS))
    if not cuts:
        return np.asarray(x), found
    fade = max(FADE_MS * sr // 1000, 1)
    bounds = [0] + [c for cut in cuts for c in cut] + [len(x)]
    out = []
    for k in range(0, len(bounds), 2):
        seg = np.array(x[bounds[k]:bounds[k + 1]], dtype=np.float64)
        n = min(fade, len(seg))
        if k > 0:                          # starts right after a cut
            seg[:n] *= np.linspace(0, 1, n)
        if k + 2 < len(bounds):            # ends right at a cut
            seg[len(seg) - n:] *= np.linspace(1, 0, n)
        out.append(seg)
    return np.concatenate(out).astype(np.asarray(x).dtype), found


def join(phrases, pauses_ms, sr, extra_ms=MEASURED_EXTRA_MS, offsets=False):
    """One line from trimmed phrases. pauses_ms[i] is the front end's pause after phrase i (the
    last one is ignored); the silence measured at each join comes out pauses_ms[i] + extra_ms,
    counting what the phrases already have at their edges. With offsets=True, also returns the
    sample where each phrase starts in the line."""
    parts, starts, pos = [], [], 0
    for i, p in enumerate(phrases):
        parts.append(np.asarray(p, dtype=np.float64))
        starts.append(pos)
        pos += len(p)
        if i < len(phrases) - 1:
            have = edge_silence_ms(p, sr)[1] + edge_silence_ms(phrases[i + 1], sr)[0]
            add = max(pauses_ms[i] + extra_ms - have, 0)
            parts.append(np.zeros(int(add * sr / 1000)))
            pos += len(parts[-1])
    line = np.concatenate(parts) if parts else np.zeros(0)
    return (line, starts) if offsets else line
