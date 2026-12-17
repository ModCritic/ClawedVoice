"""Take out the silences Kokoro puts inside a phrase, at the model, by shortening the tokens that
hold them.

Kokoro predicts a length in 25 ms frames for every token: sounds, stress marks, the spaces
between words and the closing punctuation. Inside a phrase it sometimes stops after a word ("The
summary [170 ms] and", "a path list [220] that"); the author's own readings have no gap inside a
clause. The PyTorch model's durations show where those stops
live (2026-11-27): in the word's last sound, which gets a long duration that the decoder renders
mostly as silence ("summary": its final "i" 9 frames, 5 of them quiet; "list": its "t" 8 frames, 7
quiet, then 2 more in the space), not in the spaces, which stay 1-4 frames.

So, from one render: count the quiet frames inside each word-final sound and each space. Where a
token inside the phrase holds MIN_QUIET or more, it loses all but KEEP_QUIET of them (a stop's
closure is about one frame), or all but KEEP_QUIET_SOFT for a vowel or r, l, m, n, ng, whose
fading tail counts as quiet: cut to one, "bootloader" lost its "-er" and Parakeet heard
"bootload" (2026-11-28). The phrase's last word is left as it is, and so is everything else:
word lengths, stress, the spaces' own timing. The caller renders again with the new durations.

One more, found when that edit turned "fastboot" into "fastbit": Kokoro gives a full vowel under
secondary stress (the "boot" of "fastboot", the "O" of "photos") as little as 2-3 frames, and once
the phrase's timing changes, the decoder can lose such a vowel's quality. Parakeet heard
"Fastboot" with the "u" at 4 frames or more and "Fastbit" at 3, whatever the seed (2026-11-28).
So those vowels get at least MIN_SECONDARY_FULL_VOWEL frames; 10 of 12 in the first seven texts
were shorter.
"""
import numpy as np

from .prosody import EMPHASIS as EMPHASIS_SEMITONES
from .timing import EMPHASIS_LENGTH

FRAME_MS = 25
EMPHASIS_DB = 5.5                # engine.EMPHASIS_DB (engine imports pyworld, which the model bundle lacks)
SAMPLES_PER_FRAME = 600          # at 24 kHz, measured: audio length is 600 x the frames, every phrase
MIN_QUIET = 2
KEEP_QUIET = 1
KEEP_QUIET_SOFT = 2              # for a word ending in a vowel or r, l, m, n, ng: their tails fade slowly
VOWEL_SYMBOLS = set("iuAIOWYɑɔæəɪɛʌʊɜ")   # misaki's vowels (ɜ and ə also start its r-colored ones)
SOFT_ENDS = set("ɹlmnŋ") | VOWEL_SYMBOLS
QUIET_BELOW_DB = 35.0            # under the render's speech level (its 90th percentile frame)
SILENT_BELOW_DB = 50.0           # for a word-final fricative: its own hiss sits 20-35 dB under the vowels
FRICATIVES = set("szfvθðʃʒ")
MIN_SECONDARY_FULL_VOWEL = 4
MIN_FINAL_STOP = 2               # frames for a word-final t or d after a consonant, before a consonant
MIN_SPELLED_END = 4              # frames for the last consonant of a word said as letters ("MACOS")
FULL_VOWELS = set("iuAIOWYɑɔæ")   # misaki's tense vowels and diphthongs, plus the open ones


def quiet_frames(audio, durations, sr_frame=SAMPLES_PER_FRAME, below_db=QUIET_BELOW_DB):
    """Per token (pads included), how many of its frames are quiet in the rendered audio: more
    than below_db under its speech level."""
    x = np.asarray(audio, dtype=np.float64)
    n = len(x) // sr_frame
    db = 20 * np.log10(np.sqrt(np.mean(x[: n * sr_frame].reshape(n, sr_frame) ** 2, 1)) + 1e-9)
    quiet = db < np.percentile(db, 90) - below_db
    out, pos = [], 0
    for d in np.asarray(durations):
        out.append(int(quiet[pos:pos + d].sum()))
        pos += int(d)
    return np.array(out)


def edit(durations, layout, words, quiet, symbols=None, silent=None):
    """durations and quiet: per token including Kokoro's pad token at each end. layout: per
    phrase token, (word index, kind) from misaki.layout. symbols: the phrase's misaki string, for
    the secondary-stress floor (skipped without it). silent: quiet_frames at SILENT_BELOW_DB, used
    for a word-final fricative, since the 35 dB test took most of the "s" of "-docious" for silence
    and cut it from 325 ms to 75 (it sounded like "expialidosheh", 2026-11-29). Returns (new durations, changes), each change
    (word index, "end of word", "space after" or "secondary vowel", frames before, frames after)."""
    d = np.asarray(durations).copy()
    assert len(d) == len(layout) + 2 == len(quiet), (len(d), len(layout), len(quiet))
    last = len(words) - 1
    changes = []
    for i, (w, kind) in enumerate(layout):
        t = i + 1
        nxt = layout[i + 1][1] if i + 1 < len(layout) else "end"
        word_final = kind == "sound" and nxt in ("space", "end")
        if not (word_final or kind == "space") or w == last or w < 0:
            continue
        keep = KEEP_QUIET_SOFT if (symbols is not None and kind == "sound" and symbols[i] in SOFT_ENDS) else KEEP_QUIET
        q = quiet[t]
        if symbols is not None and kind == "sound" and symbols[i] in FRICATIVES:
            q = silent[t] if silent is not None else 0
        if q >= max(MIN_QUIET, keep + 1):
            new = max(int(d[t]) - (int(q) - keep), 1)
            changes.append((w, "space after" if kind == "space" else "end of word", int(d[t]), new))
            d[t] = new
    if symbols is not None:
        assert len(symbols) == len(layout)
        # "checked the": Kokoro gave the "t" one frame between "k" and "ð", Parakeet heard "check"
        # (2026-11-28); a final t or d after a consonant, before a consonant, gets MIN_FINAL_STOP
        for i in range(1, len(symbols) - 2):
            if (symbols[i] in "td" and layout[i][1] == "sound" and layout[i + 1][1] == "space"
                    and layout[i - 1][1] == "sound" and symbols[i - 1] not in FULL_VOWELS | set("əɪɛʌʊɜ")
                    and symbols[i + 2] not in FULL_VOWELS | set("əɪɛʌʊɜˈˌ") and d[i + 1] < MIN_FINAL_STOP):
                changes.append((layout[i][0], "final stop", int(d[i + 1]), MIN_FINAL_STOP))
                d[i + 1] = MIN_FINAL_STOP
        for i in range(1, len(symbols)):
            if symbols[i - 1] == "ˌ" and symbols[i] in FULL_VOWELS and d[i + 1] < MIN_SECONDARY_FULL_VOWEL:
                changes.append((layout[i][0], "secondary vowel", int(d[i + 1]), MIN_SECONDARY_FULL_VOWEL))
                d[i + 1] = MIN_SECONDARY_FULL_VOWEL
        # "MACOS.md" in a sentence: Kokoro gave the last letter's "s" 2 frames, one of them quiet,
        # and the S sounded whispered (2026-12-08). The last sound of a word said as
        # letters, a consonant, gets MIN_SPELLED_END.
        ends = {}
        for i, (w, kind) in enumerate(layout):
            if kind == "sound" and w >= 0:
                ends[w] = i
        for w, i in ends.items():
            if (words[w].get("spelled") and symbols[i] not in VOWEL_SYMBOLS
                    and d[i + 1] < MIN_SPELLED_END):
                changes.append((w, "spelled end", int(d[i + 1]), MIN_SPELLED_END))
                d[i + 1] = MIN_SPELLED_END
    return d, changes


def emphasize(durations, layout, words, factor=EMPHASIS_LENGTH):
    """[i]...[/i] in Kokoro's terms, from the author's recorded readings: every
    sound and stress mark of an emphasized word held factor x as long. Returns (new durations,
    [(first token, end token)] per emphasized word, as indexes into durations, pads counted)."""
    d = np.asarray(durations).copy()
    spans = []
    for w, info in enumerate(words):
        if not info.get("emphasis"):
            continue
        toks = [i + 1 for i, (wi, k) in enumerate(layout) if wi == w and k in ("sound", "stress")]
        if toks:
            d[toks] = np.maximum(np.round(d[toks] * factor), 1)
            spans.append((toks[0], toks[-1] + 1))
    return d, spans


def token_samples(durations, spans):
    """Token spans (first, end) as audio sample spans."""
    starts = np.concatenate([[0], np.cumsum(durations)]) * SAMPLES_PER_FRAME
    return [(int(starts[a]), int(starts[b])) for a, b in spans]


def lift_f0(f0, durations, spans, semitones=EMPHASIS_SEMITONES, ramp=3):
    """Kokoro's pitch curve (two points per duration frame) raised by semitones over each token
    span, ramping in and out over `ramp` points so the pitch glides instead of jumping."""
    f0 = f0.clone() if hasattr(f0, "clone") else np.array(f0, dtype=float)
    starts = np.concatenate([[0], np.cumsum(np.asarray(durations))]) * 2
    n = f0.shape[-1]
    gain = np.ones(n)
    for a, b in spans:
        a, b = int(starts[a]), int(starts[b])
        g = np.full(b - a, 2 ** (semitones / 12))
        r = min(ramp, (b - a) // 2)
        if r:
            ramp_up = 2 ** (semitones / 12 * np.linspace(0, 1, r + 2)[1:-1])
            g[:r], g[len(g) - r:] = ramp_up, ramp_up[::-1]
        gain[a:b] = g[: max(0, min(b, n) - a)]
    if hasattr(f0, "clone"):
        import torch
        return f0 * torch.from_numpy(gain).to(f0.dtype)
    return f0 * gain


def gain_envelope(n, spans, db=EMPHASIS_DB, sr=24000, ramp_ms=20.0):
    """Per-sample gain: +db over each sample span, raised-cosine ramps of ramp_ms at each side."""
    env = np.ones(n)
    r = int(sr * ramp_ms / 1000)
    up = 10 ** (db / 20)
    for a, b in spans:
        a, b = max(a, 0), min(b, n)
        env[a:b] = up
        for k in range(r):
            t = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / (r + 1))
            if a - r + k >= 0:
                env[a - r + k] = max(env[a - r + k], 1 + (up - 1) * t)
            if b + r - 1 - k < n:
                env[b + r - 1 - k] = max(env[b + r - 1 - k], 1 + (up - 1) * t)
    return env
