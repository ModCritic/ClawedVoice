"""The pitch rules against her measured numbers, each with a negative control."""
import numpy as np

from clawed_voice import prosody
from clawed_voice.frontend import Phrase, Syllable, Word


def phrase(pattern, end=".", start=True):
    """pattern: one character per syllable, each its own word: 'A' an accented content word, 's'
    secondary stress, '.' an unstressed syllable of a content word, 'f' a function word."""
    words, syls = [], []
    for ch in pattern:
        words.append(Word("x", ["AH0"], "dict", function=ch == "f"))
        syls.append(Syllable(len(words) - 1, [], {"A": 1, "s": 2, ".": 0, "f": 0}[ch], ch == "A"))
    return Phrase(words, syllables=syls, end=end, sentence_start=start)


def corpus(seed=0, n=400):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = int(rng.integers(3, 20))
        out.append(phrase("".join(rng.choice(list("A.sf"), size=k, p=[0.35, 0.30, 0.10, 0.25])),
                          end=str(rng.choice([".", ","])), start=bool(rng.random() < 0.6)))
    return out


def test_notes_are_whole_semitones_in_her_range():
    notes = [n for p in corpus() for n in prosody.phrase_notes(p)]
    assert all(isinstance(n, int) for n in notes)
    assert min(notes) >= prosody.LOW and max(notes) <= prosody.HIGH
    assert 49 <= np.median(notes) <= 53                       # her median is MIDI 51


def in_her_band(stats):
    # hers: median step 0.9 semitones, 65% of steps falling
    return 0.5 <= stats["median_abs"] <= 1.5 and 0.55 <= stats["falling_share"] <= 0.8


def test_steps_small_and_mostly_falling():
    st = prosody.step_stats([prosody.phrase_notes(p) for p in corpus()])
    assert in_her_band(st), st
    assert in_her_band(prosody.step_stats([prosody.phrase_notes(p, v1=True) for p in corpus()]))
    # negative controls: a random walk and a flat line both fail the same check
    rng = np.random.default_rng(1)
    walk = [list(np.cumsum(rng.integers(-3, 4, size=12)) + 51) for _ in range(400)]
    flat = [[51] * 12 for _ in range(400)]
    assert not in_her_band(prosody.step_stats(walk))
    assert not in_her_band(prosody.step_stats(flat))


def test_stressed_syllable_steps_up():
    notes = prosody.phrase_notes(phrase("..A.."))
    plain = prosody.phrase_notes(phrase("....."))
    assert notes[2] > notes[1]
    assert notes[2] - plain[2] == prosody.ACCENT              # ACCENT above the falling baseline
    assert notes[3] < notes[2]                                # and the next falls back
    assert plain[2] <= plain[1]                               # negative control: no accent, no step up


def test_phrase_end():
    st = prosody.phrase_notes(phrase("A.A.A", end="."))
    q = prosody.phrase_notes(phrase("A.A.A", end="?"))
    c = prosody.phrase_notes(phrase("A.A.A", end=","))
    assert st[-1] == st[-2] - 1                    # a one-semitone fall: the references end 1.2-1.6 down
    assert c[-1] < c[-2]                           # a comma falls too (no consistent difference in them)
    assert q == st                                 # a question ends like a statement, as the author's do
    import pytest
    mp = pytest.MonkeyPatch()
    mp.setattr(prosody, "QUESTIONS_RISE", True)
    try:
        q2 = prosody.phrase_notes(phrase("A.A.A", end="?"))
        assert q2[-1] > q2[-2]                     # negative control: the old rule rose
    finally:
        mp.undo()


def test_function_words_ride():
    # content words A at 0, 2, 4, 6 with function words between them
    notes = prosody.phrase_notes(phrase("AfAfAfA", end=","))
    plain = prosody.phrase_notes(phrase("AfAfAfA", end=","), v1=True)
    # function words sit between their neighbors instead of dipping below both
    for i in (1, 3):
        assert min(notes[i - 1], notes[i + 1]) <= notes[i] <= max(notes[i - 1], notes[i + 1])
        assert plain[i] < min(plain[i - 1], plain[i + 1])       # negative control: v1 dipped
    assert notes[2] - notes[1] < plain[2] - plain[1]            # so the zigzag is smaller


def test_later_phrase_starts_lower():
    a = prosody.phrase_notes(phrase("....", start=True))
    b = prosody.phrase_notes(phrase("....", start=False))
    assert b[0] == a[0] - 1


def test_baseline_declines():
    notes = prosody.phrase_notes(phrase("." * 10, end=","))
    steps = np.diff(notes[:-1])
    assert notes[0] - notes[-2] >= 3                           # the phrase falls on its own
    assert set(steps) <= {0, -1}                               # in steps of 0 or 1 semitone
    # negative control: accents break the monotone fall, so the same step check rejects them
    accented = np.diff(prosody.phrase_notes(phrase("A.A.A.A.A.", end=","))[:-1])
    assert not set(accented) <= {0, -1}


def test_fewer_reversals_than_v1():
    def reversals(notes):
        d = [b - a for a, b in zip(notes, notes[1:]) if b != a]
        return sum((x > 0) != (y > 0) for x, y in zip(d, d[1:]))
    now = sum(reversals(prosody.phrase_notes(p)) for p in corpus())
    v1 = sum(reversals(prosody.phrase_notes(p, v1=True)) for p in corpus())
    assert now < 0.85 * v1          # function words ride, so the contour zigzags less
