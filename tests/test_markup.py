"""The markup Claude writes for the voice: [i]...[/i] emphasis and [pN] pauses. Each effect is
measured where it lands (notes, lengths, loudness, silence), with a negative control."""
import numpy as np
import pytest

from clawed_voice import prosody
from clawed_voice.frontend import FrontEnd
from clawed_voice.timing import Timing
from synth import SR
from test_engine import LEX, coded, unit, vowel, voice

WORDS = {"the": [["DH", "AH0"]], "cat": [["K", "AE1", "T"]], "sat": [["S", "AE1", "T"]],
         "on": [["AA1", "N"]], "mat": [["M", "AE1", "T"]], "in": [["IH0", "N"]], "sun": [["S", "AH1", "N"]]}


@pytest.fixture
def fe():
    return FrontEnd(WORDS)


def test_emphasis_marks_the_stressed_syllable(fe):
    ph = fe.phrases("the [i]cat[/i] sat on the mat")[0]
    assert [w.emphasis for w in ph.words] == [False, True, False, False, False, False]
    plain = prosody.phrase_notes(fe.phrases("the cat sat on the mat")[0])
    notes = prosody.phrase_notes(ph)
    assert notes[1] - plain[1] == 2                           # 2 semitones above a normal accent
    # the words after it don't settle: the author's own readings don't (2026-11-26)
    long_plain = prosody.phrase_notes(fe.phrases("the cat sat on the mat in the sun")[0])
    long_emph = prosody.phrase_notes(fe.phrases("the [i]cat[/i] sat on the mat in the sun")[0])
    assert long_emph[5] == long_plain[5]
    # negative control: emphasis on a function word lifts it too, where it normally has no accent
    the = prosody.phrase_notes(fe.phrases("[i]the[/i] cat sat on the mat")[0])
    assert the[0] - plain[0] == 4


def test_emphasis_lengthens(fe):
    med = ({"DH": 0.04, "AH0": 0.05, "K": 0.06, "AE1": 0.1, "T": 0.07, "S": 0.1, "AA1": 0.1,
            "N": 0.06, "M": 0.06}, {})
    t = Timing(med, rate=1.0)
    plain = t.durations(fe.phrases("the cat sat on the mat")[0])
    emph = t.durations(fe.phrases("the [i]cat[/i] sat on the mat")[0])
    # every phone of "cat" 1.65x, the author's own stressed words being 1.66x their unstressed share
    assert emph[2] == pytest.approx(plain[2] * 1.65) and emph[4] == pytest.approx(plain[4] * 1.65)
    assert emph[6] == pytest.approx(plain[6])                   # control: "sat" unchanged
    # the whole word, unstressed syllable too: "matter" is M AE1 | T ER0
    fe2 = FrontEnd(dict(WORDS, matter=[["M", "AE1", "T", "ER0"]]))
    p2 = t.durations(fe2.phrases("the matter sat")[0])
    e2 = t.durations(fe2.phrases("the [i]matter[/i] sat")[0])
    assert e2[5] == pytest.approx(p2[5] * 1.65)                 # the ER0


def test_pause_tags(fe):
    ps = fe.phrases("the cat [p3] sat on the mat")
    assert [p.end for p in ps] == ["p3", "."] and ps[0].pause_ms == 790   # the author's p3: 835 ms
    assert not ps[0].sentence_end
    # right after punctuation, the tag sets that pause instead of adding a break
    ps = fe.phrases("the cat, [p4] sat. [p2] On the mat.")
    assert [p.pause_ms for p in ps] == [1080, 500, fe.pause_table["."]]
    # negative control: no tag, no break
    assert len(fe.phrases("the cat sat on the mat")) == 1


def test_unknown_tags_are_dropped_and_listed(fe):
    ps = fe.phrases("the [b]cat[/b] sat [x2] on the mat")
    assert [w.text for w in ps[0].words] == ["the", "cat", "sat", "on", "the", "mat"]
    assert fe.unknown_tags == ["[b]", "[/b]", "[x2]"]
    fe.phrases("the cat")
    assert fe.unknown_tags == []                               # control: cleared on the next call


@pytest.fixture(scope="module")
def ah_line():
    return [coded(vowel(700, 1200, seconds=0.9))]


def test_pause_tag_is_silence_in_the_audio(ah_line):
    rows = [unit(ah_line[0], 0, "sil", "AA1", 0.0, 0.05, 0.3), unit(ah_line[0], 0, "AA1", "sil", 0.6, 0.85, 0.9)]
    v = voice(rows, ah_line)
    for n in (1, 3):
        r = v.say(f"ah [p{n}] ah")
        quiet = np.abs(r.audio) < 1e-6
        edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(int), [0]])))
        inner = [(b - a) / SR for a, b in zip(edges[::2], edges[1::2]) if a > 0 and b < len(quiet)]
        assert max(inner) == pytest.approx({1: 0.21, 3: 0.79}[n], abs=0.002)
    # negative control: without the tag the two words run together, no silence in between
    r = v.say("ah ah")
    quiet = np.abs(r.audio[int(0.06 * SR): -int(0.06 * SR)]) < 1e-6
    assert quiet.sum() / SR < 0.01


def test_emphasis_is_louder(ah_line):
    rows = [unit(ah_line[0], 0, "sil", "AA1", 0.0, 0.05, 0.3), unit(ah_line[0], 0, "AA1", "AA1", 0.3, 0.45, 0.6),
            unit(ah_line[0], 0, "AA1", "sil", 0.6, 0.85, 0.9)]
    v = voice(rows, ah_line)

    def levels(text):
        frames, result, target = v.phrase_frames(v.frontend.phrases(text)[0], [52, 52])
        y, k0, k1 = v.render_phrase(frames, target)
        owner = frames[5][k0:k1]
        hop = SR * 0.005
        out = []
        for j in (1, 2):
            idx = np.flatnonzero(owner == j)
            a, b = int(idx[len(idx) // 4] * hop), int(idx[3 * len(idx) // 4] * hop)
            out.append(20 * np.log10(np.sqrt(np.mean(y[a:b] ** 2))))
        return out
    plain, emph = levels("ah ah"), levels("ah [i]ah[/i]")
    # (the toy word "ah" is a content word, so function-word softening doesn't enter here)
    assert emph[1] - plain[1] == pytest.approx(5.5, abs=0.3)           # the emphasized word, +5.5 dB
    assert emph[0] == pytest.approx(plain[0], abs=0.3)                 # control: its neighbor isn't


def test_function_words_are_softer(ah_line):
    from test_engine import LEX
    rows = [unit(ah_line[0], 0, "sil", "AA1", 0.0, 0.05, 0.3), unit(ah_line[0], 0, "AA1", "AA1", 0.3, 0.45, 0.6),
            unit(ah_line[0], 0, "AA1", "sil", 0.6, 0.85, 0.9)]
    v = voice(rows, ah_line)
    v.frontend.lex["uh"] = [["AA1"]]              # a function word made of the same sound
    import clawed_voice.frontend as fr
    fr.FUNCTION_WORDS.add("uh")
    try:
        def word_db(text, j):
            frames, result, target = v.phrase_frames(v.frontend.phrases(text)[0], [52, 52])
            y, k0, k1 = v.render_phrase(frames, target)
            owner = frames[5][k0:k1]
            idx = np.flatnonzero(owner == j)
            hop = SR * 0.005
            a, b = int(idx[len(idx) // 4] * hop), int(idx[3 * len(idx) // 4] * hop)
            return 20 * np.log10(np.sqrt(np.mean(y[a:b] ** 2)))
        assert word_db("ah uh", 2) - word_db("ah ah", 2) == pytest.approx(-1.5, abs=0.3)
        assert word_db("ah uh", 1) == pytest.approx(word_db("ah ah", 1), abs=0.3)   # control: its neighbor isn't
    finally:
        fr.FUNCTION_WORDS.discard("uh")
