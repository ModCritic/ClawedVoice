"""The duration model, optimal coupling and phone-class seam costs, each with a negative control."""
import numpy as np
import pytest

from clawed_voice import prosody
from clawed_voice.engine import Piece, Voice
from clawed_voice.frontend import FrontEnd
from clawed_voice.picker import SEAM_CLASS, Picker, Target, Weights
from clawed_voice.timing import FINAL_RHYME, PENULTIMATE, ELSEWHERE, Timing, phone_medians
from fakebank import make_bank
from test_engine import LEX, coded, unit, vowel


def run_rows(spec):
    """Back-to-back units in one line from (left, right, start, join, end) tuples."""
    return [dict(line=0, left=a, right=b, start=s, join=j, end=e) for a, b, s, j, e in spec]


def test_medians_from_back_to_back_units():
    # phone T lasts 0.10 and 0.06 s, AH1 0.20 s: from one join to the next
    rows = run_rows([("sil", "T", 0.0, 0.1, 0.15), ("T", "AH1", 0.15, 0.2, 0.3), ("AH1", "T", 0.3, 0.4, 0.43),
                     ("T", "sil", 0.43, 0.46, 0.5)])
    by_label, by_base, counts = phone_medians(make_bank(rows))
    assert by_label["T"] == pytest.approx(0.08) and by_label["AH1"] == pytest.approx(0.2)  # median of 0.10, 0.06
    assert counts == {"T": 2, "AH1": 1}
    assert by_base["AH"] == pytest.approx(0.2)
    # negative control: units not recorded back to back don't count
    rows[2]["start"] = 0.31
    assert "AH1" not in phone_medians(make_bank(rows))[0]


def test_final_lengthening_and_rate():
    fe = FrontEnd(lexicon={"cat": [["K", "AE1", "T"]], "the": [["DH", "AH0"]]})
    ph = fe.phrases("the cat the cat")[0]
    med = ({"K": 0.06, "AE1": 0.12, "T": 0.07, "DH": 0.04, "AH0": 0.05}, {})
    d = Timing(med, rate=1.0).durations(ph)
    assert d[-2] == pytest.approx(0.12 * FINAL_RHYME)       # last vowel
    assert d[-1] == pytest.approx(0.07 * FINAL_RHYME)       # and its coda
    assert d[-3] == pytest.approx(0.06 * PENULTIMATE)       # the last syllable's onset
    assert d[3] == pytest.approx(0.12 * ELSEWHERE)          # an earlier vowel
    slow = Timing(med, rate=0.5).durations(ph)
    assert slow[3] == pytest.approx(2 * d[3])                # vowels follow the rate fully
    assert slow[2] == pytest.approx(d[2] * 2 ** 0.5)         # stops only halfway
    assert slow[2] != pytest.approx(2 * d[2])                # negative control


@pytest.fixture(scope="module")
def ah():
    return [coded(vowel(700, 1200))]


def test_units_are_stretched_to_the_target(ah):
    rows = [unit(ah[0], 0, "sil", "AA1", 0.0, 0.05, 0.3), unit(ah[0], 0, "AA1", "sil", 0.3, 0.55, 0.6)]
    bank = make_bank(rows, line_data=dict(enumerate(ah)))
    ph = FrontEnd(lexicon=LEX).phrases("ah")[0]
    notes = prosody.phrase_notes(ph)

    def owned(v):
        return int(np.sum(v.phrase_frames(ph, notes)[0][5] == 1))
    for rate in (1.0, 0.5):
        v = Voice(bank=bank, frontend=FrontEnd(lexicon=LEX), rate=rate)
        assert abs(owned(v) - v.timing.durations(ph)[0] * 200) <= 1   # the phone's target, in frames
    assert owned(Voice(bank=bank, frontend=FrontEnd(lexicon=LEX), rate=0.5)) > 1.9 * owned(
        Voice(bank=bank, frontend=FrontEnd(lexicon=LEX), rate=1.0))
    # negative control: with no duration model the phone keeps its recorded 100 frames
    assert owned(Voice(bank=bank, frontend=FrontEnd(lexicon=LEX), rate=None)) == 100


def test_coupling_moves_the_cut_to_matching_frames():
    v_spec = np.zeros(60)
    v_spec[1:4] = 2.0
    m0 = np.zeros((40, 60))
    m0[20:24] = v_spec                      # line 0 only reaches the other side's spectrum after frame 20
    m1 = np.tile(v_spec, (40, 1))
    lines = {i: {"f0": np.full(40, 150.0), "mcep": m, "bap": np.zeros((40, 5)), "sr": 16000}
             for i, m in enumerate((m0, m1))}
    rows = [dict(line=0, left="AA1", right="IY1", start=0.0, join=0.05, end=0.1),
            dict(line=1, left="IY1", right="T", start=0.05, join=0.1, end=0.15)]
    voice = Voice(bank=make_bank(rows, line_data=lines), frontend=FrontEnd(lexicon=LEX))

    def step(couple):
        p = Piece(0, 0, 0, 10, 20, 0, False, "mid")
        c = Piece(1, 1, 10, 20, 30, 1, False, "mid")
        if couple:
            voice._couple([p, c])
        return np.abs(m0[p.i1 - 1] - m1[c.i0]).sum(), p.i1
    after, end = step(True)
    assert after == 0 and 21 <= end <= 24
    before, end0 = step(False)
    assert before > 5 and end0 == 20        # negative control: the nominal cut is a mismatch


def test_seams_cost_more_in_vowels():
    rows = [dict(line=0, left=a, right=b, start=0.0, join=0.05, end=0.1, edge_end=np.full(60, 1.0))
            for a, b in (("T", "AA1"), ("T", "S"))] + \
           [dict(line=1, left=a, right=b, start=0.0, join=0.05, end=0.1) for a, b in (("AA1", "T"), ("S", "T"))]
    bank = make_bank(rows)

    def cost(shared, by_class):
        p = Picker(bank, Weights(by_class=by_class))
        a = p.candidates(Target("T", shared, 0, 0.5, 51.0))
        b = p.candidates(Target(shared, "T", 0, 0.5, 51.0))
        return float(p.join_cost(a, b)[0, 0])
    ratio = cost("AA1", True) / cost("S", True)
    assert ratio == pytest.approx(SEAM_CLASS["vowel"] / SEAM_CLASS["voiceless"])
    assert cost("AA1", False) == pytest.approx(cost("S", False))   # negative control: off, equal


def test_phrase_length_follows_small_rate_changes(ah):
    rows = [unit(ah[0], 0, "sil", "AA1", 0.0, 0.05, 0.1), unit(ah[0], 0, "AA1", "AA1", 0.1, 0.15, 0.2),
            unit(ah[0], 0, "AA1", "sil", 0.2, 0.25, 0.3)]
    bank = make_bank(rows, line_data=dict(enumerate(ah)))
    ph = FrontEnd(lexicon=LEX).phrases("ah " * 10)[0]
    notes = prosody.phrase_notes(ph)
    med = ({"AA1": 0.06}, {})   # 27.6 ms per half at 0.92: 5.8 frames at rate 0.95, 6.1 at 0.9

    def speech_frames(rate):
        v = Voice(bank=bank, frontend=FrontEnd(lexicon=LEX))
        v.timing = Timing(med, rate)
        return int(np.sum(v.phrase_frames(ph, notes)[0][4])), sum(v.timing.durations(ph)) * 200
    for rate in (0.95, 0.9):
        got, want = speech_frames(rate)
        assert abs(got - want) <= 1
    assert speech_frames(0.9)[0] - speech_frames(0.95)[0] >= 3
    # negative control: rounding each half on its own misses both targets by more than a frame,
    # which the check above rejects, and squeezes the gap between the rates to 2 frames
    for r in (0.95, 0.9):
        d = Timing(med, r).durations(ph)
        assert abs(sum(2 * round(x * 100) for x in d) - sum(d) * 200) > 1


def test_phrase_end_stretch_follows_the_readers():
    from clawed_voice import timing
    # readers stretch a word before a pause 1.17x, she 1.61x; her phone-level stretch is scaled
    # by the same proportion
    k = (1.17 - 1) / (1.61 - 1)
    want = timing.ELSEWHERE * (1 + k * (timing.HER_FINAL_RHYME / timing.ELSEWHERE - 1))
    assert timing.FINAL_RHYME == pytest.approx(want, abs=0.01)
    assert timing.FINAL_RHYME / timing.ELSEWHERE < 1.3          # well under her 1.98
    assert timing.HER_FINAL_RHYME / timing.ELSEWHERE > 1.9      # control: hers is the long one


def test_function_words_are_shorter():
    fe = FrontEnd(lexicon={"cat": [["K", "AE1", "T"]], "the": [["DH", "AH0"]]})
    med = ({"K": 0.06, "AE1": 0.12, "T": 0.07, "DH": 0.04, "AH0": 0.05}, {})
    d = Timing(med, rate=1.0).durations(fe.phrases("the cat the cat")[0])
    # "the" phones at 0.81 of their medians (the author's function words), elsewhere 0.92 mid-phrase
    assert d[0] == pytest.approx(0.04 * 0.92 * 0.81) and d[1] == pytest.approx(0.05 * 0.92 * 0.81)
    assert d[2] == pytest.approx(0.06 * 0.92)   # negative control: "cat" untouched


def test_sound_profile_reshapes_lengths_but_keeps_the_mean():
    from clawed_voice.timing import SOUND_PROFILE
    med = ({"IY1": 0.11, "P": 0.07, "S": 0.10}, {}, {"IY1": 10, "P": 10, "S": 10})
    plain, shaped = Timing(med), Timing(med, profile=SOUND_PROFILE)
    # Fry's rhythm: the vowel shorter, the stop longer, relative to the other sounds
    assert shaped.median("IY1") / shaped.median("S") < 0.9 * plain.median("IY1") / plain.median("S")
    assert shaped.median("P") / shaped.median("S") > 1.1 * plain.median("P") / plain.median("S")
    # the count-weighted mean stays put
    mean = lambda t: sum(10 * t.median(lab) for lab in med[0]) / 30
    assert mean(shaped) == pytest.approx(mean(plain))
    # negative control: no profile, her medians as they are
    assert plain.median("IY1") == pytest.approx(0.11)


def test_engine_uses_the_profile_and_the_slower_rate(ah):
    from clawed_voice.engine import DEFAULT_RATE
    from clawed_voice.timing import SOUND_PROFILE
    rows = [unit(ah[0], 0, "sil", "AA1", 0.0, 0.05, 0.3), unit(ah[0], 0, "AA1", "sil", 0.3, 0.55, 0.6)]
    v = Voice(bank=make_bank(rows, line_data=dict(enumerate(ah))), frontend=FrontEnd(lexicon=LEX))
    assert v.timing.profile is SOUND_PROFILE
    assert DEFAULT_RATE == pytest.approx(0.9 * 0.95)          # 0.9 picked by ear, then 5% slower
    # negative control: rate=None (v0's own durations) has no timing model at all
    assert Voice(bank=v.bank, frontend=v.frontend, rate=None).timing is None
