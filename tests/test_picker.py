"""The unit picker on a toy bank: each fallback level fires when, and only when, the level
before it has nothing, and the search weighs notes and joins the way it claims to."""
import numpy as np

from clawed_voice.picker import Picker, Target
from fakebank import make_bank


def row(left, right, line=0, t=0.0, **kw):
    return dict(left=left, right=right, line=line, start=t, join=t + 0.05, end=t + 0.1, **kw)


def tgt(left, right, note=51.0, wp=0):
    return Target(left, right, wp, 0.5, note)


BANK_ROWS = [
    row("sil", "T", t=0.0), row("T", "AH1", t=0.1), row("AH1", "N", t=0.2), row("N", "sil", t=0.3),
    row("S", "IH0", line=1, t=0.0), row("IH0", "N", line=1, t=0.1),
    row("Z", "AH1", line=2, t=0.0),
]


def test_exact_pair():
    p = Picker(make_bank(BANK_ROWS))
    c = p.candidates(tgt("T", "AH1"))
    assert c.level == "exact" and len(c.segs) == 1 and len(c.segs[0]) == 1


def test_relax_stress_only_when_needed():
    p = Picker(make_bank(BANK_ROWS))
    c = p.candidates(tgt("T", "AH0"))                 # the bank only has T-AH1
    assert c.level == "relaxed_stress"
    assert p.bank.phones[p.bank.right[c.first[0]]] == "AH1"
    assert p.candidates(tgt("T", "AH1")).level == "exact"  # negative control


def test_half_phone_join():
    p = Picker(make_bank(BANK_ROWS))
    c = p.candidates(tgt("S", "N"))                   # no S-N unit, but S-IH0 and IH0-N / AH1-N
    assert c.level == "half_phone"
    (u1, a1, b1), (u2, a2, b2) = c.segs[0]
    assert (a1, b1, a2, b2) == ("start", "join", "join", "end")
    assert p.bank.phones[p.bank.left[u1]] == "S" and p.bank.phones[p.bank.right[u2]] == "N"


def test_similar_swap_and_missing():
    p = Picker(make_bank(BANK_ROWS))
    c = p.candidates(tgt("ZH", "AH1"))                # no ZH anywhere; ZH's nearest present is Z
    assert c.level == "similar_swap" and c.labels == ("Z", "AH1")
    assert p.candidates(tgt("OY1", "AH1")) is None    # no OY, AO or OW in the bank


def test_fallbacks_are_counted():
    p = Picker(make_bank(BANK_ROWS))
    p.pick([tgt("sil", "T", wp=2), tgt("T", "AH0"), tgt("S", "N"), tgt("ZH", "AH1"), tgt("OY1", "AH1")])
    assert p.counts == {"exact": 1, "relaxed_stress": 1, "half_phone": 1, "similar_swap": 1, "missing": 1}


def test_note_distance_decides():
    rows = [row("T", "AH1", t=0.0, note=48.0), row("T", "AH1", line=1, t=0.0, note=55.0)]
    p = Picker(make_bank(rows))
    lo = p.pick([tgt("T", "AH1", note=48.0)])
    hi = p.pick([tgt("T", "AH1", note=55.0)])
    def pick(result):
        _, cands, k = result[0]
        return int(cands.first[k])

    assert p.bank.note[pick(lo)] == 48.0
    assert p.bank.note[pick(hi)] == 55.0              # negative control: the other target flips it


def test_recorded_neighbors_join_free():
    far = np.full(60, 5.0)
    rows = [
        row("sil", "T", line=0, t=0.0, edge_end=np.zeros(60)),
        row("T", "AH1", line=0, t=0.1, note=53.0, edge_start=far),      # recorded after unit 0
        row("T", "AH1", line=1, t=0.0, note=51.0, edge_start=far),      # better note, no neighbor
    ]

    def chosen(bank):
        _, cands, k = Picker(bank).pick([tgt("sil", "T", wp=2), tgt("T", "AH1")])[1]
        return int(cands.first[k])

    bank = make_bank(rows)
    assert bool(bank.contig[0]) and chosen(bank) == 1  # the back-to-back unit wins despite its note
    # negative control: break the recording link and the closer note wins
    bank.contig[0] = False
    assert chosen(bank) == 2


def test_unvoiced_units_lose_for_voiced_phones():
    from clawed_voice.picker import Weights
    voiced_vowel = np.concatenate([np.zeros(10), np.full(30, 150.0)])  # T unvoiced, then the vowel
    lines = {0: {"f0": voiced_vowel}, 1: {"f0": np.zeros(40)}}   # line 1 has no pitch at all
    rows = [row("T", "AE1", line=0, t=0.0, note=55.0), row("T", "AE1", line=1, t=0.0, note=float("nan"))]
    bank = make_bank(rows, line_data=lines)
    assert bank.voiced_right[0] == 1.0 and bank.voiced_right[1] == 0.0

    def pick(w):
        _, cands, k = Picker(bank, w).pick([tgt("T", "AE1", note=51.0)])[0]
        return int(cands.first[k])
    assert pick(Weights()) == 0              # voiced, though 4 semitones off
    # negative control: without the voicing cost the pitchless unit wins on its free note
    assert pick(Weights(voicing=0.0)) == 1


def test_units_close_to_their_target_length_win():
    from clawed_voice.picker import Weights
    rows = [dict(left="T", right="AE1", line=0, start=0.0, join=0.04, end=0.10, note=52.0),   # 40 + 60 ms
            dict(left="T", right="AE1", line=1, start=0.0, join=0.01, end=0.025, note=51.0)]  # 10 + 15 ms
    bank = make_bank(rows)
    t = Target("T", "AE1", 0, 0.5, 51.0, half_left=0.04, half_right=0.06)

    def pick(w):
        _, cands, k = Picker(bank, w).pick([t])[0]
        return int(cands.first[k])
    assert pick(Weights()) == 0              # the right length, a semitone off
    assert pick(Weights(stretch=0.0)) == 1   # negative control: without the cost, the note wins


def test_voiced_t_loses_as_a_flap():
    from clawed_voice.picker import Weights
    flap = np.full(40, 150.0)                                          # voiced all through: a flapped T
    clean = np.concatenate([np.zeros(10), np.full(30, 150.0)])         # T unvoiced, then the vowel
    rows = [row("T", "OW1", line=0, t=0.0, note=51.0), row("T", "OW1", line=1, t=0.0, note=53.0)]
    bank = make_bank(rows, line_data={0: {"f0": flap}, 1: {"f0": clean}})

    def pick(w):
        _, cands, k = Picker(bank, w).pick([tgt("T", "OW1", note=51.0)])[0]
        return int(cands.first[k])
    assert pick(Weights()) == 1              # the clean T, though 2 semitones off
    assert pick(Weights(voicing=0.0)) == 0   # negative control: without the cost the flap wins


def test_word_joins_use_word_edge_halves():
    rows = [row("TH", "L", line=0, t=0.0, word_pos="inside"),      # TH-L only inside a word
            row("TH", "AH0", line=1, t=0.0, word_pos="across"),    # a word-final TH
            row("IY1", "L", line=2, t=0.0, word_pos="across")]     # a word-initial L
    p = Picker(make_bank(rows))
    c = p.candidates(tgt("TH", "L", wp=1))
    assert c.level == "word_halves"
    (u1, a1, b1), (u2, a2, b2) = c.segs[0]
    assert (u1, u2) == (1, 2) and (a1, b1, a2, b2) == ("start", "join", "join", "end")
    # negative control: the same pair inside a word takes the whole unit
    assert p.candidates(tgt("TH", "L", wp=0)).level == "exact"


def test_word_joins_prefer_units_recorded_across_words():
    from clawed_voice.picker import Weights
    rows = [row("S", "T", line=0, t=0.0, word_pos="inside", note=51.0),
            row("S", "T", line=1, t=0.0, word_pos="across", note=54.0)]
    bank = make_bank(rows)

    def pick(w, wp):
        _, cands, k = Picker(bank, w).pick([tgt("S", "T", note=51.0, wp=wp)])[0]
        return int(cands.first[k])
    # across words, units recorded across a word come first whatever the weight
    assert pick(Weights(), wp=1) == 1 and pick(Weights(word_pos=0.3), wp=1) == 1
    # inside a word the weight decides: an across unit with a better note loses at 2.0...
    rows2 = [row("S", "T", line=0, t=0.0, word_pos="inside", note=54.0),
             row("S", "T", line=1, t=0.0, word_pos="across", note=51.0)]
    bank = make_bank(rows2)
    assert pick(Weights(), wp=0) == 0
    assert pick(Weights(word_pos=0.3), wp=0) == 1   # negative control: ...and wins at v0's 0.3


def test_word_join_skips_a_flapped_t():
    flap = np.full(40, 150.0)
    clean = np.concatenate([np.zeros(10), np.full(30, 150.0)])
    rows = [row("T", "OW1", line=0, t=0.0, word_pos="across", note=52.0),    # across, but flapped
            row("T", "OW1", line=1, t=0.0, word_pos="inside", note=51.0)]    # inside, released
    p = Picker(make_bank(rows, line_data={0: {"f0": flap}, 1: {"f0": clean}}))
    _, cands, k = p.pick([tgt("T", "OW1", note=51.0, wp=1)])[0]
    assert int(cands.first[k]) == 1
    # negative control: inside a word with only the flap on offer, the flap is still used
    rows2 = [row("T", "OW1", line=0, t=0.0, word_pos="inside", note=52.0)]
    p2 = Picker(make_bank(rows2, line_data={0: {"f0": flap}}))
    assert int(p2.pick([tgt("T", "OW1", note=51.0)])[0][1].first[0]) == 0
