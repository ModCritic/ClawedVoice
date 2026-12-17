"""The letter-to-sound model and when the front end uses it, each with a negative control."""
import random

import pytest

from clawed_voice.frontend import FrontEnd, pronounceable
from clawed_voice.lts import LTS, align_all, evaluate

ONSETS = {"b": "B", "c": "K", "d": "D", "f": "F", "g": "G", "h": "HH", "l": "L", "m": "M",
          "n": "N", "p": "P", "r": "R", "s": "S", "t": "T"}
VOWELS = {"a": "AE1", "i": "IH1", "o": "AA1", "u": "AH1"}
LONG = {"a": "EY1", "i": "AY1", "o": "OW1", "u": "UW1"}


def regular_words():
    """Consonant-vowel-consonant words spelled the way they sound, a few with x, and the same
    with a silent final e, which makes the vowel long ("mat", "mate"): there the vowel depends on
    a letter two places later, so a model that ignores context gets it wrong."""
    out = [(c1 + v + c2, [ONSETS[c1], VOWELS[v], ONSETS[c2]])
           for c1 in ONSETS for v in VOWELS for c2 in "dgmnpt"]
    out += [(c1 + v + c2 + "e", [ONSETS[c1], LONG[v], ONSETS[c2]])
            for c1 in ONSETS for v in VOWELS for c2 in "dmnpt"]
    out += [(c1 + v + "x", [ONSETS[c1], VOWELS[v], "K", "S"]) for c1 in "bfmst" for v in VOWELS]
    return out


def test_alignment_gives_x_two_phones():
    aligned = dict(align_all(regular_words(), log=lambda s: None))
    assert aligned["box"] == ["B", "AA1", "K S"]
    assert aligned["bad"] == ["B", "AE1", "D"]


def test_learns_spelling_rules_it_was_not_shown(monkeypatch):
    words = regular_words()
    random.Random(0).shuffle(words)
    held, train = words[:60], words[60:]
    model = LTS.train(train, log=lambda s: None)
    assert evaluate(model, held)["exact"] > 0.9
    assert model.predict("tame") == ["T", "EY1", "M"] and model.predict("tam") == ["T", "AE1", "M"]
    # negative control: trees cut to one leaf (no context) miss the silent-e words
    import clawed_voice.lts as lts
    monkeypatch.setattr(lts, "MAX_DEPTH", 0)
    flat = LTS.train(train, log=lambda s: None)
    assert evaluate(flat, held)["exact"] < 0.7
    # negative control: the same words with their pronunciations shuffled teach nothing
    prons = [p for _, p in train]
    random.Random(1).shuffle(prons)
    noise = LTS.train([(w, p) for (w, _), p in zip(train, prons)], log=lambda s: None)
    assert evaluate(noise, held)["exact"] < 0.2


def test_one_primary_stress(tmp_path):
    model = LTS.train(regular_words(), log=lambda s: None)
    p = model.predict("batmanfox")
    assert sum(x.endswith("1") for x in p) == 1
    path = tmp_path / "m.npz"
    model.save(path)
    assert LTS.load(path).predict("batmanfox") == p       # survives a save and load


def test_pronounceable():
    for w in ("pincer", "gluon", "anthropic", "kvantum", "Strengths"):
        assert pronounceable(w), w
    # negative control: letter jumbles and short abbreviations are spelled
    for w in ("xvfb", "px", "cfgmgr", "src", "pid", "ffmpeg", "scrcpy"):
        assert not pronounceable(w), w


@pytest.fixture(scope="module")
def model():
    return LTS.train(regular_words(), log=lambda s: None)


def test_front_end_reads_real_words(model):
    lex = {"pincers": [["P", "IH1", "N", "S", "ER0", "Z"]], "boxes": [["B", "AA1", "K", "S", "IH0", "Z"]]}
    fe = FrontEnd(lexicon=lex, lts=model)
    w = fe.word("Pincer")[0]
    assert w.source == "singular" and w.phones == ["P", "IH1", "N", "S", "ER0"]
    assert fe.word("box")[0].phones == ["B", "AA1", "K", "S"]
    assert fe.word("dabnut")[0].source == "lts"
    pos = fe.word("dabnut's")[0]
    assert pos.source == "possessive" and pos.phones == fe.word("dabnut")[0].phones + ["S"]
    assert fe.word("xvfb")[0].source == "spelled"
    # negative control: with no model, a pronounceable unknown word is still spelled
    assert FrontEnd(lexicon=lex).word("dabnut")[0].source == "spelled"
