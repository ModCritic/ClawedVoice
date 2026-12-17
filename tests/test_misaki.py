"""ARPAbet to misaki's symbols, checked against the examples in misaki's own EN_PHONES.md, each
with a negative control."""
import pytest

from clawed_voice import misaki
from clawed_voice.frontend import FrontEnd, Word

LEX = {"red": [["R", "EH1", "D"]], "easy": [["IY1", "Z", "IY0"]], "sung": [["S", "AH1", "NG"]],
       "her": [["HH", "ER1"]], "jump": [["JH", "AH1", "M", "P"]], "hey": [["HH", "EY1"]],
       "the": [["DH", "AH0"]], "cat": [["K", "AE1", "T"]], "sofa": [["S", "OW1", "F", "AH0"]],
       "butter": [["B", "AH1", "T", "ER0"]]}


def test_matches_misakis_examples():
    w = lambda text: misaki.word(Word(text, LEX[text][0], "dict"))
    # EN_PHONES.md: red => ɹˈɛd, easy => ˈizi, sung => sˈʌŋ, jump => ʤˈʌmp, hey => hˈA
    assert w("red") == "ɹˈɛd" and w("easy") == "ˈizi" and w("sung") == "sˈʌŋ"
    assert w("jump") == "ʤˈʌmp" and w("hey") == "hˈA"
    assert w("her") == "hɜɹ"                       # a function word: misaki writes it "hɜɹ" too
    # unstressed AH and ER are reduced; stressed AH is not
    assert w("sofa") == "sˈOfə" and w("butter") == "bˈʌɾəɹ"      # misaki's own example: butter => bˈʌɾəɹ
    assert w("sung") != "sˈəŋ"                      # negative control: stressed AH isn't a schwa


def test_function_words_carry_no_stress_mark():
    fe = FrontEnd(LEX)
    s = misaki.phrase(fe.phrases("the cat")[0])
    assert s == "ðə kˈæt."
    # negative control: as a content word the same phones would carry the mark
    assert misaki.word(Word("x", ["K", "AE1", "T"], "dict")) == "kˈæt"


def test_phrase_ends_and_pauses():
    fe = FrontEnd(LEX)
    parts = misaki.text(fe, "Hey, the cat. Red?")
    assert [p for p, _ in parts] == ["hˈA,", "ðə kˈæt.", "ɹˈɛd?"]
    assert parts[0][1] == fe.pause_table[","]


def test_tokens_refuse_unknown_symbols():
    vocab = {c: i for i, c in enumerate(" ɹˈɛd.")}
    assert misaki.tokens("ɹˈɛd.", vocab) == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        misaki.tokens("ɹˈɛd!", vocab)                 # negative control: "!" isn't in this vocabulary


def test_every_phone_in_the_bank_maps():
    for p in ["AA1", "AE0", "AH0", "AH1", "AO2", "AW1", "AY1", "EH1", "ER0", "ER1", "EY1", "IH0", "IY1",
              "OW1", "OY1", "UH1", "UW1", "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N",
              "NG", "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH"]:
        assert misaki.phone(p)
    with pytest.raises(ValueError):
        misaki.phone("Q")                             # negative control: not an ARPAbet phone


def test_layout_lines_up_with_the_string():
    fe = FrontEnd(LEX)
    ph = fe.phrases("Hey, the butter is easy.")[1]      # "butter" has a two-symbol ER
    lay = misaki.layout(ph)
    s = misaki.phrase(ph)
    assert len(lay) == len(s)
    assert [k for (_, k), c in zip(lay, s) if c == " "] == ["space"] * s.count(" ")
    assert [k for (_, k), c in zip(lay, s) if c in "ˈˌ"] == ["stress"] * sum(c in "ˈˌ" for c in s)
    assert lay[-1] == (-1, "end")
    # negative control: counting phones instead of symbols would come out short for "butter"
    words = ph.words
    assert sum(len(w.phones) for w in words) + len(words) - 1 + 1 < len(s)


def test_an_emphasized_function_word_keeps_its_stress():
    lex = dict(LEX, you=[["Y", "UW1"]], asked=[["AE1", "S", "K", "T"]])
    fe = FrontEnd(lex)
    ph = fe.phrases("[i]You[/i] asked.")[0]
    assert misaki.phrase(ph).startswith("jˈu ")
    assert len(misaki.layout(ph)) == len(misaki.phrase(ph))
    # negative control: without [i] the same word is a weak "ju"
    assert misaki.phrase(fe.phrases("You asked.")[0]).startswith("ju ")


def test_a_final_secondary_o_is_written_unstressed():
    w = lambda phones: misaki.word(Word("x", phones.split(), "dict"))
    assert w("F OW1 T OW2 Z") == "fˈOɾOz"                     # photos, with its flapped t
    # negative controls: other secondary vowels keep their mark
    assert w("F AE1 S T B UW2 T") == "fˈæstbˌut"              # fastboot
    assert w("AE1 N D R OY2 D") == "ˈændɹˌYd"                 # Android
    assert w("R EY0 D IY0 OW2") == "ɹAɾiˌO"                   # no main stress before it: kept (its d flaps)


def test_a_phrase_initial_i_keeps_its_stress():
    lex = dict(LEX, i=[["AY1"]], ok=[["OW1", "K", "EY1"]])
    fe = FrontEnd(lex)
    assert misaki.phrase(fe.phrases("I ok.")[0]).startswith("ˈI ")
    assert len(misaki.layout(fe.phrases("I ok.")[0])) == len(misaki.phrase(fe.phrases("I ok.")[0]))
    # negative control: later in the phrase it's a weak "I"
    assert " I " in misaki.phrase(fe.phrases("ok I ok.")[0])


def test_the_american_flap():
    w = lambda phones, source="dict": misaki.word(Word("x", phones.split(), source))
    assert w("M AE1 T ER0 Z") == "mˈæɾəɹz"                    # matters
    assert w("B AA1 D IY0") == "bˈɑɾi"                        # body
    assert w("P AA1 R T IY0") == "pˈɑɹɾi"                     # party: after r too
    # negative controls: before a stressed vowel, or after a consonant, the t stays
    assert w("AH0 T AE1 K") == "ətˈæk"                        # attack
    assert w("W IH1 N T ER0") == "wˈɪntəɹ"                    # winter


def test_a_built_compound_gets_the_long_oo():
    w = lambda phones, source: misaki.word(Word("x", phones.split(), source))
    assert w("F AE1 S T B UW2 T", "compound") == "fˈæstbˈuːt"
    # negative control: the same phones from the dictionary keep CMUdict's stress
    assert w("F AE1 S T B UW2 T", "dict") == "fˈæstbˌut"
    fe = FrontEnd(dict(LEX, fastboot=[]))
    ph = [p for p in fe.phrases("Red fastboot.") if p.words][0]
    assert len(misaki.layout(ph)) == len(misaki.phrase(ph))


def test_two_identical_vowels_side_by_side(monkeypatch):
    # "kded" (K D E D): D's "ee" and E's "ee". With nothing between them the E sounded like "ay";
    # a glottal stop sounded like a T (heard 2026-12-02). SAME_VOWEL picks what goes between.
    from clawed_voice.frontend import Word
    from clawed_voice import misaki as m
    kded = Word("kded", ["K", "EY2", "D", "IY2", "IY2", "D", "IY1"], "dict")
    create = Word("create", ["K", "R", "IY0", "EY1", "T"], "dict")
    import os
    if "CLAWED_VOICE_SAME_VOWEL" not in os.environ:
        assert m.SAME_VOWEL == "space"          # picked by ear
    monkeypatch.setattr(m, "SAME_VOWEL", "none")
    plain = m.word(kded)
    assert "ʔ" not in plain and " " not in plain
    monkeypatch.setattr(m, "SAME_VOWEL", "space")
    assert m.word(kded).count(" ") == 1 and m.word(kded).replace(" ", "") == plain
    monkeypatch.setattr(m, "SAME_VOWEL", "glide")
    assert m.word(kded).replace("j", "") == plain and "j" in m.word(kded)
    monkeypatch.setattr(m, "SAME_VOWEL", "length")
    assert "ː" in m.word(kded)
    # negative control: two different vowels ("create") are never touched
    for how in ("space", "glide", "length"):
        monkeypatch.setattr(m, "SAME_VOWEL", how)
        assert m.word(create) == m.word(Word("create", ["K", "R", "IY0", "EY1", "T"], "dict"))
        assert " " not in m.word(create) and "ː" not in m.word(create)


def test_a_lexicon_flap_is_written_as_one():
    # "setup" said its t, where the lazy American t was wanted (2026-12-09). The rule skips it
    # (the vowel after has secondary stress), so the lexicon writes ARPAbet's flap, DX.
    assert misaki.word(Word("setup", ["S", "EH1", "DX", "AH2", "P"], "dict")) == "sˈɛɾˌʌp"
    # negative control: CMUdict's own T stays a t
    assert misaki.word(Word("setup", ["S", "EH1", "T", "AH2", "P"], "dict")) == "sˈɛtˌʌp"
