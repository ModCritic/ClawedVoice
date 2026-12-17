"""Text to phones, with a small inline lexicon so the tests don't depend on CMUdict or the
shipped lexicons. Each check has a negative control: a case the same assertion would reject."""
import os

import pytest

from clawed_voice.frontend import (BREATH, BREATH_MIN_WORDS, DEFAULT_CMUDICT, ONSETS, PAUSE_MS,
                                   V0_PAUSE_MS, FrontEnd, count_variants, load_lexicon,
                                   preferred_variants, spell, syllabify)

LEX = {
    "hello": [["HH", "AH0", "L", "OW1"]], "world": [["W", "ER1", "L", "D"]],
    "the": [["DH", "AH0"]], "cat": [["K", "AE1", "T"]], "gluon": [["G", "L", "UW1", "AA0", "N"]],
    "java": [["JH", "AA1", "V", "AH0"]], "extra": [["EH1", "K", "S", "T", "R", "AH0"]],
    "forty": [["F", "AO1", "R", "T", "IY0"]], "two": [["T", "UW1"]], "three": [["TH", "R", "IY1"]],
    "point": [["P", "OY1", "N", "T"]], "five": [["F", "AY1", "V"]], "one": [["W", "AH1", "N"]],
    "ok": [["OW1", "K", "EY1"]], "is": [["IH1", "Z"]], "it": [["IH1", "T"]],
    "bus": [["B", "AH1", "S"]],
}


@pytest.fixture
def fe():
    return FrontEnd(lexicon=LEX)


def words(fe, text):
    return [w for ph in fe.phrases(text) for w in ph.words]


def test_maximal_onset():
    # "extra" splits EH1 K | S T R AH0: S T R is a legal onset, K S T R is not
    assert syllabify("EH1 K S T R AH0".split()) == [[0, 1], [2, 3, 4, 5]]
    assert ("K", "S", "T", "R") not in ONSETS and ("S", "T", "R") in ONSETS
    # "hello": the L starts the second syllable
    assert syllabify("HH AH0 L OW1".split()) == [[0, 1], [2, 3]]
    # negative control: NG can't start a syllable, so "singer" keeps it in the first
    assert syllabify("S IH1 NG ER0".split()) == [[0, 1, 2], [3]]
    assert syllabify("S IH1 NG ER0".split()) != [[0, 1], [2, 3]]


def test_dictionary_words_and_case(fe):
    w = words(fe, "Hello world")
    assert [x.source for x in w] == ["dict", "dict"]
    assert w[0].phones == ["HH", "AH0", "L", "OW1"]
    # negative control: a word the lexicon lacks is not looked up but spelled
    assert words(fe, "Hullo")[0].source == "spelled"


def test_acronyms_spelled_letter_by_letter(fe):
    vm = words(fe, "the VM")[1]
    assert vm.source == "acronym"
    assert vm.phones == ["V", "IY2", "EH1", "M"]   # the last letter takes the main stress
    assert len(vm.syllables) == 2
    # negative control: all-capital OK is said as a word
    ok = words(fe, "OK")[0]
    assert ok.source == "dict" and ok.phones == ["OW1", "K", "EY1"]


def test_unknown_word_last_fallback(fe):
    w = words(fe, "zxqv")[0]
    assert w.source == "spelled"
    assert w.phones == spell("zxqv")[0]
    assert len(w.syllables) == 4                     # one per letter
    assert len(spell("w")[1]) == 3                   # "double you"


def test_numbers(fe):
    assert [x.text for x in words(fe, "42")] == ["forty", "two"]
    assert [x.text for x in words(fe, "3.5")] == ["three", "point", "five"]
    # a lone leading zero isn't said, the way "0.855" is read aloud; "10.5" keeps its ten
    assert [x.text for x in words(fe, "0.5")] == ["point", "five"]
    assert [x.text for x in words(fe, "10.5")][:2] == ["ten", "point"]
    assert all(x.source == "number" for x in words(fe, "42"))
    # negative control: digits inside a word are split off, not read as one number
    assert [x.text for x in words(fe, "v1")] == ["v", "one"]


def test_possessive_plural_and_parts(fe):
    g = words(fe, "gluon's")[0]
    assert g.source == "possessive" and g.phones[-1] == "Z"
    c = words(fe, "cats")[0]
    assert c.source == "plural" and c.phones == ["K", "AE1", "T", "S"]  # voiceless T takes S
    # a name in camelCase is its words (the case_split rule, 2026-12-03): "Java" and "F X"
    j = words(fe, "JavaFX")
    assert [w.text for w in j] == ["Java", "FX"] and j[0].phones == ["JH", "AA1", "V", "AH0"]
    # "buses" isn't "buse" plus S: the plural rule misses it and the suffix rules build bus + es
    b = words(fe, "buses")[0]
    assert b.source == "derived" and b.phones == ["B", "AH1", "S", "IH0", "Z"]


def test_phrases_and_pauses(fe):
    ps = fe.phrases("One, two. Three?")
    assert [p.end for p in ps] == [",", ".", "?"]
    assert [p.pause_ms for p in ps] == [PAUSE_MS[","], PAUSE_MS["."], PAUSE_MS["?"]]
    assert [p.pause_ms for p in FrontEnd(LEX, pause_ms=V0_PAUSE_MS).phrases("One, two.")] == [200, 450]
    assert [p.sentence_start for p in ps] == [True, False, True]
    assert ps[0].phones == ["W", "AH1", "N"]
    # negative control: no punctuation, one phrase
    assert len(fe.phrases("one two three")) == 1


def test_function_words_take_no_accent(fe):
    ph = fe.phrases("the cat")[0]
    assert [s.accent for s in ph.syllables] == [False, True]
    assert ph.phone_syl == [0, 0, 1, 1, 1]
    # negative control: "is" has stress 1 in the lexicon but is a function word
    ph = fe.phrases("is it")[0]
    assert [s.stress for s in ph.syllables] == [1, 1] and not any(s.accent for s in ph.syllables)


@pytest.mark.skipif(not os.path.exists(DEFAULT_CMUDICT), reason="CMUdict file not present")
def test_real_lexicon():
    lex = load_lexicon()
    assert lex["hello"][0] == ["HH", "AH0", "L", "OW1"]
    assert "neurotoxin" in lex                       # from lexicon_extra.txt
    assert "neurotoxin" not in load_lexicon([DEFAULT_CMUDICT])  # negative control: CMUdict alone lacks it


def test_breath_pauses_only_in_long_clauses(fe):
    on = FrontEnd(LEX, breath_words=BREATH_MIN_WORDS)
    long = " ".join(["the cat"] * 5 + ["and the cat"] + ["the cat"] * 4)        # 21 words
    ps = on.phrases(long)
    assert [p.end for p in ps] == [BREATH, "."] and ps[1].words[0].text == "and"
    assert not ps[1].sentence_start
    # negative controls: a 15-word clause like the one heard split stays whole, a long
    # clause with no conjunction stays whole, and the default is off
    assert len(on.phrases(" ".join(["the cat"] * 3 + ["and the cat"] + ["the cat"] * 3))) == 1
    assert len(on.phrases(" ".join(["the cat"] * 11))) == 1
    assert len(fe.phrases(long)) == 1


def test_paragraph_pause(fe):
    ps = fe.phrases("One two.\n\nThree.")
    assert [p.pause_ms for p in ps] == [PAUSE_MS["\u00b6"], PAUSE_MS["."]]
    assert fe.phrases("One two. Three.")[0].pause_ms == PAUSE_MS["."]   # control: same sentence break


DERIVE_LEX = dict(LEX, **{
    "token": [["T", "OW1", "K", "AH0", "N"]], "wrap": [["R", "AE1", "P"]], "run": [["R", "AH1", "N"]],
    "time": [["T", "AY1", "M"]], "tim": [["T", "IH1", "M"]], "class": [["K", "L", "AE1", "S"]],
    "path": [["P", "AE1", "TH"]], "size": [["S", "AY1", "Z"]],
})


def test_derived_words_before_spelling():
    fe = FrontEnd(lexicon=DERIVE_LEX)
    t = fe.word("tokenizer")[0]
    assert t.source == "derived" and t.phones == ["T", "OW1", "K", "AH0", "N", "AY2", "Z", "ER0"]
    assert fe.word("tokenizers")[0].phones[-1] == "Z"
    assert fe.word("rewrapped")[0].phones == ["R", "IY2", "R", "AE1", "P", "T"]   # re + wrap + ed
    assert fe.word("resizing")[0].phones[:3] == ["R", "IY2", "S"]                 # re + size, not "res"
    # negative controls: a known word isn't taken apart, and nonsense is still spelled
    assert fe.word("token")[0].source == "dict"
    assert fe.word("zxqv")[0].source == "spelled"


def test_compounds_only_as_a_last_resort():
    fe = FrontEnd(lexicon=DERIVE_LEX)
    w = fe.word("runtimes")[0]
    # run + times, not run + tim (a surname in CMUdict) + es
    assert w.source == "compound" and w.phones == ["R", "AH1", "N", "T", "AY2", "M", "Z"]
    c = fe.word("classpath")[0]
    assert c.phones == ["K", "L", "AE1", "S", "P", "AE2", "TH"]                   # second part demoted
    assert fe.word("runtim")[0].source == "compound"                              # control: the trap exists


def tg_text(words, phones):
    def tier(name, items):
        body = "".join(f"""        intervals [{i}]:
            xmin = {a}
            xmax = {b}
            text = "{lab}"
""" for i, (a, b, lab) in enumerate(items, 1))
        return f"""    item [{name[0]}]:
        class = "IntervalTier"
        name = "{name[1]}"
        xmin = 0
        xmax = 10
        intervals: size = {len(items)}
{body}"""
    return ('File type = "ooTextFile"\nObject class = "TextGrid"\nxmin = 0\nxmax = 10\ntiers? <exists>\n'
            'size = 2\nitem []:\n' + tier((1, "words"), words) + tier((2, "phones"), phones))


def test_her_preferred_variants(tmp_path):
    lex = {"and": [["AH0", "N", "D"], ["AE1", "N", "D"]], "to": [["T", "UW1"], ["T", "AH0"]],
           "as": [["AE1", "Z"], ["EH1", "Z"]],
           "record": [["R", "EH1", "K", "ER0", "D"], ["R", "IH0", "K", "AO1", "R", "D"]]}
    said = [("and", "AE1 N D")] * 3 + [("and", "AH0 N D")] + [("to", "T AH0")] * 4 + \
           [("record", "R IH0 K AO1 R D")] * 4 + [("as", "EH1 Z")] * 4
    words, phones, t = [], [], 0.0
    for w, ph in said:
        ps = ph.split()
        words.append((t, t + 0.1 * len(ps), w))
        phones += [(t + 0.1 * i, t + 0.1 * (i + 1), p) for i, p in enumerate(ps)]
        t += 0.1 * len(ps)
    path = tmp_path / "x.TextGrid"
    path.write_text(tg_text(words, phones))
    counts = count_variants([str(path)])
    assert counts["and"] == {"AE1 N D": 3, "AH0 N D": 1}
    prefs = preferred_variants(counts, lex, min_count=3)
    # "to" would be a reduction, "record" a different word, "as" no fuller than CMUdict's
    assert prefs == {"and": "AE1 N D"}
    assert FrontEnd(lex, prefs=prefs).word("and")[0].phones == ["AE1", "N", "D"]
    assert FrontEnd(lex).word("and")[0].phones == ["AH0", "N", "D"]   # negative control: no table


def test_doubled_consonant_said_once():
    fe = FrontEnd({"misspoke": [["M", "IH0", "S", "S", "P", "OW1", "K"]], "this": [["DH", "IH1", "S"]],
                   "sun": [["S", "AH1", "N"]]})
    assert fe.word("misspoke")[0].phones == ["M", "IH0", "S", "P", "OW1", "K"]
    # negative control: across two words both stay ("this sun")
    assert fe.phrases("this sun")[0].phones == ["DH", "IH1", "S", "S", "AH1", "N"]


def test_the_before_a_vowel_is_thee():
    fe = FrontEnd({"the": [["DH", "AH0"]], "end": [["EH1", "N", "D"]], "cat": [["K", "AE1", "T"]]})
    assert fe.phrases("the end")[0].phones[:2] == ["DH", "IY0"]
    assert fe.phrases("the cat")[0].phones[:2] == ["DH", "AH0"]   # negative control: before a consonant


def test_use_is_a_verb_unless_a_noun_is_marked():
    from clawed_voice.frontend import FrontEnd
    lex = {"use": [["Y", "UW1", "S"], ["Y", "UW1", "Z"]], "uses": [["Y", "UW1", "S", "AH0", "Z"]], "or": [["AO1", "R"]],
           "the": [["DH", "AH0"]], "new": [["N", "UW1"]], "of": [["AH1", "V"]], "it": [["IH1", "T"]], "in": [["IH1", "N"]],
           "is": [["IH1", "Z"]], "she": [["SH", "IY1"]]}
    fe = FrontEnd(lex)
    def phones(text, word):
        return next(" ".join(w.phones) for ph in fe.phrases(text) for w in ph.words if w.text.lower() == word)
    assert phones("or use the new", "use") == "Y UW1 Z"
    assert phones("she uses it", "uses") == "Y UW1 Z IH0 Z"
    # negative controls: the noun stays an S
    assert phones("the use of it", "use") == "Y UW1 S"
    assert phones("it is in use", "use") == "Y UW1 S"


def test_a_sed_word_keeps_its_silent_e_stem():
    from clawed_voice.frontend import FrontEnd
    travers = [["T", "R", "AE1", "V", "ER0", "Z"]]                   # CMUdict has "Travers", a surname
    fe = FrontEnd({"traverse": [["T", "R", "AH0", "V", "ER1", "S"]], "travers": travers})
    w = fe.phrases("untraversed")[0].words[0]
    assert w.phones[-2:] == ["S", "T"]
    # negative control: without "traverse" the only way in is through the surname, "-zd"
    fe2 = FrontEnd({"travers": travers})
    assert fe2.phrases("untraversed")[0].words[0].phones[-2:] == ["Z", "D"]


def test_the_override_list_goes_first():
    from clawed_voice.frontend import load_lexicon
    lex = load_lexicon()
    assert lex["github"][0] == ["G", "IH1", "T", "HH", "AH2", "B"]
    assert ["G", "IH1", "T", "HH", "AH0", "B"] in lex["github"]      # CMUdict's own is kept behind it


def test_a_daemon_name_is_the_program_and_the_letter_d():
    # chosen 2026-11-29: "voxd" is "vox D", the way "systemd" is "system D"
    system = [["S", "IH1", "S", "T", "AH0", "M"]]
    fe = FrontEnd({"system": system, "vox": [["V", "AA1", "K", "S"]], "google": [["G", "UW1", "G", "AH0", "L"]]})
    w = fe.phrases("systemd")[0].words[0]
    assert (w.phones, w.source) == (system[0] + ["D", "IY1"], "daemon")
    assert fe.phrases("voxd")[0].words[0].phones == ["V", "AA1", "K", "S", "D", "IY1"]
    # negative controls: a past tense in -ed isn't one, nor a word whose stem isn't a word
    assert fe.phrases("googled")[0].words[0].source != "daemon"
    assert fe.phrases("blorfd")[0].words[0].source != "daemon"


def test_glyph_and_glados_are_in_the_lexicon():
    lex = load_lexicon()
    fe = FrontEnd(lex)
    assert fe.phrases("glyphs")[0].words[0].phones == ["G", "L", "IH1", "F", "S"]
    w = fe.phrases("GLaDOS")[0].words[0]
    assert w.phones == ["G", "L", "AE1", "D", "AA2", "S"]   # "DOS" keeps its vowel and its d
    # negative control: without the entry, GLaDOS is split at its capitals and partly spelled
    lex2 = {k: v for k, v in lex.items() if k != "glados"}
    assert len(FrontEnd(lex2).phrases("GLaDOS")[0].words) > 1


def test_read_is_present_unless_the_words_before_make_it_past():
    # heard 2026-11-29: "read" always came out "red" (CMUdict lists the past tense first)
    fe = FrontEnd({"read": [["R", "EH1", "D"], ["R", "IY1", "D"]], "reads": [["R", "IY1", "D", "Z"]]})
    said = lambda text, i: [w for ph in fe.phrases(text) for w in ph.words][i].phones

    for text, i in (("Read it aloud.", 0), ("I'll read the file.", 1), ("Let me read it.", 2),
                    ("You need to read it.", 3), ("It's read-only.", 1), ("Did you read it?", 2)):
        assert said(text, i) == ["R", "IY1", "D"], text
    for text, i in (("I read the file.", 1), ("It was read twice.", 2), ("The file has been read.", 4),
                    ("I've read it.", 1), ("She read it.", 1)):
        assert said(text, i) == ["R", "EH1", "D"], text
    # negative control: "reads" isn't touched
    assert said("It reads the file.", 1) == ["R", "IY1", "D", "Z"]


UNIT_LEX = {"forty": [["F", "AO1", "R", "T", "IY0"]], "one": [["W", "AH1", "N"]], "point": [["P", "OY1", "N", "T"]],
            "zero": [["Z", "IH1", "R", "OW0"]], "pixel": [["P", "IH1", "K", "S", "AH0", "L"]],
            "pixels": [["P", "IH1", "K", "S", "AH0", "L", "Z"]], "second": [["S", "EH1", "K", "AH0", "N", "D"]],
            "seconds": [["S", "EH1", "K", "AH0", "N", "D", "Z"]], "the": [["DH", "AH0"]],
            "manual": [["M", "AE1", "N", "Y", "UW0", "AH0", "L"]], "alt": [["AA1", "L", "T"]],
            "id": [["IH1", "D"]], "abc": [["EY1", "B", "IY2", "S", "IY2"]], "system": [["S", "IH1", "S", "T", "AH0", "M"]]}


def test_a_unit_after_a_number_is_said_by_name():
    fe = FrontEnd(UNIT_LEX)
    ws = words(fe, "40 px")
    assert ws[-1].phones == UNIT_LEX["pixels"][0] and ws[-1].source == "unit"
    assert words(fe, "1 px")[-1].phones == UNIT_LEX["pixel"][0]
    assert words(fe, "0.1 s")[-1].phones == UNIT_LEX["seconds"][0]          # "point one" is plural
    # negative control: without a number before it, "px" is still spelled
    assert words(fe, "the px")[-1].source == "spelled"


def test_all_caps_words_acronym_plurals_and_the_tech_lexicon():
    fe = FrontEnd(UNIT_LEX)
    assert words(fe, "MANUAL")[0].phones == UNIT_LEX["manual"][0]         # four letters or more, in the dictionary
    assert words(fe, "ALT")[0].phones == UNIT_LEX["alt"][0]               # a short one said as a word
    assert words(fe, "APKs")[0].phones[-1] == "Z" and words(fe, "APKs")[0].source == "acronym"
    # negative control: a short all-caps word the dictionary has wrong for the acronym stays spelled
    assert words(fe, "ID")[0].source == "acronym"
    # an entry in a forced lexicon applies in capitals, ahead of the acronym rule
    cute = [["K", "Y", "UW1", "T"]]
    assert words(FrontEnd({"qt": cute}, forced={"qt"}), "QT")[0].phones == cute[0]
    assert words(FrontEnd({"qt": cute}), "QT")[0].source == "acronym"      # not forced: spelled


def test_the_d_rule_skips_a_stem_the_dictionary_spells():
    fe = FrontEnd(UNIT_LEX)
    assert words(fe, "abcd")[0].source != "daemon"
    # negative control: a stem that's a word still takes it
    assert words(fe, "systemd")[0].source == "daemon"


def test_the_lexicon_stamp_changes_with_the_person_s_own_file(tmp_path, monkeypatch):
    import clawed_voice.frontend as f
    mine = tmp_path / "lexicon.txt"
    monkeypatch.setattr(f, "USER_LEXICON", str(mine))
    before = f.lexicon_stamp()
    assert f.lexicon_stamp() == before          # negative control: nothing changed, same stamp
    mine.write_text("VOXD  V AA1 K S D IY1\n")
    assert f.lexicon_stamp() != before


def test_accented_letters_stay_inside_their_word():
    lex = {"cafe": [["K", "AE0", "F", "EY1"]], "naive": [["N", "AY0", "IY1", "V"]], "congress": [["K", "AA1", "NG", "G", "R", "AH0", "S"]]}
    fe = FrontEnd(lex)
    assert [w.text for w in words(fe, "café naïve Congreſs")] == ["cafe", "naive", "Congress"]
    assert words(fe, "café")[0].phones == lex["cafe"][0]
    # negative control: plain ASCII text comes through unchanged
    assert [w.text for w in words(fe, "cafe naive")] == ["cafe", "naive"]


PREFIX_LEX = {"kill": [["K", "IH1", "L"]], "lib": [["L", "IH1", "B"]], "bus": [["B", "AH1", "S"]],
              "settings": [["S", "EH1", "T", "IH0", "NG", "Z"]], "face": [["F", "EY1", "S"]], "cafe": [["K", "AE0", "F", "EY1"]],
              "test": [["T", "EH1", "S", "T"]]}


def test_a_hex_run_is_spelled():
    fe = FrontEnd(PREFIX_LEX)
    w = words(fe, "ecce")[0]
    assert w.source == "hex" and w.phones == spell("ecce")[0]
    # negative control: a word of hex letters the dictionary has is still that word
    assert words(fe, "face")[0].phones == PREFIX_LEX["face"][0]


def test_a_letter_or_lib_before_a_known_word():
    fe = FrontEnd(PREFIX_LEX)
    w = words(fe, "pkill")[0]
    assert w.source == "prefix" and w.phones == spell("p")[0] + PREFIX_LEX["kill"][0]
    assert words(fe, "dbus")[0].phones == spell("d")[0] + PREFIX_LEX["bus"][0]
    assert words(fe, "gsettings")[0].phones == spell("g")[0] + PREFIX_LEX["settings"][0]
    lib = words(fe, "libvlc")[0]
    assert lib.source == "prefix" and lib.phones == PREFIX_LEX["lib"][0] + spell("vlc")[0]
    # negative controls: a letter before a word that isn't one, and a word that is itself known
    assert words(fe, "pzorbl")[0].source != "prefix"
    assert words(fe, "test")[0].source == "dict"


def test_display_sentences_keep_their_punctuation_and_lose_the_markup():
    from clawed_voice.frontend import display_sentences
    text = "Okay, [i]that[/i] fixed it. [p1] The tests pass: all 40.\nDone"
    assert display_sentences(text) == ["Okay, that fixed it.", "The tests pass: all 40.", "Done"]
    # negative control: a decimal point isn't a sentence end
    assert display_sentences("It took 0.855 s. Then it stopped.") == ["It took 0.855 s.", "Then it stopped."]


def test_a_respelling_becomes_phones():
    from clawed_voice.frontend import respell_to_phones
    assert respell_to_phones("sis-temm-DEE") == ["S", "IH0", "S", "T", "EH0", "M", "D", "IY1"]
    assert respell_to_phones("JAY-sun") == ["JH", "EY1", "S", "AH0", "N"]
    assert respell_to_phones("SOO-doo") == ["S", "UW1", "D", "UW0"]
    assert respell_to_phones("eye-dee") == ["AY1", "D", "IY2"]               # no capitals: the first is stressed; "dee" is a letter
    assert respell_to_phones("NOH-op") == ["N", "OW1", "AA0", "P"]
    assert respell_to_phones("kuh-NEK-shun") == ["K", "AH0", "N", "EH1", "K", "SH", "AH0", "N"]
    assert respell_to_phones("KAR-go") == ["K", "AA1", "R", "G", "OW0"]       # "ar"; a final o is "oh"
    assert respell_to_phones("TAK-si") == ["T", "AE1", "K", "S", "IY0"]       # a final i is "ee"
    assert respell_to_phones("JAH-va") == ["JH", "AA1", "V", "AH0"]          # a final a is a schwa
    assert respell_to_phones("FOR-mat") == ["F", "AO1", "R", "M", "AE0", "T"]
    # chosen 2026-12-01: a stressed final a is "a", "air" is "mare", "nk" is "bank"
    assert respell_to_phones("SHA-luhs") == ["SH", "AE1", "L", "AH0", "S"]
    assert respell_to_phones("MAIR-ee") == ["M", "EH1", "R", "IY0"]
    assert respell_to_phones("LANK-zohs") == ["L", "AE1", "NG", "K", "Z", "OW0", "S"]
    # a syllable that is a letter's name keeps a light stress, so letters don't run together:
    # unstressed, "pee-eye" became "pie" and "ehs-pee" "spee" (heard 2026-12-01)
    assert respell_to_phones("pee-eye-DEEZ") == ["P", "IY2", "AY2", "D", "IY1", "Z"]
    assert respell_to_phones("Ay-TEE-ehs-pee-eye") == ["EY2", "T", "IY1", "EH2", "S", "P", "IY2", "AY2"]
    assert respell_to_phones("ehl-ehks-TOOLZ") == ["EH2", "L", "EH2", "K", "S", "T", "UW1", "L", "Z"]
    assert respell_to_phones("letters") is None                              # "spell it": not a respelling
    # negative control: something with no vowel sound can't be said
    assert respell_to_phones("xxx-zz") is None


def test_ctl_is_control():
    # chosen 2026-12-01: "vmctl" is "V M control", "voxctl" "vox control"
    lex = {"system": [["S", "IH1", "S", "T", "AH0", "M"]], "control": [["K", "AH0", "N", "T", "R", "OW1", "L"]],
           "vox": [["V", "AA1", "K", "S"]]}
    fe = FrontEnd(lex)
    w = words(fe, "systemctl")[0]
    assert w.source == "ctl" and w.phones == lex["system"][0] + lex["control"][0]
    assert words(fe, "vmctl")[0].phones == spell("vm")[0] + lex["control"][0]
    # negative control: a word that only ends in those letters isn't touched when it's known
    fe2 = FrontEnd({**lex, "ectl": [["EH1", "K", "T", "AH0", "L"]]})
    assert words(fe2, "ectl")[0].source == "dict"


def test_a_compound_beats_a_letter_prefix():
    # "keyring" was K and "Eyring" (a surname CMUdict has), 79 times in Claude's replies
    lex = {**PREFIX_LEX, "key": [["K", "IY1"]], "ring": [["R", "IH1", "NG"]], "eyring": [["EY1", "R", "IH0", "NG"]]}
    w = words(FrontEnd(lex), "keyring")[0]
    assert w.source == "compound" and w.phones[:2] == ["K", "IY1"]
    # negative control: a letter before a word that isn't a compound still takes the prefix rule
    assert words(FrontEnd(lex), "pkill")[0].source == "prefix"


# CMUdict's own entries for the words below, in its order (the order is the bug: the front end took
# the first everywhere).
ROLE_LEX = {
    "animates": [["AE1", "N", "AH0", "M", "AH0", "T", "S"], ["AE1", "N", "AH0", "M", "EY2", "T", "S"]],
    "animate": [["AE1", "N", "AH0", "M", "AH0", "T"], ["AE1", "N", "AH0", "M", "EY2", "T"]],
    "separate": [["S", "EH1", "P", "ER0", "EY2", "T"], ["S", "EH1", "P", "ER0", "IH0", "T"], ["S", "EH1", "P", "R", "AH0", "T"]],
    "estimates": [["EH1", "S", "T", "AH0", "M", "AH0", "T", "S"], ["EH1", "S", "T", "AH0", "M", "EY2", "T", "S"]],
    "approximate": [["AH0", "P", "R", "AA1", "K", "S", "AH0", "M", "AH0", "T"], ["AH0", "P", "R", "AA1", "K", "S", "AH0", "M", "EY2", "T"]],
    "record": [["R", "AH0", "K", "AO1", "R", "D"], ["R", "EH1", "K", "ER0", "D"], ["R", "IH0", "K", "AO1", "R", "D"]],
    "upgrade": [["AH0", "P", "G", "R", "EY1", "D"], ["AH1", "P", "G", "R", "EY1", "D"]],
    "converts": [["K", "AA1", "N", "V", "ER0", "T", "S"], ["K", "AH0", "N", "V", "ER1", "T", "S"]],
    "transform": [["T", "R", "AE0", "N", "S", "F", "AO1", "R", "M"], ["T", "R", "AE1", "N", "S", "F", "AO0", "R", "M"]],
    "close": [["K", "L", "OW1", "S"], ["K", "L", "OW1", "Z"]],
    "live": [["L", "AY1", "V"], ["L", "IH1", "V"]], "lives": [["L", "IH1", "V", "Z"], ["L", "AY1", "V", "Z"]],
    "template": [["T", "EH1", "M", "P", "L", "AH0", "T"], ["T", "EH1", "M", "P", "L", "EY0", "T"]],
}
for _w in """the a it its same drawing fine report's agent that takes week files first can only ever curve values are
kernel so we take again button to window edge is documented image view in pane lines clicks cursor
pipewire""".split():
    ROLE_LEX.setdefault(_w, [["AH0"]])


def _said(fe, text, word, nth=0):
    found = [w for ph in fe.phrases(text) for w in ph.words if w.text.lower() == word]
    return found[nth].phones


@pytest.mark.parametrize("text, word, nth, form", [
    # heard 2026-12-03: "The same drawing animates fine" came out AN-ih-mits
    ("The same drawing animates fine.", "animates", 0, "verb"),
    ("It animates.", "animates", 0, "verb"),
    ("The clicks animate the cursor.", "animate", 0, "verb"),
    ("a separate folder", "separate", 0, "other"),
    ("Separate the files first.", "separate", 0, "verb"),
    ("We separate the files.", "separate", 0, "verb"),
    ("The agent estimates that it takes a week.", "estimates", 0, "verb"),
    ("The values are estimates.", "estimates", 0, "other"),
    ("It can only ever approximate the curve.", "approximate", 0, "verb"),
    ("The values are approximate.", "approximate", 0, "other"),
    ("The record is in the pane.", "record", 0, "other"),
    ("So record the take again.", "record", 0, "verb"),
    ("It's the kernel upgrade.", "upgrade", 0, "other"),
    ("So upgrade the kernel.", "upgrade", 0, "verb"),
    ("PipeWire converts that.", "converts", 0, "verb"),
    ("The transform is documented.", "transform", 0, "other"),
    ("Transform the image first.", "transform", 0, "verb"),
    ("Press the close button.", "close", 0, "verb"),
    ("It's close to the edge.", "close", 0, "other"),
    ("The live view lives in the pane.", "live", 0, "other"),
    ("The live view lives in the pane.", "lives", 0, "verb"),
])
def test_a_verb_and_its_noun_or_adjective_are_said_by_their_role(text, word, nth, form):
    fe = FrontEnd(ROLE_LEX)
    from clawed_voice.frontend import role_forms
    other, verb = role_forms(ROLE_LEX[word])
    said = _said(fe, text, word, nth)
    assert said == (verb if form == "verb" else other), (text, said)
    # negative control: the two forms really differ, so the same assertion would reject the other
    assert verb != other


def test_role_forms_pick_the_pairs_and_leave_other_words_alone():
    from clawed_voice.frontend import role_forms
    assert role_forms(ROLE_LEX["animates"]) == (ROLE_LEX["animates"][0], ROLE_LEX["animates"][1])
    assert role_forms(ROLE_LEX["record"]) == (ROLE_LEX["record"][1], ROLE_LEX["record"][0])
    assert role_forms(ROLE_LEX["close"]) == (["K", "L", "OW1", "S"], ["K", "L", "OW1", "Z"])
    assert role_forms(ROLE_LEX["live"]) == (["L", "AY1", "V"], ["L", "IH1", "V"])
    # negative controls: a word with one pronunciation has no pair, and "template" (two ways to say
    # the same noun) isn't in the table, so the front end keeps CMUdict's first
    assert role_forms([["K", "AE1", "T"]]) is None
    fe = FrontEnd(ROLE_LEX)
    assert _said(fe, "Separate the template.", "template") == ROLE_LEX["template"][0]


def test_a_word_in_the_persons_own_lexicon_keeps_their_pronunciation():
    mine = [["S", "EH1", "P", "R", "IH0", "T"]]
    fe = FrontEnd({**ROLE_LEX, "separate": mine}, forced={"separate"})
    assert _said(fe, "Separate the files first.", "separate") == mine[0]
    # negative control: without their entry the same sentence takes the verb
    assert _said(FrontEnd(ROLE_LEX), "Separate the files first.", "separate") == ROLE_LEX["separate"][0]


def test_the_override_list_fixes_words_that_never_change_role():
    lex = load_lexicon()
    assert lex["lead"][0] == ["L", "IY1", "D"]
    assert lex["simulate"][0][-2:] == ["EY2", "T"]
    assert lex["recreated"][0][:2] == ["R", "IY0"]
    assert lex["invalid"][0] == ["IH2", "N", "V", "AE1", "L", "AH0", "D"]
    # negative control: CMUdict's own first entries are still there, behind them
    assert ["L", "EH1", "D"] in lex["lead"] and ["S", "IH1", "M", "Y", "AH0", "L", "AH0", "T"] in lex["simulate"]


@pytest.mark.parametrize("text, said", [
    # heard 2026-12-03: "7-11" was "seven eleven"
    ("It took 7-11 s.", "It took 7 to 11 s."),
    ("150-300 lines", "150 to 300 lines"),
    ("0.05–0.2 s", "0.05 to 0.2 s"),
    ("from 05:48-05:53", "from 5 48 to 5 53"),
    # a time is one run of numbers, not split at its colon
    ("At 05:48 it crashed.", "At 5 48 it crashed."),
    ("06:19:04", "6 19 oh 4"),
    ("at 06:00", "at 6 o'clock"),
    ("05:09", "5 oh 9"),
    # negative controls: these keep their dash or colon
    ("x86-64", "x86-64"), ("SHA-256", "SHA-256"), ("2026-12-03", "2026-12-03"), ("10 - 3", "10 - 3"),
    ("16:9", "16:9"), ("file.py:104", "file.py:104"), ("127.0.0.1:47812", "127.0.0.1:47812"),
    ("v1.2-3", "v1.2-3"), ("-5", "-5"),
])
def test_ranges_say_to_and_times_run_together(text, said):
    from clawed_voice.frontend import speak_numbers
    assert speak_numbers(text) == said


def test_a_time_has_no_pause_at_its_colon():
    fe = FrontEnd({"at": [["AE1", "T"]], "it": [["IH1", "T"]], "status": [["S", "T", "AE1", "T", "AH0", "S"]],
                   "ok": [["OW1", "K", "EY1"]], **{w: [["AH0"]] for w in "five forty eight".split()}})
    assert [ph.end for ph in fe.phrases("At 05:48 it")] == ["."]
    # negative control: a colon after a word still ends a phrase
    assert [ph.end for ph in fe.phrases("Status: ok")] == [":", "."]


@pytest.mark.parametrize("text, form", [
    # heard 2026-12-03: "an 898 MB core dump" said "megabytes"
    ("The crash left an 898 MB core dump.", 0),
    ("a 5 GB file", 0), ("two 1.8 GB leftover folders", 0), ("the 0.5 s window", 0),
    # negative controls: the amount itself, at a phrase's end or before a word that isn't its noun
    ("It is 132 MB.", 1), ("the 8 GB.", 1), ("the 5 GB free", 1), ("It took 7 s to load.", 1),
    # heard 2026-12-03: "every 280 ms" was "millisecond"
    ("Every 280 ms the ring moves.", 1), ("every 280 ms it moves", 1), ("one echo every 280 ms, moving out", 1),
    ("each 5 GB block", 0), ("every 5 MB chunk", 0),
])
def test_a_unit_is_singular_where_its_amount_describes_a_noun(text, form):
    from clawed_voice.frontend import UNITS
    lex = load_lexicon()
    fe = FrontEnd(lex)
    unit = next(w for ph in fe.phrases(text) for w in ph.words if w.source == "unit")
    name = UNITS[unit.text][form]
    assert unit.phones == [p for part in name.split() for p in lex[part][0]], text


def test_graphics_names_are_in_the_tech_lexicon():
    from clawed_voice.frontend import TECH_LEXICON
    tech = load_lexicon([TECH_LEXICON])
    assert tech["radeon"][0] == ["R", "EY1", "D", "IY0", "AA2", "N"]       # RAY-dee-on, a clear "on"
    assert tech["geforce"][0] == ["JH", "IY1", "F", "AO2", "R", "S"]        # JEE-force (by ear, 2026-12-03)
    assert tech["nvidia"][0] == ["EH2", "N", "V", "IH1", "D", "IY0", "AH2"]  # en-VID-ee-uh, a clear end
    # negative control: without the entry, "GeForce" was split at its capital and spelled
    fe = FrontEnd({k: v for k, v in load_lexicon().items() if k != "geforce"}, forced=set())
    assert fe.phrases("GeForce")[0].words[0].source != "dict"


def test_the_neural_voice_says_the_full_and_on_any_machine():
    # The preference used to come only from the old engine's bank, which a fresh install never has,
    # so a new machine said "uhnd" (found by the release install test, 2026-12-17).
    from clawed_voice import frontend
    assert frontend.load_prefs(frontend.SHIPPED_PREFS) == {"and": "AE1 N D"}
    package = os.path.dirname(frontend.__file__)
    assert frontend.SHIPPED_PREFS.startswith(package + os.sep)           # ships with the code
    src = open(os.path.join(package, "neural.py")).read()
    assert "SHIPPED_PREFS" in src and "DEFAULT_PREFS" not in src      # every front end it builds
    lex = {"and": [["AH0", "N", "D"], ["AE1", "N", "D"]]}
    shipped = frontend.FrontEnd(lex, prefs=frontend.load_prefs(frontend.SHIPPED_PREFS))
    assert shipped.word("and")[0].phones == ["AE1", "N", "D"]
    assert FrontEnd(lex, prefs={}).word("and")[0].phones == ["AH0", "N", "D"]   # the control: "uhnd"
