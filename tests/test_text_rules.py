"""The front end's text rules (frontend.speak_text): each kind with a case it rewrites and the
look-alikes it must leave alone. The kinds come from an audit of 18,710 of Claude's replies.

Negative control: `pytest tests/test_text_rules.py --rules-off=all` (or one rule's name) makes the
rewrite cases fail; the look-alikes pass either way, and fail only if a rule reaches too far."""
import pytest

from clawed_voice import frontend
from clawed_voice.frontend import SPELL, FrontEnd, load_lexicon, speak_text
from clawed_voice.numbers import ordinal_words, year_words

S = SPELL

REWRITES = [
    # hex: commit hashes said one character at a time (1,192 replies)
    ("hex", "Committed as e71c715 today.", f"Committed as {S}e71c715 today."),
    ("hex", "branch angry-lalande-ae23e4", f"branch angry-lalande-{S}ae23e4"),
    ("hex", "commit 4719943 (", f"commit {S}4719943 ("),
    ("hex", "sha 0856cdd5f7978903aa", f"sha {S}0856cdd"),
    ("hex", "at 0x4000 now", f"at hex {S}4000 now"),
    ("hex", "6355164 (11/13/26)", f"{S}6355164 (November thirteenth, twenty twenty six)"),
    ("hex", "the accent #E28150.", f"the accent {S}e28150."),
    # dates (slash 652, ISO 195, a month and day 117)
    ("dates", "Committed (11/21/26).", "Committed (November twenty first, twenty twenty six)."),
    ("dates", "On 2026-09-20 you picked", "On September twentieth, twenty twenty six, you picked"),
    ("dates", "built Oct 3", "built October third"),
    ("dates", "after November 13, 2023.", "after November thirteenth, twenty twenty three."),
    ("dates", "on 30 September 2026.", "on September thirtieth, twenty twenty six."),
    ("dates", "Mon, Dec 3", "Monday, December third"),
    ("dates", "in March 2027", "in March twenty twenty seven"),
    ("dates", "was Nov 9-10 and", "was November ninth to tenth and"),
    ("dates", "file I read on 11/26 to", "file I read on November twenty sixth to"),
    # versions (491 and 157) and addresses (36)
    ("versions", "Emulator 37.3.10 runs", "Emulator 37 point 3 point 10 runs"),
    ("versions", "Android 5.0.2", "Android 5 point 0 point 2"),
    ("versions", "at v0.3.50 from", "at v0 point 3 point 50 from"),
    ("versions", "Claude Code 2.1.317", "Claude Code 2 point 1 point 3 1 7"),
    ("versions", "milestone M6.5.2", "milestone M6 point 5 point 2"),
    ("versions", "on 127.0.0.1:47812", "on 127 dot 0 dot 0 dot 1 port 47812"),
    ("versions", "to 192.168.1.1.", "to 192 dot 168 dot 1 dot 1."),
    ("versions", "GraalVM 22.1.0.1", "GraalVM 22 point 1 point 0 point 1"),
    # money (100)
    ("money", "costs $25.", "costs 25 dollars."),
    ("money", "cost $0.27,", "cost 27 cents,"),
    ("money", "is $24.72", "is 24 dollars and 72 cents"),
    ("money", "a $1 fee", "a 1 dollar fee"),
    ("money", "$1.5M deal", "1.5 million dollars deal"),
    ("money", "$9/month", "9 dollars a month"),
    ("money", "earning $10,000 a year", "earning 10000 dollars a year"),
    # fractions and scores (411)
    ("fractions", "12/12 tests pass", "12 out of 12 tests pass"),
    ("fractions", "match to 1/255", "match to 1 out of 255"),
    ("fractions", "a 1/8 in gap", "a one eighth in gap"),
    ("fractions", "3/4 of it", "three quarters of it"),
    ("fractions", "scored 10.9/20", "scored 10.9 out of 20"),
    ("fractions", "14/16 correct", "14 out of 16 correct"),
    ("fractions", "runs at 2048/48000 s", "runs at 2048 over 48000 s"),
    # signs
    ("signs", "renders at 360 x 740.", "renders at 360 by 740."),
    ("signs", "a 4x8 sheet", "a 4 by 8 sheet"),
    ("signs", "about 18×19px.", "about 18 by 19px."),
    ("signs", "is 334 x 1.4", "is 334 times 1.4"),
    ("signs", "0.05 × 2", "0.05 times 2"),
    ("signs", "zooms 1.25x,", "zooms 1.25 times,"),
    ("signs", "at 8× size", "at 8 times size"),
    ("signs", "louder than -55 dB", "louder than minus 55 dB"),
    ("signs", "prefWidth(-1)", "prefWidth(minus 1)"),
    ("signs", "x = −29.5", "x = minus 29.5"),
    ("signs", "the same ~24 ms", "the same about 24 ms"),
    ("signs", "from 782 → 14.7 ms", "from 782 to 14.7 ms"),
    ("signs", "Python ≥3.10", "Python at least 3.10"),
    ("signs", "x >= 3", "x at least 3"),
    ("signs", "±16° of tilt", "plus or minus 16 degrees of tilt"),
    ("signs", "at 20 °C", "at 20 degrees Celsius"),
    ("signs", "y ≈ 798", "y about 798"),
    ("signs", "CLAUDE §5", "CLAUDE section 5"),
    ("signs", "10^6 rows", "10 to the sixth rows"),
    ("signs", "2**14 bytes", "2 to the fourteenth bytes"),
    ("signs", "x^2", "x squared"),
    ("signs", "a .5 s gap", "a 0.5 s gap"),
    ("signs", "2230 ÷ 363", "2230 divided by 363"),
    # abbreviations
    ("abbreviations", "text vs. a PDF", "text versus a PDF"),
    ("abbreviations", "text vs PDF", "text versus PDF"),
    ("abbreviations", "plain, e.g. a README", "plain, for example, a README"),
    ("abbreviations", "E.g., this", "For example, this"),
    ("abbreviations", "safe, i.e. local", "safe, that is, local"),
    ("abbreviations", "fonts, icons, etc. and more", "fonts, icons, et cetera and more"),
    ("abbreviations", "fonts, icons, etc. Then", "fonts, icons, et cetera. Then"),
    ("abbreviations", "runs w/ a cap", "runs with a cap"),
    ("abbreviations", "at 9am", "at 9 AM"),
    ("abbreviations", "at 9 a.m. today", "at 9 AM today"),
    ("abbreviations", "No. 5", "Number 5"),
    ("abbreviations", "Dr. Smith", "Doctor Smith"),
    # names in code
    ("names", "The rule is in README.md.", "The rule is in README dot md."),
    ("names", "at SaveFormat.java:110 only", "at SaveFormat dot java line 110 only"),
    ("names", "see App.java:1039-1050.", "see App dot java lines 1039 to 1050."),
    ("names", "Integer.parseInt throws", "Integer dot parseInt throws"),
    ("names", "the .deb goes", "the dot deb goes"),
    ("names", "example.com works", "example dot com works"),
    ("names", "written in C#.", "written in C sharp."),
    ("names", "Press Ctrl+Shift+P", "Press Ctrl Shift P"),
    ("names", "the microphone(s) list", "the microphones list"),
    ("names", "isDirect() decides", "isDirect decides"),
    ("names", "a Node.js app", "a Node JS app"),
    # numbers in words
    ("numbers", "the 4th pass", "the fourth pass"),
    ("numbers", "the 21st and 90th", "the twenty first and ninetieth"),
    ("numbers", "a 5th-gen part", "a fifth-gen part"),
    ("numbers", "the 1990s", "the nineteen nineties"),
    ("numbers", "the '90s", "the nineties"),
    ("numbers", "Since 2022, it works.", "Since twenty twenty two, it works."),
    ("numbers", "in 1999 nobody", "in nineteen ninety nine nobody"),
    ("numbers", "in 2005.", "in two thousand five."),
    ("numbers", "World War II ended", "World War 2 ended"),
    ("numbers", "Knockback III", "Knockback 3"),
    ("numbers", "at 1080p", "at 10 80p"),
    ("numbers", "a 1:1 copy at 16:9", "a 1 to 1 copy at 16 to 9"),
    ("numbers", "holds 1,000,000 rows", "holds 1000000 rows"),
    ("numbers", "1,241 of the 2,459, nothing", "1241 of the 2459, nothing"),
    ("numbers", "pixel at (163,151) is", "pixel at (163, 151) is"),
    ("numbers", "rgb(61,137,199)", "rgb(61, 137, 199)"),
    # raw rules, before NFKD
    ("superscripts", "z² over", "z squared over"),
    ("superscripts", "10⁶ rows", "10 to the sixth rows"),
    ("superscripts", "the (AB)²C mod", "the AB squared C mod"),
    ("superscripts", "(AB)²C Milestone 2", "AB squared C Milestone 2"),
    ("superscripts", "a part number.²² The", "a part number. The"),
    ("superscripts", "the same or close.¹ ² Online", "the same or close.  Online"),
    ("vulgar", "about 15½ hours", "about 15 and a half hours"),
    ("vulgar", "¾ full", "three quarters full"),
]

LEAVE = [
    # hex: numbers, words of hex letters, short runs, a hash inside a word, an issue number
    *[("hex", t) for t in ["It has 1234567 rows.", "a decade ago", "the facade", "ae23 is short", "x0e71c715y",
                           "issue #555", "1e100"]],
    # dates: inside names, impossible dates, a fraction, a modal verb
    *[("dates", t) for t in ["notes-2026-11-19.md", "2026-11-21-text-handles", "13/45/26", "the 1/8 gap",
                             "May I", "page 30 Mayhem"]],
    # versions: two-part decimals, a dotted name, a 4-part number over 255
    *[("versions", t) for t in ["Python 3.12", "x86-64", "M6.8", "a.b.c", "1.5"]],
    # money: a "$" before a name
    *[("money", t) for t in ["echo $HOME", "costs 5 dollars"]],
    # fractions: a bigger first number, a path, words, two versions, a date-like
    *[("fractions", t) for t in ["24/7", "16/9", "and/or", "src/main", "Android 5/6 emulators", "1/0"]],
    # dates: a fraction after "by" stays a fraction
    *[("dates", t) for t in ["divide by 1/4", "on 13/45"]],
    # signs: ranges, a hyphen between words or with spaces, a home path, x in a name, bare x
    *[("signs", t) for t in ["7-11", "x86-64 builds", "10 - 3", "~/.local", "a x b", "the 5-hour window",
                             "Box3D", "0x1F", "e-mail", "end - start", "a—b"]],
    # abbreviations: VS Code, the word "No", "Dr" without a name, "am" the verb
    *[("abbreviations", t) for t in ["VS Code", "No, it doesn't.", "the dr folder", "I am here", "pm2 runs",
                                     "/etc/pacman.conf", "in /etc.", "src/vs/code"]],
    # names: decimals, U.S., an ellipsis, a sentence end, a milestone
    *[("names", t) for t in ["1.5 ms", "U.S. law", "wait... no", "It ends. Then", "M6.4i", "C++", "f(x)"]],
    # numbers: counts that look like years, Roman-looking words, a single letter
    *[("numbers", t) for t in ["it takes 2048 steps", "1920 x 1080", "from 2048 to 4096", "1500 lines",
                               "the CLI", "Model X", "grows by 2048.", "World War I", "in 2048 steps",
                               "(1, 2)", "the 4K screen", "2026", "at 12:30", "file.py:104", "p5:8",
                               "06:19:04"]],
    # raw rules: plain digits
    *[("superscripts", t) for t in ["z2", "10 6"]], *[("vulgar", t) for t in ["1/2", "15 1/2"]],
]


def same(a, b):
    return " ".join(a.split()) == " ".join(b.split())


@pytest.mark.parametrize("rule, text, said", REWRITES)
def test_a_rule_rewrites_its_kind(rule, text, said):
    # the whole chain, so a later rule can't undo it; the expected text gets the range and time
    # steps that run after the rules
    out = speak_text(text)
    assert same(out, frontend.speak_numbers(said)), (rule, text, out)


@pytest.mark.parametrize("rule, text", LEAVE)
def test_look_alikes_stay(rule, text):
    out = dict(frontend.TEXT_RULES + frontend.RAW_RULES)[rule](text)
    assert out == text, (rule, text, out)


def test_every_rule_has_cases():
    names = {n for n, _ in frontend.TEXT_RULES + frontend.RAW_RULES}
    assert names <= {r for r, _, _ in REWRITES}
    # negative control: a made-up name isn't among them
    assert "nonsense" not in {r for r, _, _ in REWRITES}


def test_ordinal_and_year_words():
    assert ordinal_words(1) == ["first"] and ordinal_words(21) == ["twenty", "first"]
    assert ordinal_words(12) == ["twelfth"] and ordinal_words(90) == ["ninetieth"]
    assert ordinal_words(100) == ["one", "hundredth"]
    assert year_words(1999) == ["nineteen", "ninety", "nine"] and year_words(2026) == ["twenty", "twenty", "six"]
    assert year_words(1905) == ["nineteen", "oh", "five"] and year_words(1900) == ["nineteen", "hundred"]
    assert year_words(2005) == ["two", "thousand", "five"]
    # negative control: as a plain number it's the thousands reading
    assert year_words(2026, pairs=False) == ["two", "thousand", "twenty", "six"]


@pytest.fixture(scope="module")
def real():
    return FrontEnd(load_lexicon())


def said(fe, text):
    return [(w.text, w.source) for ph in fe.phrases(text) for w in ph.words]


def test_a_hash_is_said_one_character_at_a_time(real):
    words = said(real, "Committed as e71c715.")
    assert [t for t, _ in words[2:]] == ["e", "seven", "one", "c", "seven", "one", "five"]
    assert {s for _, s in words[2:]} == {"hash"}
    # the letter "a" is its name, not the article
    a = [w for ph in real.phrases("on a4c7f9e") for w in ph.words][1]
    assert a.phones == ["EY1"]


def test_a_number_keeps_its_s(real):
    lex = load_lexicon()
    w = [w for ph in real.phrases("the 3's") for w in ph.words][-1]
    assert w.phones == lex["three"][0] + ["Z"]
    six = [w for ph in real.phrases("the 6's") for w in ph.words][-1]
    assert six.phones[-2:] == ["IH0", "Z"]            # "sixes"
    s9 = said(real, "S9's are rare")
    assert [t for t, _ in s9[:2]] == ["S", "nines"]


def test_a_camel_case_name_is_its_words(real):
    assert [t for t, _ in said(real, "MenuWindowAppTest starts")] == ["Menu", "Window", "App", "Test", "starts"]
    assert [t for t, _ in said(real, "isDirect")] == ["is", "Direct"]
    # its possessive goes on the last word
    words = [w for ph in real.phrases("MenuWindowApp's size") for w in ph.words]
    assert [w.text for w in words[:3]] == ["Menu", "Window", "App's"] and words[2].phones[-1] == "S"
    # two words that make a compound stay one word, stressed on the first ("TOUCH-event")
    assert said(real, "MenuWindow")[0][1] == "compound"


def test_a_piece_with_no_vowel_in_a_camel_case_name_is_its_letters(real, monkeypatch):
    # "SdkAdapter" was one word to the letter-to-sound model, "skadapter" (heard 2026-12-08)
    assert said(real, "SdkAdapter")[:2] == [("Sdk", "spelled"), ("Adapter", "dict")]
    sdk = [w for ph in real.phrases("SdkAdapter") for w in ph.words][0]
    assert [p.rstrip("012") for p in sdk.phones] == ["EH", "S", "D", "IY", "K", "EY"]
    # a name whose spelled piece has a vowel isn't split this way: it stays one word
    assert [t for t, _ in said(real, "XqzaThing")] == ["XqzaThing"]
    monkeypatch.setattr(frontend, "RULES_OFF", {"vowelless_piece"})  # negative control
    assert [t for t, _ in said(real, "SdkAdapter")] == ["SdkAdapter"]


def test_abbreviations_no_longer_end_a_sentence(real):
    phrases = real.phrases("Use plain text, e.g. a README.")
    assert sum(ph.sentence_end and ph.end == "." for ph in phrases) == 1
    # and the band shows one sentence too
    assert frontend.display_sentences("Use plain text, e.g. a README.") == ["Use plain text, e.g. a README."]
    # negative control: two real sentences are still two
    assert len(frontend.display_sentences("It works. Then it stops.")) == 2


def test_sh_after_a_dot_is_its_letters():
    from clawed_voice.frontend import TECH_LEXICON
    assert load_lexicon([TECH_LEXICON])["sh"][0] == ["EH2", "S", "EY1", "CH"]
    # negative control: CMUdict alone says the hushing sound
    assert load_lexicon([frontend.DEFAULT_CMUDICT])["sh"][0] == ["SH"]
