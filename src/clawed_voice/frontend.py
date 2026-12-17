"""Text to phones: words, ARPAbet phones with stress, syllables, and phrase breaks.

"She" and "her" in this file mean the source voice: GLaDOS's lines from Portal 2, which the
voice is built from. The bank is the unit bank (bank.py): her sounds, cut at phone boundaries.

Pronunciations come from the raw CMUdict file (CMU's BSD-style data; never the GPL `cmudict`
Python wrapper) plus src/clawed_voice/data/lexicon_extra.txt, the same two sources the aligner
(Montreal Forced Aligner, MFA) used on her lines, so the engine asks the bank for the same phone
labels it holds. No eSpeak.

A word is looked up in this order, and each word records which step found it:
  number     digits, spelled by numbers.py
  acronym    two or more capital letters, spelled letter by letter
  dict       CMUdict or the extra lexicon: her usual pronunciation where the bank's preference
             table has one, else the first
  possessive or plural of a known word ("gluon's", "builds")
  derived    a known word with a suffix or prefix ("tokenizer" is "token" + "izer")
  compound   two known words run together ("codebase")
  singular   the singular of a plural the dictionary has ("pincer" from "pincers")
  parts      camelCase or letters-and-digits split into known pieces ("JavaFX")
  lts        a word that looks pronounceable, from the letter-to-sound model (lts.py)
  spelled    anything else, letter by letter: no vowel letter, a run of four or more
             consonants, three letters or fewer ("xvfb", "px", "src")

Before any of that, FrontEnd.phrases runs speak_text, which rewrites written forms (numbers,
dates, versions, money, file names and more) as the words to say. Markdown in a Claude reply is
stripped earlier still, by clean.for_speech.
"""
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field

from . import textgrid
from .numbers import number_words, ordinal_words, year_words

_HERE = os.path.dirname(os.path.abspath(__file__))
# CMUdict ships in the package, unchanged, with CMU's license beside it (data/cmudict/SOURCE says
# which upstream commit). Wherever cmudict.dict goes, its LICENSE goes too.
DEFAULT_CMUDICT = os.path.join(_HERE, "data", "cmudict", "cmudict.dict")
EXTRA_LEXICON = os.path.join(_HERE, "data", "lexicon_extra.txt")
# Tech words (shipped) and the person's own words (never shipped): both go ahead of CMUdict and
# apply in any case, ahead of the acronym rule, so "JSON" and "json" are both "JAY-sun".
TECH_LEXICON = os.path.join(_HERE, "data", "lexicon_tech.txt")
USER_LEXICON = os.path.expanduser(os.environ.get("CLAWED_VOICE_LEXICON", "~/.config/clawed-voice/lexicon.txt"))
# Entries here go first, ahead of CMUdict's own, for words CMUdict has but says in a way Claude
# shouldn't (it reduces "GitHub"'s "hub" to a schwa).
OVERRIDE_LEXICON = os.path.join(_HERE, "data", "lexicon_override.txt")
# Which pronunciation she uses for words CMUdict lists several ways, counted from her aligned
# lines. Built into the private bank folder (python -m clawed_voice.build_bank ... --prefs-only),
# never into git, since it comes from her lines.
DEFAULT_PREFS = os.path.expanduser("~/.local/share/clawed-voice/bank/prefer.json")
# The neural voice's copy, the same on every machine: the full "and" (AE1 N D), not CMUdict's first
# "AH0 N D", which sounded like "uhnd". Shipped, because a fresh install has no bank.
SHIPPED_PREFS = os.path.join(_HERE, "data", "prefer.json")
# The letter-to-sound model, trained from CMUdict on each machine (python -m clawed_voice.lts).
DEFAULT_LTS = os.path.expanduser("~/.local/share/clawed-voice/lts.npz")
PREF_MIN_COUNT = 5

VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}

# Letter names, for acronyms and spelled-out words. CMUdict's own entry for "a" is the article.
LETTERS = {
    "a": "EY1", "b": "B IY1", "c": "S IY1", "d": "D IY1", "e": "IY1", "f": "EH1 F",
    "g": "JH IY1", "h": "EY1 CH", "i": "AY1", "j": "JH EY1", "k": "K EY1", "l": "EH1 L",
    "m": "EH1 M", "n": "EH1 N", "o": "OW1", "p": "P IY1", "q": "K Y UW1", "r": "AA1 R",
    "s": "EH1 S", "t": "T IY1", "u": "Y UW1", "v": "V IY1", "w": "D AH1 B AH0 L Y UW0",
    "x": "EH1 K S", "y": "W AY1", "z": "Z IY1",
}

# All-capital words that are said as words, not letters.
# All-caps tokens of three letters or fewer said as words: words written in capitals for weight
# ("NOT"), and short names said as words (ALT, RAM, DOS). Longer all-caps words the dictionary has
# are said as words anyway (MANUAL, HEAD); it spells real acronyms (HTML, USB) itself.
SAY_AS_WORD = set("""OK I NOT ALL AND THE ANY NEW OLD ONE TWO ADD SET GET PUT RUN BUT YES NO OFF BUG FIX
LOG TAR ZIP JAR WAR MAC ARM NOW YOU OUR HAS WAS ARE CAN TOO BIG TOP END KEY OUT USE FOR NOR YET MAX MIN
ALT RAM ROM DOS LAN SIM ELF APE SHA TAB DEL WHY HOW WHO ASK SEE SAY DID DO""".split())

# A unit written after a number, said by name: (singular, plural).
UNITS = {
    "px": ("pixel", "pixels"), "ms": ("millisecond", "milliseconds"), "s": ("second", "seconds"),
    "ns": ("nanosecond", "nanoseconds"), "us": ("microsecond", "microseconds"), "µs": ("microsecond", "microseconds"),
    "min": ("minute", "minutes"), "KB": ("kilobyte", "kilobytes"), "kB": ("kilobyte", "kilobytes"),
    "MB": ("megabyte", "megabytes"), "GB": ("gigabyte", "gigabytes"), "TB": ("terabyte", "terabytes"),
    "KiB": ("kibibyte", "kibibytes"), "MiB": ("mebibyte", "mebibytes"), "GiB": ("gibibyte", "gibibytes"),
    "TiB": ("tebibyte", "tebibytes"), "Hz": ("hertz", "hertz"), "kHz": ("kilohertz", "kilohertz"),
    "MHz": ("megahertz", "megahertz"), "GHz": ("gigahertz", "gigahertz"), "dB": ("decibel", "decibels"),
    "ft": ("foot", "feet"), "mm": ("millimeter", "millimeters"), "cm": ("centimeter", "centimeters"),
    "km": ("kilometer", "kilometers"), "kg": ("kilogram", "kilograms"), "W": ("watt", "watts"),
    "kW": ("kilowatt", "kilowatts"), "fps": ("frame per second", "frames per second"),
}

# Words that don't take the pitch step up a stressed syllable gets, even though CMUdict gives
# most of them a stress 1.
FUNCTION_WORDS = set("""
a an the of to in on at by for with from into onto upon about as than then so and or but nor if
is am are was were be been being it its it's this that these those there here i me my you your
he him his she her we us our they them their do does did has have had can could will would shall
should may might must not no just also up out off over what which who whom whose when where how
s that's there's i'm you're we're they're isn't aren't wasn't doesn't don't didn't can't won't
""".split())

# Maximal onset: the consonant clusters a syllable may start with. Every consonant but NG alone,
# then the clusters.
ONSETS = {(c,) for c in "P B T D K G F V TH DH S Z SH ZH HH CH JH M N L R W Y".split()} | {
    tuple(o.split()) for o in """P L|P R|P Y|B L|B R|B Y|T R|T W|D R|D W|K L|K R|K W|K Y|G L|G R|G W
    |F L|F R|F Y|TH R|TH W|SH R|S L|S W|S P|S T|S K|S M|S N|S F|V Y|M Y|HH Y|HH W|N Y
    |S P L|S P R|S T R|S K R|S K W|S K Y|S P Y""".split("|")}

# Pauses after each kind of phrase end, in ms, from eight LibriVox readers of an Asimov text
# (measured 2026-11-22). Where they paused (150 ms or more): commas 190 / 250 / 322 at the 25th,
# 50th and 75th percentiles, though only a third of commas got a pause at all; full stops
# 370 / 480 / 617; semicolons 390 (8 of them); dashes 340; parentheses 280; paragraph ends
# 570 / 730 / 840; pauses with no punctuation 190. "~" is a breath pause the front end may add
# inside a long clause, "\u00b6" the end of a paragraph. V0_PAUSE_MS is what the first version
# of the engine used.
PARAGRAPH = "\u00b6"
# Each value is the silence the engine puts between two phrases after trimming their edges; what
# a listener hears is a little more (the fades, and any stop closure next to the pause). Set from
# the author's own readings of 58 lines in the tone wanted for Claude (2026-11-26): the engine's
# renders and those takes aligned the same way (MFA), the engine's gaps ran 30-60 ms past these
# values, and the takes' medians were: comma 150 ms, full stop 430, semicolon or colon 285. Before
# that: commas 120 (250 sounded long by ear, then 180 a bit long), others about 70 under the
# audiobook readers.
PAUSE_MS = {",": 100, ";": 260, ":": 230, "-": 270, "(": 210, ")": 210, "~": 120,
            ".": 400, "!": 400, "?": 400, "": 400, PARAGRAPH: 660}
V0_PAUSE_MS = {",": 200, ";": 250, ":": 250, "-": 250, "(": 200, ")": 200, "~": 250,
               ".": 450, "!": 450, "?": 450, "": 450, PARAGRAPH: 450}

# Breath pauses inside a clause, the way the readers took them: almost never in a clause under
# 13 words (13% at 9-12 words), 27% at 13-16, 43% at 17-24 and 52% past that, about once, and
# most often before "and" (19% of the unpunctuated ones) or "but" (31%). The first version split
# any phrase over 30 phones up to three times, which sounded like pauses where there should be
# none ("because a path list | that silently resolves | to nothing reads exactly | like a
# clean result"). Now: only a clause of BREATH_MIN_WORDS or more, only before a word in
# BREAK_BEFORE, keeping at least BREATH_MIN_PART words each side. Off unless asked for.
# Markup Claude can write in text for the voice (designed 2026-11-22):
#   [i]words[/i]  emphasis, like italics: the stressed syllable of each word higher, longer and
#                 a little louder (prosody.EMPHASIS, timing.EMPHASIS_LENGTH, engine.EMPHASIS_DB)
#   [pN]          a pause of about N x 290 ms (levels from the author's own readings): [p1] a
#                 long comma, [p2] a bit more than a full stop, [p3] a paragraph; right after
#                 punctuation it replaces that punctuation's pause
# Any other [tag] is dropped, never spoken, and listed in FrontEnd.unknown_tags.
EMPH = "\ue000"   # marks a word inside [i]...[/i] on its way through tokenizing
PAUSE_TAG = re.compile(r"\[p(\d+)\]")
KNOWN_TAG = re.compile(r"\[/?i\]|\[p\d+\]")
ANY_TAG = re.compile(r"\[/?[A-Za-z]+\d*\]")


def pause_level_ms(n):
    """The silence to put in for [pN]. The author's own [p1], [p2], [p3], read aloud, measured 255,
    570 and 835 ms (MFA, 2026-11-26), about 290 ms a level; the engine adds 30-60 ms to what it's
    given."""
    return max(int(n) * 290 - 80, 0)


BREATH_MIN_WORDS = 17
BREATH_MIN_PART = 6
BREATH = "~"
BREAK_BEFORE = set("""and but or if so because while although though unless whereas""".split())

def base(phone):
    return phone.rstrip("012")


def is_vowel(phone):
    return base(phone) in VOWELS


@dataclass
class Word:
    text: str
    phones: list
    source: str           # number, acronym, dict, possessive, plural, parts or spelled
    function: bool = False
    syllables: list = None  # lists of indexes into phones; None means syllabify(phones)
    emphasis: bool = False  # inside [i]...[/i]

    def __post_init__(self):
        # one consonant where the dictionary doubles it inside a word ("misspoke" is M IH0 S S P OW1
        # K in CMUdict): said as one, and two made the word drag (2026-11-22)
        if self.syllables is None:
            self.phones = [p for i, p in enumerate(self.phones)
                           if i == 0 or p != self.phones[i - 1] or is_vowel(p)]
            self.syllables = syllabify(self.phones)


@dataclass
class Syllable:
    word: int             # index into the phrase's words
    phones: list          # indexes into the phrase's phones
    stress: int           # the nucleus vowel's stress digit, 0 1 or 2
    accent: bool          # a stressed syllable of a content word: takes the step up
    emphasis: bool = False  # the stressed syllable of a word inside [i]...[/i]


@dataclass
class Phrase:
    words: list
    phones: list = field(default_factory=list)       # ARPAbet labels with stress
    phone_word: list = field(default_factory=list)   # word index of each phone
    phone_syl: list = field(default_factory=list)    # syllable index of each phone
    syllables: list = field(default_factory=list)
    end: str = ""         # the punctuation that closed it, or BREATH
    sentence_start: bool = True
    sentence_end: bool = True
    pause: int = None     # ms of silence after it; None means PAUSE_MS for its end

    @property
    def pause_ms(self):
        return self.pause if self.pause is not None else PAUSE_MS.get(self.end, 350)


def load_lexicon(paths=None):
    """word -> list of pronunciations (each a list of phones), from files in CMUdict's format."""
    if paths is None:
        paths = [DEFAULT_CMUDICT, EXTRA_LEXICON]
    lex = {}
    for path in paths:
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                head, *phones = line.split()
                w = re.sub(r"\(\d+\)$", "", head.lower())
                if phones not in lex.setdefault(w, []):
                    lex[w].append(phones)
    if paths == [DEFAULT_CMUDICT, EXTRA_LEXICON]:
        for first in (TECH_LEXICON, OVERRIDE_LEXICON, USER_LEXICON):     # the last one wins
            if os.path.exists(first):
                for w, phones in load_lexicon([first]).items():
                    lex[w] = phones + [p for p in lex.get(w, []) if p not in phones]
    return lex


def lexicon_stamp():
    """The lexicon files' modification times, so a long-running voice can tell one changed."""
    return tuple(os.path.getmtime(p) if os.path.exists(p) else 0.0
                 for p in (DEFAULT_CMUDICT, EXTRA_LEXICON, TECH_LEXICON, OVERRIDE_LEXICON, USER_LEXICON))


def forced_words():
    """The words of the tech and user lexicons, which apply in any case."""
    return {w for path in (TECH_LEXICON, USER_LEXICON) if os.path.exists(path) for w in load_lexicon([path])}


def count_variants(textgrid_paths):
    """How often each word was said each way in MFA's TextGrids: word -> {phones: count}."""
    counts = {}
    for path in textgrid_paths:
        tg = textgrid.read(path)
        phones = tg.get("phones", [])
        for a, b, w in tg.get("words", []):
            if not w.strip():
                continue
            ph = " ".join(p for s, e, p in phones if s >= a - 1e-6 and e <= b + 1e-6)
            c = counts.setdefault(w.lower(), {})
            c[ph] = c.get(ph, 0) + 1
    return counts


# Words whose pronunciations differ by meaning rather than by how carefully they're said; her
# favorite in her lines says nothing about the next sentence.
# "read": present ("reed") by default, past ("red") after these. CMUdict lists the past first, so
# every "read" was "red" (heard 2026-11-29). A pronoun before it means past too: Claude's "I
# read the file" is one it has read, and third person present would be "reads".
PRESENT_BEFORE_READ = set("""to will 'll i'll you'll we'll they'll he'll she'll it'll can could would
should must might may let me us do does did don't doesn't didn't can't won't wouldn't couldn't
shouldn't please""".split())
PRONOUNS = set("i you we they he she it".split())
PAST_BEFORE_READ = set("""have has had 've i've you've we've they've 's it's that's he's she's
there's what's was were is are be been being already just well never i you we they he she it""".split())
NOUN_BEFORE_USE = set("""the a an no any some this that its my your our their his her in of for much little
fair own each every one good full practical common""".split())
HOMOGRAPHS = set("""live lives read lead leads close use used wind wound tear tears bass bow row
sow dove minute polish does object present content project produce record subject perfect""".split())

# Words said one way as a verb and another as a noun or adjective, chosen from the words around
# them (FrontEnd._roles, role_forms):
# - the "-ate" words: the verb says "ayt", the noun or adjective "it" ("it animates", "a separate
#   folder");
# - stress pairs: the verb's stress comes later ("upgrade the kernel", "the kernel upgrade");
# - "close" and "reuse" end in Z as verbs, S otherwise; "live" and "lives" have IH as verbs, AY
#   otherwise.
# CMUdict lists one form first and the front end used it everywhere: "animates" came out
# AN-ih-mits (heard 2026-12-03), "separate" the verb in "a separate folder" (231 times in
# Claude's sessions), "records" always the verb, "converts" always the noun. The letter is the
# role a word takes when the words around it say nothing: n (noun or adjective) or v, from how
# Claude's replies use it most often.
ROLE_DEFAULT = {
    **dict.fromkeys("""advocate advocates affiliate affiliates aggregate aggregates alternate appropriate
    approximate articulate associate associates confederate consummate coordinate coordinates degenerate
    deliberate desolate duplicate elaborate estimate estimates expatriate expatriates geminate graduate
    graduates guesstimate guesstimates incarnate intimate laminate moderate moderates postulate postulates
    predicate predicates separate sophisticate subordinate subordinates syndicate syndicates
    record records import updates rewrite address addresses object objects present offset offsets upgrade
    upgrades transfer transfers survey surveys transport transports conflict conflicts mismatch mismatches
    compact perfect digest digests suspect suspects accent accents subject subjects progress contract
    contracts contrast combat compound refill impact defect defects research project projects permit permits
    protest protests refund refunds conduct console consoles content contents segment segments attribute
    attributes rebel rebels insult insults escort discount discounts recap overflow export live""".split(), "n"),
    **dict.fromkeys("""animate animates approximates correlate correlates delegate delegates separates
    underestimate underestimates update reset imports exports presents extract extracts compacts transform
    transforms increase increases decrease decreases insert inserts convert converts produce recall detach
    reject rejects upset combine refuse close reuse lives""".split(), "v"),
}
# The words before that make it a verb: "to", a modal, "do" and its forms.
ROLE_VERB_BEFORE = set("""to will 'll i'll you'll we'll they'll he'll she'll it'll that'll can could would
should must might may shall let let's please do does did don't doesn't didn't can't cannot won't wouldn't
couldn't shouldn't i'd you'd we'd they'd""".split())
ROLE_SUBJECTS = set("i you we they".split())                         # "we separate them"
ROLE_SUBJECTS_S = set("he she it this that which who what".split())  # "it animates"
# The words before that make it a noun or adjective: determiners, numbers' neighbors, copulas,
# prepositions and degree words ("a separate folder", "is approximate", "of record", "very close").
ROLE_NOUN_BEFORE = set("""the a an these those my your our their his her its each every no some any many few
several both all another other such same rough first last latest final initial new old own whole one two
three four five six seven eight nine ten twenty hundred thousand
is are was were be been being am seems seem looks look stays stay remains remain becomes become feels as
kept keep it's that's there's what's he's she's here's
of in on at for with from by about into onto without between per like via through under over after
before during within across against than
very too quite more most less least fairly rather pretty""".split())
# Skipped on the way back to the word that decides ("can only ever approximate", "so upgrade it").
ROLE_SKIP = set("""only ever also just never always often still then now already not sometimes usually
again actually properly safely correctly cleanly fully partly manually silently even really directly
simply quickly automatically first so""".split())
# The word after that makes it a verb: the start of its object ("separate the files", "converts that").
ROLE_OBJECT_AFTER = set("""the a an this these those them it its their his her my your our each every all
both some any me us him that""".split())
# The word after that makes it a noun: a verb it's the subject of ("the transform is documented").
ROLE_SUBJECT_OF = set("""is are was were has have had does did can will would should must might may
isn't aren't wasn't weren't hasn't haven't""".split())
# "close" is the verb in UI talk ("the close button") unless one of these follows or comes before.
CLOSE_ADJ_AFTER = set("to by enough together look match call second attention".split())


def _reduced_vowels(phones):
    return sum(1 for p in phones if is_vowel(p) and p.endswith("0"))


def _primary(phones):
    vowels = [p for p in phones if is_vowel(p)]
    return next((i for i, p in enumerate(vowels) if p.endswith("1")), None)


def role_forms(prons):
    """A word's (noun or adjective, verb) pronunciations among its lexicon entries, or None:
    "-it" against "-ayt" at an "-ate" ending, then S against Z at the end, AY against IH, and
    last the main stress on the first vowel against a later one."""
    joined = [" ".join(p) for p in prons]
    ate = [re.search(r"(AH0|IH0|EY\d) T( S| IH0 D| IH0 NG)?$", j) for j in joined]
    full = [p for p, m in zip(prons, ate) if m and m.group(1).startswith("EY")]
    reduced = [p for p, m in zip(prons, ate) if m and m.group(1) in ("AH0", "IH0")]
    if full and reduced:
        return reduced[0], full[0]
    s = [p for p in prons if p[-1] == "S"]
    z = [p for p in prons if s and p[-1] == "Z" and p[:-1] == s[0][:-1]]
    if s and z:
        return s[0], z[0]
    ay = [p for p in prons if "AY1" in p]
    ih = [p for p in prons if "IH1" in p]
    if ay and ih and len(ay[0]) == len(ih[0]):
        return ay[0], ih[0]
    early = [p for p in prons if _primary(p) == 0]
    late = [p for p in prons if _primary(p) not in (None, 0)]
    if early and late:
        return early[0], late[0]
    return None


def preferred_variants(counts, lexicon, min_count=PREF_MIN_COUNT):
    """word -> the pronunciation she said most, for words the lexicon lists more than one way,
    said at least min_count times, where her favorite isn't already the lexicon's first.

    Only strictly fuller forms are taken: a variant needs fewer reduced vowels than CMUdict's first;
    one with fewer phones (a dropped T) or syllables ("our" as one syllable), or the main stress
    elsewhere (a different word, like "record") is left out, as are the HOMOGRAPHS. The reduced
    "and" (AH0 N D, CMUdict's first) was heard as "uhnd"; she says AE1 N D twice as often, and the
    reductions she favors elsewhere ("to" as T AH0, "for" as F ER0) would bring the same problem
    back."""
    out = {}
    for w, c in counts.items():
        prons = [" ".join(p) for p in lexicon.get(w, [])]
        if len(prons) < 2 or sum(c.values()) < min_count or w in HOMOGRAPHS:
            continue
        best = max(prons, key=lambda p: (c.get(p, 0), -prons.index(p)))
        if best == prons[0] or c.get(best, 0) <= c.get(prons[0], 0):
            continue
        b, f = best.split(), prons[0].split()
        fewer = len(b) < len(f) or sum(map(is_vowel, b)) < sum(map(is_vowel, f))
        moved = _primary(f) is not None and _primary(b) != _primary(f)
        # strictly fuller only: nothing should sound slurred, and her other habits ("as" as
        # EH1 Z, "new" as N Y UW1) are hers, not clearer
        if fewer or moved or _reduced_vowels(b) >= _reduced_vowels(f):
            continue
        out[w] = best
    return out


def load_prefs(path=DEFAULT_PREFS):
    """The preference table, or {} if it hasn't been built."""
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def syllabify(phones):
    """Split one word's phones into syllables by maximal onset. Returns lists of indexes."""
    nuclei = [i for i, p in enumerate(phones) if is_vowel(p)]
    if not nuclei:
        return [list(range(len(phones)))] if phones else []
    starts = [0]
    for a, b in zip(nuclei, nuclei[1:]):
        cons = [base(p) for p in phones[a + 1: b]]
        split = b  # the next syllable starts at its vowel unless an onset can move left
        for k in range(len(cons) + 1):
            if not cons[k:] or tuple(cons[k:]) in ONSETS:
                split = a + 1 + k
                break
        starts.append(split)
    ends = starts[1:] + [len(phones)]
    return [list(range(s, e)) for s, e in zip(starts, ends)]


def spell(letters):
    """Letter names for a run of letters, and their syllables (one per letter, two for W). All
    but the last letter are demoted to secondary stress, the way "VM" is said."""
    out, syls = [], []
    letters = letters.lower()
    for i, ch in enumerate(letters):
        p = LETTERS[ch].split()
        if i < len(letters) - 1:
            p = [ph[:-1] + "2" if ph[-1] == "1" else ph for ph in p]
        syls += [[len(out) + k for k in s] for s in syllabify(p)]
        out += p
    return out, syls


def _spelled(text, letters, source):
    phones, syls = spell(letters)
    return Word(text, phones, source, syllables=syls)


# Suffixes and prefixes for words built from known ones, longest first. A suffix whose phones
# carry a primary stress takes it from the stem ("tokenization"). "ed" and "s" depend on the
# sound before them.
SUFFIXES = [
    ("izations", "AH0 Z EY1 SH AH0 N Z"), ("ization", "AH0 Z EY1 SH AH0 N"),
    ("izers", "AY2 Z ER0 Z"), ("izer", "AY2 Z ER0"), ("izing", "AY2 Z IH0 NG"),
    ("ized", "AY2 Z D"), ("izes", "AY2 Z IH0 Z"), ("ize", "AY2 Z"),
    ("isations", "AH0 Z EY1 SH AH0 N Z"), ("isation", "AH0 Z EY1 SH AH0 N"), ("isers", "AY2 Z ER0 Z"),
    ("iser", "AY2 Z ER0"), ("ising", "AY2 Z IH0 NG"), ("ised", "AY2 Z D"), ("ises", "AY2 Z IH0 Z"),
    ("ise", "AY2 Z"),
    ("ments", "M AH0 N T S"), ("ment", "M AH0 N T"), ("ness", "N AH0 S"), ("less", "L AH0 S"),
    ("able", "AH0 B AH0 L"), ("ings", "IH0 NG Z"), ("ing", "IH0 NG"), ("ers", "ER0 Z"),
    ("er", "ER0"), ("ful", "F AH0 L"), ("ly", "L IY0"), ("ed", None), ("s", None), ("es", None),
]  # "s" before "es": "times" is time + s, not tim + es; "boxes" fails as "boxe" and falls to "es"
PREFIXES = [("inter", "IH2 N T ER0"), ("multi", "M AH2 L T IY0"), ("over", "OW2 V ER0"),
            ("under", "AH2 N D ER0"), ("non", "N AA2 N"), ("pre", "P R IY2"), ("sub", "S AH2 B"),
            ("un", "AH2 N"), ("re", "R IY2"), ("de", "D IY2")]


def _suffix_ed(phones):
    last = base(phones[-1])
    if last in {"T", "D"}:
        return phones + ["IH0", "D"]
    return phones + (["T"] if last in {"P", "K", "F", "TH", "S", "SH", "CH"} else ["D"])


def _demote(phones):
    return [p[:-1] + "2" if is_vowel(p) and p.endswith("1") else p for p in phones]


def _stems(stem):
    """Spellings the stem may have had before the suffix: as is, with a final e, with a doubled
    consonant undone ("running"), with y for i ("happily")."""
    out = [stem, stem + "e"]
    if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in "aeiouls":
        out.append(stem[:-1])
    if stem.endswith("i"):
        out.append(stem[:-1] + "y")
    return out


def pronounceable(word):
    """Whether an unknown word should be read as a word rather than spelled. The rule
    (2026-11-22): a real word gets pronounced even when it's a name ("Pincer", "Gluon"); a
    letter jumble or abbreviation gets spelled ("xvfb", "px")."""
    w = word.lower()
    if len(w) <= 3 or not w.isalpha():
        return False
    w = re.sub(r"th|sh|ch|ph|gh|wh|ck|ng", "t", w)   # one sound each: "anthropic" has n-th-r
    vowel = [c in "aeiou" or (c == "y" and i > 0) for i, c in enumerate(w)]
    if not any(vowel):
        return False
    run = longest = 0
    for v in vowel:
        run = 0 if v else run + 1
        longest = max(longest, run)
    return longest <= 3 and not re.search(r"(.)\1\1", w)


def _suffix_s(phones):
    last = base(phones[-1])
    if last in {"S", "Z", "SH", "ZH", "CH", "JH"}:
        return phones + ["IH0", "Z"]
    if last in {"P", "T", "K", "F", "TH"}:
        return phones + ["S"]
    return phones + ["Z"]


class FrontEnd:
    def __init__(self, lexicon=None, breath_words=None, pause_ms=PAUSE_MS, prefs=None, lts=None, forced=None):
        """breath_words turns breath pauses on for clauses that long (BREATH_MIN_WORDS is the
        readers' value); off by default. prefs maps a word to the pronunciation to use instead of
        the lexicon's first (load_prefs())."""
        self.lex = load_lexicon() if lexicon is None else lexicon
        # words whose lexicon entry applies in any case (forced_words()); the default lexicon's own
        self.forced = (forced_words() if lexicon is None else set()) if forced is None else set(forced)
        self.prefs = {w: p.split() for w, p in (prefs or {}).items()}
        self.lts = lts   # an lts.LTS, or None to spell every unknown word
        self.unknown_tags = []   # tags the last phrases() call dropped, for the speak tool to report
        self.breath_words = breath_words
        self.pause_table = pause_ms

    def word(self, token):
        """One token (letters, digits, apostrophes) to a list of Words."""
        if token.startswith(EMPH):
            words = self.word(token[len(EMPH):])
            for w in words:
                w.emphasis = True
            return words
        if token.startswith(SPELL):
            # a commit hash or a hex number (the "hex" text rule): each character on its own, digits
            # as their names and letters as theirs, "e71c715" as "E seven one C seven one five"
            out = []
            for ch in token[len(SPELL):].lower():
                if ch.isdigit():
                    d = number_words(int(ch))[0]
                    out.append(Word(d, list(self.lookup(d) or spell(d)[0]), "hash"))
                elif ch.isalpha():
                    out.append(_spelled(ch, ch, "hash"))
            return out
        t = token.replace("’", "'")
        low = t.lower()
        m = re.fullmatch(r"(\d+)'s", t)
        if m and "number_s" not in RULES_OFF:
            # "the 3's", "S9's": the number's last word with its S or Z, "threes", "nine's"
            words = self.word(m.group(1))
            last = words[-1]
            return words[:-1] + [Word(last.text + "s", _suffix_s(list(last.phones)), "number")]
        if t.isdigit():
            # long digit strings (ids, hashes) are read one digit at a time
            words = number_words(int(t)) if len(t) <= 12 else [number_words(int(d))[0] for d in t]
            return [Word(w, list(self.lookup(w)), "number") if self.lookup(w)
                    else _spelled(w, w, "number") for w in words]
        if low in self.forced and self.lookup(low):
            return [Word(t, list(self.lookup(low)), "dict", low in FUNCTION_WORDS)]
        if re.fullmatch(r"[A-Z]{2,}s", t):
            # an acronym's plural ("APKs", "VMs"): its letters, then Z
            phones, syls = spell(t[:-1])
            return [Word(t, phones + ["Z"], "acronym", syllables=syls[:-1] + [syls[-1] + [len(phones)]])]
        if len(t) >= 2 and t.isalpha() and t.isupper() and t not in SAY_AS_WORD:
            if len(t) >= 4 and self.lookup(low):
                return [Word(t, list(self.lookup(low)), "dict")]
            return [_spelled(t, t, "acronym")]
        p = self.lookup(low)
        if p:
            return [Word(t, list(p), "dict", low in FUNCTION_WORDS)]
        if low.endswith("'s") and len(low) > 2:
            # any stem the rest of this method can read: "compositor's" is the model's
            # "compositor" plus Z, not "compositor" plus the letter S
            stem = self.word(t[:-2])
            if len(stem) == 1:
                return [Word(t, _suffix_s(stem[0].phones), "possessive", syllables=None)]
            if len(stem) > 1 and stem[-1].phones:      # "MenuWindow's": the last part takes it
                return stem[:-1] + [Word(stem[-1].text + "'s", _suffix_s(stem[-1].phones), "possessive")]
        if low.endswith("s") and len(low) > 3 and self.lookup(low[:-1]):
            return [Word(t, _suffix_s(list(self.lookup(low[:-1]))), "plural")]
        single = self._singular(low)
        if single:
            return [Word(t, single, "singular")]
        if len(low) >= 3 and re.fullmatch(r"[a-f]+", low):
            # a piece of a commit hash ("ecce", "acbd"); words of hex letters the dictionary has
            # ("face", "dead") were found above (a pronunciation review, 2026-11-29)
            return [_spelled(t, low, "hex")]
        if low.isalpha() and low.endswith("ctl") and len(low) > 4:
            # "ctl" is "control": "systemctl" is "system control", "vmctl" "V M control" (chosen
            # 2026-12-01); the stem is said by the usual rules
            stem = self.word(t[:-3])
            if len(stem) == 1 and stem[0].phones:
                return [Word(t, stem[0].phones + list(self.lookup("control") or ["K", "AH0", "N", "T", "R", "OW1", "L"]), "ctl")]
        pre = self._prefixed(t, low)
        if pre:
            return [pre]
        if (low.isalpha() and len(low) >= 4 and low.endswith("d") and not low.endswith("ed")
                and self.lookup(low[:-1])
                and [base(p) for p in self.lookup(low[:-1])] != [base(p) for p in spell(low[:-1])[0]]):
            # a daemon's name ("systemd", "voxd", "journald"): the program, then the letter D, so
            # "systemd" is "system D" (chosen 2026-11-29). Only for words the lexicon lacks whose
            # stem it has.
            return [Word(t, list(self.lookup(low[:-1])) + ["D", "IY1"], "daemon")]
        if low.isalpha():
            built = self.derive(low)
            if built:
                return [Word(t, built[0], built[1])]
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", t)
        if len(parts) > 1:
            pieces = [(part, self.word(part)) for part in parts]
            words = [w for _, ws in pieces for w in ws]
            case_split = "case_split" not in RULES_OFF and re.search(r"[a-z][A-Z]|[A-Z]{2}[a-z]", t)
            # In a camelCase name a piece with no vowel letter is an abbreviation, said as its
            # letters: "SdkAdapter" is "S D K adapter", "HttpClient" "H T T P client" (heard
            # 2026-12-08: "sdkadapter" came out as one word, "skadapter").
            def said(part, w):
                return w.source != "spelled" or (case_split and "vowelless_piece" not in RULES_OFF
                                                 and not re.search(r"[aeiouy]", part, re.I))
            if all(said(part, w) for part, ws in pieces for w in ws):
                if case_split:
                    # a name in camelCase or PascalCase ("MenuWindowAppTest", "isDirect") is its
                    # words, each said as one ("menu window app test"); run together into one
                    # word, the voice gave every part its own stress inside a single word
                    return words
                phones, syls = [], []
                for w in words:
                    syls += [[len(phones) + k for k in s] for s in w.syllables]
                    phones += w.phones
                return [Word(t, phones, "parts", syllables=syls)]
        letters = re.sub(r"[^A-Za-z]", "", t)
        if self.lts is not None and letters == t and pronounceable(t):
            return [Word(t, self.lts.predict(low), "lts")]
        return [_spelled(t, letters, "spelled")] if letters else []

    def _prefixed(self, t, low):
        """A word the lexicon lacks that is a letter, or "lib", before something it can say: "pkill"
        is P and "kill", "xlib" X and "lib", "dbus" D and "bus"; "libvlc" is "lib" and V L C, "libc"
        "lib" and C. The letters are the ones tool names use this way (a pronunciation review,
        2026-11-29)."""
        if not low.isalpha():
            return None
        if low.startswith("lib") and len(low) >= 4 and low[3:] != "s":
            rest = self.word(t[3:])
            if len(rest) == 1 and rest[0].phones:
                return Word(t, list(self.lookup("lib") or ["L", "IH1", "B"]) + rest[0].phones, "prefix")
        if len(low) >= 4 and low[0] in "dpxkgjqnz" and self.lookup(low[1:]) and not self.derive(low):
            # (a word that builds from two words is that: "keyring" is key and ring, not K and the
            # surname Eyring, 2026-12-01)
            return Word(t, spell(low[0])[0] + list(self.lookup(low[1:])), "prefix")
        return None

    def _singular(self, w):
        """The singular of a plural the dictionary has but whose singular it lacks."""
        if not w.isalpha() or len(w) < 3:
            return None
        p = self.lookup(w + "s")
        if p and len(p) > 1 and base(p[-1]) in ("S", "Z") and base(p[-2]) not in ("S", "Z"):
            return list(p[:-1])
        p = self.lookup(w + "es")
        if p and len(p) > 2 and base(p[-1]) == "Z" and base(p[-2]) in ("IH", "AH"):
            return list(p[:-2])
        return None

    def derive(self, w, depth=2):
        """(phones, "derived" or "compound") for a lowercase word built from known words, or
        None. Affixes first; two known words run together only as a last resort and never inside
        a derivation, since CMUdict's many surnames make junk compounds ("runtim" as run + Tim).
        depth bounds how many affixes stack ("tokenizers" is token + izer + s)."""
        if len(w) < 4:
            return None
        p = self._affixed(w, depth)
        if p:
            return p, "derived"
        for cut in range(len(w) - 3, 2, -1):  # longest known first part
            a = self.lookup(w[:cut])
            b = self.lookup(w[cut:]) or self._affixed(w[cut:], 1)   # the second may be "times"
            if a and b:
                return list(a) + _demote(list(b)), "compound"
        return None

    def _affixed(self, w, depth):
        if depth <= 0:
            return None

        def known(words, e_first=False):
            hit = next((self.lookup(x) for x in words if self.lookup(x)), None)
            if hit:
                return list(hit)
            # Breaking a stem down further, the one with its silent e back goes first after "-ed":
            # "untraversed" was taken as "untravers" = un + Traver (a surname) + s, said "-zd",
            # where "untraverse" = un + traverse gives "-st" (2026-11-28); "-sed" is never a
            # plural plus "-ed".
            if e_first:
                words = sorted(words, key=lambda x: not x.endswith("e"))
            return next((r for x in words for r in [self._affixed(x, depth - 1)] if r), None)
        for suffix, phones in SUFFIXES:
            if not w.endswith(suffix):
                continue
            shortest = 4 if suffix.startswith(("iz", "is")) else 3
            p = known([x for x in _stems(w[: -len(suffix)]) if len(x) >= shortest], e_first=suffix == "ed")
            if not p:
                continue
            if phones is None:
                return _suffix_ed(p) if suffix == "ed" else _suffix_s(p)
            add = phones.split()
            return (_demote(p) if any(x.endswith("1") for x in add) else p) + add
        for prefix, phones in PREFIXES:
            rest = w[len(prefix):]
            if w.startswith(prefix) and len(rest) >= 3:
                p = known([rest])
                if p:
                    return phones.split() + p
        return None

    def lookup(self, w):
        if w in self.prefs:
            return self.prefs[w]
        prons = self.lex.get(w)
        return prons[0] if prons else None

    def phrases(self, text):
        """Text to a list of Phrases, split at punctuation and [pN] tags."""
        text = speak_text(text)      # the text rules, accents off, ranges and clock times
        self.unknown_tags = [m.group(0) for m in ANY_TAG.finditer(text) if not KNOWN_TAG.fullmatch(m.group(0))]
        text = ANY_TAG.sub(lambda m: m.group(0) if KNOWN_TAG.fullmatch(m.group(0)) else " ", text)
        text = re.sub(r"\[i\](.*?)(?:\[/i\]|$)",
                      lambda m: re.sub(r"([A-Za-z0-9][A-Za-z0-9'’]*)", EMPH + r"\1", m.group(1)),
                      text, flags=re.S)
        text = text.replace("[/i]", " ")
        out = []
        paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        for pi, para in enumerate(paragraphs):
            before = len(out)
            self._paragraph(para, out)
            if pi < len(paragraphs) - 1 and len(out) > before:
                out[-1].pause = self.pause_table.get(PARAGRAPH, 700)
        return out

    def _paragraph(self, text, out):
        for sentence in split_sentences(text):
            pieces = re.split(r"\s*(\[p\d+\]|[,;:()]|\s-\s|\s--\s|—|–|(?<=\w)[.!?]+(?=\s|$))\s*",
                              sentence)
            words, first, start = [], True, len(out)
            for i, piece in enumerate(pieces):
                if i % 2 == 0:
                    for tok in tokens(piece):
                        words += self.word(tok)
                    continue
                tag = PAUSE_TAG.fullmatch(piece.strip())
                mark = "p" + tag.group(1) if tag else (piece.strip()[:1] if piece.strip() else "")
                mark = "-" if mark in ("—", "–", "-") else mark
                if words:
                    out += self._breath_groups(words, mark, first)
                    first, words = False, []
                elif tag and out:
                    out[-1].pause = pause_level_ms(tag.group(1))   # [pN] right after punctuation
            if words:
                out += self._breath_groups(words, ".", first)
            if len(out) > start:
                out[-1].sentence_end = True

    def _breath_groups(self, words, end, sentence_start):
        n = len(words)
        if self.breath_words is None or n < self.breath_words:
            return [self._phrase(words, end, sentence_start)]
        cuts = [b for b in range(BREATH_MIN_PART, n - BREATH_MIN_PART + 1)
                if words[b].text.lower() in BREAK_BEFORE]
        if not cuts:
            return [self._phrase(words, end, sentence_start)]
        at = min(cuts, key=lambda b: abs(b - n / 2))
        return (self._breath_groups(words[:at], BREATH, sentence_start)
                + self._breath_groups(words[at:], end, False))

    @staticmethod
    def _careful(words):
        """Forms that depend on the neighboring words:
        - "the" before a vowel is "thee" (DH IY0), so "the end" doesn't run together the way DH AH0
          into a vowel does;
        - "use" and "uses" are verbs, with Z (CMUdict lists the noun's S first), unless the word
          before marks a noun ("the use", "in use", "no use") or "of" follows ("use of"). The
          verb in "or use the new ones" was heard with an S (2026-11-28).
        - "read" is "reed" unless the word before makes it past (PAST_BEFORE_READ). It stays
          present after a word in PRESENT_BEFORE_READ, after a pronoun that follows one ("did you
          read", "will they read"), before "only" or "write" ("read-only"), and with nothing before."""
        for w, nxt in zip(words, words[1:]):
            if w.text.lower() == "the" and nxt.phones and is_vowel(nxt.phones[0]):
                w.phones = ["DH", "IY0"]
                w.syllables = [[0, 1]]
        for i, w in enumerate(words):
            low = w.text.lower()
            if low in ("use", "uses") and w.phones[:3] == ["Y", "UW1", "S"]:
                prev = words[i - 1].text.lower() if i else ""
                nxt = words[i + 1].text.lower() if i + 1 < len(words) else ""
                if prev not in NOUN_BEFORE_USE and nxt != "of":
                    w.phones = ["Y", "UW1", "Z"] + (["IH0", "Z"] if low == "uses" else [])
                    w.syllables = syllabify(w.phones)
            if low == "read" and [base(p) for p in w.phones] == ["R", "EH", "D"] or low == "read" and [
                    base(p) for p in w.phones] == ["R", "IY", "D"]:
                prev = words[i - 1].text.lower().replace("’", "'") if i else ""
                prev2 = words[i - 2].text.lower().replace("’", "'") if i > 1 else ""
                nxt = words[i + 1].text.lower() if i + 1 < len(words) else ""
                present = (prev in PRESENT_BEFORE_READ or nxt in ("only", "write")
                           or (prev in PRONOUNS and prev2 in PRESENT_BEFORE_READ))
                past = not present and prev in PAST_BEFORE_READ
                w.phones = ["R", "EH1" if past else "IY1", "D"]
                w.syllables = syllabify(w.phones)
        return words

    def _role(self, words, i):
        """'v' or 'n' for words[i] from its neighbors in the phrase, or None when they don't say."""
        def low(k):
            return words[k].text.lower().replace("’", "'") if 0 <= k < len(words) else ""
        word = low(i)
        ends_s = word.endswith("s") and not word.endswith("ss")
        j = i - 1
        while j >= 0 and low(j) in ROLE_SKIP:
            j -= 1
        prev, nxt = low(j), low(i + 1)
        if word == "close":
            near = prev in ROLE_NOUN_BEFORE - {"the", "a", "an"} or nxt in CLOSE_ADJ_AFTER
            return "n" if near else "v"
        if prev in ROLE_VERB_BEFORE or prev in (ROLE_SUBJECTS_S if ends_s else ROLE_SUBJECTS):
            return "v"
        if (prev in ROLE_NOUN_BEFORE or prev.endswith("'s") or prev.endswith("s'")
                or (j >= 0 and words[j].source == "number")):
            return "n"
        if nxt in ROLE_SUBJECT_OF:
            return "n"
        if nxt in ROLE_OBJECT_AFTER:
            return "v"
        if nxt == "of":
            return "n"
        return None

    def _roles(self, words):
        """The words in ROLE_DEFAULT said as the verb or as the noun or adjective, from the words
        around them (_role), else their default. A word in the tech or the person's own lexicon is
        left as that says."""
        for i, w in enumerate(words):
            low = w.text.lower()
            if low not in ROLE_DEFAULT or w.source != "dict" or low in self.forced:
                continue
            forms = role_forms(self.lex.get(low, []))
            if not forms:
                continue
            role = self._role(words, i) or ROLE_DEFAULT[low]
            w.phones = list(forms[1] if role == "v" else forms[0])
            w.syllables = syllabify(w.phones)
        return words

    def _units(self, words):
        """A unit right after a number, said by name: "40 px" is "forty pixels", "1 MB" "one
        megabyte" (singular only after a bare "one", not "point one"). Singular too where the
        amount describes a noun after it: "an 898 MB core dump" is an eight-hundred-ninety-eight-
        megabyte core dump (it was heard as "megabytes", 2026-12-03). That's when a determiner or a
        number word comes before the number (UNIT_BEFORE) and a word that can be the noun comes
        after the unit (not one in UNIT_PLURAL_AFTER, and not the end of the phrase)."""
        for i, w in enumerate(words):
            if i and w.text in UNITS and words[i - 1].source == "number":
                one = words[i - 1].text.lower() == "one" and not (i > 1 and words[i - 2].text.lower() == "point")
                j = i - 1
                # back over the number, a decimal's "point" included (reached only from a digit after it)
                while j >= 0 and (words[j].source == "number" or words[j].text.lower() == "point"):
                    j -= 1
                before = words[j].text.lower() if j >= 0 else ""
                after = words[i + 1].text.lower() if i + 1 < len(words) else ""
                describes = ((before in UNIT_BEFORE or before.endswith("'s")) and after.isalpha()
                             and after not in UNIT_PLURAL_AFTER)
                name = UNITS[w.text][0 if one or describes else 1]
                phones = [p for part in name.split() for p in (self.lookup(part) or [])]
                if phones:
                    w.phones, w.source, w.function = list(phones), "unit", False
                    w.syllables = syllabify(w.phones)
        return words

    def _phrase(self, words, end, sentence_start):
        words = self._units(self._roles(self._careful(words)))
        pause = pause_level_ms(end[1:]) if re.fullmatch(r"p\d+", end) else self.pause_table.get(end, 350)
        ph = Phrase(words, end=end, sentence_start=sentence_start, sentence_end=end in ".!?",
                    pause=pause)
        for wi, w in enumerate(words):
            first = len(ph.phones)
            ph.phones += w.phones
            ph.phone_word += [wi] * len(w.phones)
            ph.phone_syl += [-1] * len(w.phones)
            stresses = [max((int(p[-1]) for p in (w.phones[k] for k in syl) if is_vowel(p)), default=0)
                        for syl in w.syllables]
            # the emphasized syllable: the word's main stress, or its strongest if it has none
            focus = (stresses.index(1) if 1 in stresses else
                     max(range(len(stresses)), key=lambda i: (stresses[i] == 2, -i))) if stresses else -1
            for si, syl in enumerate(w.syllables):
                idx = [first + k for k in syl]
                nucleus = [ph.phones[k] for k in idx if is_vowel(ph.phones[k])]
                stress = int(nucleus[0][-1]) if nucleus else 0
                for k in idx:
                    ph.phone_syl[k] = len(ph.syllables)
                emph = w.emphasis and si == focus
                ph.syllables.append(Syllable(wi, idx, stress, (stress == 1 and not w.function) or emph, emph))
        return ph


_SYMBOLS = {"%": " percent ", "&": " and ", "+": " plus ", "@": " at ", "=": " equals "}


# Respelling to phones: the spellings people use to write how a word sounds ("JAY-sun",
# "sis-temm-DEE"), longest first. A vowel is ("vowel", ARPAbet), a consonant ("cons", [phones]).
_RESPELL = sorted({
    "eye": ("vowel", "AY"), "igh": ("vowel", "AY"), "ee": ("vowel", "IY"), "ea": ("vowel", "IY"),
    "oo": ("vowel", "UW"), "uu": ("vowel", "UH"), "ay": ("vowel", "EY"), "ai": ("vowel", "EY"),
    "oh": ("vowel", "OW"), "oa": ("vowel", "OW"), "ow": ("vowel", "AW"), "ou": ("vowel", "AW"),
    "oy": ("vowel", "OY"), "oi": ("vowel", "OY"), "aw": ("vowel", "AO"), "au": ("vowel", "AO"),
    "ah": ("vowel", "AA"), "uh": ("vowel", "AH"), "ih": ("vowel", "IH"), "eh": ("vowel", "EH"),
    "er": ("vowel", "ER"), "ur": ("vowel", "ER"), "ir": ("vowel", "ER"), "ar": ("vowel+r", "AA"), "or": ("vowel+r", "AO"),
    "air": ("vowel+r", "EH"), "nk": ("cons", ["NG", "K"]),
    "a": ("vowel", "AE"), "e": ("vowel", "EH"), "i": ("vowel", "IH"), "o": ("vowel", "AA"), "u": ("vowel", "AH"),
    "tch": ("cons", ["CH"]), "ch": ("cons", ["CH"]), "sh": ("cons", ["SH"]), "zh": ("cons", ["ZH"]),
    "th": ("cons", ["TH"]), "dh": ("cons", ["DH"]), "ng": ("cons", ["NG"]), "ph": ("cons", ["F"]),
    "ck": ("cons", ["K"]), "qu": ("cons", ["K", "W"]), "wh": ("cons", ["W"]), "j": ("cons", ["JH"]),
    "c": ("cons", ["K"]), "q": ("cons", ["K"]), "x": ("cons", ["K", "S"]), "h": ("cons", ["HH"]),
    "y": ("cons", ["Y"]), **{c: ("cons", [c.upper()]) for c in "bdfgklmnprstvwz"},
}.items(), key=lambda kv: -len(kv[0]))
_LONG = {"AE": "EY", "IH": "AY", "AA": "OW", "AH": "UW", "EH": "IY"}
# Syllables that are a letter's name. Unstressed, a run of them runs together ("pee-eye" was "pie"),
# so in a run they keep a secondary stress, as spell() gives letters (heard 2026-12-01).
_LETTER_NAMES = set("""ay bee see dee ee ehf ef jee aych eye jay kay ehl el ehm em ehn en oh pee kyoo cue
ahr ar ehs es tee yoo vee ehks ex wy zee""".split())
_FINAL = {"o": "OW", "i": "IY", "a": "AH"}      # a lone vowel letter ending a chunk: "go", "taxi", "java"


def respell_to_phones(text):
    """A respelling ("sis-temm-DEE", "JAY-sun") to phones: the chunk in capitals carries the main
    stress (with none in capitals, the first chunk does), doubled letters count once, a final
    "e" after a consonant makes the vowel before it long ("rite"), a final "y" after a consonant is
    "ee". None for "letters" (spell it) or anything with no vowel."""
    text = text.strip()
    if text.lower() in ("letters", "spell", "spell it", "spelled") or not re.search(r"[A-Za-z]", text):
        return None
    chunks = [c for c in re.split(r"[-\s]+", text) if c]
    stressed = [i for i, c in enumerate(chunks) if re.search(r"[A-Z]", c) and c == c.upper()] or [0]
    # a letter's name in a run of two or more is a spelled letter ("pee-eye"); alone it's a
    # syllable like any other ("MAIR-ee", "VOKS-dee")
    named = [c.lower() in _LETTER_NAMES for c in chunks]
    letter_run = {i for i in range(len(chunks)) if named[i] and ((i and named[i - 1]) or (i + 1 < len(chunks) and named[i + 1]))}
    phones = []
    for ci, chunk in enumerate(chunks):
        w = re.sub(r"([b-df-hj-np-tv-z])\1+", r"\1", chunk.lower())   # doubled consonants once
        w = re.sub(r"[^a-z]", "", w)
        magic = re.search(r"[aeiou][b-df-hj-np-tv-z]e$", w) is not None and not w.endswith(("ee", "ye"))
        if magic:
            w = w[:-1]
        out, i, first_vowel = [], 0, True
        while i < len(w):
            if w[i] == "y" and i == len(w) - 1 and i > 0:          # "sunny": a final y is "ee"
                kind, val = "vowel", "IY"
                i += 1
            elif (i == len(w) - 1 and w[i] in _FINAL and i > 0 and w[i - 1] not in "aeiou" and not magic
                  and not (w[i] == "a" and ci in stressed)):          # "SHA-luhs": a stressed final a is "a"
                kind, val = "vowel", _FINAL[w[i]]
                i += 1
            else:
                for spelling, (kind, val) in _RESPELL:
                    if w.startswith(spelling, i):
                        i += len(spelling)
                        break
                else:
                    i += 1
                    continue
            if kind in ("vowel", "vowel+r"):
                lettered = ci in letter_run and ci not in stressed
                out.append([val, "2" if lettered else (ci in stressed and first_vowel)])
                first_vowel = False
                if kind == "vowel+r":
                    out.append(["R", None])
            else:
                out.extend([[p, None] for p in val])
        if magic:
            for item in reversed(out):
                if item[1] is not None:
                    item[0] = _LONG.get(item[0], item[0])
                    break
        for p, stress in out:
            phones.append(p if stress is None else p + (stress if isinstance(stress, str) else "1" if stress else "0"))
    return phones if any(p[-1].isdigit() for p in phones) else None


_SAY = {"AA": "ah", "AE": "a", "AH": "uh", "AO": "aw", "AW": "ow", "AY": "eye", "EH": "eh", "ER": "er",
        "EY": "ay", "IH": "ih", "IY": "ee", "OW": "oh", "OY": "oy", "UH": "uu", "UW": "oo",
        "CH": "ch", "DH": "th", "JH": "j", "NG": "ng", "SH": "sh", "TH": "th", "ZH": "zh", "HH": "h", "Y": "y"}


def phones_to_respelling(phones):
    """Phones as hyphenated syllables to read aloud, the main stress in capitals ("JAY-suhn")."""
    parts = []
    for syl in syllabify(phones):
        text, stress = "", False
        for k in syl:
            p = phones[k]
            b = base(p)
            text += _SAY.get(b, b.lower())
            stress = stress or p.endswith("1")
        parts.append(text.upper() if stress else text)
    return "-".join(parts)


def user_words(path=None):
    """The person's own lexicon: word -> phones (the first pronunciation of each)."""
    path = path or USER_LEXICON
    return {w: p[0] for w, p in load_lexicon([path]).items()} if os.path.exists(path) else {}


def save_user_word(word, phones=None, path=None):
    """Writes (or with phones None, removes) a word in the person's own lexicon, replacing any line
    it had; the file is replaced in one step, so a voice reading it never sees half of it."""
    path = path or USER_LEXICON
    head = word.upper()
    lines = open(path).read().splitlines() if os.path.exists(path) else [
        "# Your own words for the voice, in CMUdict's format. Private: never shipped."]
    lines = [l for l in lines if (l.split("#", 1)[0].split() or [""])[0].upper() != head]
    if phones:
        lines.append(f"{head}  {' '.join(phones)}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


def display_sentences(text):
    """The text's sentences as written, for showing while they're said: split where
    split_sentences splits (after . ! ? and a space, or at a line break), markup tags removed."""
    text = re.sub(r"\[/?i\]|\[p\d+\]", "", text).replace(EMPH, "")
    out = []
    for line in re.split(r"\n+", text):
        for piece in re.split(r"(?<=[.!?])\s+", line):
            # an abbreviation's period doesn't end a sentence for the front end (_abbreviations), so
            # it doesn't here either: "e.g. a README", "etc. and more"
            if out and out[-1] is not None and (_ABBREV_END.search(out[-1])
                                                or (_ABBREV_END_LOWER.search(out[-1]) and piece[:1].islower())):
                out[-1] += " " + piece
            else:
                out.append(piece)
        out.append(None)                # a line break always ends one
    return [re.sub(r"\s+", " ", s).strip() for s in out if s and s.strip()]


_ABBREV_END = re.compile(r"(?<![\w.])(?:[Ee]\.g|[Ii]\.e|a\.k\.a|vs|approx|Dr|Mr|Mrs|Ms|No|[Ff]ig)\.$")
_ABBREV_END_LOWER = re.compile(r"(?<![\w.])(?:etc|[ap]\.m)\.$")


def split_sentences(text):
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)      # Markdown links keep their text
    text = re.sub(r"[*_`#>]+", " ", text)                       # emphasis, code ticks, headings
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)               # 1,000 is one number
    # a lone leading zero isn't said: "0.855" is "point eight five five", matching a human
    # reading of the same text (2026-11-26)
    text = re.sub(r"(?<![\d.])0\.(\d+)", lambda m: " point " + " ".join(m.group(1)), text)
    text = re.sub(r"(\d)\.(\d+)", lambda m: m.group(1) + " point " + " ".join(m.group(2)), text)
    for k, v in _SYMBOLS.items():
        text = text.replace(k, v)
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


# Number ranges and clock times, rewritten before the text is split (FrontEnd.phrases):
# - "7-11", "150–300", "0.05-0.2" say "to" for the dash; "7-11" was heard as "seven eleven"
#   (2026-12-03). Not when a letter, a dot, a colon or another dash touches either number ("x86-64",
#   "SHA-256", "1.2-3", the parts of "2026-12-03"), and not with spaces around the dash ("10 - 3").
# - a time ("05:48", "06:19:04") is said as one run of numbers, not split at its colon like a
#   clause: "five forty-eight", "six nineteen oh four"; "06:00" is "six o'clock". Minutes and
#   seconds with a leading zero say "oh". A ratio ("16:9") or a line number ("file.py:104") isn't
#   a time: the minutes need two digits and the hours can't follow a letter, dot or colon.
_TIME = r"(?<![\w.:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![:\d])"
_TIME_RANGE = re.compile(_TIME + r"[-–](?=\d{1,2}:\d{2})")
_NUMBER_RANGE = re.compile(r"(?<![\w.:/–-])(\d+(?:\.\d+)?)[-–](\d+(?:\.\d+)?)(?![\w.:/–-]?\d|[A-Za-z])")
_CLOCK = re.compile(_TIME)


def _clock(m):
    hours, minutes, seconds = m.group(1), m.group(2), m.group(3)
    two = lambda d: f"oh {int(d)}" if d.startswith("0") and d != "00" else ("oh oh" if d == "00" else d)
    if seconds is None and minutes == "00":
        return f"{int(hours)} o'clock"
    return " ".join([str(int(hours)), two(minutes)] + ([two(seconds)] if seconds else []))


# "a 5 GB file", "the 8 GB cap", "two 1.8 GB folders", "each 5 GB block": the amount describes the
# noun after it.
UNIT_BEFORE = set("""a an the this that these those each every its their our my your his her another any
some same one two three four five six seven eight nine ten""".split())
# After the unit, these mean the amount is the thing itself: "the 5 GB free", "a 2 s gap between".
# A determiner or a pronoun starts something else: "every 280 ms the ring moves" counts milliseconds
# (it was heard as "millisecond", 2026-12-03), as does "every 280 ms it moves".
UNIT_PLURAL_AFTER = set("""of to in on at for with from by and or but nor than per each more less free left
total used apart away ago later earlier is are was were be been has have had will would can could should
must may might do does did that which the a an this these those its their his her my your our
i you he she it we they""".split())


def speak_numbers(text):
    """Ranges and clock times as the words to say (the rules are above)."""
    text = _TIME_RANGE.sub(lambda m: m.group(0)[:-1] + " to ", text)
    text = _NUMBER_RANGE.sub(r"\1 to \2", text)
    return _CLOCK.sub(_clock, text)


# Text rules: kinds of written text rewritten as the words to say, before the text is split into
# sentences (speak_text). The kinds come from counting them over 18,710 of Claude's replies
# (2026-12-03); the counts in the comments below are from that audit. Each rule names what it
# leaves alone. A name in RULES_OFF switches that rule off (the tests use it to show their cases
# fail without it: pytest --rules-off=NAME).
RULES_OFF = set()
SPELL = "\ue001"     # marks a token said one character at a time: a commit hash, a hex number
# Every private-use range, not just the main block: Nerd Font icons in quoted terminal output sit
# in plane 15 too (a Hypothesis property found U+F0000 coming through, 2026-12-10).
_PRIVATE_USE = re.compile("[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]")
YEARS_IN_PAIRS = True      # 2026 is "twenty twenty six"; False says "two thousand twenty six"
VERSION_ZERO = "0"         # a version's 0 part ("1.0.2"): "0" says "zero"; "oh" says "oh"

MONTHS = "January February March April May June July August September October November December".split()
_MONTH_NUMBER = {**{m.lower(): i + 1 for i, m in enumerate(MONTHS)},
                 **{m[:3].lower(): i + 1 for i, m in enumerate(MONTHS)}, "sept": 9}
_MONTH_RX = "|".join(MONTHS + [m[:3] for m in MONTHS] + ["Sept"])
_WEEKDAYS = {"Mon": "Monday", "Tue": "Tuesday", "Tues": "Tuesday", "Wed": "Wednesday", "Thu": "Thursday",
             "Thur": "Thursday", "Thurs": "Thursday", "Fri": "Friday", "Sat": "Saturday", "Sun": "Sunday"}


def _words(words):
    return " ".join(words)


def _year(y):
    return _words(year_words(int(y), YEARS_IN_PAIRS))


def _date(month, day, year=None, after=""):
    """ "November twenty first, twenty twenty six", with a comma after the year when a word follows."""
    out = f"{MONTHS[month - 1]} {_words(ordinal_words(day))}"
    if year is not None:
        out += f", {_year(year)}"
        if re.match(r"\s+\w", after):
            out += ","
    return out


def _superscripts(text):
    """Superscript digits, before NFKD flattens them into plain ones ("z²" was "z2", "10⁶" "106"):
    after a number, a ")", a lone letter or a unit, a power ("z squared", "ten to the sixth"); after
    anything else (punctuation, a space, a longer word) a footnote mark, which isn't said."""
    sup = "⁰¹²³⁴⁵⁶⁷⁸⁹"

    def power(m):
        before, digits = m.group(1), "".join(str(sup.index(c)) for c in m.group(2))
        base_ok = (before[-1:].isdigit() or before.endswith(")") or len(before) == 1
                   or before in UNITS)
        after = " " if m.string[m.end():m.end() + 1].isalpha() else ""
        if re.fullmatch(r"[A-Za-z]+\)", before) and (m.start() == 0 or m.string[m.start() - 1] != "("):
            before = before[:-1]        # the "(AB)²C" case, its opening parenthesis already gone
        return before + (_power(digits) + after if base_ok else "")
    # "(AB)²C", a name: "AB squared C", without the parentheses' pauses
    text = re.sub(rf"\(([A-Za-z]{{1,4}})\)(?=[{sup}])", r"\1)", text)
    # ASCII before it: superscript digits are \w too, and "part.²²" is two footnote marks
    text = re.sub(rf"([A-Za-z0-9_]*[A-Za-z0-9_)])([{sup}]+)", power, text)
    return re.sub(rf"[{sup}]+", "", text)          # after punctuation or a space: footnote marks


def _power(exp):
    """ " squared", " cubed", " to the sixth", " to the minus two", " to the bits"."""
    neg = exp.startswith("-")
    e = exp.lstrip("-")
    if e.isdigit() and not neg:
        if e == "2":
            return " squared"
        if e == "3":
            return " cubed"
        return " to the " + _words(ordinal_words(int(e)))
    return " to the " + ("minus " if neg else "") + e


_FRACTION_NAME = {2: ("half", "halves"), 3: ("third", "thirds"), 4: ("quarter", "quarters")}


def _fraction_words(a, b):
    """ "one half", "three quarters", "five sixteenths" for a/b with a < b."""
    if b in _FRACTION_NAME:
        one, many = _FRACTION_NAME[b]
    else:
        one = _words(ordinal_words(b))
        many = one + "s"
    return f"{_words(number_words(a))} {one if a == 1 else many}"


_VULGAR = {"½": (1, 2), "⅓": (1, 3), "⅔": (2, 3), "¼": (1, 4), "¾": (3, 4), "⅛": (1, 8), "⅜": (3, 8),
           "⅝": (5, 8), "⅞": (7, 8)}


def _vulgar_fractions(text):
    """ "15½ hours" is "15 and a half hours", "¾" "three quarters" (NFKD would make "15 1⁄2")."""
    def one(m):
        a, b = _VULGAR[m.group(2)]
        if m.group(1):
            return m.group(1) + " and " + ("a half" if (a, b) == (1, 2) else _fraction_words(a, b))
        return _fraction_words(a, b)
    return re.sub(r"(\d+)?([½⅓⅔¼¾⅛⅜⅝⅞])", one, text)


# Commit hashes (1,192 replies) were read as numbers between letters: "e71c715" was "e seventy one
# c seven hundred fifteen". A run of 6 or more lowercase hex characters with a letter and a digit is
# said one character at a time; past 12 characters, only the first 7, the way a commit is named.
# An all-digit run is a hash only right after "commit" or right before a commit's date
# ("6355164 (11/13/26)"). "0x4000" is "hex" and its characters; a
# color ("#E28150", "#1a1a1a", "#ddd") its characters. Left alone: numbers, words ("decade",
# "facade" have no digit), a 3-character "#555" (an issue number as often as a color).
_HASH = re.compile(r"(?<![\w.#\ue001])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{6,}(?!\w)|(?<=\bcommit )\d{7,12}(?!\w)|(?<![\w.])\d{7}(?=\s\(\d{1,2}/\d{1,2}/\d{2}\))")
_HEX = re.compile(r"(?<![\w.])0x([0-9a-fA-F]+)\b")
_COLOR = re.compile(r"(?<![\w&#])#([0-9a-fA-F]{6}|[0-9a-fA-F]{8}|(?=[0-9]*[a-fA-F])[0-9a-fA-F]{3})(?!\w)")


def _hex(text):
    text = _HEX.sub(lambda m: "hex " + SPELL + m.group(1).lower(), text)
    text = _COLOR.sub(lambda m: SPELL + m.group(1).lower(), text)
    return _HASH.sub(lambda m: SPELL + (m.group(0) if len(m.group(0)) <= 12 else m.group(0)[:7]), text)


# Dates (slash 652 replies, mostly a commit's "(11/21/26)"; ISO 195; a month and day 117). Said
# "November twenty first, twenty twenty six". Left alone: a date inside a name ("notes-2026-11-19.md",
# "2026-11-21-notes"), numbers that can't be a month and day ("13/45/26"), and fractions ("1/8").
_ISO_DATE = re.compile(r"(?<![\w./-])(\d{4})-(\d{2})-(\d{2})(?![\w-]|\.\w)")
_SLASH_DATE = re.compile(r"(?<![\w/.:-])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\w/]|\.\w)")
_SLASH_MONTH_DAY = re.compile(r"(?<![\w/.:-])(\d{1,2})/(0\d)(?![\w/]|\.\w)")      # "11/08"
# "on 11/26", "since 10/28": a month and day after a word that marks a time
_CUED_MONTH_DAY = re.compile(r"\b([Oo]n|[Ss]ince|[Ff]rom|[Uu]ntil|[Tt]ill|[Bb]efore|[Aa]fter) (\d{1,2})/(\d{1,2})(?![\w/]|\.\w)")
_MONTH_DAY = re.compile(rf"\b({_MONTH_RX})\.?\s(\d{{1,2}})(?:st|nd|rd|th)?(?:[-–](\d{{1,2}})(?:st|nd|rd|th)?)?\b(?![:.]?\d)(?:,?\s(\d{{4}})\b(?![\w:.]\w))?")
_DAY_MONTH = re.compile(rf"(?<![\w.,])(\d{{1,2}})\s({_MONTH_RX})\b\.?(?:,?\s(\d{{4}})\b(?![\w:.]\w))?")
_MONTH_YEAR = re.compile(rf"\b({_MONTH_RX})\.?\s(\d{{4}})\b(?![\w:.]\w)")
_WEEKDAY = re.compile(rf"\b({'|'.join(_WEEKDAYS)})\b\.?(?=,?\s+(?:{_MONTH_RX}|\d))")


def _valid(month, day):
    return 1 <= month <= 12 and 1 <= day <= 31


def _dates(text):
    def iso(m):
        y, mo, d = map(int, m.groups())
        return _date(mo, d, y, m.string[m.end():]) if _valid(mo, d) else m.group(0)

    def slash(m):
        mo, d, y = int(m.group(1)), int(m.group(2)), m.group(3)
        y = int(y) + 2000 if len(y) == 2 else int(y)
        return _date(mo, d, y, m.string[m.end():]) if _valid(mo, d) else m.group(0)

    def month_day(m):
        mo, d, to, y = _MONTH_NUMBER[m.group(1).lower()], int(m.group(2)), m.group(3), m.group(4)
        if not _valid(mo, d) or (to and not _valid(mo, int(to))):
            return m.group(0)
        said = _date(mo, d, y, m.string[m.end():]) if y and not to else _date(mo, d)
        if to:                          # "Nov 9-10": "November ninth to tenth"
            said += " to " + _words(ordinal_words(int(to))) + (f", {_year(y)}" if y else "")
        return said

    def day_month(m):
        d, mo = int(m.group(1)), _MONTH_NUMBER[m.group(2).lower()]
        if not _valid(mo, d):
            return m.group(0)
        return _date(mo, d, m.group(3), m.string[m.end():]) if m.group(3) else _date(mo, d)

    text = _ISO_DATE.sub(iso, text)
    text = _SLASH_DATE.sub(slash, text)
    text = _SLASH_MONTH_DAY.sub(lambda m: _date(int(m.group(1)), int(m.group(2)))
                                if _valid(int(m.group(1)), int(m.group(2))) else m.group(0), text)
    text = _CUED_MONTH_DAY.sub(lambda m: f"{m.group(1)} {_date(int(m.group(2)), int(m.group(3)))}"
                               if _valid(int(m.group(2)), int(m.group(3))) else m.group(0), text)
    text = _WEEKDAY.sub(lambda m: _WEEKDAYS[m.group(1)], text)
    text = _MONTH_DAY.sub(month_day, text)
    text = _DAY_MONTH.sub(day_month, text)
    return _MONTH_YEAR.sub(lambda m: f"{MONTHS[_MONTH_NUMBER[m.group(1).lower()] - 1]} {_year(m.group(2))}", text)


# Versions (3 or more parts, 491 replies; "v" and a number, 157) and IP addresses (36). "37.3.10" was
# "thirty seven point three ten" and "v0.3.50" "v point three point five zero". Each part is said
# whole, joined by "point": "thirty seven point three point ten"; a part of 3 or more digits digit
# by digit ("2.1.317": "three one seven"). An address of four parts up to 255 says "dot", and a port
# after it "port": "127.0.0.1:47812"; it's an address when a port follows, it starts like a local
# one (127, 10, 172, 192, 169, 0) or its parts are all the same ("1.1.1.1"), else a version. Left alone: two-part numbers without a "v" ("3.12" stays a
# decimal), and a version inside a longer dotted name ("1.2.3.4.5" isn't an address).
_IP = re.compile(r"(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?::(\d{1,5}))?(?![\w.]?\d)")
_VERSION = re.compile(r"(?<![\d.])(?:(?<![A-Za-z])(v)(\d+(?:\.\d+)+)|(\d+(?:\.\d+){2,}))(?![\w.]?\d)")


def _version_part(p):
    if p == "0":
        return VERSION_ZERO
    if len(p) >= 3 or p.startswith("0"):
        return " ".join(p)
    return p


def _versions(text):
    def ip(m):
        parts = m.groups()[:4]
        if any(int(p) > 255 for p in parts):
            return m.group(0)
        if not (m.group(5) or parts[0] in ("0", "10", "127", "169", "172", "192") or len(set(parts)) == 1):
            return " point ".join(_version_part(p) for p in parts)     # "GraalVM 22.1.0.1" is a version
        return " dot ".join(parts) + (f" port {m.group(5)}" if m.group(5) else "")

    def version(m):
        v, dotted = (m.group(1) or ""), (m.group(2) or m.group(3))
        return v + " point ".join(_version_part(p) for p in dotted.split("."))
    return _VERSION.sub(version, _IP.sub(ip, text))


# Money (100 replies): "$25" was "twenty five", "$0.27" "point two seven". Said "25 dollars", "27
# cents", "24 dollars and 72 cents", "1.5 million dollars", "9 dollars a month", "5 to 10 dollars".
# Left alone: a "$" before anything but a number ("$HOME").
_CURRENCY = {"$": ("dollar", "dollars", "cent", "cents"), "€": ("euro", "euros", "cent", "cents"),
             "£": ("pound", "pounds", "penny", "pence"), "¥": ("yen", "yen", "", "")}
_SCALE = {"k": "thousand", "K": "thousand", "M": "million", "B": "billion"}
_MONEY = re.compile(r"(?<![\w$€£¥])([$€£¥])\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
                    r"(?:\s?[-–]\s?[$€£¥]?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?)?"
                    r"(?:\s?([kKMB](?![\w])|thousand|million|billion|trillion)\b)?"
                    r"(?:/(month|mo|year|yr|hour|hr|day|week|wk)\b)?")
_PER = {"mo": "month", "yr": "year", "hr": "hour", "wk": "week"}


def _money(text):
    def one(m):
        sign, whole, cents, whole2, cents2, scale, per = m.groups()
        one_, many, cent, cents_ = _CURRENCY[sign]
        whole = whole.replace(",", "")
        if whole2:
            whole2 = whole2.replace(",", "")
            amount = f"{whole}{'.' + cents if cents else ''} to {whole2}{'.' + cents2 if cents2 else ''}"
            said = f"{amount} {_SCALE.get(scale, scale) + ' ' if scale else ''}{many}"
        elif scale:
            said = f"{whole}{'.' + cents if cents else ''} {_SCALE.get(scale, scale)} {many}"
        elif cents and len(cents) <= 2 and int(cents) and cent:
            c = int(cents.ljust(2, "0"))
            cent_words = f"{c} {cent if c == 1 else cents_}"
            said = cent_words if whole == "0" else f"{whole} {one_ if whole == '1' else many} and {cent_words}"
        elif cents and int(cents):
            said = f"{whole}.{cents} {many}"
        else:
            said = f"{whole} {one_ if whole == '1' else many}"
        if per:
            per = _PER.get(per, per)
            said += f" {'an' if per == 'hour' else 'a'} {per}"
        return said
    return _MONEY.sub(one, text)


# Fractions and scores (411 replies): "12/12" was "twelve twelve", "1/8" "one eight". A fraction
# with a small denominator (2, 3, 4, 8, 16, 32, 64) and a smaller numerator, in lowest terms, is
# said as one ("one eighth", "three quarters"); "14/16" is a score. Any other a/b with a no bigger
# than b is a score, "12 out of 12", or past 999 a division, "2048 over 48000". Left alone: a bigger first number ("24/7", "16/9"), dates (the date rule runs first), paths and
# words ("and/or"), and "Android 5/6" (a capitalized word before, and b is a + 1: two versions).
_FRACTION = re.compile(r"(?<![\w/.:-])(\d+(?:\.\d+)?)/(\d+)(?![\w/]|\.\d)")
_FRACTION_BOTTOMS = {2, 3, 4, 8, 16, 32, 64}


def _fractions(text):
    def one(m):
        a, b = m.group(1), int(m.group(2))
        before = re.search(r"(\S+)\s+$", m.string[:m.start()])
        if b == 0 or float(a) > b:
            return m.group(0)
        if before and before.group(1)[:1].isupper() and a.isdigit() and b == int(a) + 1:
            return m.group(0)
        if a.isdigit() and 0 < int(a) < b and b in _FRACTION_BOTTOMS and math.gcd(int(a), b) == 1:
            return _fraction_words(int(a), b)
        return f"{a} {'over' if b >= 1000 else 'out of'} {b}"      # "2048/48000" is a division
    return _FRACTION.sub(one, text)


# Signs. The audit's counts: "×" 327 (dropped: "0.05 × 2" was "point zero five two"), x between
# numbers 321, a minus 249 ("-55 dB" was "fifty five"), "§" 314 (dropped), "→" 274 (dropped), "~"
# 95, "°" 109 (dropped), multipliers 99, then "≈", "±", "≥", "÷", powers ("10^6", "2**14").
# - x or × between whole numbers is "by" ("360 x 740", "4x8"); with a decimal it's "times" ("334 x
#   1.4"), and so is × anywhere else and a number before x or × with nothing after ("1.25x").
# - a minus before a number, after a space or "(" or "=" ("-55 dB", "(-1)", U+2212 "−29.5"): "minus".
#   Left alone: "5-10" (a range), "x86-64", a dash with spaces, a hyphen between words.
# - "~" before a number is "about"; "~/" (home) is left alone.
# - "→", "->", "=>", "⇒" are "to"; "↔" "and"; "≥"/">=" "at least"; "≤"/"<=" "at most"; "≠"/"!="
#   "not equal to"; "==" "equals"; "<" or ">" before a number "less than", "more than".
# - "°" is "degrees" ("°C" "degrees Celsius"); "§" "section"; "±" and "+/-" "plus or minus";
#   "≈" "about"; "÷" "divided by"; ".5" "point five".
_BY = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\s?[x×]\s?)(\d+(?:\.\d+)?)(?![\w.]?\d)"
                 r"(?!(?!(?:px|pt|dp|mm|cm|ft|em|in)\b)[A-Za-z])")
_TIMES_AFTER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)[x×](?!\w)")
_MINUS = re.compile(r"(?:(?<=^)|(?<=[\s(\[=,:]))-(?=\.?\d)")
_POWER = re.compile(r"(?<=\w)(?:\^|\*\*)(-?\w+)")


def _signs(text):
    text = re.sub(r"\s*(?:→|->|⟶|⇒|=>)\s*", " to ", text)
    text = re.sub(r"\s*↔\s*", " and ", text)
    for sign, said in ((r"≥|>=", "at least"), (r"≤|<=", "at most"), (r"≠|!=", "not equal to"),
                       (r"==", "equals"), (r"±|\+/-", "plus or minus"), (r"≈|~=", "about"),
                       (r"÷", "divided by")):
        text = re.sub(rf"\s*(?:{sign})\s*", f" {said} ", text)
    text = re.sub(r"(?<=\s)<\s?(?=\.?\d)", "less than ", text)
    text = re.sub(r"(?<=\s)>\s?(?=\.?\d)", "more than ", text)
    text = re.sub(r"\s?−\s?", " minus ", text)
    text = _MINUS.sub("minus ", text)
    text = re.sub(r"(?<![\w/~])~\s?(?=\.?\d|\$)", "about ", text)
    text = re.sub(r"\s?°\s?([CF])\b", lambda m: " degrees " + ("Celsius" if m.group(1) == "C" else "Fahrenheit"), text)
    text = re.sub(r"\s?°", " degrees", text)
    text = re.sub(r"§\s?", "section ", text)
    text = _POWER.sub(lambda m: _power(m.group(1)), text)
    for _ in range(3):              # "4x8x2"
        text = _BY.sub(lambda m: m.group(0) if m.group(1) + m.group(2) == "0x" else      # hex, "0x10"
                       f"{m.group(1)} {'by' if '.' not in m.group(1) + m.group(3) else 'times'} {m.group(3)}", text)
    text = _TIMES_AFTER.sub(r"\1 times", text)
    text = re.sub(r"\s*×\s*", " times ", text)
    return re.sub(r"(?<![\w.])\.(?=\d+(?![A-Za-z]))", "0.", text)


# Abbreviations (vs. 47 replies, etc. 17, e.g. 8, i.e. 7, then w/ and a.m./p.m.). Their periods also
# ended sentences early ("e.g. a README" was split after "e.g."). "etc." and "a.m." keep a period
# where the sentence ends there (a capital or the end follows). Left alone: "VS Code" (capital VS),
# "No" without a number after, "Dr" without a name after.
_ABBREVIATIONS = [
    (r"(?<![\w.])([Ee])\.g\.?(?![\w.])(?=\s\w)", "for example,"),
    (r"(?<![\w.])([Ee])\.g\.?(?![\w.])", "for example"),
    (r"(?<![\w.])([Ii])\.e\.?(?![\w.])(?=\s\w)", "that is,"),
    (r"(?<![\w.])([Ii])\.e\.?(?![\w.])", "that is"),
    (r"(?<![\w.])a\.k\.a\.?(?!\w)", "also known as"),
    (r"(?<![\w./])vs\.?(?![\w/])", "versus"),
    (r"(?<![\w/])w/o(?![\w/])", "without"),
    (r"(?<![\w/])w/(?=\s)", "with"),
    (r"(?<![\w.])approx\.(?!\w)", "approximately"),
    (r"(?<![\w.])Dr\.(?=\s[A-Z])", "Doctor"), (r"(?<![\w.])Mr\.(?=\s[A-Z])", "Mister"),
    (r"(?<![\w.])Mrs\.(?=\s[A-Z])", "Missus"), (r"(?<![\w.])Ms\.(?=\s[A-Z])", "Miz"),
    (r"(?<![\w.])No\.(?=\s?\d)", "number"), (r"(?<![\w.])[Ff]ig\.(?=\s?\d)", "figure"),
]
_SENTENCE_END_AFTER = re.compile(r"\s*(?:$|\n|[A-Z\"'(])")


def _abbreviations(text):
    for rx, said in _ABBREVIATIONS:
        text = re.sub(rx, lambda m, s=said: s[0].upper() + s[1:] if m.group(0)[0].isupper() and s[0].islower()
                      else s, text)

    def keep_end(said):
        return lambda m: said + ("." if m.group(1) and _SENTENCE_END_AFTER.match(m.string, m.end()) else "")
    text = re.sub(r"(?<![\w./])etc(\.)?(?![\w/])", keep_end("et cetera"), text)    # not "/etc/"
    # "9 a.m.", "9am", "9:30 pm": the letters, not the word "am"
    text = re.sub(r"(?<=\d)\s?([ap])\.m(\.)?(?!\w)", lambda m: f" {m.group(1).upper()}M"
                  + ("." if m.group(2) and _SENTENCE_END_AFTER.match(m.string, m.end()) else ""), text)
    return re.sub(r"(?<=\d)\s?([ap])m\b", lambda m: f" {m.group(1).upper()}M", text, flags=re.I)


# Names in code (file names 1,772 replies, dotted names 654, line references 151, a dot before an
# extension 300 chunks): a Markdown file's name ran into "M D" with no dot, "SaveFormat.java:110"
# was "SaveFormat java", a pause, "one hundred ten". A dot between two names is "dot" ("notes dot
# M D", "example dot com", ".deb" "dot deb"); a line number after a file is "line" ("lines 4 to
# 9" for "4-9"); "C#" is "C sharp"; "Ctrl+Z" is "Ctrl Z"; "microphone(s)" is "microphones". Left
# alone: decimals ("1.5"), single letters with dots ("U.S."), and "Node.js"-style names, said
# "Node JS".
_LINE_REF = re.compile(r"(?<=\w)(\.[A-Za-z]\w{0,7}):(\d+)(?:[-–](\d+))?(?![\w:])")
_INNER_DOT = re.compile(r"(?<=[A-Za-z0-9_])\.(?=[A-Za-z_])")
_LEADING_DOT = re.compile(r"(?:(?<=^)|(?<=[\s(/\"'\[]))\.(?=[A-Za-z_])")


def _names(text):
    text = _LINE_REF.sub(lambda m: f"{m.group(1)} line {m.group(2)}" if not m.group(3)
                         else f"{m.group(1)} lines {m.group(2)} to {m.group(3)}", text)
    text = re.sub(r"\b([CF])#(?!\w)", r"\1 sharp", text)
    for _ in range(3):              # "Ctrl+Shift+P"
        text = re.sub(r"\b(Ctrl|Alt|Shift|Cmd|Super|Meta|Win|Fn|Option|ctrl|alt|shift|cmd)\+(?=\w)", r"\1 ", text)
    text = re.sub(r"(?<=[A-Za-z])\((e?s)\)", r"\1", text)
    text = re.sub(r"(?<=\w)\(\)", "", text)          # "isDirect()": no pause for the empty parentheses
    text = re.sub(r"\b([A-Z][A-Za-z0-9]*)\.js\b", r"\1 JS", text)

    def inner(m):
        left = re.search(r"\w+$", m.string[:m.start()]).group(0)
        right = re.match(r"\w+", m.string[m.end():]).group(0)
        return "." if len(left) == 1 and len(right) == 1 and left.isalpha() else " dot "
    text = _INNER_DOT.sub(inner, text)
    return _LEADING_DOT.sub("dot ", text)


# Numbers in words. Ordinals (34 replies) were "four th"; a decade "nineteen hundred ninety s"; a
# year "one thousand nine hundred ninety nine"; "II" its letters; "1080p" "one thousand eighty p";
# "1,000,000" "one thousand", a pause, "zero"; "(163,151)" one number.
# - an ordinal ("4th", "21st", "5th-gen") is "fourth", "twenty first".
# - a decade ("1990s", "'90s", "2020s") is "nineteen nineties", "nineties", "twenty twenties".
# - a year is said in pairs ("nineteen ninety nine", "twenty twenty two") after a month (the date
#   rule), or after a word that marks a time (in, since, until, during, from, before, after, around,
#   year...) when nothing but punctuation or a short word follows ("in 1999,", "since 2022 the").
#   Left alone: "2048 steps", "1920 x 1080", "by 2048", "1500 lines" (counts, not years).
# - a Roman numeral after a capitalized word ("World War II", "Knockback III") is the number.
#   Left alone: "I", "V", "X" (a pronoun, letters), and Roman-looking words alone ("CLI", "MIX").
# - "1080p" is "ten eighty p"; a ratio ("16:9", 34 replies, was split at its colon) "16 to 9".
# - a number with groups of three ("1,000,000") is one number; numbers in parentheses with commas
#   and no spaces ("(163,151)", "rgb(61,137,199)") are a list, said with pauses.
_ORDINAL = re.compile(r"(?<![\w.])(\d+)(?:st|nd|rd|th)\b")
_DECADE = re.compile(r"(?<![\w'’])(1[1-9]|20)(\d)0['’]?s\b")
_SHORT_DECADE = re.compile(r"(?<!\w)['’]([2-9])0s\b")
_YEAR_CUE = r"(?:[Ii]n|[Ss]ince|[Uu]ntil|[Tt]ill|[Dd]uring|[Ff]rom|[Bb]efore|[Aa]fter|[Aa]round|[Cc]irca|[Ee]arly|[Ll]ate|[Mm]id|year|[Ss]ummer|[Ww]inter|[Ss]pring|[Ff]all|[Aa]utumn|[Cc]opyright|©)"
# words that can follow a year, but not a count ("in 1999 nobody had it", not "in 2048 steps");
# "to" isn't one: "from 2048 to 4096" is a count
_YEAR_NEXT = "|".join("""and or but so the a an it its we I you they he she this that these those there here
when while as nobody no none nothing everyone everything someone people is was were are had has have did
would could will after before with without for on at""".split())
_YEAR = re.compile(rf"\b({_YEAR_CUE}) (1[5-9]\d\d|20\d\d)(?=\s*(?:[,.;:!?)]|$)|\s(?:{_YEAR_NEXT})\b)")
_ROMAN_VALUES = {"II": 2, "III": 3, "IV": 4, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "XI": 11, "XII": 12,
                 "XIII": 13, "XIV": 14, "XV": 15, "XVI": 16, "XVII": 17, "XVIII": 18, "XIX": 19}
_ROMAN = re.compile(rf"\b([A-Z][a-z]{{1,15}}) ({'|'.join(sorted(_ROMAN_VALUES, key=len, reverse=True))})\b(?![\w-])")
_SCREEN = re.compile(r"(?<![\w.])(\d{3,4})p\b")
# a ratio ("1:1", "16:9", "301:1"): its second part has one digit or three or more, since two
# digits after a colon is a clock time ("12:30", the time rule's)
_RATIO = re.compile(r"(?<![\w.:])(\d+):(\d|\d{3,})(?![\d:])")
_TUPLE = re.compile(r"(\b(?:rgba?|hsla?)\(|\()(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)+)(\))")
_THOUSANDS = re.compile(r"(?<![\d,.])\d{1,3}(?:,\d{3})+(?!\d|,\d|\.\d)")


def _numbers(text):
    def tuple_(m):
        nums = re.split(r"\s*,\s*", m.group(2))
        thousands = (len(nums) > 2 and not m.group(1).strip("(") and re.fullmatch(r"\d{1,3}", nums[0])
                     and all(re.fullmatch(r"\d{3}", n) for n in nums[1:]))
        return m.group(0) if thousands else m.group(1) + ", ".join(nums) + m.group(3)

    def decade(m):
        words = year_words(int(m.group(1) + m.group(2) + "0"), YEARS_IN_PAIRS)
        last = words[-1]
        words[-1] = last[:-1] + "ies" if last.endswith("y") else last + "s"
        return _words(words)

    def screen(m):
        d = m.group(1)
        a, b = (d[:-2], d[-2:])
        return f"{a} {b}p" if b != "00" else f"{d}p"
    text = _TUPLE.sub(tuple_, text)
    text = _THOUSANDS.sub(lambda m: m.group(0).replace(",", ""), text)
    text = _ORDINAL.sub(lambda m: _words(ordinal_words(int(m.group(1)))), text)
    text = _DECADE.sub(decade, text)
    text = _SHORT_DECADE.sub(lambda m: TENS_WORDS[int(m.group(1))][:-1] + "ies", text)
    text = _YEAR.sub(lambda m: f"{m.group(1)} {_year(m.group(2))}", text)
    text = _ROMAN.sub(lambda m: f"{m.group(1)} {_ROMAN_VALUES[m.group(2)]}", text)
    text = _RATIO.sub(r"\1 to \2", text)
    return _SCREEN.sub(screen, text)


TENS_WORDS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

# The order matters: hashes before anything reads their digits; dates before fractions and ranges;
# versions and money before decimals; names after versions (so "1.0.2" isn't "1 dot 0").
TEXT_RULES = [("hex", _hex), ("dates", _dates), ("versions", _versions), ("money", _money),
              ("fractions", _fractions), ("signs", _signs), ("abbreviations", _abbreviations),
              ("names", _names), ("numbers", _numbers)]
RAW_RULES = [("superscripts", _superscripts), ("vulgar", _vulgar_fractions)]   # before NFKD


def speak_text(text):
    """Text to the words to say, before it's split into sentences: the text rules above, then
    ranges and clock times (speak_numbers). Accents come off in between."""
    text = _PRIVATE_USE.sub("", text)
    for name, rule in RAW_RULES:
        if name not in RULES_OFF:
            text = rule(text)
    # accents off, so "café" is one word, "cafe", not "caf" and a stray letter (2026-11-29);
    # NFKD also turns the long s of "Congreſs" into s
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    for name, rule in TEXT_RULES:
        if name not in RULES_OFF:
            text = rule(text)
    return speak_numbers(text) if "ranges" not in RULES_OFF else text


def tokens(piece):
    out = []
    for tok in re.findall(f"[{EMPH}{SPELL}]*" + r"[A-Za-z0-9]+(?:'[A-Za-z]+)*", piece):
        marks = re.match(f"[{EMPH}{SPELL}]*", tok).group(0)
        tok = tok[len(marks):]
        mark = (EMPH if EMPH in marks else "") + (SPELL if SPELL in marks else "")
        if SPELL in marks:
            out.append(mark + tok)          # said one character at a time (word())
            continue
        # letters followed by digits or the reverse split ("v0" is "v zero") unless all one kind;
        # a number keeps its "'s" ("the 3's", "S9's")
        num = r"\d+(?:'s)?" if "number_s" not in RULES_OFF else r"\d+"
        parts = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*|" + num, tok) if re.search(r"\d", tok) else [tok]
        out += [mark + p for p in parts]
    return out
