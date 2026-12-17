"""Our phonemes in misaki's symbols, the input Kokoro was trained on.

Kokoro-82M reads phoneme strings in misaki's American symbol set (hexgrad/misaki EN_PHONES.md,
read 2026-11-26). Its own text pipeline falls back to espeak-ng (GPL) for unknown words, so the
engine never uses it: our front end (CMUdict, the extra lexicon, word building and the
letter-to-sound model) gives ARPAbet with stress, mapped here symbol for symbol.

- Consonants map one to one (R is "ɹ", Y is "j", JH and CH the single symbols "ʤ" and "ʧ"), except
  the American flapped t and d, "ɾ" (see spelled()).
- AH is "ʌ" stressed and "ə" unstressed; ER is "ɜɹ" stressed and "əɹ" unstressed; the diphthongs
  are misaki's capitals (EY "A", AY "I", AW "W", OY "Y", OW "O").
- A stress mark goes right before its vowel, as misaki writes it ("ɹˈɛd", "ˈizi"): "ˈ" for
  primary, "ˌ" for secondary. Function words get none, matching recorded human readings, where
  those words carry no weight, unless they're emphasized with [i].
- Words are separated by spaces; a phrase ends with its punctuation.
"""
import os

from .frontend import FUNCTION_WORDS, base, is_vowel

CONSONANTS = {
    "B": "b", "CH": "ʧ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "ʤ", "K": "k",
    "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t",
    "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
    "DX": "ɾ",   # ARPAbet's flap, for a lexicon entry that needs it where the rule doesn't fire ("setup")
}
VOWELS = {
    "AA": "ɑ", "AE": "æ", "AO": "ɔ", "AW": "W", "AY": "I", "EH": "ɛ", "EY": "A", "IH": "ɪ",
    "IY": "i", "OW": "O", "OY": "Y", "UH": "ʊ", "UW": "u",
}
STRESS = {"1": "ˈ", "2": "ˌ", "0": ""}
END = {",": ",", ";": ";", ":": ":", ".": ".", "!": "!", "?": "?", "-": "—", "(": ",", ")": ",",
       "~": ",", "": "."}


def phone(p, stressed_ok=True):
    """One ARPAbet phone (with its stress digit, for a vowel) in misaki's symbols."""
    b = base(p)
    if b in CONSONANTS:
        return CONSONANTS[b]
    digit = p[-1] if p[-1] in "012" else "0"
    mark = STRESS[digit] if stressed_ok else ""
    if b == "AH":
        return mark + ("ə" if digit == "0" else "ʌ")
    if b == "ER":
        return mark + ("əɹ" if digit == "0" else "ɜɹ")
    if b in VOWELS:
        return mark + VOWELS[b]
    raise ValueError(f"no misaki symbol for {p}")


def stressed(w, first=False):
    """Whether the word's vowels carry their stress marks: content words do, function words
    don't, unless the word is inside [i]...[/i] (an unstressed "you" said 1.65x as long was still
    a weak "you", 150 ms in a test sentence, 2026-11-28), or it's the pronoun "I" starting a phrase
    (unmarked, Kokoro said "I haven't heard it" with the "I" 14 dB under the phrase, and Parakeet,
    the speech recognizer, lost it)."""
    if first and w.text == "I":
        return True
    return w.emphasis or (not w.function and w.text.lower() not in FUNCTION_WORDS)


def marks(w, first=False):
    """Per phone, whether its stress mark is written. A word-final "o" with secondary stress right
    after the main one (CMUdict's photo, photos, audio, radio, studio: OW2) is written unstressed:
    with its mark Kokoro said "pho-TOES", each half deliberate (heard 2026-11-28)."""
    ok = [stressed(w, first)] * len(w.phones)
    vowels = [i for i, p in enumerate(w.phones) if is_vowel(p)]
    if len(vowels) >= 2 and w.phones[vowels[-1]] == "OW2" and any(w.phones[i].endswith("1") for i in vowels[:-1]):
        ok[vowels[-1]] = False
    return ok


def spelled(w, first=False):
    """Per phone, its misaki symbols, with two American habits that Kokoro reads from the spelling:
    - the flap: a t or d after a vowel or r, before a vowel written unstressed, is "ɾ", as misaki
      writes it ("butter => bˈʌɾəɹ", EN_PHONES.md, read 2026-11-28). Written as "t", "photos" came
      out with a careful t that sounded deliberate (heard 2026-11-28). A t before a stressed
      vowel ("attack") or after a consonant ("winter") stays;
    - in a compound the front end built itself (source "compound" or "parts"), a "u" with secondary
      stress in its last syllable is "ˈuː": as "ˌu" Kokoro said "fastboot" as "fastbuht", and this
      spelling was picked by ear from four (2026-11-28). Dictionary words keep their own stress;
    - two identical vowels side by side (across spelled letters: "kded", D IY then IY) get what
      SAME_VOWEL says between them."""
    out = [phone(p, ok) for p, ok in zip(w.phones, marks(w, first))]
    vowels = [i for i, p in enumerate(w.phones) if is_vowel(p)]
    if w.source in ("compound", "parts") and vowels and w.phones[vowels[-1]] == "UW2":
        out[vowels[-1]] = "ˈuː"
    for i in range(1, len(w.phones) - 1):
        if (base(w.phones[i]) in ("T", "D") and (is_vowel(w.phones[i - 1]) or base(w.phones[i - 1]) == "R")
                and is_vowel(w.phones[i + 1]) and not out[i + 1].startswith(("ˈ", "ˌ"))):
            out[i] = "ɾ"
    for i in range(1, len(w.phones)):
        if (is_vowel(w.phones[i]) and is_vowel(w.phones[i - 1]) and base(w.phones[i]) == base(w.phones[i - 1])
                and base(w.phones[i]) != "ER"):     # "renderer": its r already parts the two
            out[i] = {"space": " " + out[i], "glide": "j" + out[i], "length": out[i] + "ː",
                      "glottal": "ʔ" + out[i]}.get(SAME_VOWEL, out[i])
    return out


# What goes between two identical vowels side by side, as in "kded" (D's "ee", then E's): "none";
# "space", a word break; "glide", a y ("dee-yee"); "length", the second one held; "glottal", a
# glottal stop. With none the E sounded like "ay"; the glottal stop sounded like a T. The word
# break, "K, D, E", was picked by ear (2026-12-02); Parakeet, the speech recognizer, heard only
# that one right in both KDE and kded. CLAWED_VOICE_SAME_VOWEL overrides it.
SAME_VOWEL = os.environ.get("CLAWED_VOICE_SAME_VOWEL", "space")


def word(w, first=False):
    return "".join(spelled(w, first))


def phrase(ph):
    """A frontend.Phrase as one misaki string, its end punctuation kept."""
    mark = ph.end if ph.end in END else ("," if ph.end.startswith("p") else ".")
    return " ".join(word(w, i == 0) for i, w in enumerate(ph.words)) + END[mark]


def layout(ph):
    """What each character of phrase(ph) is, in order, as (word index, kind): kind "sound" or
    "stress" inside word i, "space" for the space after word i, "end" (word index -1) for the
    closing punctuation. Kokoro predicts a duration for every token, so this says which word a
    duration belongs to."""
    out = []
    for i, w in enumerate(ph.words):
        if i:
            out.append((i - 1, "space"))
        for sym in spelled(w, i == 0):
            out.extend((i, "stress" if ch in "ˈˌ" else "sound") for ch in sym)
    mark = ph.end if ph.end in END else ("," if ph.end.startswith("p") else ".")
    out.extend((-1, "end") for _ in END[mark])
    return out


def text(frontend, text):
    """Each phrase of the text in misaki symbols, with the pause the front end puts after it."""
    return [(phrase(ph), ph.pause_ms) for ph in frontend.phrases(text)]


def tokens(s, vocab):
    """Kokoro token ids for a misaki string; symbols outside the vocabulary are an error, so a
    mapping mistake can't silently drop a sound."""
    missing = sorted({c for c in s if c not in vocab})
    if missing:
        raise ValueError(f"not in Kokoro's vocabulary: {missing}")
    return [vocab[c] for c in s]


def has_vowel(ph):
    return any(is_vowel(p) for p in ph.phones)
