"""How long each phone lasts: her median for that phone, stretched where she stretches, scaled by
a speaking rate.

Engine v0 kept each unit's own duration. Units come from lines spoken at different speeds and
from different spots in a phrase, so a phrase-final unit (long) could land mid-phrase and a quick
one at the end, which sounded like "some parts faster than others" (2026-11-22). Here every
phone gets a target instead, and the engine stretches or squeezes each unit's frames to fit it.

The numbers. Measured on the bank (each phone's duration over that phone's median, inside her
stretches of speech between pauses): the last syllable's vowel and what follows it, before a
pause, 1.82x; the syllable before that 1.09x; everything else 0.92x. By ear, that much stretch
sounded unbalanced, and "misspoke" at a sentence end slower than it needs to be. Human readers
stretch far less: a word before a pause runs 1.17x its length in running speech for eight
LibriVox readers, 1.61x for her (measured from word timings, 2026-11-22). So the
stretch above "everything else" is scaled by (1.17 - 1) / (1.61 - 1) = 0.28: the last rhyme
0.92 x (1 + 0.28 x (1.82 / 0.92 - 1)) = 1.17x, the syllable before 0.97x, everything else 0.92x.

`rate` scales the whole thing: 1.0 is her own tempo (about 11 phones per second inside a phrase),
0.85 is 15% slower. Stops and affricates follow the rate only halfway (rate ** 0.5), since a
stretched burst sounds wrong before a stretched vowel does.
"""
import numpy as np

from .frontend import base, is_vowel

FINAL_RHYME = 1.17
PENULTIMATE = 0.97
ELSEWHERE = 0.92
HER_FINAL_RHYME, HER_PENULTIMATE = 1.82, 1.09   # her own, for comparison
# Function words ("the", "of", "to") took 185 ms a syllable where Hannah Fry took 130 and the
# Imogen narration 120, against 207-240 for content words on both sides: theirs run at about 0.58
# of a content syllable, ours at 0.8 (2026-11-22).
# On the author's own readings of the same lines (2026-11-26), with Fry's sound proportions in,
# 0.72 left function words at 115 ms a syllable against the author's 130; 0.81 gives 130.
FUNCTION_LENGTH = 0.81
# Every phone of a word in [i]...[/i]. 1.2 on its stressed syllable alone (the first value tried)
# made the word 1.18x its unstressed share of a line; the author's own stressed words run 1.66x
# (18 readings), so the whole word now stretches: 1.65 measured 1.6x (2026-11-26).
EMPHASIS_LENGTH = 1.65
# How long each sound runs relative to the others, Hannah Fry against her: each speaker's
# trimmed-mean length of the phone over their mean phone length (stretch-final rhymes left out),
# Fry's share over hers. MFA on Fry's two talks and on her game lines, 2026-11-23. She holds
# vowels long (AA 0.68, AE 0.75, EH 0.78, IY 0.83 of hers in Fry's rhythm) and clips consonants
# (B 1.25, G 1.22, P 1.21); by ear, words were held "longer than a natural rhythm", like the
# "ee" in "sweep". Applied to her medians with one factor that keeps their count-weighted mean.
SOUND_PROFILE = {
    "AA": 0.68, "AE": 0.75, "AH": 0.89, "AO": 0.99, "AW": 1.03, "AY": 0.97, "B": 1.25,
    "CH": 1.05, "D": 1.08, "DH": 0.99, "EH": 0.78, "ER": 0.86, "EY": 0.97, "F": 1.12, "G": 1.22,
    "HH": 1.22, "IH": 0.93, "IY": 0.83, "JH": 1.05, "K": 1.20, "L": 1.08, "M": 1.08, "N": 0.96,
    "NG": 0.92, "OW": 0.94, "P": 1.21, "R": 1.10, "S": 1.02, "SH": 0.99, "T": 1.11, "TH": 1.13,
    "UH": 1.08, "UW": 0.91, "V": 1.07, "W": 1.18, "Y": 0.94, "Z": 0.88
}

HALF_ELASTIC = {"P", "B", "T", "D", "K", "G", "CH", "JH"}
MIN_S = 0.02


def phone_medians(bank):
    """Median duration of each phone label (with stress) in her stretches of speech, from one
    unit's join to the next's where they were recorded back to back; plus each base phone's."""
    sil = bank.pid.get("sil", -1)
    k = np.flatnonzero(bank.contig[:-1] & (bank.right[:-1] != sil)) if len(bank.line) > 1 else np.array([], int)
    dur = bank.join[k + 1] - bank.join[k]
    labels = bank.right[k]
    by_label, bases = {}, {}
    for pid in np.unique(labels):
        d = dur[labels == pid]
        by_label[bank.phones[pid]] = float(np.median(d))
        bases.setdefault(base(bank.phones[pid]), []).append(d)
    by_base = {b: float(np.median(np.concatenate(ds))) for b, ds in bases.items()}
    counts = {bank.phones[pid]: int(np.sum(labels == pid)) for pid in np.unique(labels)}
    return by_label, by_base, counts


class Timing:
    def __init__(self, medians, rate=1.0, profile=None):
        """medians: (by_label, by_base) or (by_label, by_base, counts) from phone_medians.
        profile: a per-sound factor table like SOUND_PROFILE, scaled so the count-weighted mean of
        the medians stays the same (equal weights without counts); None leaves her medians."""
        self.by_label, self.by_base, *rest = medians
        counts = rest[0] if rest else {}
        self.rate = rate
        self.profile = profile or {}
        if self.profile and self.by_label:
            w = {lab: counts.get(lab, 1) for lab in self.by_label}
            plain = sum(w[lab] * m for lab, m in self.by_label.items())
            shaped = sum(w[lab] * m * self.profile.get(base(lab), 1.0) for lab, m in self.by_label.items())
            self.norm = plain / shaped if shaped else 1.0
        else:
            self.norm = 1.0

    def median(self, label):
        m = self.by_label[label] if label in self.by_label else self.by_base.get(base(label), 0.08)
        return m * self.profile.get(base(label), 1.0) * self.norm

    def durations(self, phrase):
        """Target seconds for each phone of a frontend.Phrase."""
        syls = phrase.syllables
        last = len(syls) - 1
        out = []
        for j, ph in enumerate(phrase.phones):
            s = phrase.phone_syl[j]
            if s == last and s >= 0:
                # the rhyme of the last syllable (its vowel and the consonants after it); the
                # consonants before its vowel count with the syllable before, as measured
                nucleus = next((k for k in syls[s].phones if is_vowel(phrase.phones[k])), None)
                factor = FINAL_RHYME if nucleus is None or j >= nucleus else PENULTIMATE
            elif s == last - 1 and s >= 0:
                factor = PENULTIMATE
            else:
                factor = ELSEWHERE
            word = phrase.words[phrase.phone_word[j]]
            if getattr(word, "emphasis", False):
                factor *= EMPHASIS_LENGTH
            elif word.function:
                factor *= FUNCTION_LENGTH
            r = self.rate ** 0.5 if base(ph) in HALF_ELASTIC else self.rate
            out.append(max(self.median(ph) * factor / r, MIN_S))
        return out
