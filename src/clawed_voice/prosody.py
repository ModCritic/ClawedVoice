"""Pitch rules: one held note per syllable, on the A440 semitone grid, in her own register.

Built from her measured delivery (pitch tracks of her lines):
held notes of about 110 ms, roughly one per syllable; steps between notes with a median of 0.9
semitones, 0 and 1 the most common, 65% of steps of half a semitone or more falling; notes from
MIDI 47 to 58 (5th to 95th percentile), median 51.

The rules, per phrase:
- a baseline starts at START (a semitone lower for a phrase that doesn't start its sentence) and
  falls by up to DECLINE semitones over the phrase;
- each syllable sits on the baseline rounded to a whole semitone, so the decline shows up as
  steps of 0 or -1;
- a stressed syllable of a content word steps up ACCENT semitones above the baseline, a
  secondary stress one semitone;
- function words take the level between the words on either side of them, so the contour
  moves through them instead of dipping at every one (in Hannah Fry's talks and a narrated
  documentary they sit at the stretch's median; ours sat 1.5 semitones under);
- the last syllable falls FINAL_FALL below the one before it at the end of a sentence (half that
  before a comma), and at a question mark too (the author's recorded questions fall);
- an emphasized syllable ([i]...[/i] in the text) steps up EMPHASIS more than an accent (the
  author's own lift: +2.4 semitones), and accents after it step up ACCENT_AFTER_FOCUS;
- everything is clamped to LOW..HIGH.

Notes are in her register; world_path's character (+5 semitones) moves them up afterward, and
since the shift is a whole number of semitones they stay on the grid.
"""
START = 52
DECLINE = 4.0
DECLINE_PER_SYLLABLE = 0.45
ACCENT = 2
EMPHASIS = 2          # an emphasized syllable sits this far above a normal accent
# Accents after an emphasized word step up this far. Set to 1 at first (speech often settles after
# a focus); the author's own readings don't settle (words after the stressed one: +0.3 semitones
# against the same words unstressed, 18 readings), so 2, as any.
ACCENT_AFTER_FOCUS = 2
# The last syllable's drop at a sentence end. At 2, with the accent rule below, a stretch's last
# word ended 3 semitones under its median, where Hannah Fry's ended 1.6 and the Imogen
# narration's 1.2; at 1 it ends 2 under, the nearest whole step.
FINAL_FALL = 1
# A question used to end rising QUESTION_RISE. The author's three recorded questions all fall
# (last word -1.3, -1.4 and -6.5 semitones from the line's median word, a yes-or-no, a wh- and an
# either-or question), so a question now ends like a statement; QUESTION_RISE stays for a later
# markup.
QUESTION_RISE = 3
QUESTIONS_RISE = False
LOW, HIGH = 47, 58


def accented_words(phrase):
    """The content words that take a pitch accent: all of them. Accenting only every other one
    matched the references' spread of middle content words better, but followed their pitch word
    by word worse (correlation 0.50 against 0.55 for Hannah Fry, 300 stretches each); they accent
    by meaning, which plain text doesn't carry, so the focus word is left to [i] markup."""
    return {s.word for s in phrase.syllables if s.accent and not phrase.words[s.word].function}


def phrase_notes(phrase, v1=False):
    """MIDI notes, one per syllable of a frontend.Phrase. v1=True gives the first rules, with
    function words on the baseline instead of riding between their neighbors."""
    syls = phrase.syllables
    n = len(syls)
    if not n:
        return []
    start = START if phrase.sentence_start else START - 1
    step = min(DECLINE_PER_SYLLABLE, DECLINE / n)
    accented = {s.word for s in syls} if v1 else accented_words(phrase)
    notes = []
    after_focus = False
    for i, s in enumerate(syls):
        b = int(round(start - step * i))
        word = phrase.words[s.word]
        if getattr(s, "emphasis", False):
            note = b + ACCENT + EMPHASIS
            after_focus = True
        elif s.accent and (s.word in accented or word.function):
            note = b + (ACCENT_AFTER_FOCUS if after_focus else ACCENT)
        elif s.stress == 2 and not word.function and s.word in accented:
            note = b + 1
        elif word.function and not v1:
            note = None   # rides between its neighbors, below
        else:
            note = b
        notes.append(note)
    if not v1:
        # function words take the level between the words around them instead of dipping to the
        # baseline; before the first word that has a note, and after the last, the baseline
        known = [i for i, x in enumerate(notes) if x is not None]
        for i, x in enumerate(notes):
            if x is not None:
                continue
            prev = max((k for k in known if k < i), default=None)
            nxt = min((k for k in known if k > i), default=None)
            b = int(round(start - step * i))
            notes[i] = b if prev is None or nxt is None else int(round((notes[prev] + notes[nxt]) / 2))
    if n >= 2:
        if phrase.end == "?" and QUESTIONS_RISE:
            notes[-1] = notes[-2] + QUESTION_RISE
        elif phrase.end in ".!?":
            notes[-1] = min(notes[-1], notes[-2] - FINAL_FALL)
        else:
            notes[-1] = min(notes[-1], notes[-2] - (FINAL_FALL + 1) // 2)
    return [min(max(x, LOW), HIGH) for x in notes]


def step_stats(notes_per_phrase):
    """Steps between consecutive notes inside phrases: median size, share of steps of half a
    semitone or more that fall. The measurement her numbers were taken with."""
    steps = [b - a for notes in notes_per_phrase for a, b in zip(notes, notes[1:])]
    if not steps:
        return {"steps": 0, "median_abs": 0.0, "falling_share": 0.0}
    mags = sorted(abs(s) for s in steps)
    moved = [s for s in steps if abs(s) >= 0.5]
    return {"steps": len(steps), "median_abs": float(mags[len(mags) // 2]),
            "falling_share": sum(s < 0 for s in moved) / max(len(moved), 1),
            "zero_or_one": sum(abs(s) <= 1 for s in steps) / len(steps)}
