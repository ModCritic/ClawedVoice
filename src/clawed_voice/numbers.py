"""Spell whole numbers as words, the way they are said: 75 is "seventy five", 5000 is "five
thousand", 2026 is "two thousand twenty six".

The text normalizer and the alignment corpus both use this. Hyphens are left out ("seventy five",
not "seventy-five") because the pronunciation dictionary has the words separately.
"""
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
SCALES = [(10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")]


def _under_thousand(n):
    words = []
    if n >= 100:
        words += [ONES[n // 100], "hundred"]
        n %= 100
    if n >= 20:
        words.append(TENS[n // 10])
        n %= 10
        if n:
            words.append(ONES[n])
    elif n or not words:
        words.append(ONES[n])
    return words


def number_words(n):
    """Words for a whole number from -999,999,999,999,999 to the same positive."""
    n = int(n)
    if n < 0:
        return ["minus"] + number_words(-n)
    if n >= 10 ** 15:
        raise ValueError(f"{n} is too large to spell")
    if n == 0:
        return ["zero"]
    words = []
    for value, name in SCALES:
        if n >= value:
            words += _under_thousand(n // value) + [name]
            n %= value
    if n:
        words += _under_thousand(n)
    return words


# The last word of a number, as an ordinal: "twenty one" is "twenty first", "twelve" "twelfth".
_ORDINAL_LAST = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
                 "nine": "ninth", "twelve": "twelfth"}


def ordinal_words(n):
    """Words for the nth: 1 is "first", 21 "twenty first", 100 "one hundredth", 90 "ninetieth"."""
    words = number_words(n)
    last = words[-1]
    if last in _ORDINAL_LAST:
        words[-1] = _ORDINAL_LAST[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return words


def year_words(year, pairs=True):
    """Words for a year the way Americans say it: 1999 "nineteen ninety nine", 1905 "nineteen oh
    five", 1900 "nineteen hundred", 2026 "twenty twenty six"; 2000-2009 as "two thousand (nine)".
    With pairs False, every year is a plain number ("two thousand twenty six"). Years outside
    1100-2099 are plain numbers too."""
    if not pairs or not 1100 <= year <= 2099 or 2000 <= year <= 2009:
        return number_words(year)
    hi, lo = divmod(year, 100)
    if lo == 0:
        return number_words(hi) + ["hundred"]
    if lo < 10:
        return number_words(hi) + ["oh"] + number_words(lo)
    return number_words(hi) + number_words(lo)
