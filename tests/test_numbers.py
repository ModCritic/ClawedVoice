"""Number spelling, with cases chosen to hit every branch and a negative control."""
import pytest

from clawed_voice.numbers import number_words


@pytest.mark.parametrize("n, said", [
    (0, "zero"), (7, "seven"), (14, "fourteen"), (20, "twenty"), (75, "seventy five"),
    (100, "one hundred"), (500, "five hundred"), (101, "one hundred one"),
    (5000, "five thousand"), (2026, "two thousand twenty six"),
    (1_000_000, "one million"), (3_004_005, "three million four thousand five"),
    (-12, "minus twelve"),
])
def test_spelling(n, said):
    assert " ".join(number_words(n)) == said


def test_negative_control():
    assert " ".join(number_words(75)) != "seven five"  # digit by digit is not how 75 is said


def test_too_large_is_refused():
    with pytest.raises(ValueError):
        number_words(10 ** 15)
