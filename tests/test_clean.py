"""clean.for_speech: a Claude reply in Markdown made into text to read aloud. Each check has a
negative control. The voice's markup is checked with the front end's own KNOWN_TAG."""
import random
import re

from clawed_voice.clean import for_speech
from clawed_voice.frontend import KNOWN_TAG

LOOKS_LIKE_A_TAG = re.compile(r"\[\s*/?\s*[iI]\s*\]|\[\s*[pP]\s*\d+\s*\]")


def test_fenced_code_goes():
    reply = "Here's the fix:\n\n```python\nresult = compute(x)\n```\n\nThat should do it"
    assert for_speech(reply) == "Here's the fix.\n\nThat should do it."
    assert for_speech("Try this:\n~~~\nresult = compute(x)\n~~~\nthen run it") == \
        "Try this.\n\nthen run it."
    # negative control: the same code outside a fence is kept as text
    assert "result = compute(x)" in for_speech("Here's the fix:\n\nresult = compute(x)\n")


def test_a_reply_of_only_code_is_empty():
    assert for_speech("```bash\nnpm test\n```") == ""
    assert for_speech("```\na\n```\n\n~~~\nb\n~~~\n") == ""
    assert for_speech("```js\nnever closed\n\nstill code") == ""     # runs to the end
    assert for_speech("") == ""
    # negative control: one sentence beside the code survives
    assert for_speech("```\na\n```\nDone") == "Done."


def test_fence_inside_a_list_item_and_a_quote():
    reply = "1. Install it:\n   ```\n   pip install x\n   ```\n2. Run it\n\n> ```\n> rm -rf /\n> ```"
    assert for_speech(reply) == "Install it.\n\nRun it."
    # negative control: three backticks inside a line are inline code, not a fence
    assert for_speech("Use ```x``` here") == "Use x here."


def test_inline_code_keeps_its_text():
    assert for_speech("Run `npm test` and open ``a ` b``") == "Run npm test and open a ` b."
    # a URL is still a URL inside backticks
    assert for_speech("It serves `http://localhost:3000` now") == "It serves now."
    # negative control: inline code text that isn't a URL, with Markdown-ish characters, is kept
    assert for_speech("The `*args` and `__init__` names") == "The *args and __init__ names."


def test_links_images_and_urls():
    reply = ('Read [the docs](https://example.com/docs "Docs") and [this][ref]. '
             "![a logo](logo.png) See https://example.com/a/b, or www.example.org.\n\n"
             "[ref]: https://example.com/ref\n\nMail <me@example.com> or <https://x.y>")
    assert for_speech(reply) == "Read the docs and this. See, or.\n\nMail or."
    # negative control: link text is kept, and words that only mention URLs stay
    assert for_speech("The https scheme and the www prefix") == "The https scheme and the www prefix."
    assert for_speech("[a link](x.html)") == "a link."


def test_markers_go_and_their_text_stays():
    reply = ("# Status\n\nThe **build** is *green* and __fast__, _mostly_, ~~not~~ ***done***.\n\n"
             "> Quoted\n> line\n\n- one\n* two\n+ three\n1. first\n2) second\n- [ ] todo\n"
             "- [x] done\n\nSetext title\n===\n")
    assert for_speech(reply) == ("Status.\n\nThe build is green and fast, mostly, not done.\n\nQuoted line.\n\n"
                                 "one.\n\ntwo.\n\nthree.\n\nfirst.\n\nsecond.\n\ntodo.\n\ndone.\n\nSetext title.")
    # negative control: underscores inside words and spaced asterisks aren't emphasis
    assert for_speech("snake_case_name is 2 * 3 * 4") == "snake_case_name is 2 * 3 * 4."
    assert for_speech("#hashtag and 1.5 seconds") == "#hashtag and 1.5 seconds."


def test_tables_go():
    reply = ("Results:\n\n| test | result |\n|---|:---:|\n| a | pass |\n| b | fail |\n\n"
             "name | count\n--- | ---\nx | 1\n\nAll done")
    assert for_speech(reply) == "Results.\n\nAll done."
    # negative control: a pipe in a sentence is not a table
    assert for_speech("Pipe it like a | b to see") == "Pipe it like a | b to see."


def test_html_and_rules_go():
    reply = "Hello <b>there</b>,<br>friend.<!-- note\nto self -->\n\n---\n\n***\n\n<div align=center>\n\nBye"
    assert for_speech(reply) == "Hello there, friend.\n\nBye."
    assert for_speech("Tom &amp; Jerry") == "Tom & Jerry."
    # negative controls: comparisons aren't tags, and a list item isn't a rule
    assert for_speech("a < b and c > d") == "a < b and c > d."
    assert for_speech("- item") == "item."


def test_every_block_ends_as_a_sentence():
    reply = "First paragraph\n\nIs it done?\n\nYes!\n\n(see above)\n\nA list:\n\n- apples,\n- pears;"
    assert for_speech(reply) == "First paragraph.\n\nIs it done?\n\nYes!\n\n(see above).\n\nA list.\n\napples.\n\npears."
    # negative control: lines inside one paragraph join into one sentence, not two
    assert for_speech("one line\nand the next") == "one line and the next."


def test_whitespace_collapses():
    assert for_speech("  a \t lot   of space\n\n\n\nhere  ") == "a lot of space.\n\nhere."
    # negative control: words aren't glued together where a space was all there was
    assert for_speech("a\tb") == "a b."


def test_markup_tags_are_removed_and_other_brackets_kept():
    reply = ("[i]Really[/i] good [p2] see [1] and [WIP] and [b]bold[/b]. [ i ]x[/ I ] [P3] "
             "[[i]i] [[p1]p2] [`i`] \\[i\\] [p]")
    out = for_speech(reply)
    assert out == "Really good see [1] and [WIP] and [b]bold[/b]. x [p]."
    assert not LOOKS_LIKE_A_TAG.search(out) and not KNOWN_TAG.search(out)
    # negative control: the input is full of tags the front end would act on
    assert len(KNOWN_TAG.findall(reply)) == 5
    # removing a tag can make another, however deep they nest
    nested = "[" * 6 + "i]" * 6 + " and " + "[" * 6 + "p1]" * 6
    assert for_speech(nested) == "and."


def test_never_makes_a_tag():
    rng = random.Random(1129)
    alphabet = list("[]/ip1`*_~<>!()#- \n|") + ["[i]", "[/i]", "[p2]", "```", "**", "> ", "- "]
    replies = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40)))
               for _ in range(4000)]
    for r in replies:
        out = for_speech(r)
        assert not LOOKS_LIKE_A_TAG.search(out), (r, out)
        assert "" not in out
    # negative controls: the inputs carry tags, and removing them once (not until none are left)
    # leaves tags in some, so these inputs do test that removing one can't make another
    assert sum(bool(KNOWN_TAG.search(r)) for r in replies) > 1000
    assert any(KNOWN_TAG.search(KNOWN_TAG.sub("", r)) for r in replies)


def test_private_use_characters_go():
    # U+E000 is the front end's own emphasis mark; it must not arrive from a reply
    assert for_speech("aword and  0 ") == "aword and 0."
    # negative control: ordinary non-ASCII text is kept
    assert for_speech("café, naïve") == "café, naïve."


def test_a_line_that_is_all_bold_is_a_heading():
    # heard 2026-12-03: "**GPU**" over a paragraph was read as the start of its first sentence
    reply = "**GPU**\nYes, it is on the GPU.\n\n**Pronunciation:**\nYou were right."
    assert for_speech(reply) == "GPU.\n\nYes, it is on the GPU.\n\nPronunciation.\n\nYou were right."
    assert for_speech("__Result__\nIt works.") == "Result.\n\nIt works."
    # negative controls: bold inside a line, and a bold lead-in with text after it, stay inline
    assert for_speech("Text with **bold** inside.\nMore.") == "Text with bold inside. More."
    assert for_speech("**Result:** it works.") == "Result: it works."
