"""clean: a Claude reply written in Markdown, made into plain text to read aloud.

voxd runs it on a /speak whose source is "reply" (service/README.md). Plain re, no Markdown
library, so it follows CommonMark and GitHub's tables only as far as replies need:

- fenced code blocks go entirely, and a reply that is only code comes out as ""
- inline code keeps its text without the backticks (a URL inside it still goes)
- links keep their text, not the URL; bare URLs, autolinks and images go
- heading, bold, italic and strikethrough markers, blockquote markers, list bullets and numbers
  and task boxes go, keeping the text; table rows, HTML tags, reference definitions and
  horizontal rules go
- a line that is all bold ("**Result**", "**Result:**") is a heading too: Claude's replies use
  them as section labels, and joined to the paragraph under them they were read as the start of
  its first sentence (heard 2026-12-03)
- each heading, list item and paragraph ends as a sentence: a period goes on when it ends
  without punctuation, and a trailing comma, colon or semicolon becomes one
- whitespace inside a block collapses to single spaces; blocks (paragraphs, headings, list
  items) are separated by a blank line, which the front end reads as a paragraph's pause
- the voice's own markup never comes out: anything that looks like [i], [/i] or [pN] (any case,
  spaces inside) is removed, again after every other step, so nothing a reply says by accident
  turns into emphasis or a pause. Other square-bracket text passes through.

    from clawed_voice.clean import for_speech
    for_speech("**Done.** See [the docs](https://example.com)")    # 'Done. See the docs.'

From a shell: python3 -I src/clawed_voice/clean.py < reply.md
"""
import re
import sys

# The front end marks emphasis with U+E000 on its way through, and the placeholders below use
# the same private-use area, so none of it may come in from a reply.
_PRIVATE = re.compile("[\ue000-\uf8ff]")
_HOLD = "\ue100{}\ue101"
_HELD = re.compile("\ue100(\\d+)\ue101")

_TAG = re.compile(r"\[\s*/?\s*[iI]\s*\]|\[\s*[pP]\s*\d+\s*\]")
_COMMENT = re.compile(r"<!--.*?-->", re.S)

# block level, one line at a time
_QUOTE = re.compile(r"^[ \t]{0,3}>[ \t]?")
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
_RULE = re.compile(r"^[ \t]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,}|=+[ \t]*)$")
_BOLD_LINE = re.compile(r"^[ \t]{0,3}(\*\*|__)(?=\S)(.+?)(?<=\S)\1[ \t]*:?[ \t]*$")
_ITEM = re.compile(r"^[ \t]*(?:[-*+]|\d{1,9}[.)])(?:[ \t]+(.*))?$")
_TASK = re.compile(r"^\[[ xX]\][ \t]+")
_REFDEF = re.compile(r"^[ \t]{0,3}\[[^\]]+\]:[ \t]*\S")
_TABLE_DELIM = re.compile(r"^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)+\|?[ \t]*$"
                          r"|^[ \t]*\|[ \t]*:?-+:?[ \t]*\|[ \t]*$")

# inline
_CODE = re.compile(r"(`+)(.+?)(?<!`)\1(?!`)", re.S)
_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
_IMAGE = re.compile(r"!\[[^\]]*\](?:\([^)]*\)|\[[^\]]*\])")
_LINK = re.compile(r"\[([^\]]*)\]\(\s*(?:<[^>]*>|(?:[^()\s]|\([^()\s]*\))*)"
                   r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?\s*\)")
_REFLINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_AUTOLINK = re.compile(r"<(?:[A-Za-z][A-Za-z0-9+.-]{1,31}:[^<>\s]*|[^<>\s@]+@[^<>\s]+)>")
_URL = re.compile(r"(?:\b(?:https?|ftp|file)://|\bwww\.)[^\s<>]*[^\s<>.,;:!?'\")\]]")
_HTML = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]*)?/?>")
_EMPHASIS = [   # outermost first, so **a *b* c** comes apart in two steps
    re.compile(r"\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*"),
    re.compile(r"(?<!\w)___(?=\S)(.+?)(?<=\S)___(?!\w)"),
    re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*"),
    re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)"),
    re.compile(r"(?<!\*)\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?!\*)"),
    re.compile(r"(?<!\w)_(?=[^\s_])(.+?)(?<=[^\s_])_(?!\w)"),   # snake_case stays whole
    re.compile(r"~~(?=\S)(.+?)(?<=\S)~~"),
]
_LEFTOVER = re.compile(r"\*{2,}|_{2,}|~{2,}|`+")
_ENTITIES = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&apos;": "'",
             "&nbsp;": " "}
_ENTITY = re.compile("|".join(_ENTITIES))
_EMPTY_PAIR = re.compile(r"\(\s*\)|\[\s*\]")


def _untag(text):
    """Remove anything that looks like the voice's markup, until removing makes no new one
    ("[[i]i]" is "[i]" once the inner one goes)."""
    while True:
        out = _TAG.sub(" ", text)
        if out == text:
            return out
        text = out


def _lines(text):
    """(quote depth, line) for every line outside fenced code, and None where a fence was, since
    a fence ends the paragraph before it. An unclosed fence runs to the end, as in CommonMark."""
    fence = None
    for line in text.split("\n"):
        depth = 0
        while m := _QUOTE.match(line):
            depth += 1
            line = line[m.end():]
        m = _FENCE.match(line)
        if fence:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                    and not m.group(2).strip():
                fence = None
            continue
        if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
            fence = m.group(1)
            yield None
            continue
        yield depth, line


def _table_rows(lines):
    """Indexes of table lines: any line starting with |, and a header, its delimiter row and the
    rows under it for a table written without outer pipes."""
    rows = set()
    for i, item in enumerate(lines):
        if item is None:
            continue
        line = item[1]
        if line.lstrip().startswith("|"):
            rows.add(i)
        elif _TABLE_DELIM.match(line) and i and lines[i - 1] is not None and "|" in lines[i - 1][1]:
            rows.update((i - 1, i))
            j = i + 1
            while j < len(lines) and lines[j] is not None and "|" in lines[j][1]:
                rows.add(j)
                j += 1
    return rows


def _blocks(text):
    """The text of each paragraph, heading and list item, in order."""
    lines = list(_lines(text))
    table = _table_rows(lines)
    blocks, current, depth = [], [], 0

    def end():
        if current:
            blocks.append(" ".join(current))
            current.clear()

    for i, item in enumerate(lines):
        if item is None or i in table:
            end()
            continue
        d, line = item
        if d != depth:
            end()
            depth = d
        if not line.strip() or _RULE.match(line) or _REFDEF.match(line):
            end()
        elif m := _HEADING.match(line):
            end()
            current.append(m.group(1) or "")
            end()
        elif _BOLD_LINE.match(line):
            end()
            current.append(line.strip().rstrip(":"))
            end()
        elif m := _ITEM.match(line):
            end()
            current.append(_TASK.sub("", m.group(1) or ""))
        else:
            current.append(line.strip())
    end()
    return blocks


def _sentence(block):
    held = []

    def hold(text):
        held.append(text)
        return _HOLD.format(len(held) - 1)

    s = _CODE.sub(lambda m: hold(m.group(2).strip()), block)
    s = _ESCAPE.sub(lambda m: hold(m.group(1)), s)
    s = _IMAGE.sub(" ", s)
    s = _LINK.sub(r"\1", s)
    s = _REFLINK.sub(r"\1", s)
    s = _AUTOLINK.sub(" ", s)
    s = _URL.sub(" ", s)
    s = _HTML.sub(" ", s)
    for rx in _EMPHASIS:
        s = rx.sub(r"\1", s)
    s = _LEFTOVER.sub(" ", s)
    s = _ENTITY.sub(lambda m: _ENTITIES[m.group(0)], s)
    s = _EMPTY_PAIR.sub(" ", s)
    s = _HELD.sub(lambda m: _URL.sub(" ", held[int(m.group(1))]), s)
    s = _untag(s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"([.!?])\s+\.(?=\s|$)", r"\1", s)        # "Done. ." once a URL has gone
    s = re.sub(r"\s+([.,!?;:])(?=\s|$)", r"\1", s)       # "see ." the same way
    if not re.search(r"\w", s):
        return ""
    if m := re.search(r"[,;:]+([\"')\]\u2019\u201d]*)$", s):
        return s[:m.start()] + "." + m.group(1)
    if not re.search(r"[.!?\u2026][\"')\]\u2019\u201d]*$", s):
        return s + "."
    return s


def for_speech(markdown: str) -> str:
    """A Claude reply in Markdown, as plain text to read aloud (the module docstring has the
    rules). A reply that is only code, or nothing, comes back as ""."""
    if not markdown:
        return ""
    text = markdown.replace("\r\n", "\n").replace("\r", "\n")
    text = _PRIVATE.sub("", text)
    text = _untag(text)
    text = _COMMENT.sub(" ", text)
    # a blank line between blocks: the front end gives each a paragraph's pause (660 ms)
    out = "\n\n".join(s for s in map(_sentence, _blocks(text)) if s)
    return _untag(out)      # each sentence already ends in punctuation, so this finds nothing


if __name__ == "__main__":
    print(for_speech(sys.stdin.read()))
