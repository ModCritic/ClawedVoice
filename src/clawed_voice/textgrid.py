"""Read Praat TextGrids in the long text format Montreal Forced Aligner writes."""
import re

_ITEM = re.compile(r'name = "([^"]*)"\s*\n.*?intervals: size = \d+\s*\n(.*?)(?=\n\s*item \[|\Z)', re.S)
_INTERVAL = re.compile(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "([^"]*)"')


def parse(text):
    """{tier name: [(start, end, label), ...]}. Tiers that aren't interval tiers are skipped."""
    return {name: [(float(a), float(b), lab) for a, b, lab in _INTERVAL.findall(body)]
            for name, body in _ITEM.findall(text)}


def read(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return parse(f.read())
