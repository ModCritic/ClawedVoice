"""Refuse a Demucs safetensors file whose metadata could make the loader run unexpected code.

Usage: check_demucs_safetensors.py <file.safetensors> ...

Demucs 4.1's load_safetensors_model reads a class path ("klass") and nested "_class" entries
from the file's metadata, imports them with importlib, and calls the class with arguments also
taken from the metadata. So a doctored file can call any importable function, the same risk as
a pickle. This reads only the JSON header (8-byte length, then JSON), never the tensors, and
passes a file only if:
  - klass is one of Demucs's own model classes,
  - every nested _class lives under demucs. or torch.,
  - args and kwargs hold only plain values (numbers, strings, booleans, null, lists of those, and
    Demucs's own {"_type": "fraction"} encoding).
Exit 1 if any file fails. Standard library only.
"""
import json
import re
import struct
import sys

MODEL_CLASSES = {"demucs.htdemucs.HTDemucs", "demucs.hdemucs.HDemucs", "demucs.demucs.Demucs"}


def plain(value):
    if isinstance(value, (int, float, str, bool)) or value is None:
        return True
    if isinstance(value, list):
        return all(plain(v) for v in value)
    if isinstance(value, dict):
        if value.get("_type") == "fraction":
            return set(value) == {"_type", "numerator", "denominator"} and all(
                isinstance(value[k], int) for k in ("numerator", "denominator"))
        return all(isinstance(k, str) and plain(v) for k, v in value.items())
    return False


def check(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    meta = header.get("__metadata__", {})
    problems = []
    if meta.get("klass") not in MODEL_CLASSES:
        problems.append(f"klass is {meta.get('klass')!r}")
    for c in re.findall(r'"_class"\s*:\s*"([^"]+)"', meta.get("structure", "")):
        if not c.startswith(("demucs.", "torch.")):
            problems.append(f"structure names {c!r}")
    for key in ("args", "kwargs"):
        if not plain(json.loads(meta.get(key, "null"))):
            problems.append(f"{key} holds something other than plain values")
    extra = set(meta) - {"klass", "args", "kwargs", "structure"}
    if extra:
        problems.append(f"unexpected metadata keys {sorted(extra)}")
    return problems


def main(paths):
    failed = False
    for p in paths:
        problems = check(p)
        print(f"{p}: {'OK' if not problems else 'REFUSED: ' + '; '.join(problems)}")
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
