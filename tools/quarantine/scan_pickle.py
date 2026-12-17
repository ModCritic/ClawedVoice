"""List what a PyTorch checkpoint would import when loaded, without loading it.

Usage: python3 -I tools/quarantine/scan_pickle.py <file.pt> ...

A .pt file is a pickle (often inside a zip as <name>/data.pkl). Unpickling can call any function
the pickle names, which is how a checkpoint runs code on load. This reads the pickle's opcodes
with pickletools (nothing is executed), collects every GLOBAL and STACK_GLOBAL it would import,
and refuses any outside ALLOWED: the classes and functions torch uses to rebuild tensors and
dictionaries. Standard library only. Exit status 1 when anything is refused.
"""
import io
import pickletools
import sys
import zipfile

ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "FloatStorage"), ("torch", "HalfStorage"), ("torch", "LongStorage"),
    ("torch", "IntStorage"), ("torch", "BoolStorage"), ("torch", "DoubleStorage"),
    ("torch", "BFloat16Storage"), ("torch", "ByteStorage"),
    ("torch", "float32"), ("torch", "float16"),
}


def pickles(path):
    """(name, bytes) of each pickle in the file: the members of a zip checkpoint, or the file."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return [(n, z.read(n)) for n in z.namelist() if n.endswith(".pkl")]
    with open(path, "rb") as f:
        return [(path, f.read())]


def globals_in(data):
    """Every (module, name) the pickle imports. STACK_GLOBAL takes them from the two most recent
    string pushes, which is how protocol 4 and later write them."""
    found, strings = [], []
    for op, arg, _ in pickletools.genops(io.BytesIO(data)):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
            strings.append(arg)
        elif op.name == "GLOBAL":
            module, name = arg.split(" ", 1)
            found.append((module, name))
        elif op.name == "STACK_GLOBAL":
            found.append((strings[-2], strings[-1]) if len(strings) >= 2 else ("?", "?"))
    return found


def check(path):
    refused = []
    for name, data in pickles(path):
        for g in sorted(set(globals_in(data))):
            ok = g in ALLOWED
            print(f"  {'ok     ' if ok else 'REFUSED'} {g[0]}.{g[1]}   ({name})")
            if not ok:
                refused.append(g)
    return refused


def main(paths):
    bad = 0
    for p in paths:
        print(p)
        bad += bool(check(p))
    print("refused" if bad else "all imports allowed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
