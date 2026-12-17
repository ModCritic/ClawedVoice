"""List what an ONNX model asks the runtime for, without loading it, and refuse two things.

Usage: python3 -I tools/quarantine/punct-en/check_onnx.py <model.onnx> ...
       python3 -I tools/quarantine/punct-en/check_onnx.py --self-test

An ONNX file is a protobuf: a graph of named operators and their weights. Two parts of it reach
outside the file when onnxruntime loads it:
- a tensor whose data lives elsewhere (external_data, or data_location EXTERNAL) makes the runtime
  open a file by a path the model names;
- an operator in a domain the runtime doesn't build in needs a custom-op library, a shared object
  someone has to load, which is code.
This reads the protobuf wire format with the standard library (nothing in the file is run), walks
the graph, its subgraphs (If, Loop, Scan bodies) and model-local functions, and prints the opset
imports, every operator by domain with counts, the metadata, and the weights' total size. Exit
status 1 when a tensor points outside the file or an operator's domain is not one onnxruntime
builds in (ALLOWED_DOMAINS) or a function in the model defines.

--self-test builds small models in memory, one clean and three that must be refused, and checks
the verdicts (the negative control). Written 2026-11-29 for the punctuation model's quarantine.
"""
import struct
import sys
from collections import Counter

ALLOWED_DOMAINS = {"", "ai.onnx", "ai.onnx.ml", "com.microsoft"}


def fields(buf):
    """(field number, wire type, value) for each field of one message. Varints come back as ints,
    length-delimited fields as bytes, fixed ones as raw bytes."""
    i, n = 0, len(buf)
    while i < n:
        key, i = varint(buf, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = varint(buf, i)
        elif wt == 1:
            v, i = buf[i:i + 8], i + 8
        elif wt == 2:
            ln, i = varint(buf, i)
            v, i = buf[i:i + ln], i + ln
            if i > n:
                raise ValueError("length runs past the end of the message")
        elif wt == 5:
            v, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"wire type {wt} (groups) not expected in ONNX")
        yield num, wt, v


def varint(buf, i):
    out = shift = 0
    while True:
        b = buf[i]
        i += 1
        out |= (b & 0x7F) << shift
        if not b & 0x80:
            return out, i
        shift += 7


def text(b):
    return b.decode("utf-8", "replace")


class Report:
    def __init__(self):
        self.ops = Counter()          # (domain, op_type) -> count
        self.external = []            # where a tensor points outside the file
        self.tensor_bytes = 0
        self.tensors = 0
        self.functions = set()        # (domain, name) defined in the model
        self.opsets = []
        self.metadata = []
        self.header = {}


def tensor(buf, rep, where):
    rep.tensors += 1
    name, ext, loc = "", [], 0
    for num, wt, v in fields(buf):
        if num == 8:
            name = text(v)
        elif num == 9:
            rep.tensor_bytes += len(v)
        elif num in (4, 5, 7, 10, 11) and wt == 2:
            rep.tensor_bytes += len(v)
        elif num == 13:
            kv = dict((k, text(x)) for k, _, x in fields(v))
            ext.append(f"{kv.get(1, '')}={kv.get(2, '')}")
        elif num == 14:
            loc = v
    if ext or loc == 1:
        rep.external.append(f"{where}: tensor {name!r} data_location={loc} external_data={ext}")


def attribute(buf, rep, where):
    for num, wt, v in fields(buf):
        if num == 5:
            tensor(v, rep, where)
        elif num == 10:
            tensor(v, rep, where)
        elif num in (6, 11):
            graph(v, rep, where + "/subgraph")
        elif num in (22, 23):
            sparse(v, rep, where)


def sparse(buf, rep, where):
    for num, wt, v in fields(buf):
        if num in (1, 2):
            tensor(v, rep, where)


def node(buf, rep, where):
    op, dom, attrs = "", "", []
    for num, wt, v in fields(buf):
        if num == 4:
            op = text(v)
        elif num == 7:
            dom = text(v)
        elif num == 5:
            attrs.append(v)
    rep.ops[(dom, op)] += 1
    for a in attrs:
        attribute(a, rep, f"{where}/{op}")


def graph(buf, rep, where="graph"):
    for num, wt, v in fields(buf):
        if num == 1:
            node(v, rep, where)
        elif num == 5:
            tensor(v, rep, where + " initializer")
        elif num == 15:
            sparse(v, rep, where + " sparse initializer")


def function(buf, rep):
    name, dom, nodes = "", "", []
    for num, wt, v in fields(buf):
        if num == 1:
            name = text(v)
        elif num == 10:
            dom = text(v)
        elif num == 7:
            nodes.append(v)
    rep.functions.add((dom, name))
    for v in nodes:
        node(v, rep, f"function {dom}.{name}")


def model(buf):
    rep = Report()
    for num, wt, v in fields(buf):
        if num == 1:
            rep.header["ir_version"] = v
        elif num == 2:
            rep.header["producer"] = text(v)
        elif num == 3:
            rep.header["producer_version"] = text(v)
        elif num == 8:
            kv = {k: x for k, _, x in fields(v)}
            rep.opsets.append((text(kv.get(1, b"")), kv.get(2, 0)))
        elif num == 7:
            graph(v, rep)
        elif num == 14:
            kv = {k: text(x) for k, _, x in fields(v)}
            rep.metadata.append((kv.get(1, ""), kv.get(2, "")))
        elif num == 25:
            function(v, rep)
    return rep


def refusals(rep):
    out = list(rep.external)
    for (dom, op), n in sorted(rep.ops.items()):
        if dom not in ALLOWED_DOMAINS and (dom, op) not in rep.functions:
            out.append(f"operator {dom}.{op} (x{n}) needs a custom-op library")
    return out


def show(path, rep):
    print(f"== {path}")
    print("  header:", rep.header)
    print("  opset imports:", rep.opsets)
    print(f"  tensors: {rep.tensors}, {rep.tensor_bytes:,} bytes of data inside the file")
    print("  operators by domain:")
    for (dom, op), n in sorted(rep.ops.items()):
        print(f"    {dom or '(default)':14s} {op:28s} {n}")
    if rep.functions:
        print("  model-local functions:", sorted(rep.functions))
    print("  metadata:")
    for k, v in rep.metadata:
        print(f"    {k} = {v[:120]!r}{' ...' if len(v) > 120 else ''} ({len(v)} chars)")
    bad = refusals(rep)
    print("  REFUSED:" if bad else "  accepted: no external data, no custom-op domain")
    for b in bad:
        print("    " + b)
    return not bad


# --- the negative control: hand-built models -------------------------------------------------

def enc_varint(x):
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        out.append(b | (0x80 if x else 0))
        if not x:
            return bytes(out)


def f_len(num, payload):
    if isinstance(payload, str):
        payload = payload.encode()
    return enc_varint(num << 3 | 2) + enc_varint(len(payload)) + payload


def f_int(num, x):
    return enc_varint(num << 3) + enc_varint(x)


def t_proto(name, external=None):
    t = f_int(1, 2) + f_int(2, 1) + f_len(8, name) + f_len(9, struct.pack("<2f", 1.0, 2.0))
    if external:
        t += f_len(13, f_len(1, "location") + f_len(2, external)) + f_int(14, 1)
    return t


def n_proto(op, domain="", attrs=b""):
    return f_len(1, "x") + f_len(2, "y") + f_len(4, op) + (f_len(7, domain) if domain else b"") + attrs


def m_proto(nodes, inits=()):
    g = b"".join(f_len(1, n) for n in nodes) + b"".join(f_len(5, t) for t in inits) + f_len(2, "g")
    return f_int(1, 8) + f_len(2, "self-test") + f_len(8, f_len(1, "") + f_int(2, 17)) + f_len(7, g) \
        + f_len(14, f_len(1, "model_type") + f_len(2, "test"))


def self_test():
    clean = m_proto([n_proto("Add")], [t_proto("w")])
    ext = m_proto([n_proto("Add")], [t_proto("w", external="../../../../etc/passwd")])
    custom = m_proto([n_proto("Run", domain="evil.custom")])
    sub = f_len(6, f_len(1, n_proto("Add")) + f_len(5, t_proto("v", external="/home/x/.ssh/id_ed25519")))
    nested = m_proto([n_proto("If", attrs=f_len(5, f_len(1, "then_branch") + sub))])
    cases = [("clean", clean, True), ("external data", ext, False),
             ("custom-op domain", custom, False), ("external data inside an If subgraph", nested, False)]
    ok = True
    for name, buf, want in cases:
        got = not refusals(model(buf))
        print(f"  {name:40s} {'accepted' if got else 'refused'}  ({'as expected' if got == want else 'WRONG'})")
        ok &= got == want
    print("self-test", "passed" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(0 if self_test() else 1)
    good = True
    for p in sys.argv[1:]:
        with open(p, "rb") as f:
            good &= show(p, model(f.read()))
    sys.exit(0 if good else 1)
