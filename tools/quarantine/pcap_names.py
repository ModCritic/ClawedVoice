"""DNS query names and TLS SNI host names in a netwatch capture, with each one's time in its run.

usage: python3 -I tools/quarantine/pcap_names.py <capture.pcap> <times.json> <clock offset s>
(the offset is the "+N s" on line 2 of netwatch's report). Standard library only. Written
2026-11-27 to find onnxruntime's telemetry host in the Kokoro quarantine capture.
"""
import json, socket, struct, sys

def names(buf, off):
    out = []
    while buf[off]:
        n = buf[off]
        if n & 0xC0:
            return ".".join(out) + ".<ptr>", off + 2
        out.append(buf[off + 1: off + 1 + n].decode("ascii", "replace")); off += n + 1
    return ".".join(out), off + 1

def dns_qname(msg):
    if len(msg) < 13: return None
    qd = struct.unpack(">H", msg[4:6])[0]
    flags = struct.unpack(">H", msg[2:4])[0]
    if flags & 0x8000 or qd == 0: return None      # queries only
    name, off = names(msg, 12)
    qtype = struct.unpack(">H", msg[off:off + 2])[0]
    return f"{name} type {qtype}"

def sni(p):
    try:
        if p[0] != 0x16 or p[5] != 1: return None
        off = 5 + 4 + 2 + 32
        off += 1 + p[off]
        off += 2 + struct.unpack(">H", p[off:off + 2])[0]
        off += 1 + p[off]
        end = off + 2 + struct.unpack(">H", p[off:off + 2])[0]; off += 2
        while off + 4 <= end:
            t, l = struct.unpack(">HH", p[off:off + 4]); off += 4
            if t == 0:
                return p[off + 5: off + 5 + struct.unpack(">H", p[off + 3:off + 5])[0]].decode()
            off += l
    except Exception:
        return "?"
    return "(no SNI)"

cap, times, offset = sys.argv[1], json.load(open(sys.argv[2])), float(sys.argv[3])
runs = [(r["label"], r["start"], r["end"]) for r in times["runs"]]
def where(t):
    for lab, a, b in runs:
        if a - 5 <= t <= b + 5: return f"{lab} +{t - a:.1f}s"
    return "outside runs"
f = open(cap, "rb")
gh = f.read(24)
magic = struct.unpack("<I", gh[:4])[0]
nano = magic == 0xa1b23c4d
link = struct.unpack("<I", gh[20:24])[0]
while True:
    h = f.read(16)
    if len(h) < 16: break
    ts, tu, incl, orig = struct.unpack("<IIII", h)
    d = f.read(incl)
    t = ts + tu / (1e9 if nano else 1e6) - offset
    off = 14 if link == 1 else 0
    if link == 1 and d[12:14] != b"\x08\x00": continue
    ip = d[off:]
    if len(ip) < 20 or ip[0] >> 4 != 4: continue
    ihl = (ip[0] & 15) * 4; proto = ip[9]
    src, dst = socket.inet_ntoa(ip[12:16]), socket.inet_ntoa(ip[16:20])
    seg = ip[ihl:]
    if proto == 6 and len(seg) >= 20:
        sp, dp = struct.unpack(">HH", seg[:4]); doff = (seg[12] >> 4) * 4; pay = seg[doff:]
        if dp == 443 and pay:
            s = sni(pay)
            if s: print(f"{where(t):24s} TLS hello {src}:{sp} -> {dst}  SNI {s}")
        if dp == 53 and len(pay) > 2:
            q = dns_qname(pay[2:])
            if q: print(f"{where(t):24s} DNS/tcp {q}")
    elif proto == 17 and len(seg) >= 8:
        sp, dp = struct.unpack(">HH", seg[:4])
        if dp == 53:
            q = dns_qname(seg[8:])
            if q: print(f"{where(t):24s} DNS/udp {q}")
