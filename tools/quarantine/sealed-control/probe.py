"""Negative control for sealed_run.sh: one of everything the seal must see.
  sealed_run.sh <report> python3 -I probe.py
The report must list the name example.com, packets to 93.184.215.14 tcp 443, 8.8.8.8 udp 53 and
2606:4700:4700::1111 tcp 443, and the five canary files below; a run of `true` must list none.
"""
import os
import socket

done = []
try:
    socket.getaddrinfo("example.com", 443)
    done.append("resolved example.com (should not happen)")
except OSError as exc:
    done.append(f"lookup of example.com failed: {exc}")
for fam, addr in ((socket.AF_INET, ("93.184.215.14", 443)), (socket.AF_INET6, ("2606:4700:4700::1111", 443))):
    s = socket.socket(fam, socket.SOCK_STREAM)
    s.settimeout(1)
    try:
        s.connect(addr)
        done.append(f"connected to {addr} (should not happen)")
    except OSError as exc:
        done.append(f"connect {addr}: {exc}")
    s.close()
u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    u.sendto(b"probe", ("8.8.8.8", 53))
    done.append("sent a UDP datagram to 8.8.8.8:53")
except OSError as exc:              # the seal's drop rule refuses it once it's counted
    done.append(f"UDP to 8.8.8.8:53: {exc}")
home, run = os.path.expanduser("~"), os.environ.get("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid())
os.makedirs(os.path.join(home, ".cache", "sealed-canary"), exist_ok=True)
for p in (os.path.join(home, ".cache", "sealed-canary", "a.txt"), os.path.join(home, "sealed-canary.txt"),
          "/tmp/sealed-canary", "/dev/shm/sealed-canary", os.path.join(run, "sealed-canary")):
    with open(p, "w") as f:
        f.write("canary\n")
    done.append(f"wrote {p}")
print("\n".join(done))
