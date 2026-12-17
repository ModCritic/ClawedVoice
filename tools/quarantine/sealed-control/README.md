# Negative control for `tools/quarantine/sealed_run.sh`

`probe.py` does one of everything the seal has to see: a lookup of example.com, TCP connections to
93.184.215.14:443 and [2606:4700:4700::1111]:443, a UDP datagram to 8.8.8.8:53, and five canary
files (`~/.cache/sealed-canary/a.txt`, `~/sealed-canary.txt`, `/tmp/sealed-canary`,
`/dev/shm/sealed-canary`, `$XDG_RUNTIME_DIR/sealed-canary`).

    sh tools/quarantine/sealed_run.sh <report> python3 -I tools/quarantine/sealed-control/probe.py
    sh tools/quarantine/sealed_run.sh <report> true

Result on 2026-11-30 [1]: the probe's report listed example.com (A and AAAA) among the DNS names, all
three destinations among the packets (3 dropped off the machine), and all five files; none of the
canaries existed on the real disk afterwards. The run of `true` listed no names, no packets and no
files. The UDP send comes back "Operation not permitted": the drop rule refuses it after counting.

What the seal doesn't cover: a Unix socket by path outside the hidden folders (the home folder,
/tmp, /var/tmp, /dev/shm, the runtime folder, /run/systemd, /run/dbus) is still reachable, and a
file written outside those folders (only root-owned places remain, which an unprivileged process
can't write) would not be listed. The DNS stand-in's own answers show up as a loopback
destination (127.0.0.1, a high UDP port).
