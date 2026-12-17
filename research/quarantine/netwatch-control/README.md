# Quarantine negative control, 2026-11-20

`tools/quarantine/netwatch-control/probe.py` makes one DNS lookup and one HTTPS request to
example.com. It ran through `netwatch.py` on the `fedora-45` test VM (1 boot, 1 run, 60 s
idle baseline), with libvirt's daemon started capped by `vmdaemon.sh`:

    cd <netwatch's folder>
    python3 netwatch.py "<repo>/tools/quarantine/netwatch-control" 'python3 probe.py' --boots 1 --runs 1 --idle 60

Result (`report-2026-11-20.txt`, copied from
`runs/netwatch-2026-11-20-0035/`):

- The program's output: the DNS lookup returned an address and the HTTPS request got status 200.
- strace: 50 network calls by the program, 21 naming an internet address family. They include
  the DNS query through systemd-resolved's socket and `connect` calls to example.com's addresses on
  port 443.
- Firewall count: 11 packets sent as the test user.
- Capture while the program ran: 12 TCP packets to example.com on 443, 2 to the VM's DNS relay.

So netwatch sees both kinds of contact a phoning-home model would make. The idle baseline before
the run shows the VM's own traffic (Fedora's update and mirror servers, NTP, and the `dnf install
strace` that netwatch does on the first networked boot), which the report keeps apart from the
program's.
