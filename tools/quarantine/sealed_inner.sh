#!/bin/sh
# The inside of sealed_run.sh: runs as root of a new user, network and mount namespace, sets the
# seal up, runs the command as the real user again (a nested user namespace mapping it back), then
# writes the report. Not meant to be run on its own.
set -eu
uid=$SEALED_UID
home=$SEALED_HOME
# The report folder may sit under /tmp, which gets covered below; an open descriptor keeps it
# reachable (/proc/<pid>/fd/9 is the folder itself, whatever is mounted over its path later).
exec 9<"$SEALED_REPORT"
R=/proc/$$/fd/9
mkdir -p "$SEALED_REPORT/.scratch"
mount -t tmpfs -o size=4g,mode=0755 sealed "$SEALED_REPORT/.scratch"
S=$R/.scratch

# Network: loopback, and a dummy card that takes the default routes, so a packet to anywhere is
# actually sent (and seen) instead of failing with "network unreachable" before it exists.
ip link set lo up
ip link add dummy0 type dummy
ip link set dummy0 up
ip addr add 192.0.2.2/24 dev dummy0
ip route add default via 192.0.2.1 dev dummy0
ip -6 addr add 2001:db8::2/64 dev dummy0 nodad
ip -6 route add default via 2001:db8::1 dev dummy0
nft -f - <<'EOF'
table inet watch {
    set seen4 { type ipv4_addr . inet_proto . inet_service; flags dynamic; size 65535; }
    set seen6 { type ipv6_addr . inet_proto . inet_service; flags dynamic; size 65535; }
    chain out {
        type filter hook output priority 0; policy accept;
        meta nfproto ipv4 meta l4proto { tcp, udp } add @seen4 { ip daddr . meta l4proto . th dport }
        meta nfproto ipv6 meta l4proto { tcp, udp } add @seen6 { ip6 daddr . meta l4proto . th dport }
        ip daddr 127.0.0.53 udp dport 53 counter accept comment "dns stand-in"
        oifname "lo" counter accept comment "other loopback"
        icmpv6 type nd-router-solicit counter drop comment "the kernel's own router solicitations on the dummy card"
        counter drop comment "bound off the machine"
    }
}
EOF

# Files: the home folder as an overlay whose upper layer is in the scratch tmpfs; fresh tmpfs over
# the other writable places. The session's D-Bus, PipeWire and systemd sockets are hidden with
# them, so nothing can ask a service outside to fetch for it.
mkdir -p "$S/home-up" "$S/home-work" "$S/dns"
mount -t overlay overlay -o "lowerdir=$home,upperdir=$S/home-up,workdir=$S/home-work,userxattr" "$home"
printf 'nameserver 127.0.0.53\noptions attempts:1 timeout:1\n' > "$S/resolv.conf"
mount --bind "$S/resolv.conf" /etc/resolv.conf
for d in /tmp /var/tmp /dev/shm; do
    mount -t tmpfs -o size=2g,mode=1777 sealed "$d"
done
mount -t tmpfs -o size=64m,mode=0700 sealed "/run/user/$uid"
for d in /run/systemd /run/dbus; do
    if [ -d "$d" ]; then mount -t tmpfs -o size=1m sealed "$d"; fi
done

# The DNS stand-in: logs each name asked and answers that it doesn't exist.
python3 -I "$SEALED_HERE/dns_logger.py" "$S/dns/names.txt" &
dns=$!
sleep 0.3

set +e
unshare --user --map-user="$uid" --map-group="$SEALED_GID" -- \
    env XDG_RUNTIME_DIR="/run/user/$uid" "$@" > "$R/command-output.txt" 2>&1
rc=$?
set -e
echo "$rc" > "$R/exit-status"
kill "$dns" 2>/dev/null || true

nft list table inet watch > "$R/nft.txt"
cp "$S/dns/names.txt" "$R/dns.txt" 2>/dev/null || : > "$R/dns.txt"
{
    (cd "$S/home-up" && find . -mindepth 1 \( -type f -o -type l \) -printf "$home/%P\t%s\n")
    (cd "$S/home-up" && find . -mindepth 1 -type c -printf "$home/%P\tdeleted\n")
    for d in /tmp /var/tmp /dev/shm "/run/user/$uid"; do
        find "$d" -mindepth 1 \( -type f -o -type l \) -printf "%p\t%s\n"
    done
} | sort > "$R/files-written.txt"
# Copies of what was written, for reading afterwards: up to 2 MB a file from the home folder (caches
# can be hundreds of MB), up to 20 MB from the temporary folders (where a command can leave outputs).
mkdir -p "$R/written"
(cd "$S/home-up" && find . -mindepth 1 -type f -size -2048k -print0 | cpio -0 -pdm --quiet "$R/written/home" 2>/dev/null) || true
for d in /tmp /var/tmp /dev/shm; do
    (cd "$d" && find . -mindepth 1 -type f -size -20480k -print0 | cpio -0 -pdm --quiet "$R/written/$(basename "$d")" 2>/dev/null) || true
done
{
    echo "exit status: $rc"
    echo "destinations (address . protocol . port) the command sent packets to:"
    tr -d '\n' < "$R/nft.txt" | grep -o 'elements = {[^}]*}' | sed 's/elements = {//; s/}//' | tr ',' '\n' \
        | sed 's/^[[:space:]]*/    /' | grep -v '^ *$' || echo "    none"
    echo "packet counters:"
    grep -o 'counter packets [0-9]* bytes [0-9]*.*comment "[^"]*"' "$R/nft.txt" | sed 's/^/    /'
    echo "DNS names asked: $(wc -l < "$R/dns.txt")"
    sed 's/^/    /' "$R/dns.txt"
    echo "files written: $(wc -l < "$R/files-written.txt")"
    sed 's/^/    /' "$R/files-written.txt" | head -300
} > "$R/summary.txt"
cat "$R/summary.txt"
