#!/bin/sh
# One quarantine run inside netwatch: the bundle's workload under its own Python, then a list of
# every file this user created or changed outside the bundle while it ran (caches, persistence,
# stray copies). netwatch runs this from the bundle folder as its test user, under strace.
#   usage (as netwatch's command):  sh run_workload.sh <workload.py | workload.sh>
# A .py workload runs under the bundle's own Python; a .sh workload brings its own runtime.
set -u
here=$(pwd)
marker=$(mktemp)
case "$1" in
    *.sh) sh "$here/$1" ;;
    *) "$here/python/bin/python3" -I "$here/$1" ;;
esac
rc=$?
out="${NETWATCH_OUT:-/tmp}/${NETWATCH_LABEL:-run}-files-written.txt"
# /var/tmp/quarantine-scratch is a declared work area (a workload unpacks a runtime there); it is
# left out of the list, its size reported, and it is deleted here whatever the workload did.
scratch=/var/tmp/quarantine-scratch
# Every filesystem but /proc and /sys. Until 2026-11-27 this ran `find / -xdev`, which skips other
# mounts and btrfs subvolumes, so on the Fedora test VM it may never have looked in the home
# folder or /tmp (probe_telemetry.sh in tools/quarantine/kokoro/ tests that with canary files).
find / \( -path /proc -o -path /sys \) -prune -o -user "$(id -u)" -newer "$marker" \
    ! -path "$here" ! -path "$here/*" ! -path "$marker" ! -path "$out" \
    ! -path "$scratch" ! -path "$scratch/*" \
    ! -path "${NETWATCH_OUT:-/nonexistent}" ! -path "${NETWATCH_OUT:-/nonexistent}/*" -print 2>/dev/null > "$out"
echo "files written outside the bundle: $(wc -l < "$out")"
[ -d "$scratch" ] && echo "scratch left by the workload: $(du -sh "$scratch" 2>/dev/null | cut -f1)" && rm -rf "$scratch"
rm -f "$marker"
exit "$rc"
