#!/bin/sh
# A sealed run on the host: the command runs with no network but loopback and a dummy default
# route, nftables recording the destination of every packet it sends (and dropping all that leave
# loopback), DNS answered by a logging stand-in, and every place this user can write (the home
# folder, /tmp, /var/tmp, /dev/shm, the runtime folder) behind a private layer, so each file it
# writes is listed afterwards. For what a VM can't test: a GPU runtime that needs the real device.
#   usage: sealed_run.sh <report dir> <command> [args...]
# Wrap it in the cap-heavy-jobs `limited` wrapper for a memory cap (systemd can't be reached from
# inside). The report dir gets: summary.txt, nft.txt (sets of destinations, packet counters),
# dns.txt (names asked), files-written.txt (path, bytes), command-output.txt, exit-status.
# Negative control: tools/quarantine/sealed-control/probe.py (README there).
set -eu
report=$(realpath -m "$1")
shift
mkdir -p "$report"
here=$(cd "$(dirname "$0")" && pwd)
set +e
unshare --map-root-user --net --mount --fork --kill-child \
    env SEALED_REPORT="$report" SEALED_HERE="$here" SEALED_UID="$(id -u)" SEALED_GID="$(id -g)" \
        SEALED_HOME="$HOME" sh "$here/sealed_inner.sh" "$@"
rc=$?
rmdir "$report/.scratch" 2>/dev/null
exit "$rc"
