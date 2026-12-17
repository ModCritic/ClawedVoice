#!/bin/sh
# Probe after the 2026-11-27 run caught onnxruntime 1.32.0 uploading to
# mobile.events.data.microsoft.com about 10 s after start. Run by netwatch with --runs 3 in one
# boot; the run number picks the mode: run 1 changes nothing (the control, which should upload),
# run 2 sets ORT_DISABLE_TELEMETRY=1, run 3 calls onnxruntime.disable_telemetry_events().
# It also tests the file check: it writes two canary files where run_workload.sh's old
# `find / -xdev` may not look (the home folder and /tmp), and runs that old find itself to show
# whether it sees them. The fixed run_workload.sh must list both.
#   usage (as netwatch's command):  sh run_workload.sh probe_telemetry.sh
here=$(cd "$(dirname "$0")" && pwd)
label=${NETWATCH_LABEL:-run3}
case $label in
    *run1) mode=control ;;
    *run2) mode=env ;;
    *) mode=api ;;
esac
echo "$label: mode $mode, HOME=$HOME, uid $(id -u)"
findmnt -n -o TARGET,FSTYPE / /home /tmp /var /var/tmp 2>&1
stat -c 'device %d  %n' / /home /tmp /var /var/tmp "$HOME"
echo "cache before:"; ls -la "$HOME/.cache" 2>&1
marker=$(mktemp -p /var/tmp)
sleep 1
mkdir -p "$HOME/.cache" && echo canary > "$HOME/.cache/quarantine-canary-$label"
echo canary > "/tmp/quarantine-canary-$label"
if [ "$mode" = env ]; then
    ORT_DISABLE_TELEMETRY=1 "$here/python/bin/python3" -I "$here/probe_ort.py" "$mode"
else
    "$here/python/bin/python3" -I "$here/probe_ort.py" "$mode"
fi
echo "cache after:"; ls -laR "$HOME/.cache" 2>&1 | head -40
echo "the old check (find / -xdev) sees:"
find / -xdev -user "$(id -u)" -newer "$marker" ! -path "$here/*" ! -path "/proc/*" 2>/dev/null
rm -f "$marker"
