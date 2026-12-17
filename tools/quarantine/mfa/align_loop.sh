#!/bin/sh
# Quarantine workload for Montreal Forced Aligner 3.4.4. Unpacks the packed conda environment
# into the run folder, aligns the public-domain sample over and over for about 12 minutes with
# verbose mode off (verbose mode asks GitHub for MFA's latest release on every run), copies one
# TextGrid out, and deletes the unpacked environment. MFA_ROOT_DIR points into the run folder, so
# nothing lands in ~/Documents/MFA.
#
# The environment unpacks onto the VM's own disk under /var/tmp/quarantine-scratch, which
# run_workload.sh leaves out of its files-written list and deletes afterward. Unpacking into the
# shared folder instead (the first attempt, 2026-11-21) wrote 1.8 GB of small files per run through
# the VM's file sharing: slow enough to overrun netwatch's 15-minute limit, and its file cache on
# the host helped push the VM's memory slice into an OOM kill.
set -u
here=$(pwd)
work="/var/tmp/quarantine-scratch/mfa-${NETWATCH_LABEL:-run}"
rm -rf "$work"
mkdir -p "$work/env" "$work/corpus"
start=$(date +%s)
tar -xzf "$here/mfa-env.tar.gz" -C "$work/env" || exit 1
# conda-pack's activate script trips on unset variables, so set the environment up directly.
"$work/env/bin/python" "$work/env/bin/conda-unpack" || exit 1
export PATH="$work/env/bin:$PATH" CONDA_PREFIX="$work/env"
cp "$here/sample.wav" "$here/sample.lab" "$work/corpus/"
export MFA_ROOT_DIR="$work/root"
n=0
rc=0
while [ $(( $(date +%s) - start )) -lt "${QUARANTINE_RUN_S:-720}" ]; do
    if ! mfa align --clean --no_verbose --single_speaker "$work/corpus" "$here/dict.txt" \
            "$here/english_us_arpa.zip" "$work/out" > "$work/align.log" 2>&1; then
        rc=1
        echo "align failed:"
        tail -8 "$work/align.log"
        break
    fi
    n=$((n + 1))
done
echo "aligned the sample $n times in $(( $(date +%s) - start )) s"
[ -f "$work/out/sample.TextGrid" ] && cp "$work/out/sample.TextGrid" "${NETWATCH_OUT:-/tmp}/"
rm -rf "$work"
exit "$rc"
