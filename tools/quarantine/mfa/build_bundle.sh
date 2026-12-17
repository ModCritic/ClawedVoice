#!/bin/sh
# Assemble the quarantine bundle for Montreal Forced Aligner 3.4.4: the conda environment packed
# with conda-pack (so it can be unpacked at another path inside the VM), the English ARPAbet
# acoustic model, a public-domain LibriSpeech sample with its transcript and a CMUdict dictionary
# for it, and the workload. Nothing installs inside the VM.
#   usage: build_bundle.sh <env prefix> <models dir> <sample.wav> [bundle dir]
#   <models dir> holds english_us_arpa.zip, sample.lab and sample_dict.txt.
set -eu
env=$1
models=$2
sample=$3
bundle=${4:-$HOME/.local/share/clawed-voice/quarantine/mfa}
tools=$(cd "$(dirname "$0")/.." && pwd)
rm -rf "$bundle"
mkdir -p "$bundle"
"$env/bin/conda-pack" -p "$env" -o "$bundle/mfa-env.tar.gz" -q
cp "$models/english_us_arpa.zip" "$models/sample.lab" "$bundle/"
cp "$models/sample_dict.txt" "$bundle/dict.txt"
cp "$sample" "$bundle/sample.wav"
cp "$tools/mfa/align_loop.sh" "$tools/run_workload.sh" "$bundle/"
du -sh "$bundle"
