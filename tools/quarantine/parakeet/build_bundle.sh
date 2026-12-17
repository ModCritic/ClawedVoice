#!/bin/sh
# Assemble the quarantine bundle for Parakeet TDT 0.6B v2 under sherpa-onnx: a portable CPython
# (uv's python-build-standalone 3.12), the packages installed into a folder next to it, the
# model files, and the workload. Nothing gets installed inside the VM, so any network call in
# netwatch's report comes from the model's own run.
#   usage: build_bundle.sh <model dir> [bundle dir]
set -eu
model=$1
bundle=${2:-$HOME/.local/share/clawed-voice/quarantine/parakeet}
tools=$(cd "$(dirname "$0")/.." && pwd)
py=$(dirname "$(dirname "$(readlink -f "$(uv python find 3.12)")")")
case "$py" in */.local/share/uv/python/*) ;; *) echo "not a uv-managed Python: $py" >&2; exit 1 ;; esac
rm -rf "$bundle"
mkdir -p "$bundle/model/test_wavs"
cp -a "$py" "$bundle/python"
uv pip install -q --python "$bundle/python/bin/python3" --target "$bundle/site" "sherpa-onnx==2.0.1" numpy
for f in encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt; do cp "$model/$f" "$bundle/model/"; done
cp "$model/test_wavs/0.wav" "$bundle/model/test_wavs/"
cp "$tools/parakeet/transcribe.py" "$tools/run_workload.sh" "$bundle/"
du -sh "$bundle"
