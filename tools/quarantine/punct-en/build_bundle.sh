#!/bin/sh
# Quarantine bundle for sherpa-onnx's English punctuation model (online-punct-en-2024-08-06). Reuses
# the Python and packages of the Parakeet bundle (sherpa-onnx 2.0.1, already through the
# quarantine) by hard link, and adds the model's two files the int8 run needs, after the static
# ONNX check, plus the workload. Nothing is installed; the archive's fp32 model.onnx stays out.
#   usage: build_bundle.sh <extracted model dir> [parakeet bundle] [new bundle]
set -eu
model=$1
base=${2:-$HOME/.local/share/clawed-voice/quarantine/parakeet}
bundle=${3:-$HOME/.local/share/clawed-voice/quarantine/punct-en}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
python3 -I "$repo/tools/quarantine/punct-en/check_onnx.py" --self-test
python3 -I "$repo/tools/quarantine/punct-en/check_onnx.py" "$model/model.int8.onnx" > /dev/null
rm -rf "$bundle"
mkdir -p "$bundle/model"
cp -al "$base/python" "$bundle/python"
cp -al "$base/site" "$bundle/site"
cp "$model/model.int8.onnx" "$model/bpe.vocab" "$bundle/model/"
cp "$repo/tools/quarantine/punct-en/workload.py" "$repo/tools/quarantine/run_workload.sh" "$bundle/"
du -sh "$bundle"
