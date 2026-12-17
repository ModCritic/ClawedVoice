#!/bin/sh
# Quarantine bundle for Kokoro-82M's PyTorch model. Reuses the Python, packages and ONNX model of
# the Kokoro + kNN-VC bundle (already through the quarantine) by hard link, and adds Kokoro's
# model code (four files from hexgrad/kokoro at dfb907a, Apache-2.0), its weights pickle after the
# static scan, its config, this project's ALBERT stand-in and glue, and the workload. No
# transformers, huggingface_hub, loguru or attrs: the glue stands in for them.
#   usage: build_bundle.sh <kokoro-torch downloads dir> [kokoro bundle] [new bundle]
set -eu
dl=$1
base=${2:-$HOME/.local/share/clawed-voice/quarantine/kokoro}
bundle=${3:-$HOME/.local/share/clawed-voice/quarantine/kokoro-torch}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
python3 -I "$repo/tools/quarantine/scan_pickle.py" "$dl/kokoro-v1_0.pth"
rm -rf "$bundle"
mkdir -p "$bundle/weights/voices" "$bundle/kokoro_code" "$bundle/glue/clawed_voice" "$bundle/input"
cp -al "$base/python" "$bundle/python"
cp -al "$base/site" "$bundle/site"
cp -al "$base/weights/model.onnx" "$bundle/weights/"
cp -al "$base/weights/voices/af_heart.bin" "$bundle/weights/voices/"
cp "$dl/kokoro-v1_0.pth" "$bundle/weights/"
cp "$HOME/.local/share/clawed-voice/quarantine/downloads/kokoro/hexgrad/config.json" "$bundle/weights/"
cp "$dl"/code/model.py "$dl"/code/modules.py "$dl"/code/istftnet.py "$dl"/code/custom_stft.py "$dl"/code/LICENSE "$bundle/kokoro_code/"
cp "$repo/research/scripts/kokoro_torch.py" "$bundle/glue/"
cp "$repo/src/clawed_voice/__init__.py" "$repo/src/clawed_voice/albert.py" "$bundle/glue/clawed_voice/"
cp "$base/input/lines.json" "$bundle/input/"
cp "$repo/tools/quarantine/kokoro-torch/workload.py" "$repo/tools/quarantine/run_workload.sh" "$bundle/"
du -sh "$bundle"
