#!/bin/sh
# Assemble the quarantine bundle for Demucs v4.1 (htdemucs): a portable CPython 3.12 from uv,
# CPU-only PyTorch plus Demucs and the five small packages its inference code imports (no
# huggingface-hub, so no download path exists), the weights after their header check, the song
# as a 44.1 kHz WAV, and the workload. Nothing installs inside the VM.
#   usage: build_bundle.sh <weights dir> <song audio> [bundle dir]
set -eu
weights=$1
song=$2
bundle=${3:-$HOME/.local/share/clawed-voice/quarantine/demucs}
tools=$(cd "$(dirname "$0")/.." && pwd)
python3 -I "$tools/check_demucs_safetensors.py" "$weights"/*.safetensors
py=$(dirname "$(dirname "$(readlink -f "$(uv python find 3.12)")")")
case "$py" in */.local/share/uv/python/*) ;; *) echo "not a uv-managed Python: $py" >&2; exit 1 ;; esac
rm -rf "$bundle"
mkdir -p "$bundle/weights" "$bundle/input"
cp -a "$py" "$bundle/python"
p="$bundle/python/bin/python3"
uv pip install -q --python "$p" --target "$bundle/site" torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -q --python "$p" --target "$bundle/site" --no-deps demucs==4.1.0 einops julius pyyaml safetensors tqdm numpy
cp "$weights"/*.yaml "$weights"/*.safetensors "$bundle/weights/"
ffmpeg -v error -i "$song" -ac 2 -ar 44100 -sample_fmt s16 "$bundle/input/song.wav"
cp "$tools/demucs/separate.py" "$tools/run_workload.sh" "$bundle/"
du -sh "$bundle"
