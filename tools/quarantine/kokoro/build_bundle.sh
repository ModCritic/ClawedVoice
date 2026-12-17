#!/bin/sh
# Assemble the quarantine bundle for Kokoro-82M (ONNX) and kNN-VC: a portable CPython 3.12 from uv,
# CPU-only PyTorch, onnxruntime, safetensors and numpy (no torchaudio: the workload passes
# kNN-VC 16 kHz tensors and does its own resampling, so none of torchaudio would run; no
# huggingface-hub, so no download path exists), the weights after their static checks, kNN-VC's
# model code without its hubconf.py (the only file with download calls), the inputs from
# prepare_inputs.py, and the workload. Nothing installs inside the VM.
#   usage: build_bundle.sh <downloads dir> <inputs dir> [bundle dir]
set -eu
dl=$1
inputs=$2
bundle=${3:-$HOME/.local/share/clawed-voice/quarantine/kokoro}
tools=$(cd "$(dirname "$0")/.." && pwd)
python3 -I "$tools/scan_pickle.py" "$dl"/knnvc/WavLM-Large.pt "$dl"/knnvc/prematch_g_02500000.pt
py=$(dirname "$(dirname "$(readlink -f "$(uv python find 3.12)")")")
case "$py" in */.local/share/uv/python/*) ;; *) echo "not a uv-managed Python: $py" >&2; exit 1 ;; esac
rm -rf "$bundle"
mkdir -p "$bundle/weights/voices" "$bundle/knnvc/wavlm" "$bundle/knnvc/hifigan" "$bundle/input"
cp -a "$py" "$bundle/python"
p="$bundle/python/bin/python3"
uv pip install -q --python "$p" --target "$bundle/site" torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -q --python "$p" --target "$bundle/site" onnxruntime safetensors numpy
cp "$dl"/kokoro/onnx/model.onnx "$dl"/kokoro/tokenizer.json "$bundle/weights/"
cp "$dl"/kokoro/voices/af_heart.bin "$bundle/weights/voices/"
cp "$dl"/knnvc/WavLM-Large.pt "$dl"/knnvc/prematch_g_02500000.pt "$bundle/weights/"
src="$dl/knnvc/src/knn-vc-master"
cp "$src"/matcher.py "$src"/knnvc_utils.py "$src"/LICENSE "$bundle/knnvc/"
cp "$src"/wavlm/WavLM.py "$src"/wavlm/modules.py "$bundle/knnvc/wavlm/"
cp "$src"/hifigan/models.py "$src"/hifigan/utils.py "$src"/hifigan/config_v1_wavlm.json "$bundle/knnvc/hifigan/"
cp -a "$inputs"/. "$bundle/input/"
cp "$tools/kokoro/workload.py" "$tools/run_workload.sh" "$bundle/"
du -sh "$bundle"
