#!/bin/sh
# Quarantine bundle for PyTorch 2.15.0+rocm7.14 with ROCm 7.14.1 (core, libraries, gfx1030 device
# kernels), the picked voice's torch parts run on it. Reuses the Kokoro bundle's Python and its
# packages (already through the quarantine) by hard link, all but its CPU torch and onnxruntime,
# and puts the four unpacked wheels in their place, the device wheel over the libraries one as pip
# would. Adds Kokoro's code (from the kokoro-torch bundle), kNN-VC's code, the converted weights
# (safetensors only, no pickles), this project's glue, the five test lines, her 114 DLC lines as
# the matching set, and the workload.
#   usage: build_bundle.sh <unpacked wheels dir> [kokoro bundle] [new bundle]
# Then the reference, with the CPU build (its torch, never the ROCm one), into the bundle's input/:
#   cd <new bundle> && QUARANTINE_RUN_S=0 NETWATCH_OUT=<scratch> WORKLOAD_SITE=<kokoro bundle>/site \
#       unshare --map-current-user --net <kokoro bundle>/python/bin/python3 -I workload.py --make-reference
# It holds her voice (kNN-VC output), so it lives only in the bundle, never in the repository.
set -eu
wheels=$1
base=${2:-$HOME/.local/share/clawed-voice/quarantine/kokoro}
bundle=${3:-$HOME/.local/share/clawed-voice/quarantine/rocm-torch}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
models=$HOME/.local/share/clawed-voice/models
torchdir=$HOME/.local/share/clawed-voice/quarantine/kokoro-torch
rm -rf "$bundle"
mkdir -p "$bundle/site" "$bundle/weights/voices" "$bundle/glue/clawed_voice" "$bundle/input"
cp -al "$base/python" "$bundle/python"
for e in "$base"/site/* "$base"/site/.[!.]*; do
    [ -e "$e" ] || continue
    case "$(basename "$e")" in
        torch|torch-*.dist-info|torchgen|functorch|onnxruntime|onnxruntime-*.dist-info|__pycache__) ;;
        *) cp -al "$e" "$bundle/site/" ;;
    esac
done
for w in torch-2.15.0+rocm7.14-cp312-cp312-manylinux_2_28_x86_64 rocm_sdk_core-7.14.1-py3-none-linux_x86_64 \
         rocm_sdk_libraries-7.14.1-py3-none-linux_x86_64 rocm_sdk_device_gfx1030-7.14.1-py3-none-linux_x86_64; do
    [ -d "$wheels/$w" ] || { echo "missing $wheels/$w" >&2; exit 1; }
    # cp -al merges folders, so the device wheel's files land inside _rocm_sdk_libraries/
    cp -al "$wheels/$w"/. "$bundle/site/"
done
cp -al "$base/knnvc" "$bundle/knnvc"
cp -al "$torchdir/kokoro_code" "$bundle/kokoro_code"
cp "$torchdir/weights/config.json" "$bundle/weights/"
cp -al "$base/weights/voices/af_heart.bin" "$bundle/weights/voices/"
cp -al "$models/kokoro/kokoro_v1_0.safetensors" "$bundle/weights/"
cp -al "$models/knnvc/wavlm_large.safetensors" "$models/knnvc/wavlm_large_cfg.json" \
       "$models/knnvc/knnvc_prematch_hifigan.safetensors" "$bundle/weights/"
cp "$repo/research/scripts/kokoro_torch.py" "$repo/research/scripts/knnvc_song.py" "$bundle/glue/"
cp "$repo/src/clawed_voice/__init__.py" "$repo/src/clawed_voice/albert.py" "$repo/src/clawed_voice/tone.py" \
   "$bundle/glue/clawed_voice/"
cp "$base/input/lines.json" "$bundle/input/"
cp -al "$base/input/ref" "$bundle/input/ref"
cp "$repo/tools/quarantine/rocm-torch/workload.py" "$repo/tools/quarantine/run_workload.sh" "$bundle/"
find "$bundle" -name __pycache__ -prune -exec rm -rf {} +
du -sh "$bundle"
