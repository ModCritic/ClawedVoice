"""The three pickled checkpoints setup downloads, as safetensors: run by setup_voice.py's convert
stage under the voice's own Python, inside `unshare --net` (no network).

Usage: setup_convert.py <root>

Reads <root>/downloads (kokoro/kokoro-v1_0.pth, knnvc/WavLM-Large.pt, knnvc/prematch_g_02500000.pt)
and writes <root>/models/kokoro/kokoro_v1_0.safetensors and <root>/models/knnvc/wavlm_large.safetensors,
wavlm_large_cfg.json and knnvc_prematch_hifigan.safetensors: what the quarantine wrote
(tools/quarantine/kokoro/workload.py and kokoro-torch/workload.py). Each pickle is opened with
torch's restricted loader (weights_only=True), which refuses anything but tensors and plain
containers, so loading one runs no code from it. Kokoro's sections are rebuilt strictly, so a
misnamed weight stops it.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
# WavLM Large's feature extractor, as kNN-VC's model code expects it
EXPECTED_LAYERS = "[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2"


def save(tensors, path):
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.detach().clone().contiguous() for k, v in tensors.items()}, path + ".part")
    os.replace(path + ".part", path)
    print("wrote", path, flush=True)


def main(root):
    import torch
    down, models = os.path.join(root, "downloads"), os.path.join(root, "models")
    wl = torch.load(os.path.join(down, "knnvc", "WavLM-Large.pt"), map_location="cpu", weights_only=True)
    if wl["cfg"]["conv_feature_layers"] != EXPECTED_LAYERS:
        sys.exit(f"convert: WavLM's feature layers aren't the standard ones: {wl['cfg']['conv_feature_layers']}")
    save(wl["model"], os.path.join(models, "knnvc", "wavlm_large.safetensors"))
    with open(os.path.join(models, "knnvc", "wavlm_large_cfg.json"), "w") as f:
        json.dump(wl["cfg"], f, indent=1)
    del wl
    gen = torch.load(os.path.join(down, "knnvc", "prematch_g_02500000.pt"), map_location="cpu", weights_only=True)
    save(gen["generator"], os.path.join(models, "knnvc", "knnvc_prematch_hifigan.safetensors"))
    del gen
    sys.path.insert(0, os.path.join(REPO, "research", "scripts"))
    import kokoro_torch as kt
    kt.install_stubs(os.path.join(REPO, "src"))
    with open(os.path.join(down, "kokoro", "config.json")) as f:
        config = json.load(f)
    _, nested = kt.build(os.path.join(down, "kokoro", "code"), config, os.path.join(down, "kokoro", "kokoro-v1_0.pth"))
    save({f"{top}.{k}": v for top, sd in nested.items() for k, v in sd.items()},
         os.path.join(models, "kokoro", "kokoro_v1_0.safetensors"))


if __name__ == "__main__":
    main(sys.argv[1])
