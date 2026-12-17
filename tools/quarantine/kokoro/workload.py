"""Quarantine workload for Kokoro-82M (ONNX) and kNN-VC: convert the pickles, render, stay loaded.

Run inside netwatch from the folder build_bundle.sh makes. In order:
1. load kNN-VC's two PyTorch checkpoints with the restricted loader (weights_only=True; the
   host's scan found only tensor and dictionary rebuilds in them), check the WavLM setting its
   model code passes to eval() is the standard layer list, and write both as safetensors (plus
   WavLM's settings as JSON) to the run folder, once;
2. render each line in input/lines.json with Kokoro from our own phoneme tokens, phrase by
   phrase, joined by the pause the engine's front end gives each phrase;
3. convert each render to her voice with kNN-VC, matching against input/ref/ (her lossless
   lines at 16 kHz), as many of them as fit before REF_BUDGET_S since start (the VM's CPU speed
   is unknown, and the full set runs on the host once this passes);
4. stay loaded until about 13 minutes have passed since start, rendering one short phrase every
   2 minutes. netwatch stops a run after 900 s.
Outputs go to the run folder (NETWATCH_OUT): <line>_kokoro.wav (24 kHz), <line>_knnvc.wav
(16 kHz), and the converted weights.
"""
import json
import os
import sys
import time
import types
import wave

START = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "site"))
sys.path.insert(0, os.path.join(HERE, "knnvc"))
# matcher.py imports torchaudio at the top; with 16 kHz tensors in, no VAD and no loudness
# normalization, none of it runs, so an empty stand-in is enough and torchaudio isn't installed
ta = types.ModuleType("torchaudio")
ta.transforms = types.ModuleType("torchaudio.transforms")
sys.modules["torchaudio"], sys.modules["torchaudio.transforms"] = ta, ta.transforms

# onnxruntime 1.32.0 uploads telemetry to mobile.events.data.microsoft.com on import and keeps a
# device ID under ~/.cache/Microsoft unless this is set before the import (found by the first
# quarantine run and the probe on 2026-11-27; disable_telemetry_events() did not stop it)
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

RUN_S = int(os.environ.get("QUARANTINE_RUN_S", "780"))
OUT = os.environ.get("NETWATCH_OUT", "/tmp")
W = os.path.join(HERE, "weights")
EXPECTED_LAYERS = "[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2"
REF_BUDGET_S = 480


def write_wav(path, x, sr):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768, w.getframerate()


def resample(x, sr_in, sr_out, taps=64):
    """Windowed-sinc resampling by a rational factor (24 kHz to 16 kHz is up 2, down 3)."""
    from math import gcd
    g = gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    n = np.arange(-taps * max(up, down), taps * max(up, down) + 1)
    cutoff = 0.5 / max(up, down)
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(len(n), 8.0) * up
    y = np.zeros(len(x) * up, dtype=np.float64)
    y[::up] = x
    y = np.convolve(y, h, mode="same")
    return y[::down].astype(np.float32)


def trim(x, sr, floor_db=-50.0):
    """Cut a phrase's leading and trailing near-silence (10 ms frames)."""
    hop = sr // 100
    m = len(x) // hop
    if m == 0:
        return x
    db = 20 * np.log10(np.sqrt(np.mean(x[: m * hop].reshape(m, hop) ** 2, 1)) + 1e-9)
    loud = np.flatnonzero(db > max(floor_db, db.max() - 45))
    return x[max(loud[0] - 2, 0) * hop: min(loud[-1] + 3, m) * hop] if len(loud) else x


# 1. the pickles, restricted loader, then safetensors (copies, so tensors that share memory save)
from hifigan.models import Generator  # noqa: E402
from hifigan.utils import AttrDict  # noqa: E402
from matcher import KNeighborsVC  # noqa: E402
from wavlm.WavLM import WavLM, WavLMConfig  # noqa: E402


def to_safetensors(sd, name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        save_file({k: v.detach().clone().contiguous() for k, v in sd.items()}, path)
        os.chmod(path, 0o644)  # safetensors writes 0600, which the host can't read from the share
        print("wrote", name, flush=True)


wl = torch.load(os.path.join(W, "WavLM-Large.pt"), map_location="cpu", weights_only=True)
assert wl["cfg"]["conv_feature_layers"] == EXPECTED_LAYERS, wl["cfg"]["conv_feature_layers"]
to_safetensors(wl["model"], "wavlm_large.safetensors")
with open(os.path.join(OUT, "wavlm_large_cfg.json"), "w") as f:
    json.dump(wl["cfg"], f, indent=1)
wavlm = WavLM(WavLMConfig(wl["cfg"]))
wavlm.load_state_dict(wl["model"])
wavlm.eval()
del wl
gen_ckpt = torch.load(os.path.join(W, "prematch_g_02500000.pt"), map_location="cpu", weights_only=True)
to_safetensors(gen_ckpt["generator"], "knnvc_prematch_hifigan.safetensors")
h = AttrDict(json.load(open(os.path.join(HERE, "knnvc", "hifigan", "config_v1_wavlm.json"))))
gen = Generator(h)
gen.load_state_dict(gen_ckpt["generator"])
gen.eval()
gen.remove_weight_norm()
del gen_ckpt
knn = KNeighborsVC(wavlm, gen, h, device="cpu")
print(f"kNN-VC loaded at {time.time() - START:.0f} s", flush=True)

# 2. Kokoro from our tokens
sess = ort.InferenceSession(os.path.join(W, "model.onnx"), providers=["CPUExecutionProvider"])
print("Kokoro inputs:", [(i.name, i.shape, i.type) for i in sess.get_inputs()], flush=True)
# the model card's example names the token input "input_ids"; some exports call it "tokens"
IDS = "input_ids" if "input_ids" in [i.name for i in sess.get_inputs()] else "tokens"
voice = np.fromfile(os.path.join(W, "voices", "af_heart.bin"), dtype=np.float32).reshape(-1, 1, 256)


def kokoro(ids):
    audio = sess.run(None, {IDS: np.array([[0, *ids, 0]], dtype=np.int64), "style": voice[len(ids)],
                            "speed": np.ones(1, dtype=np.float32)})[0]
    return np.asarray(audio, dtype=np.float32).reshape(-1)


lines = json.load(open(os.path.join(HERE, "input", "lines.json")))
t0 = time.time()
renders = {}
for lid, phrases in lines.items():
    parts = []
    for i, ph in enumerate(phrases):
        parts.append(trim(kokoro(ph["ids"]), 24000))
        if i < len(phrases) - 1:
            parts.append(np.zeros(int(ph["pause_ms"] / 1000 * 24000), dtype=np.float32))
    renders[lid] = np.concatenate(parts)
    write_wav(os.path.join(OUT, f"{lid}_kokoro.wav"), renders[lid] / max(np.abs(renders[lid]).max(), 1e-9) * 0.89, 24000)
print(f"Kokoro: {len(renders)} lines in {time.time() - t0:.1f} s", flush=True)

# 3. kNN-VC to her voice
t0 = time.time()
ref_dir = os.path.join(HERE, "input", "ref")
names = sorted(os.listdir(ref_dir))
feats, seconds = [], 0.0
for n in names:
    if time.time() - START > REF_BUDGET_S:
        break
    x, _ = read_wav(os.path.join(ref_dir, n))
    feats.append(knn.get_features(torch.from_numpy(x)[None], vad_trigger_level=0))
    seconds += len(x) / 16000
matching = torch.concat(feats, dim=0)
print(f"matching set: {matching.shape[0]} frames from {len(feats)} of {len(names)} lines ({seconds:.0f} s of her)"
      f" in {time.time() - t0:.1f} s", flush=True)
for lid, x in renders.items():
    t1 = time.time()
    x16 = resample(x, 24000, 16000)
    query = knn.get_features(torch.from_numpy(x16)[None], vad_trigger_level=0)
    y = knn.match(query, matching, topk=4, tgt_loudness_db=None).numpy()
    write_wav(os.path.join(OUT, f"{lid}_knnvc.wav"), y / max(np.abs(y).max(), 1e-9) * 0.89, 16000)
    print(f"{lid}: kNN-VC {len(x16) / 16000:.1f} s of audio in {time.time() - t1:.1f} s", flush=True)

# 4. stay loaded
first = next(iter(lines.values()))[0]["ids"][:40]
while time.time() - START < RUN_S:
    time.sleep(min(120, max(1, RUN_S - (time.time() - START))))
    kokoro(first)
print(f"done after {time.time() - START:.0f} s", flush=True)
