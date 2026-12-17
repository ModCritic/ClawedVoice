"""Quarantine workload for Kokoro-82M's PyTorch model: convert the pickle, check it against the
ONNX export, stay loaded.

Run inside netwatch from the folder build_bundle.sh makes. In order:
1. build Kokoro's KModel through research/scripts/kokoro_torch.py (the ALBERT stand-in, no
   transformers or download code), loading kokoro-v1_0.pth with the restricted loader
   (weights_only=True; the host's scan found only tensor and dictionary rebuilds), then reload
   every section strictly so a misnamed weight fails instead of being skipped;
2. write the weights as one safetensors file to the run folder, once;
3. say every phrase of input/lines.json with both the PyTorch model and the quarantined ONNX
   model, from the same tokens and voice, and report how closely they agree (length, the
   correlation of the two waveforms, the largest difference), plus whether the audio is 600
   samples per duration frame;
4. stay loaded until about 13 minutes from start, saying a phrase every 2 minutes.
Outputs in the run folder (NETWATCH_OUT): kokoro_v1_0.safetensors, torch_vs_onnx.json, and the
PyTorch model's phrases as <line>_<n>_torch.wav (24 kHz).
"""
import json
import os
import sys
import time
import wave

START = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "site"))
sys.path.insert(0, os.path.join(HERE, "glue"))
os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # onnxruntime uploads to Microsoft without it

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import kokoro_torch as kt  # noqa: E402

RUN_S = int(os.environ.get("QUARANTINE_RUN_S", "780"))
OUT = os.environ.get("NETWATCH_OUT", "/tmp")
W = os.path.join(HERE, "weights")
torch.set_num_threads(max(os.cpu_count() or 1, 1))


def write_wav(path, x, sr=24000):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


kt.install_stubs(os.path.join(HERE, "glue"))
config = json.load(open(os.path.join(W, "config.json")))
model, nested = kt.build(os.path.join(HERE, "kokoro_code"), config, os.path.join(W, "kokoro-v1_0.pth"))
print(f"KModel built and every section reloaded strictly at {time.time() - START:.0f} s: "
      + ", ".join(f"{k} {len(v)} tensors" for k, v in nested.items())
      + "; left at their initial values, as in Kokoro: "
      + ", ".join(f"{k} {len(v)} AdaIN norm parameters" for k, v in model.unset_norms.items()), flush=True)
path = os.path.join(OUT, "kokoro_v1_0.safetensors")
if not os.path.exists(path):
    save_file({f"{top}.{k}": v.detach().clone().contiguous() for top, sd in nested.items() for k, v in sd.items()}, path)
    os.chmod(path, 0o644)
    print("wrote kokoro_v1_0.safetensors", flush=True)

voice = np.fromfile(os.path.join(W, "voices", "af_heart.bin"), dtype=np.float32).reshape(-1, 1, 256)
sess = ort.InferenceSession(os.path.join(W, "model.onnx"), providers=["CPUExecutionProvider"])
lines = json.load(open(os.path.join(HERE, "input", "lines.json")))
report = []
for lid, phrases in lines.items():
    for i, ph in enumerate(phrases):
        ids = ph["ids"]
        t0 = time.time()
        audio, dur, f0 = kt.synthesize(model, ids, torch.from_numpy(voice[len(ids)]))
        t_torch = time.time() - t0
        a = audio.numpy().astype(np.float64)
        b = np.asarray(sess.run(None, {"input_ids": np.array([[0, *ids, 0]], dtype=np.int64), "style": voice[len(ids)],
                                       "speed": np.ones(1, dtype=np.float32)})[0], dtype=np.float64).reshape(-1)
        n = min(len(a), len(b))
        row = {"phrase": f"{lid}_{i}", "tokens": len(ids), "torch_samples": len(a), "onnx_samples": len(b),
               "frames": int(dur.sum()), "samples_per_frame": len(a) / max(int(dur.sum()), 1),
               "f0_points": int(f0.shape[-1]), "correlation": round(float(np.corrcoef(a[:n], b[:n])[0, 1]), 5),
               "max_abs_diff": round(float(np.abs(a[:n] - b[:n]).max()), 5), "torch_s": round(t_torch, 2)}
        report.append(row)
        print(row, flush=True)
        write_wav(os.path.join(OUT, f"{lid}_{i}_torch.wav"), a / max(np.abs(a).max(), 1e-9) * 0.89)
with open(os.path.join(OUT, "torch_vs_onnx.json"), "w") as f:
    json.dump(report, f, indent=1)

first = next(iter(lines.values()))[0]["ids"]
while time.time() - START < RUN_S:
    time.sleep(min(120, max(1, RUN_S - (time.time() - START))))
    kt.synthesize(model, first, torch.from_numpy(voice[len(first)]))
print(f"done after {time.time() - START:.0f} s", flush=True)
