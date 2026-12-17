"""Quarantine workload for PyTorch 2.15.0+rocm7.14 with ROCm 7.14.1's runtime, libraries and
gfx1030 kernels: load it, run the picked voice's torch parts, stay loaded.

Run inside netwatch from the folder build_bundle.sh makes (the VM has no GPU), then on the host
inside `unshare --map-current-user --net` (where it has one). In order:
1. import torch and report what it finds: versions, whether a HIP device is there, MIOpen's
   version, and the error from putting a tensor on the device when there is none;
2. render every phrase of input/lines.json with Kokoro on the CPU (seeded as voxd seeds it) and
   compare with input/reference.npz, rendered by the quarantined CPU build (torch 2.15.0+cpu);
3. kNN-VC on the CPU: WavLM features of each line, her 4 nearest frames among the 114 reference
   lines, HiFi-GAN; compared with the reference the same way;
4. with a HIP device: the same on the GPU (Kokoro's decoder there, its harmonic source on the CPU;
   WavLM, the match and HiFi-GAN there), compared with the CPU, and each stage timed on both;
5. stay loaded until QUARANTINE_RUN_S (780) from the start, rendering a phrase every 2 minutes.
Outputs in NETWATCH_OUT: rocm_report.json and each line's kNN-VC output as <line>_cpu.wav (and
<line>_gpu.wav), 16 kHz.

  python3 -I workload.py                      the run (the bundle's own Python)
  WORKLOAD_SITE=<cpu bundle>/site <cpu bundle>/python/bin/python3 -I workload.py --make-reference
                                              writes input/reference.npz with the CPU build
WORKLOAD_REFERENCE names another reference file (the negative control uses an altered copy).
Exits 1 if the ROCm build's CPU results stray from the reference (beyond float noise) or a GPU
result strays from the CPU's (beyond the bounds below), so the run can fail.
"""
import json
import os
import sys
import time
import wave

os.environ["ORT_DISABLE_TELEMETRY"] = "1"   # nothing here imports onnxruntime; set anyway
START = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE_MODE = "--make-reference" in sys.argv
sys.path.insert(0, os.environ.get("WORKLOAD_SITE", os.path.join(HERE, "site")))
sys.path.insert(0, os.path.join(HERE, "glue"))
sys.path.insert(0, os.path.join(HERE, "knnvc"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import kokoro_torch as kt  # noqa: E402

RUN_S = int(os.environ.get("QUARANTINE_RUN_S", "780"))
OUT = os.environ.get("NETWATCH_OUT", "/tmp")
W = os.path.join(HERE, "weights")
REF = os.environ.get("WORKLOAD_REFERENCE", os.path.join(HERE, "input", "reference.npz"))
SR = 24000
# A GPU result counts as the same voice when the waveforms correlate at least this well with the
# CPU's; two CPU renders with different seeds correlate 0.994 (kokoro-torch quarantine), so this
# is far tighter than "another take".
MIN_GPU_CORR = 0.999
torch.set_num_threads(min(6, os.cpu_count() or 1))
report = {"mode": "reference" if REFERENCE_MODE else "run"}


def log(*a):
    print(f"[{time.time() - START:6.1f} s]", *a, flush=True)


def write_wav(path, x, sr):
    pcm = (np.clip(x / max(np.abs(x).max(), 1e-9) * 0.89, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def compare(a, b):
    n = min(len(a), len(b))
    a, b = np.asarray(a[:n], np.float64), np.asarray(b[:n], np.float64)
    same = bool(np.array_equal(a, b))
    return {"identical": same, "len_a": len(a), "len_b": len(b),
            "max_abs_diff": float(np.abs(a - b).max()) if n else None,
            "corr": 1.0 if same else (float(np.corrcoef(a, b)[0, 1]) if n > 1 else None)}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


env = {"torch": torch.__version__, "hip": torch.version.hip, "git": torch.version.git_version,
       "cuda_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}
try:
    env["miopen"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
except Exception as exc:
    env["miopen"] = f"error: {exc!r}"
try:
    t = torch.zeros(4, device="cuda") + 1
    env["device_tensor"] = f"ok, sum {float(t.sum())}, device {torch.cuda.get_device_name(0)}"
except Exception as exc:
    env["device_tensor"] = f"error: {exc!r}"[:300]
report["env"] = env
log("torch:", env)

# Kokoro on the CPU
kt.install_stubs(os.path.join(HERE, "glue"))
config = json.load(open(os.path.join(W, "config.json")))
model, _ = kt.build(os.path.join(HERE, "kokoro_code"), config, os.path.join(W, "kokoro_v1_0.safetensors"))
voice = np.fromfile(os.path.join(W, "voices", "af_heart.bin"), dtype=np.float32).reshape(-1, 1, 256)
lines = json.load(open(os.path.join(HERE, "input", "lines.json")))
log("Kokoro loaded")


def kokoro_all():
    out, t = {}, 0.0
    for lid, phrases in lines.items():
        for i, ph in enumerate(phrases):
            ids = ph["ids"]
            torch.manual_seed(0)
            sync()
            t0 = time.perf_counter()
            audio, d, f0 = kt.synthesize(model, ids, torch.from_numpy(voice[len(ids)]))
            sync()
            t += time.perf_counter() - t0
            out[f"{lid}_{i}"] = (audio.numpy().astype(np.float32), d.numpy(), f0.numpy().ravel())
    return out, t


cpu_k, cpu_k_s = kokoro_all()
log(f"Kokoro, CPU: {len(cpu_k)} phrases in {cpu_k_s:.2f} s")

# kNN-VC on the CPU
import knnvc_song as ks  # noqa: E402
from clawed_voice import tone  # noqa: E402

knn = ks.load(HERE, W, device="cpu")
t0 = time.perf_counter()
her = ks.her_set(knn, os.path.join(HERE, "input", "ref"))
her_norms = her.norm(dim=-1)
log(f"kNN-VC loaded; her set {tuple(her.shape)} in {time.perf_counter() - t0:.1f} s")


def line_audio(k):
    return {lid: np.concatenate([k[f"{lid}_{i}"][0] for i in range(len(ph))]) for lid, ph in lines.items()}


def knn_all(knn, her, her_norms, queries):
    out, t = {}, {"wavlm": 0.0, "match": 0.0, "hifigan": 0.0}
    for lid, x in queries.items():
        q16 = tone.resample_fft(x.astype(np.float64), SR, 16000).astype(np.float32)
        sync()
        t0 = time.perf_counter()
        q = ks.feats(knn, q16)
        sync()
        t1 = time.perf_counter()
        f, _ = ks.nearest(q, her, norms=her_norms)
        sync()
        t2 = time.perf_counter()
        y = ks.vocode(knn, f)
        t3 = time.perf_counter()
        t["wavlm"] += t1 - t0
        t["match"] += t2 - t1
        t["hifigan"] += t3 - t2
        out[lid] = (q.cpu().numpy(), y)
    return out, t


queries = line_audio(cpu_k)
cpu_v, cpu_v_s = knn_all(knn, her, her_norms, queries)
log("kNN-VC, CPU:", {k: round(v, 2) for k, v in cpu_v_s.items()})
report["cpu_seconds"] = {"kokoro": round(cpu_k_s, 3), **{k: round(v, 3) for k, v in cpu_v_s.items()}}
for lid, (_, y) in cpu_v.items():
    write_wav(os.path.join(OUT, f"{lid}_cpu.wav"), y, 16000)

if REFERENCE_MODE:
    arrays = {}
    for k, (a, d, f0) in cpu_k.items():
        arrays[f"kokoro/{k}/audio"], arrays[f"kokoro/{k}/dur"], arrays[f"kokoro/{k}/f0"] = a, d, f0
    for lid, (q, y) in cpu_v.items():
        arrays[f"knn/{lid}/feats"], arrays[f"knn/{lid}/audio"] = q, y
    arrays["her/sum"] = np.array([float(her.double().sum())])
    np.savez(REF, **arrays)
    log("wrote", REF)
    json.dump(report, open(os.path.join(OUT, "rocm_report.json"), "w"), indent=1)
    sys.exit(0)

ref = np.load(REF)
failed = []
rows = {}
for k, (a, d, f0) in cpu_k.items():
    r = {"audio": compare(a, ref[f"kokoro/{k}/audio"]), "dur_identical": bool(np.array_equal(d, ref[f"kokoro/{k}/dur"])),
         "f0": compare(f0, ref[f"kokoro/{k}/f0"])}
    rows[k] = r
    if not r["dur_identical"] or r["audio"]["corr"] < 0.9999:
        failed.append(f"kokoro {k} CPU vs reference")
for lid, (q, y) in cpu_v.items():
    rows[f"knn_{lid}"] = {"feats": compare(q.ravel(), ref[f"knn/{lid}/feats"].ravel()), "audio": compare(y, ref[f"knn/{lid}/audio"])}
    if rows[f"knn_{lid}"]["audio"]["corr"] < 0.9999:
        failed.append(f"knn {lid} CPU vs reference")
report["cpu_vs_reference"] = rows
report["her_sum"] = {"run": float(her.double().sum()), "reference": float(ref["her/sum"][0])}
log("CPU vs reference:", "all within bounds" if not failed else failed)

if torch.cuda.is_available():
    dev = "cuda"
    torch.backends.cudnn.enabled = False      # as neural.py runs it
    kt.place_decoder(model, dev)
    knn_g = ks.load(HERE, W, device=dev)
    her_g, her_norms_g = her.to(dev), her_norms.to(dev)
    gpu = {}
    for rep in range(3):              # the first pass pays for kernel loading and MIOpen's choices
        gk, gk_s = kokoro_all()
        gv, gv_s = knn_all(knn_g, her_g, her_norms_g, line_audio(gk))
        gpu[f"pass{rep + 1}"] = {"kokoro": round(gk_s, 3), **{k: round(v, 3) for k, v in gv_s.items()}}
        log(f"GPU pass {rep + 1}:", gpu[f"pass{rep + 1}"])
    rows = {}
    for k, (a, d, f0) in gk.items():
        rows[k] = {"audio": compare(a, cpu_k[k][0]), "dur_identical": bool(np.array_equal(d, cpu_k[k][1])),
                   "f0_identical": bool(np.array_equal(f0, cpu_k[k][2]))}
        if not rows[k]["dur_identical"] or rows[k]["audio"]["corr"] < MIN_GPU_CORR:
            failed.append(f"kokoro {k} GPU vs CPU")
    for lid, (q, y) in gv.items():
        rows[f"knn_{lid}"] = {"feats": compare(q.ravel(), cpu_v[lid][0].ravel()), "audio": compare(y, cpu_v[lid][1])}
        write_wav(os.path.join(OUT, f"{lid}_gpu.wav"), y, 16000)
        if rows[f"knn_{lid}"]["audio"]["corr"] < MIN_GPU_CORR:
            failed.append(f"knn {lid} GPU vs CPU")
    report["gpu_seconds"] = gpu
    report["gpu_vs_cpu"] = rows
    report["gpu_memory_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    log("GPU vs CPU:", {k: v["audio"]["corr"] for k, v in rows.items()})

report["failed"] = failed
json.dump(report, open(os.path.join(OUT, "rocm_report.json"), "w"), indent=1)
first = next(iter(lines.values()))[0]["ids"]
passes = 0
while time.time() - START < RUN_S:
    time.sleep(min(120, max(1, RUN_S - (time.time() - START))))
    torch.manual_seed(0)
    kt.synthesize(model, first, torch.from_numpy(voice[len(first)]))
    passes += 1
log(f"done after {time.time() - START:.0f} s; {passes} more phrases while loaded; failed: {failed or 'none'}")
sys.exit(1 if failed else 0)
