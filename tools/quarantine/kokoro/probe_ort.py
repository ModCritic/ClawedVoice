"""Part of probe_telemetry.sh: load onnxruntime and Kokoro, speak one phrase, wait, exit.

usage: python3 -I probe_ort.py <control | env | api>
"control" does nothing about telemetry, "env" expects ORT_DISABLE_TELEMETRY=1 already set by the
caller, "api" calls onnxruntime.disable_telemetry_events() right after the import. The wait covers
the upload the full run made about 9 s after the import, and the exit covers a flush at shutdown.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "site"))
mode = sys.argv[1]
t0 = time.time()
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

if mode == "api":
    ort.disable_telemetry_events()
print(f"{mode}: ORT_DISABLE_TELEMETRY={os.environ.get('ORT_DISABLE_TELEMETRY')!r}, imported at {time.time() - t0:.1f} s", flush=True)
sess = ort.InferenceSession(os.path.join(HERE, "weights", "model.onnx"), providers=["CPUExecutionProvider"])
voice = np.fromfile(os.path.join(HERE, "weights", "voices", "af_heart.bin"), dtype=np.float32).reshape(-1, 1, 256)
ids = next(iter(json.load(open(os.path.join(HERE, "input", "lines.json"))).values()))[0]["ids"]
audio = sess.run(None, {"input_ids": np.array([[0, *ids, 0]], dtype=np.int64), "style": voice[len(ids)],
                        "speed": np.ones(1, dtype=np.float32)})[0]
print(f"{mode}: spoke {np.asarray(audio).size / 24000:.1f} s of audio at {time.time() - t0:.1f} s", flush=True)
time.sleep(90)
print(f"{mode}: exiting at {time.time() - t0:.1f} s", flush=True)
