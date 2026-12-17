"""Quarantine workload for sherpa-onnx's English punctuation model (online-punct-en-2024-08-06, int8).

Run inside netwatch from the folder build_bundle.sh makes. Loads OnlinePunctuation from the
model's two files, punctuates four lowercase test sentences written for this (none from the
project's private corpus), then stays loaded for QUARANTINE_IDLE_S seconds (720 unless set),
punctuating them again every 2 minutes, so anything delayed (an update check, a telemetry flush)
has time to show up in the capture. netwatch stops a run after 900 s. Exit status 1 if a later
pass gives a different result from the first, or the model changes nothing at all. Writes the
results and times to NETWATCH_OUT/<label>-punct.json.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "site"))
os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # before onnxruntime loads, or it sends telemetry (Kokoro's quarantine)

import sherpa_onnx  # noqa: E402

IDLE_S = int(os.environ.get("QUARANTINE_IDLE_S", "720"))
MODEL = os.path.join(HERE, "model")
OUT = os.environ.get("NETWATCH_OUT", "/tmp")
LABEL = os.environ.get("NETWATCH_LABEL", "run")
SENTENCES = [
    "hello how are you today i hope the weather is nice where you are",
    "the build finished but two tests failed so i will look at the logs first",
    "can you check whether the daemon is running and if it is not start it again",
    "after the update the voice sounded clearer however the pauses were still too short",
]

t0 = time.perf_counter()
cfg = sherpa_onnx.OnlinePunctuationConfig(model_config=sherpa_onnx.OnlinePunctuationModelConfig(
    cnn_bilstm=os.path.join(MODEL, "model.int8.onnx"), bpe_vocab=os.path.join(MODEL, "bpe.vocab"),
    num_threads=1))
punct = sherpa_onnx.OnlinePunctuation(cfg)
load_s = time.perf_counter() - t0


def one_pass():
    out, times = [], []
    for s in SENTENCES:
        t = time.perf_counter()
        out.append(punct.add_punctuation_with_case(s))
        times.append(time.perf_counter() - t)
    return out, times


first, times = one_pass()
print(f"loaded in {load_s:.2f} s; first pass:", flush=True)
for s in first:
    print("   ", s, flush=True)
passes = [times]
same = True
end = time.time() + IDLE_S
while time.time() < end:
    time.sleep(min(120.0, max(0.0, end - time.time())))
    again, times = one_pass()
    passes.append(times)
    same &= again == first
    print(time.strftime("%H:%M:%S"), "again:", "same" if again == first else "DIFFERENT", flush=True)
changed = sum(a != b for a, b in zip(first, SENTENCES))
with open(os.path.join(OUT, f"{LABEL}-punct.json"), "w") as f:
    json.dump({"load_s": load_s, "input": SENTENCES, "output": first, "pass_times_s": passes,
               "same_every_pass": same, "sentences_changed": changed}, f, indent=1)
print(f"done; {len(passes)} passes, same every pass: {same}, sentences changed: {changed} of {len(SENTENCES)}",
      flush=True)
sys.exit(0 if same and changed else 1)
