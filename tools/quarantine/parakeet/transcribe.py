"""Quarantine workload for Parakeet TDT 0.6B v2 (int8) under sherpa-onnx.

Run inside netwatch from the folder build_bundle.sh makes. Loads the model, transcribes the
model's own sample clip, then stays loaded for QUARANTINE_IDLE_S seconds (720 unless set),
transcribing again every 2 minutes, so anything delayed (an update check, a telemetry flush)
has time to show up in the capture. netwatch stops a run after 900 s, so 720 leaves room for
loading.
"""
import os
import sys
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "site"))

import numpy as np  # noqa: E402
import sherpa_onnx  # noqa: E402

IDLE_S = int(os.environ.get("QUARANTINE_IDLE_S", "720"))
MODEL = os.path.join(HERE, "model")


def read_wav(path):
    with wave.open(path) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        return data.astype(np.float32) / 32768.0, w.getframerate()


rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=os.path.join(MODEL, "encoder.int8.onnx"),
    decoder=os.path.join(MODEL, "decoder.int8.onnx"),
    joiner=os.path.join(MODEL, "joiner.int8.onnx"),
    tokens=os.path.join(MODEL, "tokens.txt"),
    num_threads=4, model_type="nemo_transducer")


def transcribe(samples, sr):
    s = rec.create_stream()
    s.accept_waveform(sr, samples)
    rec.decode_stream(s)
    return s.result.text


x, sr = read_wav(os.path.join(MODEL, "test_wavs", "0.wav"))
print("loaded; first pass:", transcribe(x, sr)[:80], flush=True)
end = time.time() + IDLE_S
while time.time() < end:
    time.sleep(min(120.0, max(0.0, end - time.time())))
    print(time.strftime("%H:%M:%S"), "again:", transcribe(x, sr)[:40], flush=True)
print("done", flush=True)
