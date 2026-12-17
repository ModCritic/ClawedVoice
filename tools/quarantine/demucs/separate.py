"""Quarantine workload for Demucs v4.1 (htdemucs): separate the song's vocal, then stay loaded.

Run inside netwatch from the folder build_bundle.sh makes. Loads the model only from the
bundle's local safetensors file (no Hugging Face library is installed, so no download path
exists), separates input/song.wav, writes the vocal to the run folder as vocals.wav (once), and
keeps the model loaded until about 13 minutes have passed since start, separating one second of
audio every 2 minutes. netwatch stops a run after 900 s.
"""
import os
import sys
import time
import wave

START = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "site"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from demucs.apply import BagOfModels, apply_model  # noqa: E402
from demucs.hf import load_safetensors_model  # noqa: E402

RUN_S = int(os.environ.get("QUARANTINE_RUN_S", "780"))
torch.set_num_threads(4)

weights = os.path.join(HERE, "weights")
bag = yaml.safe_load(open(os.path.join(weights, "htdemucs.yaml")))
model = BagOfModels([load_safetensors_model(os.path.join(weights, f"{s}.safetensors"))
                     for s in bag["models"]], bag.get("weights"), bag.get("segment"))
model.eval()

with wave.open(os.path.join(HERE, "input", "song.wav")) as w:
    assert w.getsampwidth() == 2 and w.getframerate() == model.samplerate
    ch = w.getnchannels()
    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, ch).T
mix = torch.from_numpy(pcm.astype(np.float32) / 32768.0)
ref = mix.mean(0)
norm = (mix - ref.mean()) / ref.std()


def separate(x):
    with torch.no_grad():
        return apply_model(model, x[None], device="cpu", shifts=1, split=True, overlap=0.25,
                           progress=False)[0] * ref.std() + ref.mean()


t0 = time.time()
vocals = separate(norm)[model.sources.index("vocals")].numpy()
print(f"loaded and separated {mix.shape[1] / model.samplerate:.0f} s of audio in "
      f"{time.time() - t0:.0f} s", flush=True)
dest = os.path.join(os.environ.get("NETWATCH_OUT", "/tmp"), "vocals.wav")
if not os.path.exists(dest):
    out = (np.clip(vocals.T, -1, 1) * 32767).astype(np.int16)
    with wave.open(dest, "wb") as w:
        w.setnchannels(out.shape[1])
        w.setsampwidth(2)
        w.setframerate(model.samplerate)
        w.writeframes(out.tobytes())
    print("wrote", dest, flush=True)
one_second = norm[:, : model.samplerate]
while time.time() - START < RUN_S:
    time.sleep(min(120.0, max(0.0, RUN_S - (time.time() - START))))
    separate(one_second)
    print(time.strftime("%H:%M:%S"), "still loaded", flush=True)
print("done", flush=True)
