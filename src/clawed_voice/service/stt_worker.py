"""Parakeet (sherpa-onnx) as voxd's child: one JSON line in, one JSON line out.

Run by voxd under the quarantined Parakeet bundle's own Python, never directly:
  <parakeet bundle>/python/bin/python3 -I stt_worker.py <parakeet bundle>

Reads {"id": n, "path": "<16 kHz mono 16-bit WAV>"} lines on stdin and answers {"id": n, "text": "..."}
(or {"id": n, "error": "..."}) on stdout, flushed per line; prints {"ready": true} once the model has
loaded. Audio longer than 28 s goes through in pieces of at most 28 s, the way the model ran in its
quarantine (a VM with network capture that each model runs in first), each cut in the quietest part of
its last 10 s so no word is split. Exits when stdin closes.
"""
import json
import os
import sys
import wave

if __name__ == "__main__":
    bundle = sys.argv[1]
    sys.path.insert(0, os.path.join(bundle, "site"))
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")   # its onnxruntime has no telemetry built in; harmless
import numpy as np  # noqa: E402

SR = 16000
PIECE = 28 * SR
SEARCH = 10 * SR       # how far back from a full piece's end to look for a pause
QUIET = 3 * SR // 10   # a cut goes in the middle of the quietest 300 ms


def pieces(x):
    """(start, end) of each piece of x, none longer than PIECE."""
    out, start = [], 0
    while len(x) - start > PIECE:
        a = start + PIECE - SEARCH
        power = np.concatenate([[0.0], np.cumsum(x[a:start + PIECE].astype(np.float64) ** 2)])
        end = a + int((power[QUIET:] - power[:-QUIET]).argmin()) + QUIET // 2
        out.append((start, end))
        start = end
    return out + [(start, len(x))]


def main():
    import sherpa_onnx
    m = os.path.join(bundle, "model")
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(m, "encoder.int8.onnx"), decoder=os.path.join(m, "decoder.int8.onnx"),
        joiner=os.path.join(m, "joiner.int8.onnx"), tokens=os.path.join(m, "tokens.txt"),
        num_threads=4, model_type="nemo_transducer")
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            with wave.open(req["path"]) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
            texts = []
            for a, b in pieces(x):
                piece = x[a:b]
                if len(piece) < SR // 10:
                    continue
                s = rec.create_stream()
                s.accept_waveform(SR, piece)
                rec.decode_stream(s)
                texts.append(s.result.text.strip())
            print(json.dumps({"id": req.get("id"), "text": " ".join(t for t in texts if t)}), flush=True)
        except Exception as exc:  # one bad request shouldn't end the worker
            print(json.dumps({"id": None, "error": f"{type(exc).__name__}: {exc}"}), flush=True)


if __name__ == "__main__":
    main()
