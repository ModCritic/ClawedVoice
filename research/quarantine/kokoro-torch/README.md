# Quarantine: Kokoro-82M's PyTorch model, 2026-11-27

**Passed**, on the second attempt at the run (the first stopped at its own weight check, below).
The host now runs it from the converted safetensors; the `.pth` pickle has never been loaded
outside the VM. Approved by the author on 2026-11-27 ("go ahead with the PyTorch idea"), so word
lengths can be edited, which the ONNX export doesn't allow.

## What went in

`tools/quarantine/kokoro-torch/build_bundle.sh`: the Python, packages (PyTorch 2.15.0+cpu,
onnxruntime 1.32.0, safetensors, numpy) and ONNX model of the Kokoro + kNN-VC bundle, which passed
(`research/quarantine/kokoro-knnvc/`), by hard link; plus:

| File | Bytes | SHA-256 | From (fetched 2026-11-27) |
|---|---|---|---|
| `kokoro-v1_0.pth` | 327,212,226 | `496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4` | huggingface.co/hexgrad/Kokoro-82M |
| `model.py` | 6,605 | `301c5535...` | github.com/hexgrad/kokoro at `dfb907a` (2025-08-06), `kokoro/` |
| `modules.py` | 7,784 | `6e14dadc...` | same |
| `istftnet.py` | 19,505 | `66515cb3...` | same |
| `custom_stft.py` | 7,746 | `94fed3f9...` | same |
| `LICENSE` | 11,357 | `c71d239d...` | same: Apache License 2.0 |
| `config.json` | 2,351 | | huggingface.co/hexgrad/Kokoro-82M (fetched 2026-11-26) |

Not installed: `transformers`, `huggingface_hub`, `loguru` and `attrs`, which Kokoro's code imports.
`research/scripts/kokoro_torch.py` stands in for them. ALBERT comes from `src/clawed_voice/albert.py`,
the download function refuses, and the logger is silent. Kokoro's package `__init__` isn't run, since
it imports the text pipeline and, through it, espeak.

## Static checks

- `kokoro-v1_0.pth`: `tools/quarantine/scan_pickle.py` finds only `collections.OrderedDict`,
  `torch.FloatStorage` and `torch._utils._rebuild_tensor_v2`; the workload loads it with
  `torch.load(weights_only=True)`.
- The code's only network path is `model.py`'s `hf_hub_download`, called when no local config or
  weights are given; the workload gives both, and the stand-in raises if it's ever called.

## The weight check, and why the first attempt stopped

Kokoro's own loader retries with `strict=False` when names don't match, which would skip any
misnamed weight without a word. `kokoro_torch.build()` reloads every section itself. The first
attempt (`runs/netwatch-2026-11-27-2138/`) stopped at that check,
which was correct: the checkpoint has no scale and shift for the instance norms inside the AdaIN
blocks (24 in the predictor, 116 in the decoder), so in the original model, and in its ONNX export,
they stay at their initial values (scale 1, shift 0). The check now accepts exactly those, and only if
they hold exactly those values. Every other name must load. The ALBERT stand-in loaded strictly on
the first attempt. netwatch was interrupted with SIGINT so its cleanup destroyed the VM, and the
run started over with the fix.

## The run

`netwatch.py`, 3 boots, 2 runs each, 180 s idle per boot, 6 GiB VM
(`report-2026-11-27.txt`; the full run is in `runs/netwatch-2026-11-27-2147/`).

| Check | Result, every run |
|---|---|
| Packets sent as the test user (firewall count) | 0 (and 0 logged on every boot) |
| strace network calls naming any address | 0 (the 8 per run are strace's thread-exit and signal lines) |
| DNS names or TLS SNI with "microsoft", "azure", "huggingface" or "hf.co" anywhere in the capture | 0 |
| Files written outside the bundle (every filesystem but /proc and /sys) | 1: netwatch's own strace log in `/tmp` |
| Exit status | 0 |

## Against the ONNX export [1]

Same tokens and voice, every phrase of the five lines:
identical lengths in all ten (so identical durations, which needs the ALBERT stand-in, the duration
predictor and the alignment all right), and waveforms correlated 0.974-0.991. The rest is the
decoder's random excitation noise: on the host, two PyTorch renders with different seeds correlate
0.9944 with each other and the same seed gives the same audio exactly (1.000000), against 0.9913
with ONNX. Durations and pitch don't change with the seed. Audio is 600 samples per duration frame
(25 ms) throughout. The renderer seeds each phrase so renders repeat.

Converted weights: `kokoro_v1_0.safetensors`, 548 float32 tensors, no metadata, 327,115,152 bytes,
SHA-256 `4e9ecdf03b8b6cf9...`, in `~/.local/share/clawed-voice/models/kokoro/`.

## License

Kokoro's code and weights are Apache-2.0 (the `LICENSE` in the code, and `license: apache-2.0` in the
model card). `research/scripts/kokoro_torch.py`'s `synthesize()` follows Kokoro's own forward pass,
so that file carries Apache-2.0 and lives in `research/`, not in the shipped 0BSD `src/`. On
2026-11-28 the author accepted Apache-2.0: a release may include these files with their notice.
