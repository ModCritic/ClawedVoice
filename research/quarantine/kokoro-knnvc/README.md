# Quarantine: Kokoro-82M (ONNX) and kNN-VC, 2026-11-27

**Passed on the second full run, 2026-11-27, with one condition: `ORT_DISABLE_TELEMETRY=1` must be
set before onnxruntime is imported.** The first run failed: onnxruntime 1.32.0 uploads telemetry to
Microsoft on import (below). The probe showed the variable stops it, and the second run, with the
workload setting it, sent nothing in all six runs. Torch, kNN-VC and the model files made no calls
in either run. The host now runs both models from the converted safetensors; the PyTorch pickles
have never been loaded outside the VM.

Approved by the author on 2026-11-26 ("Let's go ahead with kokoro... You can download all you
need"), after the GPL and the voice-service question were laid out. Nothing from either model
ships yet; what the release would do about them is open (see the end).

## What went in

The bundle (`tools/quarantine/kokoro/build_bundle.sh`): portable CPython 3.12 from uv, PyTorch
2.15.0+cpu, onnxruntime 1.32.0, safetensors 0.8.0, numpy 2.5.5 and what they pull in (sympy,
networkx, jinja2, fsspec, filelock, protobuf, flatbuffers). Left out on purpose: torchaudio (the
workload stubs it; nothing of it runs with 16 kHz tensors in, VAD off and loudness normalization
off), huggingface-hub and requests, so no download path exists.

| File | Bytes | SHA-256 | From (fetched 2026-11-26) |
|---|---|---|---|
| `onnx/model.onnx` | 325,532,232 | `8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb` | huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX |
| `voices/af_heart.bin` | 522,240 | `d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b` | same repo |
| `tokenizer.json` | 3,497 | `77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34` | same repo |
| `WavLM-Large.pt` | 1,261,965,425 | `6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f` | github.com/bshall/knn-vc/releases/download/v0.1/ |
| `prematch_g_02500000.pt` | 66,214,643 | `f924c7632c6eaf99004386d62293e124419e33582573552a6ae976eb88ed2dd5` | same release |
| `knn-vc-master.tar.gz` | 267,390 | `ec249288cba77fcddc4671b4f3b6bf6eed2cf5d979b5ac9d9134b620b5b09efb` | github.com/bshall/knn-vc/archive/refs/heads/master.tar.gz |

Inputs (`tools/quarantine/kokoro/prepare_inputs.py`, private, outside the repo): five script lines
(A05, A13, A17, C03, D03) as Kokoro token ids from the engine's own front end through
`src/clawed_voice/misaki.py`, so Kokoro's espeak-based text pipeline is never used; and her 114
unflagged Peer Review lines at 16 kHz mono (20 MB) as kNN-VC's reference set.

## Static checks before the run

- Both `.pt` files are pickles, and unpickling can call any function the pickle names.
  `tools/quarantine/scan_pickle.py` reads their opcodes without running them: each imports only
  `collections.OrderedDict`, `torch.FloatStorage` and `torch._utils._rebuild_tensor_v2`. A pickle
  that names `os.system` is refused (the negative control). The workload also loads them with
  `torch.load(weights_only=True)`, which refuses anything else on its own.
- `wavlm/WavLM.py:229` passes the checkpoint's `conv_feature_layers` setting to `eval()`. Read
  statically it is `[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2`, the standard WavLM layer
  list; the workload asserts that exact string before building the model.
- kNN-VC's only network calls are in `hubconf.py` (`torch.hub.load_state_dict_from_url`), which
  isn't in the bundle; the workload builds the models directly.
- HiFi-GAN's code uses `torch.nn.utils.weight_norm` and `remove_weight_norm`, still present in the
  bundled torch (`torch/nn/utils/weight_norm.py:84` and `:149`), so the checkpoint's keys match.

## First full run (failed)

`netwatch.py`, 3 boots, 2 runs each, 180 s idle baseline per boot, 8 GiB VM. Each run
converts the two pickles to safetensors once (`wavlm_large.safetensors`,
`knnvc_prematch_hifigan.safetensors`, `wavlm_large_cfg.json`), renders the five lines with Kokoro,
builds kNN-VC's matching set from as many reference lines as fit in its first 480 s, converts
the five lines, then stays loaded until about 13 minutes, rendering a phrase every 2 minutes.

| Check | Result, every run |
|---|---|
| Packets sent as the test user (firewall count) | **14-15** |
| strace network calls naming an internet address | **6**: one TCP connection to port 443 |
| Files written outside the bundle | 0, but see below: the check may have been blind |
| Exit status | 0 |

What the capture shows (`report-2026-11-27.txt` is netwatch's report without the raw strace
lines; the full run is in `runs/netwatch-2026-11-27-0007/`):
- The DNS queries name `mobile.events.data.microsoft.com`, which resolves through
  `onedscolprd*.{centralus,westus,eastus}.cloudapp.azure.com` to a different Azure address each
  boot (4.207.44.68, 74.151.238.102/131/139, 4.150.223.109). The TLS ClientHello carries the same
  name as its SNI. Read with a standard-library pcap parser [1].
- Each run sent exactly 2,293 bytes (TLS handshake included) between +9.6 and +11.3 s and
  received about 7.3 KB; the connection closed right after. Kokoro's session opened later (51 s
  in run 1), so the upload went out on import, before any model, token or audio reached
  onnxruntime. The upload is encrypted, but the queue it keeps is readable: a separate session
  read a queued event from onnxruntime 1.31.1 on 2026-11-27 and found the device ID, OS and kernel,
  CPU model and count, network type, the Python interpreter's path (which includes the login name
  and project folder), a session GUID and the library version. It also confirmed, in a namespace
  with only loopback, that 1.31.1 behaves the same and that `ORT_DISABLE_TELEMETRY=1` stops it.
- The strace shows the thread (a child of the Python process, pid 5832 in run 1) resolving the
  name through systemd-resolved, then the TLS session: two ClientHellos (a HelloRetryRequest),
  then four records out (85, 405, 757 and 37 bytes) and replies.
- The hostname is compiled into `site/onnxruntime/capi/libonnxruntime.so.1.32.0` and its Python
  binding, and nowhere else in the bundle [2] (`grep -rla`). The library's strings name
  `core/platform/posix/telemetry_1ds.cc` and `posix/device_id.cc`, the endpoint
  `https://mobile.events.data.microsoft.com/OneCollector/1.0`, an offline queue
  (`/onnxruntime.db`, SQLite) and a stored device ID (`deviceid`) under a `/.cache/` path, and two
  off switches: the `ORT_DISABLE_TELEMETRY` environment variable and
  `onnxruntime.disable_telemetry_events()` [2] (`strings`).

**The file check was blind.** `tools/quarantine/run_workload.sh` ran `find / -xdev`, which
doesn't cross into other filesystems, and in the test VM the home folder is its own btrfs
subvolume and `/tmp` a tmpfs (the probe below). That's how a library that stores a device ID under
`~/.cache` showed 0 files. The file results of the earlier quarantines (Parakeet, Demucs, MFA)
covered only the root and `/var`; their records carry a note. Their network results stand. The
check now covers every filesystem but `/proc` and `/sys`.

## The probe

`tools/quarantine/kokoro/probe_telemetry.sh`, one boot, three runs: run 1 changes nothing (the
control, which should upload), run 2 sets `ORT_DISABLE_TELEMETRY=1`, run 3 calls
`onnxruntime.disable_telemetry_events()` right after the import. Each loads Kokoro, speaks one
phrase and waits 90 s. Each also writes canary files into the home folder and `/tmp`, runs the
old `find / -xdev` to show what it sees, and prints the mounts.

Result (`report-2026-11-27-probe.txt`):

| Run | Switch | Packets sent as the test user | onnxruntime's files |
|---|---|---|---|
| 1 | none (the control) | 15, to 4.150.223.107:443 | created `~/.cache/Microsoft/DeveloperTools/.onnxruntime/deviceid` (36 bytes) and `onnxruntime.db` (24 KB), and `/tmp/.ses` |
| 2 | `ORT_DISABLE_TELEMETRY=1` | **0**, and no internet calls in strace | none touched |
| 3 | `disable_telemetry_events()` after the import | 14, to 52.182.143.212:443 | `onnxruntime.db` updated |

Only the environment variable stops it; the API call comes too late or covers less. `.ses` is
in the library's strings too, so `/tmp/.ses` is the telemetry's session file.

The file check: `/` is device 37, `/home` 53 and `/tmp` 48 in the VM, so they're separate
filesystems, and the old `find / -xdev` printed nothing in any run, canaries included. The fixed
check listed both canaries every run, plus onnxruntime's files above and netwatch's own strace
output in `/tmp`.

## Second full run

Same protocol, with the workload setting `ORT_DISABLE_TELEMETRY=1` in `os.environ` before
importing onnxruntime (the way shipped code would) and the fixed file check
(`report-2026-11-27-second.txt`; the full run is in
`runs/netwatch-2026-11-27-0203/`).

| Check | Result, every run |
|---|---|
| Packets sent as the test user (firewall count) | 0 (and 0 logged on every boot) |
| strace network calls naming any address | 0 (the 8 per run are strace's thread-exit and signal lines) |
| DNS names or TLS SNI with "microsoft" or "azure" anywhere in the capture, idle time included | 0 (the same parser found them in all six runs of the first) |
| Files written outside the bundle, every filesystem but /proc and /sys | 1: netwatch's own strace log in `/tmp` |
| Exit status | 0; all five lines rendered and converted, 114 of 114 reference lines used |

Both runs wrote byte-identical safetensors (`wavlm_large.safetensors` SHA-256 `0b295e6f...`,
`knnvc_prematch_hifigan.safetensors` `b00a1c23...`); they now live in
`~/.local/share/clawed-voice/models/knnvc/`. The large packet counts in boot 1's idle time are the
VM installing strace with dnf, as root, before any run.

## On the host

A local render script, run with the bundle's Python inside
`unshare --map-current-user --net` (a network namespace with no interfaces, as a second guard)
and capped at 6 GB: the five lines plus the full matching set in 36 s. Its ten WAV files are
sample-for-sample identical to the VM's. onnxruntime's queue on the host (below) wasn't touched.

The host already had an onnxruntime telemetry folder, `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`,
made on 2026-11-08 by another program's onnxruntime 1.31.1, not by this project. The copy of
onnxruntime inside sherpa-onnx (Parakeet's runtime here) doesn't contain the telemetry hostname.

## Licenses, read from the files

- Kokoro-82M: `license: apache-2.0` in the front matter of both model cards (onnx-community's and
  hexgrad's `README.md`).
- kNN-VC code: `LICENSE` in the archive is MIT (Stellenbosch University's MediaLab, 2023) with one
  added condition: you spend 10 seconds thinking about whether software copyright makes sense
  the first time you download it.
- WavLM-Large weights: not read yet. They are Microsoft's WavLM checkpoint as re-hosted by
  kNN-VC's authors; the release would need the license from Microsoft's own artifact before
  telling users to fetch it.
