# Quarantine: Parakeet TDT 0.6B v2 (int8) under sherpa-onnx 2.0.1, 2026-11-20

**Passed.** The bundle (`tools/quarantine/parakeet/build_bundle.sh`): a portable CPython 3.12.14
from uv, sherpa-onnx 2.0.1 and sherpa-onnx-core 2.0.1 (both Apache-2.0) with numpy 2.5.5 installed
beside it on the host, and the model's three ONNX files plus its own sample clip. Nothing was
installed inside the VM.

Static checks before the run:
- The model files are ONNX, which holds data only; nothing in them runs when loaded.
- sherpa-onnx's Python code has no network calls; its only system call is a terminal `clear` in
  `display.py`.

The run, through `netwatch.py` on `fedora-45`, 3 boots, 2 runs each, 180 s idle
baseline per boot. Each run loaded the model, transcribed the sample clip, and stayed loaded
about 12.5 minutes, transcribing it again every 2 minutes (about 75 minutes loaded in all).

| Check | Result, every run |
|---|---|
| Packets sent as the test user (firewall count) | 0 (and 0 logged on every boot) |
| strace network calls naming any address | 0 |
| Files written outside the bundle | 0 |
| Exit status | 0; same transcript every pass |

**Correction, 2026-11-27:** the file check above ran `find / -xdev`, which on the Fedora test VM never looked in the home folder (its own btrfs subvolume) or `/tmp` (tmpfs). The Kokoro probe showed it missing canary files in both (`research/quarantine/kokoro-knnvc/README.md`). So the 0 above covers only the root and `/var`; writes to `~/.cache`, `~/.config` or `/tmp` would not have shown. The network results are unaffected. The check is fixed in `tools/quarantine/run_workload.sh`; this model hasn't been rerun with it.

netwatch counted 8 "network calls" per run, none naming an address family. They are strace's
thread-exit and child-signal lines, which go into the same file; no socket, connect or send
appears in any of the six traces.

The VM's own traffic (Fedora's mirrors and `dnf install strace` on the first boot, DNS, NTP) shows
in the idle baselines and in the whole-VM lists, separate from the program's.

`report-2026-11-20.txt` is netwatch's report with the raw strace lines left out; the full run is in
`runs/netwatch-2026-11-20-2213/`.
