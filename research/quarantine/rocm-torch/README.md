# Quarantine: PyTorch 2.15.0+rocm7.14 with ROCm 7.14.1 for gfx1030, 2026-11-29/30

For rendering the picked voice on the RX 6800 XT (Navi 21, gfx1030) instead of the CPU. Downloads
approved by the author on 2026-11-29 ("Yes, download"), after the four files, their sources, sizes
and licenses were laid out, including the LGPL system libraries inside the core wheel.

**VM half passed, 2026-11-30**: netwatch on fedora-45, 3 boots, 2 runs each, 6 GiB VM (`runs/netwatch-2026-11-29-2353/`): 0 packets as the test user, 0 network calls naming an address, only netwatch's strace log written outside the bundle, 0 TLS hellos and no DNS names but the VM's own (fedoraproject.org, its reverse lookups, a DNSSEC probe) during runs. The ROCm build's CPU path was bit-identical to the CPU build on every phrase and line in all 6 runs. **Host half passed, 2026-11-30**: the GPU runs inside `tools/quarantine/sealed_run.sh` sent no packet to any address and looked up no name; every file they wrote is a local cache (below).

## What went in

`tools/quarantine/rocm-torch/build_bundle.sh`: the Kokoro bundle's Python 3.12 and packages (numpy,
safetensors and the rest, already through the quarantine), by hard link, without its CPU torch and
without onnxruntime; in their place the four wheels below, unpacked, the device wheel over the
libraries wheel as pip would. No pip ran: each wheel was unpacked with `zipfile` into its own empty
folder and every file checked against the wheel's RECORD (0 mismatches in all four).

| File | Bytes | SHA-256 | From (fetched 2026-11-29) |
|---|---|---|---|
| `torch-2.15.0+rocm7.14-cp312-cp312-manylinux_2_28_x86_64.whl` | 1,732,070,547 | `d02cdcaa6b4abd061b3a922dc2962d2adbd81b24df19555f9bc443a59876bfe5` (matches download.pytorch.org's index) | download-r2.pytorch.org/whl/rocm7.14/ |
| `rocm_sdk_core-7.14.1-py3-none-linux_x86_64.whl` | 414,575,399 | `da1f9c960a55a64c3134004ba1346d2424090cc3e2336ccfec94e9f62169cf85` | repo.amd.com/rocm/whl-multi-arch/ |
| `rocm_sdk_libraries-7.14.1-py3-none-linux_x86_64.whl` | 142,984,638 | `dfe9ed137a53d4725b2e280662f3a240fe961dce4f3ad0b977e44a74b5ba6f68` | same |
| `rocm_sdk_device_gfx1030-7.14.1-py3-none-linux_x86_64.whl` | 480,723,285 | `def360fc3f5e87ffc709f90556ca518ce16e0bb216ea9b1b02dda8548b0c5fef` | same |

AMD's index publishes no hashes, so for its three files the RECORD check proves the archives are
whole, not who made them; HTTPS from repo.amd.com is the only origin check. Left out: `triton-rocm`
(400 MB, only for `torch.compile`, which nothing here uses) and the other 24 GPUs' device wheels
that the torch wheel's `rocm[device-all]` asks for.

Why this build: torch 2.15.0 is the bundle's version, and its ROCm builds on pytorch.org are
`+rocm7.14` and `+rocm10.0` (no `+rocm7.2` past 2.14.1); AMD's own split per-GPU torch wheels stop at
2.13. The ROCm wheel is built from the same commit as the bundle's CPU build
(`git_version` `d0f2af8b66b20da4baa50644c0cd3f887a2eae2e` in both `torch/version.py`) [2]. TheRock's
`SUPPORTED_GPUS.md` lists gfx1030 as release-ready on Linux, and its `RELEASES.md` maps the RX 6800 XT
to `device-gfx1030` [3, github.com/ROCm/TheRock, main, read 2026-11-29]. The host's own ROCm 7.2.4
(`/opt/rocm`, only the HSA runtime) isn't used: torch's libraries find the wheel's copies by RPATH
(`$ORIGIN/../../_rocm_sdk_core/lib:...`, `readelf -d libc10_hip.so`) [2].

## Static checks

- GPU code for this card: `libtorch_hip.so`'s fat binary is 1,252 zstd-compressed offload bundles;
  230 of them carry gfx1030 code objects, the other 1,022 only gfx942 and gfx950 (MI300/MI350)
  [1, read as bytes with a small parser; nothing ran].
- Network endpoints in the binaries: every URL in every ELF file of the four trees is a
  documentation or error-message link (github.com, llvm.org, pytorch.org and the like); no
  collector hosts [1, `strings`-style scan of 62 hosts].
- Telemetry words: "telemetry" in `libamd_smi.so` and `librccl.so` names GPU and CPU hardware
  sensor data read from firmware (`amdsmi_get_fabric_telemetry_data`, "firmware returned no data
  for this category"), and in `libLLVM.so` LLVM's tool telemetry framework; "breakpad" in LLVM is its
  symbol-file format; "otlp" in `libtorch_hip.so` was random bytes [1].
- Python: of torch's Python files, only `torch/version.py` and three `torch._inductor` code
  generators differ from the CPU build that passed the quarantine; none is new [1, file hashes].
  The network-capable Python (`torch.hub`, `torch.distributed`'s rendezvous) is the same code and
  runs only when called. ROCm's own Python (`rocpd`, the profiler's database tools) isn't imported.

## Licenses

Read from the wheels [2]: PyTorch's BSD-3-Clause `LICENSE` (its METADATA lists only Apache-2.0,
BSD, BSL-1.0, ISC, MIT and Zlib for the third-party parts); ROCr (HSA runtime) NCSA; comgr
Apache-2.0 with LLVM exception; amd_smi, aqlprofile and rocprofiler-register MIT. The libraries and
device wheels carry no license files; MIOpen, rocBLAS, hipBLASLt, rocFFT, rocRAND and rocSPARSE are
MIT and rocSOLVER BSD-2-Clause in their repositories [3, unverified against these exact builds].
The core wheel bundles system libraries (`rocm_sysdeps`), among them GMP, MPFR, libnuma, libnl and
elfutils, which are LGPL; voxd would load some at runtime. None of it ships: the bundle lives only in
`~/.local/share/clawed-voice/quarantine/rocm-torch/`, and the repository gains only the device
setting.

## The run (VM)

`netwatch.py` on `fedora-45`, 3 boots, 2 runs each, 180 s idle baseline per boot, 6 GiB VM,
command `sh run_workload.sh workload.py` (`report-2026-11-30.txt` is netwatch's report without the raw
strace lines; the full run is in `runs/netwatch-2026-11-29-2353/`).
The workload (`tools/quarantine/rocm-torch/workload.py`) imports torch, asks for the GPU (none in the
VM: "No CUDA GPUs are available"; MIOpen 3.5.2 loads), renders the five script lines' 10 phrases with
Kokoro and the lines with kNN-VC against her 114 DLC lines on the CPU, compares them with the CPU
build's reference renders, and stays loaded 13 minutes.

| Check | Result, every run |
|---|---|
| Packets sent as the test user (firewall count) | 0 (and 0 logged on every boot) |
| strace network calls naming any address | 0 (the 8 per run are strace's thread-exit and signal lines) |
| TLS ClientHellos in the capture while a run was going | 0 |
| DNS names in the capture while a run was going | the VM's own: `fedoraproject.org` (NetworkManager's check, in every idle baseline too), reverse lookups of its own addresses, one DNSSEC root-key query |
| DNS names or SNI anywhere in the capture with amd, rocm, pytorch, microsoft, azure, github, huggingface, hf.co, nvidia or meta | 0 |
| Files written outside the bundle | 1: netwatch's own strace log in `/tmp` |
| Exit status | 0; the ROCm build's CPU renders bit-identical to the CPU build's, all 15 |

The workload's check can fail: against its own reference the CPU build passed (exit 0), and with one
phrase of the reference altered it failed and named that phrase (exit 1) [1].

## On the host

The VM has no GPU, so the HIP runtime with a device, kernel loading and runtime compilation ran only
on the host, inside `tools/quarantine/sealed_run.sh` (new for this: only loopback and a dummy default
route, nftables recording every destination, a logging DNS stand-in, private layers over the home
folder, `/tmp`, `/var/tmp`, `/dev/shm` and the runtime folder; its negative control is
`tools/quarantine/sealed-control/`). Three runs: the workload with the GPU, and a local GPU timing script twice.

| Check | Result, all three |
|---|---|
| Destinations of TCP or UDP packets | none |
| DNS names asked | none |
| Other packets | only the kernel's own IPv6 router solicitations on the dummy card (56 bytes each; `sleep 15` makes them too) |
| Files written | caches: `~/.cache/comgr/` (211 files, 173 MB, with MIOpen on), `~/.cache/miopen/`, `~/.config/miopen/`, `/tmp/miopen-lockfiles/`, `~/.cache/torch/kernels/` (3 kernels); Python bytecode in the bundle; the workload's own outputs |

One slip: a 3-second probe (`torch.ones(8, device="cuda") * 2` and two idle seconds) ran once outside
any network namespace on 2026-11-30, against the plan; nothing watched it. Every watched run, in the VM
and sealed on the host, sent nothing.
