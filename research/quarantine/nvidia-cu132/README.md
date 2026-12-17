# Check: PyTorch 2.15.0+cu132 and its CUDA libraries, 2026-12-15

For setup's gpu stage on NVIDIA cards (`src/clawed_voice/data/gpu.json`). Download approved by the
author on 2026-12-15 ("Yes, download"), after the 20 files, their sources and the 2.99 GB were laid out.
This machine has no NVIDIA card, so the check covers what the build does when it's installed and
loaded, not what the CUDA runtime does once it starts on a card. That half is a run on an RTX 3090
Ti (see "Not covered").

## What went in

The 20 wheels in `gpu.json`'s `nvidia` list: torch 2.15.0+cu132 from download-r2.pytorch.org, and
from PyPI the 19 packages uv's resolution adds beyond torch's generic dependencies: NVIDIA's CUDA
13.2 runtime, cuBLAS, cuDNN 9.26, cuFFT, cuFile, cuSOLVER, cuSPARSE, cuSPARSELt, NCCL, nvJitLink,
NVRTC, NVSHMEM, NVTX, CUPTI and CCCL, NVIDIA's
`cuda-bindings`, `cuda-pathfinder` and `cuda-toolkit`, and triton 3.9.0. Each fetched with setup's
`fetch` and checked against its pinned SHA-256 and size [1]. Installed the way setup does:
`uv pip install --target <site> --no-deps --offline` under the voice's Python 3.12 (5.1 GB).

Found on the way: the first pins chose `cuda_bindings` and `triton` wheels built for Python 3.11,
because the filter of the script that writes the pins had lost its Python check. Fixed, and
`tests/test_setup_voice.py::test_every_gpu_wheel_is_for_the_voices_python` now fails on such a pin.

## Static scan [2]

`tools/quarantine/nvidia-cu132/scan.sh`: `strings` over all 112 shared libraries for URLs and
telemetry-like words, and the Python code outside torch for network modules. Details in
`report-2026-12-15.txt`.

- **Hosts**: 34, all in links to source, docs, papers, bug trackers or license texts (github.com,
  gcc.gnu.org, pytorch.org, docs.nvidia.com, arxiv.org, llvm.org...). NVIDIA's internal hosts
  (nvbugs, jirasw, p4sw-swarm, gitlab-master) appear only as links in cuDNN's kernel notes.
- **Words**: "telemetry" only in NVML's NvLink telemetry API (reads the card's own link counters);
  triton's "usage statistics" and "CrashReporter" are LLVM's linker help text and its local
  crash printout.
- **nvJitLink** carries an HTTP client template (`http://%s`, POST, keep-alive) and imports
  `connect`, `getaddrinfo` and `socket`: it has OpenSSL compiled in (its OCSP and CMP routines are
  there), and that's OpenSSL's network code. No host is built in besides license and bug links.
- **Python**: one file outside torch names a network module, triton's
  `experimental/gsan/symmetric_memory.py`, which passes file descriptors over a Unix socket between
  local processes.

## Sealed run [1]

`tools/quarantine/sealed_run.sh` with `tools/quarantine/nvidia-cu132/workload.py`: imports torch from
the site as voxd would, asks for the GPU (none), reads cuDNN's version, sums on the CPU, imports
triton and NVIDIA's Python packages, and loads every shared library the NVIDIA wheels and triton
ship (61 of 67; the other 6 are a header file and five NVSHMEM multi-machine transports needing MPI,
PMIx, OpenSHMEM, libfabric or UCX).

- 0 packets to any address, 0 DNS names asked.
- 841 files written, every one Python bytecode in the site's `__pycache__` folders.
- Negative control the same day: `sealed-control/probe.py` showed its lookup, all three
  destinations (3 dropped off the machine) and its files.

## Not covered

Anything the CUDA runtime does after `cuInit` on a real card, in a sealed run. The ROCm build's
host half covered that on the RX 6800 XT. Setup ran on an RTX 3090 Ti on 2026-12-16 and worked,
but not in a sealed run; voxd itself runs there with no network (`PrivateNetwork=yes`, Unix sockets
only), so the runtime has nowhere to send to while voxd uses it.

## Licenses

Nothing here ships: setup downloads these on the machine it sets up. Read from each package's METADATA
in the installed site [2]: torch `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND
BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib` (its bundled parts; its own LICENSE is the BSD-style
"From PyTorch" text), triton `MIT`, `cuda-bindings` and `cuda-pathfinder` `Apache-2.0`, and NVIDIA's
libraries (cuBLAS, cuDNN and the rest) `LicenseRef-NVIDIA-Proprietary`, NVIDIA's own terms, which
whoever installs them accepts, as with any install of PyTorch's CUDA build.
