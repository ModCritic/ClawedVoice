"""What the NVIDIA build does when it loads, for a sealed run on a machine with no NVIDIA card.

Usage: <voice's python> -I workload.py <site>   (site: setup's gpu-site, built from data/gpu.json)
Imports torch from the site the way voxd does, asks for the GPU (there is none here, so the CUDA
runtime is never initialized; that half waits for a machine with the card), does a CPU sum, imports
triton and NVIDIA's Python packages, and loads every shared library the NVIDIA wheels ship, which
runs their load-time code. Prints what each step gave; never stops at a failure.
"""
import ctypes
import glob
import importlib
import os
import sys

site = sys.argv[1]
sys.path.insert(0, site)


def step(what, fn):
    try:
        print(f"{what}: {fn()}", flush=True)
    except BaseException as e:            # a missing driver is expected here; keep going
        print(f"{what}: {type(e).__name__}: {str(e)[:160]}", flush=True)


import torch  # noqa: E402

print("torch", torch.__version__, "from", os.path.dirname(torch.__file__), flush=True)
step("cuda available", torch.cuda.is_available)
step("cudnn version", torch.backends.cudnn.version)
step("CPU sum of 8 x 2", lambda: float((torch.ones(8) * 2).sum()))
for name in ("triton", "cuda.bindings.runtime", "cuda.bindings.driver", "cuda.pathfinder"):
    step("import " + name, lambda n=name: importlib.import_module(n).__name__)
libs = sorted(glob.glob(os.path.join(site, "nvidia", "**", "*.so*"), recursive=True)
              + glob.glob(os.path.join(site, "triton", "**", "*.so*"), recursive=True))
loaded = 0
for lib in libs:
    try:
        ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        loaded += 1
    except OSError as e:
        print("not loaded:", os.path.relpath(lib, site), str(e)[:120], flush=True)
print(f"loaded {loaded} of {len(libs)} shared libraries", flush=True)
