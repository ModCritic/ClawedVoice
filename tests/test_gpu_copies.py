"""Copies between the CPU and the GPU never let the GPU read or write pageable memory in place.

On 2026-12-03 voxd died loading the voice: the GPU's copy engine (SDMA0) faulted reading a 48 MiB
malloc'd region on the host while a tensor moved to the GPU, and the ROCm runtime aborted the
process. HIP copies a pageable tensor over 1 MiB by locking its pages and letting the copy engine
read them in place; neural.GPU_ENV turns that off. With AMD_LOG_LEVEL=4 the runtime logs each lock
as "Locking to pool ..., hostMem = <address>", so the check counts those lines.

Needs the ROCm bundle and /dev/kfd; skipped without them. Runs the bundle's Python with no network
(unshare), as everything from the quarantined bundles does on the host.
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(REPO, "src")
ROCM = os.path.expanduser("~/.local/share/clawed-voice/quarantine/rocm-torch")
PYTHON = os.path.join(ROCM, "python", "bin", "python3")
UNIT = os.path.join(SRC, "clawed_voice", "service", "units", "clawed-voice.service")

sys.path.insert(0, SRC)
from clawed_voice import neural  # noqa: E402

PROBE = r"""
import os, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
if sys.argv[3] == "voxd":
    from clawed_voice import neural
    neural.gpu_env()
else:
    os.environ.setdefault("HSA_TOOLS_DISABLE_REGISTER", "1")
import torch
torch.ones(1, device="cuda").sum().item()
for mb in (4, 48):
    t = torch.arange(mb * 2**20 // 4, dtype=torch.float32)
    d = t.to("cuda")
    back = d.cpu()
    torch.cuda.synchronize()
    assert torch.equal(back, t), mb
print("ok", flush=True)
"""

gpu = pytest.mark.skipif(not (os.access(PYTHON, os.X_OK) and os.access("/dev/kfd", os.R_OK | os.W_OK)
                              and shutil.which("unshare")), reason="needs the ROCm bundle and /dev/kfd")


def locks(env_from):
    """Runs the probe; returns how many in-place locks the runtime logged."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPU_", "HSA_", "AMD_LOG"))}
    env["AMD_LOG_LEVEL"] = "4"
    r = subprocess.run(["unshare", "--map-current-user", "--net", PYTHON, "-I", "-W", "ignore", "-c", PROBE,
                        os.path.join(ROCM, "site"), SRC, env_from],
                       env=env, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]
    return len(re.findall(r"Locking to pool", r.stderr))


@gpu
def test_no_copy_locks_pageable_memory_with_voxd_s_environment():
    assert locks("voxd") == 0


@gpu
def test_control_without_it_the_runtime_locks_pages_in_place():
    # 4 MiB and 48 MiB each way: one lock per 32 MiB piece, so at least 4 (6 on ROCm 7.14.1)
    assert locks("plain") >= 4


def unit_env(text):
    """Environment= values in a unit file's text."""
    return dict(m.groups() for m in re.finditer(r"^Environment=([A-Z_]+)=(\S+)$", text, re.M))


def test_the_unit_sets_what_neural_sets():
    env = unit_env(open(UNIT).read())
    voxd_py = open(os.path.join(SRC, "clawed_voice", "service", "voxd.py")).read()
    for key, value in neural.GPU_ENV.items():
        assert env.get(key) == value, key
        assert f'os.environ.setdefault("{key}", "{value}")' in voxd_py, key
    # the control: a unit without the line fails the same check
    assert unit_env("[Service]\nEnvironment=HSA_TOOLS_DISABLE_REGISTER=1\n").get("GPU_PINNED_MIN_XFER_SIZE") is None


def test_gpu_env_keeps_values_already_set():
    env = {"GPU_PINNED_MIN_XFER_SIZE": "7"}
    neural.gpu_env(env)
    assert env == {"GPU_PINNED_MIN_XFER_SIZE": "7", "HSA_TOOLS_DISABLE_REGISTER": "1"}
    empty = {}
    neural.gpu_env(empty)
    assert empty == neural.GPU_ENV                 # the control: nothing set, everything added
