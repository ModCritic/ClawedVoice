"""setup_voice.py: it finds Portal 2 where Steam keeps it, and her set leaves out the listed lines.
Each check has a negative control."""
import json
import pathlib
import os
import re
import shutil
import subprocess
import sys
import wave

import numpy as np
import pytest

from clawed_voice import setup_voice as sv


def fake_game(lib):
    game = lib / "steamapps" / "common" / "Portal 2"
    (game / "portal2").mkdir(parents=True)
    (game / "portal2" / "pak01_dir.vpk").write_bytes(b"vpk")
    return game


def test_finds_portal2_in_the_steam_root(tmp_path):
    root = tmp_path / "Steam"
    root.mkdir()
    assert sv.find_portal2([str(root)]) is None  # negative control: no game, nothing found
    game = fake_game(root)
    assert sv.find_portal2([str(root)]) == str(game)


def test_a_folder_without_the_archive_is_not_portal2(tmp_path):
    root = tmp_path / "Steam"
    (root / "steamapps" / "common" / "Portal 2").mkdir(parents=True)
    assert sv.find_portal2([str(root)]) is None


def test_finds_portal2_in_a_library_libraryfolders_names(tmp_path):
    root = tmp_path / "Steam"
    (root / "steamapps").mkdir(parents=True)
    other = tmp_path / "games" / "SteamLibrary"
    game = fake_game(other)
    vdf = root / "steamapps" / "libraryfolders.vdf"
    vdf.write_text('"libraryfolders"\n{\n\t"0"\n\t{\n\t\t"path"\t\t"%s"\n\t}\n\t"1"\n\t{\n\t\t"path"\t\t"%s"\n\t}\n}\n'
                   % (root, other))
    assert sv.find_portal2([str(root)]) == str(game)
    vdf.write_text('"libraryfolders"\n{\n}\n')  # negative control: the library isn't named
    assert sv.find_portal2([str(root)]) is None


def write_tone(path, rate=44100, seconds=0.2):
    t = np.arange(int(rate * seconds)) / rate
    x = (np.sin(2 * np.pi * 220 * t) * 8000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.repeat(x, 2).tobytes())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_her_set_is_16k_mono_and_leaves_out_the_listed_lines(tmp_path, monkeypatch):
    src = tmp_path / "source" / "wav" / "portal2"
    src.mkdir(parents=True)
    for name in ("kept01.wav", "taunt_laugh01.wav"):
        write_tone(src / name)
    listed = tmp_path / "left_out.txt"
    listed.write_text("# comment\nportal2/taunt_laugh01.wav\n")
    monkeypatch.setattr(sv, "LEFT_OUT", str(listed))
    assert sv.her(str(tmp_path)) == 1
    out = tmp_path / "knnvc-ref" / "portal2"
    assert sorted(os.listdir(out)) == ["kept01.wav"]
    with wave.open(str(out / "kept01.wav")) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    listed.write_text("# nothing left out\n")  # negative control: unlisted, it's converted too
    assert sv.her(str(tmp_path)) == 2
    assert sorted(os.listdir(out)) == ["kept01.wav", "taunt_laugh01.wav"]


def test_the_shipped_list_holds_names_only():
    names = sv.left_out()
    assert len(names) == 53
    assert all(re.fullmatch(r"portal2(_dlc1)?/[a-z0-9_]+\.wav", n) for n in names)



def test_a_download_with_the_right_hash_is_kept(tmp_path):
    src = tmp_path / "model.bin"
    src.write_bytes(b"weights")
    good = __import__("hashlib").sha256(b"weights").hexdigest()
    dest = tmp_path / "out" / "model.bin"
    assert sv.fetch(src.as_uri(), str(dest), good, 7) is True
    assert dest.read_bytes() == b"weights"
    assert sv.fetch(src.as_uri(), str(dest), good, 7) is False  # already there: not fetched again


def test_a_download_with_the_wrong_hash_is_refused_and_deleted(tmp_path):
    src = tmp_path / "model.bin"
    src.write_bytes(b"tampered")
    dest = tmp_path / "out" / "model.bin"
    with pytest.raises(SystemExit):
        sv.fetch(src.as_uri(), str(dest), "0" * 64)
    assert not dest.exists() and not (tmp_path / "out" / "model.bin.part").exists()
    with pytest.raises(SystemExit):  # a wrong size is refused too
        sv.fetch(src.as_uri(), str(dest), None, 3)


def test_an_archive_gives_only_its_listed_members(tmp_path):
    import hashlib
    import io
    import tarfile
    arc = tmp_path / "models.tar.bz2"
    with tarfile.open(arc, "w:bz2") as t:
        for name, data in (("pack/model.onnx", b"onnx"), ("pack/extra.sh", b"rm -rf ~"), ("../escape.txt", b"x")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    out = tmp_path / "out"
    sv.unpack(str(arc), str(out), {"pack/model.onnx": hashlib.sha256(b"onnx").hexdigest()})
    assert sorted(os.listdir(out)) == ["model.onnx"]
    assert not (tmp_path / "escape.txt").exists()
    with pytest.raises(SystemExit):  # negative control: a member whose hash is wrong is refused
        sv.unpack(str(arc), str(tmp_path / "out2"), {"pack/model.onnx": "0" * 64})
    assert not (tmp_path / "out2" / "model.onnx").exists()


def test_the_shipped_download_list_pins_every_file():
    import json
    plan = json.load(open(sv.DOWNLOADS))
    urls = [f["url"] for f in plan["files"]]
    assert all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for f in plan["files"])
    # every file from a repository names a commit, never a branch
    assert not [u for u in urls if re.search(r"/(main|master)/", u)]
    assert all(re.fullmatch(r"[0-9a-f]{64}", s) for a in plan["archives"] for s in a["members"].values())


def test_the_voice_python_gets_exact_versions():
    cmds = sv.env_commands("/r")
    assert cmds[0][:4] == ["uv", "venv", "--python", "3.12"]
    pkgs = [a for a in cmds[1] if "==" in a]
    assert pkgs == sv.PACKAGES and all(re.fullmatch(r"[a-z-]+==[0-9.]+(\+cpu)?", p) for p in pkgs)
    assert "torch==2.15.0+cpu" in pkgs


def test_the_conversion_runs_with_no_network():
    cmd = sv.convert_command("/r")
    assert cmd[:3] == ["unshare", "--map-current-user", "--net"]
    assert cmd[3] == "/r/venv/bin/python" and cmd[4] == "-I"


def test_features_needs_her_set_first(tmp_path):
    with pytest.raises(SystemExit, match="her set"):
        sv.features(str(tmp_path))


def test_the_song_files_are_checked(tmp_path, monkeypatch):
    src = tmp_path / "rel"
    src.mkdir()
    import hashlib
    for name in sv.SONG:
        (src / name).write_bytes(name.encode())
    monkeypatch.setattr(sv, "SONG", {n: hashlib.sha256(n.encode()).hexdigest() for n in sv.SONG})
    monkeypatch.setenv("CLAWED_VOICE_SONG_BASE", src.as_uri() + "/")
    sv.song(str(tmp_path / "root"))
    assert sorted(os.listdir(tmp_path / "root" / "models" / "song")) == sorted(sv.SONG)
    (src / "song16.wav").write_bytes(b"other")  # negative control: a changed file is refused
    os.remove(tmp_path / "root" / "models" / "song" / "song16.wav")
    with pytest.raises(SystemExit):
        sv.song(str(tmp_path / "root"))


def _fake_root(tmp_path):
    root = tmp_path / "root"
    py = root / "app" / "python" / "bin" / "python3"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    (root / "voice.json").write_text(json.dumps({"kokoro": {"bundle": str(root / "app")}}))
    return root, py


def test_the_service_runs_from_setups_config(tmp_path):
    root, py = _fake_root(tmp_path)
    calls = []
    sv.service(str(root), run=lambda cmd, **kw: calls.append((cmd, kw)))
    (cmd, kw), = calls
    assert cmd[2:] == [sv.INSTALL, "--python", str(py)]
    assert kw["env"]["CLAWED_VOICE_CONFIG"] == str(root / "voice.json")
    # negative control: without layout's voice.json the stage stops before touching systemd
    (root / "voice.json").unlink()
    with pytest.raises(SystemExit):
        sv.service(str(root), run=lambda cmd, **kw: calls.append(cmd))
    assert len(calls) == 1


def test_install_writes_units_naming_the_config(tmp_path):
    # install.py for real, with a home of its own and a systemctl that only records its arguments
    root, py = _fake_root(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "systemctl").write_text(f"#!/bin/sh\necho \"$@\" >> {tmp_path}/systemctl.log\n")
    (bin_dir / "systemctl").chmod(0o755)
    env = dict(os.environ, HOME=str(tmp_path), PATH=f"{bin_dir}:{os.environ['PATH']}",
               CLAWED_VOICE_CONFIG=str(root / "voice.json"))
    subprocess.run([sys.executable, "-I", sv.INSTALL, "--python", str(py)], env=env, check=True,
                   capture_output=True)
    unit = (tmp_path / ".config" / "systemd" / "user" / "clawed-voice.service").read_text()
    assert f'Environment="CLAWED_VOICE_CONFIG={root / "voice.json"}"' in unit
    assert f'ExecStart="{py}"' in unit
    assert "@" not in unit.replace("@.service", "")    # every placeholder filled
    assert "enable --now clawed-voice.socket" in (tmp_path / "systemctl.log").read_text()


def _runner(get_code, get_out, calls):
    def run(cmd, **kw):
        calls.append(cmd)
        if cmd[1:3] == ["mcp", "get"]:
            return subprocess.CompletedProcess(cmd, get_code, get_out, "")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def test_mcp_registers_the_voice_server_once(monkeypatch):
    monkeypatch.setattr(sv.shutil, "which", lambda name: "/usr/bin/claude")
    calls = []
    sv.mcp(run=_runner(1, 'No MCP server named "voice".', calls))
    assert calls[-1] == sv.mcp_command()
    # already there: nothing added
    calls.clear()
    sv.mcp(run=_runner(0, f"voice:\n  Args: -I {sv.SHIM}\n", calls))
    assert calls == [["claude", "mcp", "get", "voice"]]
    # negative control: someone else's `voice` server is left alone, and the stage stops
    calls.clear()
    with pytest.raises(SystemExit):
        sv.mcp(run=_runner(0, "voice:\n  Args: /elsewhere/server.py\n", calls))
    assert calls == [["claude", "mcp", "get", "voice"]]


def _sysfs(tmp_path, vendor, gfx_versions):
    drm, kfd = tmp_path / "drm", tmp_path / "kfd"
    (drm / "card0" / "device").mkdir(parents=True)
    (drm / "card0" / "device" / "vendor").write_text(vendor + "\n")
    (drm / "renderD128").mkdir()                                     # no device/vendor: skipped
    for i, v in enumerate(gfx_versions):
        (kfd / str(i)).mkdir(parents=True)
        (kfd / str(i) / "properties").write_text(f"cpu_cores_count 0\ngfx_target_version {v}\n")
    return str(drm), str(kfd)


def test_the_gpu_is_found_from_sysfs(tmp_path):
    # node 0 is the CPU (version 0), node 1 the card; 100300 is what this machine's RX 6800 XT reports
    assert sv.detect_gpu(*_sysfs(tmp_path / "a", "0x1002", [0, 100300])) == {"vendor": "amd", "gfx": "gfx1030"}
    assert sv.detect_gpu(*_sysfs(tmp_path / "b", "0x1002", [0, 90010]))["gfx"] == "gfx90a"
    assert sv.detect_gpu(*_sysfs(tmp_path / "c", "0x10de", [])) == {"vendor": "nvidia", "gfx": None}
    # negative control: an Intel card isn't one the voice can use
    assert sv.detect_gpu(*_sysfs(tmp_path / "d", "0x8086", [])) == {"vendor": None, "gfx": None}
    assert sv.detect_gpu(str(tmp_path / "none"), str(tmp_path / "none")) == {"vendor": None, "gfx": None}


def test_the_extraction_runs_under_the_voices_python(tmp_path, monkeypatch):
    # A fresh machine's Python has no `vpk`, so the extractor runs under <root>/venv's, built first.
    assert sv.STAGES.index("env") < sv.STAGES.index("extract")
    calls = []
    monkeypatch.setattr(sv.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    root = tmp_path / "root"
    with pytest.raises(SystemExit):                                  # no voice Python yet: stop
        sv.extract("/game", str(root))
    assert calls == []
    py = pathlib.Path(sv.venv_python(str(root)))
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    sv.extract("/game", str(root))
    assert calls == [[str(py), "-I", sv.EXTRACT, "/game", str(root / "source")]]


def test_the_gpu_files_match_the_card():
    nvidia, why = sv.gpu_files({"vendor": "nvidia", "gfx": None})
    assert why is None and any(f["file"].startswith("torch-2.15.0+cu132") for f in nvidia)
    amd, _ = sv.gpu_files({"vendor": "amd", "gfx": "gfx1030"})
    assert [f["file"].split("-")[0] for f in amd] == ["torch", "rocm_sdk_core", "rocm_sdk_libraries",
                                                      "rocm_sdk_device_gfx1030"]
    assert all(f["sha256"] for f in amd)                             # gfx1030's are hash-pinned
    assert all(f["size"] > 0 and f["url"].startswith("https://") for f in nvidia + amd)
    # negative controls: a chip AMD has no package for, and no card at all
    assert sv.gpu_files({"vendor": "amd", "gfx": "gfx9999"})[0] is None
    assert sv.gpu_files({"vendor": None, "gfx": None})[0] is None


def _gpu_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir(parents=True)
    (root / "voice.json").write_text(json.dumps({"kokoro": {}}))
    return root


def test_the_gpu_stage_installs_only_what_works(tmp_path, monkeypatch):
    fetched = []
    monkeypatch.setattr(sv, "fetch", lambda url, dest, sha, size: fetched.append(dest) or True)
    amd = lambda: {"vendor": "amd", "gfx": "gfx1030"}

    def run(ok):
        def go(cmd, **kw):
            if cmd[:3] == ["uv", "pip", "install"]:
                os.makedirs(os.path.join(cmd[cmd.index("--target") + 1], "torch"))
                return subprocess.CompletedProcess(cmd, 0)
            return subprocess.CompletedProcess(cmd, 0 if ok else 1, "2.15.0+rocm7.14 AMD Radeon", "AssertionError: torch sees no GPU")
        return go

    root = _gpu_root(tmp_path)
    assert sv.gpu(str(root), install=False, detect=amd, run=run(True)) is False and fetched == []   # asks first
    assert sv.gpu(str(root), install=True, detect=amd, run=run(True)) is True
    assert len(fetched) == 4 and (root / "gpu-site" / "torch").is_dir()
    assert json.loads((root / "voice.json").read_text())["gpu_site"] == str(root / "gpu-site")
    assert not (root / "downloads" / "gpu").exists()                # the wheels go once it works
    fetched.clear()
    assert sv.gpu(str(root), install=True, detect=amd, run=run(False)) is True and fetched == []  # there already
    # negative control: a build that fails its check on the card is thrown away, and the voice stays on the CPU
    root2 = _gpu_root(tmp_path / "b")
    assert sv.gpu(str(root2), install=True, detect=amd, run=run(False)) is False
    assert not (root2 / "gpu-site").exists() and not (root2 / "gpu-site.new").exists()
    assert "gpu_site" not in json.loads((root2 / "voice.json").read_text())


FOR_PY312 = re.compile(r"-(cp312-cp312|cp312-abi3|py3-none|py2\.py3-none)-")


def test_every_gpu_wheel_is_for_the_voices_python():
    # the pins once picked cuda_bindings built for Python 3.11 (2026-12-15); the voice's is 3.12
    d = json.load(open(sv.GPU))
    files = d["nvidia"]["files"] + d["amd"]["files"] + list(d["amd"]["device"].values())
    assert all(FOR_PY312.search(f["file"]) for f in files)
    assert not FOR_PY312.search("cuda_bindings-13.5.1-cp311-cp311-manylinux_2_28_x86_64.whl")  # the control


def test_a_private_release_comes_through_gh(tmp_path, monkeypatch):
    import hashlib
    import urllib.error
    monkeypatch.setattr(sv, "SONG", {n: hashlib.sha256(n.encode()).hexdigest() for n in sv.SONG})

    def private(url, dest, sha=None, size=None):
        if os.path.exists(dest) and sv.sha256(dest) == sha:
            return False
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    monkeypatch.setattr(sv, "fetch", private)
    monkeypatch.setattr(sv.shutil, "which", lambda name: "/usr/bin/gh")
    asked = []

    def gh(content):
        def run(cmd, **kw):
            asked.append(cmd)
            folder = cmd[cmd.index("-D") + 1]
            os.makedirs(folder, exist_ok=True)
            name = cmd[cmd.index("-p") + 1]
            with open(os.path.join(folder, name), "wb") as f:
                f.write(content(name))
            return subprocess.CompletedProcess(cmd, 0)
        return run

    root = tmp_path / "root"
    sv.song(str(root), run=gh(lambda n: n.encode()))
    assert sorted(os.listdir(root / "models" / "song")) == sorted(sv.SONG)
    assert asked[0][:3] == ["gh", "release", "download"] and "song-files-1" in asked[0]
    # negative control: a file gh hands back that doesn't match its hash is refused, and not kept
    os.remove(root / "models" / "song" / "song16.wav")
    with pytest.raises(SystemExit):
        sv.song(str(root), run=gh(lambda n: b"other"))
    assert not (root / "models" / "song" / "song16.wav").exists()
    # and with no gh, setup stops and says to log in
    monkeypatch.setattr(sv.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="gh auth login"):
        sv.song(str(root), run=gh(lambda n: n.encode()))
