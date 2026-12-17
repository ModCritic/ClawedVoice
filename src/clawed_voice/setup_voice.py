"""Set up the voice: find Portal 2, copy GLaDOS's lines out of it, and build her reference set.

Usage: python3 src/clawed_voice/setup_voice.py [--portal2 PATH] [--root DIR] [--only STAGE ...]

Stages, in order; each one skips what's already done:
  env      builds the voice's own Python 3.12 in <root>/venv with uv, exact versions (PACKAGES);
           first, since the extraction runs under it (it needs `vpk`)
  extract  copies her lines and the caption files out of Portal 2's archives into <root>/source
           (research/scripts/extract_glados.py, under the voice's Python)
  her      converts every line not listed in data/her_left_out.txt to 16 kHz mono 16-bit WAV in
           <root>/knnvc-ref, with ffmpeg: the set kNN-VC matches the voice against
  download fetches the models and their code (data/downloads.json, about 2.4 GB) into
           <root>/downloads, each pinned to a commit and checked against its SHA-256
  convert  turns the three pickled checkpoints into safetensors in <root>/models, under that
           Python with no network (setup_convert.py)
  features WavLM's features of her set, cached in <root>/knnvc-ref (setup_features.py), the same
           way: kNN-VC's code copied to <root>/app/knnvc first
  song     fetches the "Am I?" vocal, its 7-semitone-down copy and EQ curve from this repo's
           release song-files-1 into <root>/models/song, checked against SONG's SHA-256
  lts      trains the letter-to-sound model for words CMUdict lacks (lts.py), into <root>/lts.npz
  layout   gives <root>/app the shape voxd expects (links to setup's files) and writes
           <root>/voice.json naming them; CLAWED_VOICE_CONFIG=<root>/voice.json runs the voice from it
  service  installs voxd's systemd user units (service/install.py) running <root>/app's Python with
           <root>/voice.json, and enables the socket; voxd starts on the first connection
  mcp      registers this repo's MCP server as `voice` at user scope with `claude mcp add`, unless
           it's already there; a different server by that name stops it
  gpu      says which graphics card setup found (from /sys, no GPU software needed); with --gpu,
           downloads the GPU build of torch for it (data/gpu.json, about 3 GB, pinned) into
           <root>/gpu-site, checks it adds right on the card, and names it in voice.json
The mod is a stage still to come (it waits on how the plugin is published).

<root> is ~/.local/share/clawed-voice unless --root says otherwise. Nothing of Valve's leaves it.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
LEFT_OUT = os.path.join(HERE, "data", "her_left_out.txt")
DOWNLOADS = os.path.join(HERE, "data", "downloads.json")
STAGES = ("env", "extract", "her", "download", "convert", "features", "song", "lts", "layout", "service", "mcp", "gpu")
AGENT = "clawed-voice-setup"
# The voice's Python: the versions the quarantine ran (the Kokoro and Parakeet bundles). torch comes
# from PyTorch's CPU index; the GPU builds are a later stage. Hash-locking them is still to do.
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
# pyworld (MIT, with WORLD's BSD-style code) imports pkg_resources, which setuptools 81 removed.
PACKAGES = ["torch==2.15.0+cpu", "numpy==2.5.5", "safetensors==0.8.0", "sherpa-onnx==2.0.1", "vpk==1.4.0",
            "pyworld==0.3.5", "setuptools==80.10.2"]

# Where Steam keeps its games on Linux: the native package, the old symlinks, Flatpak and Snap
# (from common install layouts; only the first was seen on this machine). Each one's
# steamapps/libraryfolders.vdf can name more libraries, on other drives.
STEAM_ROOTS = (
    "~/.local/share/Steam",
    "~/.steam/steam",
    "~/.steam/root",
    "~/.var/app/com.valvesoftware.Steam/.local/share/Steam",
    "~/snap/steam/common/.local/share/Steam",
)
VPK = os.path.join("portal2", "pak01_dir.vpk")


def libraries(root):
    """A Steam root and every library its libraryfolders.vdf names ("path" lines)."""
    found = [root]
    vdf = os.path.join(root, "steamapps", "libraryfolders.vdf")
    if os.path.exists(vdf):
        with open(vdf, encoding="utf-8", errors="replace") as f:
            for path in re.findall(r'"path"\s+"([^"]+)"', f.read()):
                found.append(path.replace("\\\\", "\\"))
    return found


def find_portal2(roots=STEAM_ROOTS):
    """The first Portal 2 install holding its main voice archive, or None."""
    seen = set()
    for root in roots:
        root = os.path.expanduser(root)
        if not os.path.isdir(root):
            continue
        for lib in libraries(root):
            game = os.path.join(lib, "steamapps", "common", "Portal 2")
            key = os.path.realpath(game)
            if key in seen:
                continue
            seen.add(key)
            if os.path.exists(os.path.join(game, VPK)):
                return game
    return None


def left_out():
    with open(LEFT_OUT, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


EXTRACT = os.path.join(REPO, "research", "scripts", "extract_glados.py")


def extract(game, root, force=False):
    out = os.path.join(root, "source")
    if os.path.exists(os.path.join(out, "extract_manifest.tsv")) and not force:
        print(f"extract: already done in {out}")
        return
    # Under the voice's Python, which has `vpk`; the Python running setup may not (a fresh
    # machine's doesn't).
    if not os.access(venv_python(root), os.X_OK):
        sys.exit("extract: the voice's Python isn't built yet; run the env stage first")
    subprocess.run([venv_python(root), "-I", EXTRACT, game, out], check=True)


def her(root, ffmpeg="ffmpeg"):
    """Her lines minus the left-out ones, as 16 kHz mono 16-bit WAV. Returns how many are there."""
    if shutil.which(ffmpeg) is None:
        sys.exit("her: ffmpeg isn't installed (it converts her lines to 16 kHz); install it and run again")
    src = os.path.join(root, "source", "wav")
    out = os.path.join(root, "knnvc-ref")
    skip = left_out()
    made = kept = 0
    for pack in sorted(os.listdir(src)):
        for name in sorted(os.listdir(os.path.join(src, pack))):
            if not name.endswith(".wav") or f"{pack}/{name}" in skip:
                continue
            dest = os.path.join(out, pack, name)
            kept += 1
            if os.path.exists(dest):
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            part = dest + ".part"
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-i", os.path.join(src, pack, name),
                            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav", part], check=True)
            os.replace(part, dest)
            made += 1
    print(f"her: {kept} lines in {out} ({made} converted now)")
    return kept


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest, sha=None, size=None):
    """url to dest through dest.part, hashed on the way; a wrong size or hash deletes it and stops
    setup. A dest already there with the right hash is left alone."""
    if os.path.exists(dest) and (sha is None or sha256(dest) == sha):
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part, h, got = dest + ".part", hashlib.sha256(), 0
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)
            h.update(block)
            got += len(block)
    problem = (f"{got} bytes, not {size}" if size is not None and got != size
               else f"SHA-256 {h.hexdigest()}, not {sha}" if sha is not None and h.hexdigest() != sha else None)
    if problem:
        os.remove(part)
        sys.exit(f"download: {url} came back wrong ({problem}); nothing kept")
    os.replace(part, dest)
    return True


def unpack(archive, out, members):
    """Only the listed members of a tar archive, as plain files, each checked against its hash."""
    os.makedirs(out, exist_ok=True)
    with tarfile.open(archive) as t:
        for name, sha in members.items():
            info = t.getmember(name)
            if not info.isfile():
                sys.exit(f"download: {name} in {archive} isn't a plain file")
            dest = os.path.join(out, os.path.basename(name))
            with t.extractfile(info) as src, open(dest + ".part", "wb") as f:
                shutil.copyfileobj(src, f)
            if sha256(dest + ".part") != sha:
                os.remove(dest + ".part")
                sys.exit(f"download: {name} in {archive} has the wrong SHA-256; nothing kept")
            os.replace(dest + ".part", dest)


def download(root, listing=DOWNLOADS):
    with open(listing, encoding="utf-8") as f:
        plan = json.load(f)
    base = os.path.join(root, "downloads")
    fetched = 0
    for item in plan["files"]:
        fetched += fetch(item["url"], os.path.join(base, item["dest"]), item["sha256"], item.get("size"))
    for item in plan["archives"]:
        out = os.path.join(base, item["dest"])
        if all(os.path.exists(os.path.join(out, os.path.basename(m))) and sha256(os.path.join(out, os.path.basename(m))) == s
               for m, s in item["members"].items()):
            continue
        archive = os.path.join(base, os.path.basename(item["url"]))
        fetch(item["url"], archive, None, item.get("size"))
        unpack(archive, out, item["members"])
        os.remove(archive)
        fetched += 1
    print(f"download: everything in {base} matches its pinned hash ({fetched} fetched now)")


def venv_python(root):
    return os.path.join(root, "venv", "bin", "python")


def env_commands(root, uv="uv"):
    """The commands that build <root>/venv: Python 3.12, then the pinned packages."""
    venv = os.path.join(root, "venv")
    return [[uv, "venv", "--python", "3.12", venv],
            [uv, "pip", "install", "--python", venv_python(root), "--index-url", TORCH_INDEX,
             "--extra-index-url", "https://pypi.org/simple", "--index-strategy", "unsafe-best-match", *PACKAGES]]


def env(root):
    if shutil.which("uv") is None:
        sys.exit("env: uv isn't installed (it builds the voice's Python); install it and run again")
    if os.path.exists(venv_python(root)):
        print(f"env: {venv_python(root)} is there; installing the pinned packages over it")
        commands = env_commands(root)[1:]
    else:
        commands = env_commands(root)
    for c in commands:
        subprocess.run(c, check=True)
    print("env: the voice's Python is ready")


def convert_command(root):
    """setup_convert.py under the voice's Python, with no network: a user and network namespace
    of its own, as voxd runs."""
    return ["unshare", "--map-current-user", "--net", venv_python(root), "-I",
            os.path.join(HERE, "setup_convert.py"), root]


def convert(root):
    out = os.path.join(root, "models")
    names = ["kokoro/kokoro_v1_0.safetensors", "knnvc/wavlm_large.safetensors",
             "knnvc/wavlm_large_cfg.json", "knnvc/knnvc_prematch_hifigan.safetensors"]
    if all(os.path.exists(os.path.join(out, n)) for n in names):
        print(f"convert: already done in {out}")
        return
    subprocess.run(convert_command(root), check=True)


def features(root):
    ref = os.path.join(root, "knnvc-ref")
    if not os.path.isdir(ref) or not any(f.endswith(".wav") for _, _, fs in os.walk(ref) for f in fs):
        sys.exit(f"features: her set isn't in {ref}; run the extract and her stages first")
    app = os.path.join(root, "app", "knnvc")
    if os.path.isdir(app):
        shutil.rmtree(app)
    shutil.copytree(os.path.join(root, "downloads", "knnvc", "code"), app)
    subprocess.run(["unshare", "--map-current-user", "--net", venv_python(root), "-I",
                    os.path.join(HERE, "setup_features.py"), root], check=True)


# The release's files and their hashes. CLAWED_VOICE_SONG_BASE points elsewhere (a file:// folder,
# say) while the repository is private.
SONG_BASE = "https://github.com/ModCritic/ClawedVoice/releases/download/song-files-1/"
SONG = {
    "song16.wav": "85d3f17cb6b74853e0cc308c783d95bbb2baee034e72fa701f5aaaf41c644e9a",
    "song16_down7.wav": "3ca52e94caab3103e2c7d757a8572b4d8e7ac2cd95a010e229c990255ec51306",
    "match_curve.npy": "79269d63aa6e6424bad24b6ee76f13300df00e1f5a7e6f2e3dc932bad289de42",
}


SONG_REPO, SONG_TAG = "ModCritic/ClawedVoice", "song-files-1"


def fetch_song(name, sha, dest, base, run=subprocess.run):
    """One song file. While the repository is private its release answers 404 to a plain download
    (the 3090 Ti test, 2026-12-16), so then it comes through `gh release download`, which uses the
    user's GitHub login; checked against its hash either way."""
    try:
        return fetch(base + name, dest, sha)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        if shutil.which("gh") is None:
            sys.exit(f"song: {base + name} answered 404 (the repository may be private); log in with "
                     "`gh auth login` and run setup again")
    folder = os.path.dirname(dest)
    os.makedirs(folder, exist_ok=True)
    part = dest + ".gh"
    shutil.rmtree(part, ignore_errors=True)
    run(["gh", "release", "download", SONG_TAG, "-R", SONG_REPO, "-p", name, "-D", part], check=True)
    got = os.path.join(part, name)
    if sha256(got) != sha:
        shutil.rmtree(part, ignore_errors=True)
        sys.exit(f"song: {name} from `gh release download` doesn't match its hash; nothing kept")
    os.replace(got, dest)
    shutil.rmtree(part, ignore_errors=True)
    return True


def song(root, run=subprocess.run):
    base = os.environ.get("CLAWED_VOICE_SONG_BASE", SONG_BASE)
    got = sum(fetch_song(name, sha, os.path.join(root, "models", "song", name), base, run) for name, sha in SONG.items())
    print(f"song: the three files match their hashes ({got} fetched now)")


def lts(root):
    out = os.path.join(root, "lts.npz")
    if os.path.exists(out):
        print(f"lts: already done ({out})")
        return
    subprocess.run([venv_python(root), "-I", os.path.join(HERE, "lts.py"),
                    os.path.join(HERE, "data", "cmudict", "cmudict.dict"), out], check=True)


def link(src, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.islink(dest) or os.path.isfile(dest):
        os.remove(dest)
    os.symlink(src, dest)


def layout(root):
    """<root>/app in the bundle's shape, and <root>/voice.json: research/voice.json's settings with
    every path in setup's folder."""
    app, down, venv = os.path.join(root, "app"), os.path.join(root, "downloads"), os.path.join(root, "venv")
    link(os.path.join(down, "kokoro", "code"), os.path.join(app, "kokoro_code"))
    link(os.path.join(down, "kokoro", "config.json"), os.path.join(app, "weights", "config.json"))
    link(os.path.join(down, "kokoro", "af_heart.bin"), os.path.join(app, "weights", "voices", "af_heart.bin"))
    link(venv, os.path.join(app, "python"))                      # app/python/bin/python3 is the venv's
    link(os.path.join(down, "parakeet"), os.path.join(app, "parakeet", "model"))
    link(venv, os.path.join(app, "parakeet", "python"))
    with open(os.path.join(REPO, "research", "voice.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    song_dir = os.path.join(root, "models", "song")
    cfg["kokoro"]["bundle"] = cfg["kokoro"]["torch_dir"] = app
    cfg["knnvc"]["her_ref"] = os.path.join(root, "knnvc-ref")
    cfg["song"].update(vocal=os.path.join(song_dir, "song16.wav"), vocal_down=os.path.join(song_dir, "song16_down7.wav"),
                       eq_curve=os.path.join(song_dir, "match_curve.npy"))
    cfg.update(models=os.path.join(root, "models"), lts=os.path.join(root, "lts.npz"),
               parakeet=os.path.join(app, "parakeet"), tokenizer="")
    if os.path.isdir(os.path.join(root, "gpu-site", "torch")):     # the gpu stage's, checked on the card
        cfg["gpu_site"] = os.path.join(root, "gpu-site")
    cfg["_about"] = "Written by setup_voice.py's layout stage: the voice's settings, every path in setup's folder."
    with open(os.path.join(root, "voice.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    print(f"layout: {os.path.join(root, 'voice.json')} written")


INSTALL = os.path.join(HERE, "service", "install.py")
SHIM = os.path.join(HERE, "service", "mcp_shim.py")


def service(root, run=subprocess.run):
    """voxd's units, filled in by install.py with setup's config and Python."""
    config = os.path.join(root, "voice.json")
    python = os.path.join(root, "app", "python", "bin", "python3")
    if not os.path.exists(config) or not os.access(python, os.X_OK):
        sys.exit(f"service: no {config} or {python}; run the env and layout stages first")
    run([sys.executable, "-I", INSTALL, "--python", python], env=dict(os.environ, CLAWED_VOICE_CONFIG=config),
        check=True)


def mcp_command(claude="claude"):
    return [claude, "mcp", "add", "--scope", "user", "voice", "--", "python3", "-I", SHIM]


def mcp(run=subprocess.run, claude="claude"):
    """The `voice` MCP server, which gives Claude its speak, stop and status tools."""
    if shutil.which(claude) is None:
        sys.exit("mcp: no `claude` command found; install Claude Code, or run this yourself:\n  "
                 + " ".join(f'"{a}"' if " " in a else a for a in mcp_command(claude)))
    got = run([claude, "mcp", "get", "voice"], capture_output=True, text=True)
    if got.returncode == 0:
        if SHIM in got.stdout:
            print("mcp: the voice server is already registered")
            return
        sys.exit("mcp: a different MCP server named `voice` is registered; remove it with "
                 "`claude mcp remove voice -s user` and run this stage again")
    run(mcp_command(claude), check=True)
    print("mcp: registered the voice server; its tools usually reach Claude right away, or else in a new session")


VENDORS = {"0x1002": "amd", "0x10de": "nvidia"}


def detect_gpu(drm="/sys/class/drm", kfd="/sys/class/kfd/kfd/topology/nodes"):
    """{"vendor": "amd" | "nvidia" | None, "gfx": "gfx1030" | None}: the first AMD or NVIDIA card's
    PCI vendor, and for AMD the chip from ROCm's kernel driver. gfx_target_version is major * 10000 +
    minor * 100 + stepping, the stepping written in hex in the name (100300 is gfx1030, checked on
    this machine's RX 6800 XT; the hex stepping, as in gfx90a, is an assumption not yet checked)."""
    found = {"vendor": None, "gfx": None}
    for card in sorted(os.listdir(drm)) if os.path.isdir(drm) else []:
        try:
            vendor = VENDORS.get(open(os.path.join(drm, card, "device", "vendor")).read().strip())
        except OSError:
            continue
        if vendor:
            found["vendor"] = vendor
            break
    if found["vendor"] == "amd" and os.path.isdir(kfd):
        for node in sorted(os.listdir(kfd)):
            try:
                props = open(os.path.join(kfd, node, "properties")).read()
            except OSError:
                continue
            m = re.search(r"^gfx_target_version (\d+)$", props, re.M)
            if m and int(m.group(1)):
                v = int(m.group(1))
                found["gfx"] = f"gfx{v // 10000}{v // 100 % 100}{v % 100:x}"
                break
    return found


GPU = os.path.join(HERE, "data", "gpu.json")
# Run under the voice's Python with no network: the GPU build imports, sees a card, and adds two
# numbers on it right (the same test neural.pick_device makes before it uses the card).
GPU_CHECK = ("import sys; sys.path.insert(0, sys.argv[1]); import torch; "
             "assert torch.cuda.is_available(), 'torch sees no GPU'; "
             "assert float((torch.ones(8, device='cuda') * 2).sum()) == 16.0, 'the GPU added wrong'; "
             "print(torch.__version__, torch.cuda.get_device_name(0))")


def gpu_files(found, listing=GPU):
    """The pinned wheels for the card found, or None and why not."""
    d = json.load(open(listing))
    if found["vendor"] == "nvidia":
        return d["nvidia"]["files"], None
    if found["vendor"] == "amd":
        device = d["amd"]["device"].get(found["gfx"] or "")
        if device is None:
            return None, f"AMD publishes no ROCm 7.14.1 package for {found['gfx'] or 'this chip'}"
        return d["amd"]["files"] + [device], None
    return None, "no AMD or NVIDIA card found"


def gpu(root, install=False, detect=detect_gpu, run=subprocess.run, force=False):
    """Reports the card; with install, downloads the GPU build of torch for it into <root>/gpu-site,
    checks it on the card, and names it in <root>/voice.json as gpu_site. The wheels are deleted
    once it works (2.6 GB for AMD's); a build already there is left alone unless force."""
    found = detect()
    name = found["vendor"].upper() + (f" ({found['gfx']})" if found["gfx"] else "") if found["vendor"] else None
    files, why = gpu_files(found)
    if files is None:
        print(f"gpu: {why}; the voice runs on the CPU")
        return False
    size = sum(f["size"] for f in files) / 1e9
    site = os.path.join(root, "gpu-site")
    if install and os.path.isdir(os.path.join(site, "torch")) and not force:
        print(f"gpu: the GPU build is already in {site}")
        return True
    if not install:
        print(f"gpu: found {name}; --gpu downloads its build of torch ({len(files)} files, {size:.1f} GB) "
              "so the voice runs on it")
        return False
    unpinned = [f["file"] for f in files if not f["sha256"]]
    if unpinned:
        print(f"gpu: {', '.join(unpinned)} is checked by size only (AMD publishes no hashes), and this "
              "chip is untested")
    down = os.path.join(root, "downloads", "gpu")
    paths = []
    for f in files:
        paths.append(os.path.join(down, f["file"]))
        if fetch(f["url"], paths[-1], f["sha256"], f["size"]):
            print(f"gpu: downloaded {f['file']}")
    new = site + ".new"
    shutil.rmtree(new, ignore_errors=True)
    run(["uv", "pip", "install", "--python", venv_python(root), "--target", new, "--no-deps", "--offline", *paths],
        check=True)
    checked = run(["unshare", "--map-current-user", "--net", venv_python(root), "-I", "-c", GPU_CHECK, new],
                  capture_output=True, text=True)
    if checked.returncode != 0:
        shutil.rmtree(new, ignore_errors=True)
        last = (checked.stderr.strip().splitlines() or ["no output"])[-1]
        print(f"gpu: the GPU build didn't work on this {name} ({last}); the voice stays on the CPU")
        return False
    shutil.rmtree(site, ignore_errors=True)
    os.replace(new, site)
    shutil.rmtree(down, ignore_errors=True)                     # installed and checked: not needed again
    config = os.path.join(root, "voice.json")
    if os.path.exists(config):
        with open(config, encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["gpu_site"] = site
        with open(config, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=1)
    print(f"gpu: {checked.stdout.strip()} works; voxd uses it from its next start "
          "(systemctl --user stop clawed-voice.service)")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--portal2", help="the Portal 2 folder (default: found in Steam's libraries)")
    ap.add_argument("--root", default="~/.local/share/clawed-voice", help="where the voice's files go")
    ap.add_argument("--only", nargs="+", choices=STAGES, help="run only these stages")
    ap.add_argument("--force", action="store_true", help="redo the extraction, or the GPU build, even if it's there")
    ap.add_argument("--gpu", action="store_true", help="let the gpu stage download and install the GPU "
                    "build of torch for the card it finds (data/gpu.json: about 3 GB)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)   # in order with the stages' own output when piped
    root = os.path.expanduser(a.root)
    stages = a.only or STAGES
    if "extract" in stages:                 # found before the long env stage, so a missing game stops it early
        game = a.portal2 or find_portal2()
        if game is None:
            sys.exit("extract: no Portal 2 found in Steam's libraries; pass --portal2 <folder>. "
                     "You need Portal 2 for the GLaDOS part of the voice.")
        print(f"extract: Portal 2 at {game}")
    if "env" in stages:
        env(root)
    if "extract" in stages:
        extract(game, root, a.force)
    if "her" in stages:
        her(root)
    if "download" in stages:
        download(root)
    if "convert" in stages:
        convert(root)
    if "features" in stages:
        features(root)
    if "song" in stages:
        song(root)
    if "lts" in stages:
        lts(root)
    if "layout" in stages:
        layout(root)
    if "service" in stages:
        service(root)
    if "mcp" in stages:
        mcp()
    if "gpu" in stages:
        gpu(root, install=a.gpu, force=a.force)


if __name__ == "__main__":
    main()
