"""Install voxd's systemd user units: python3 src/clawed_voice/service/install.py [--python PATH]

Writes clawed-voice.socket and clawed-voice.service into ~/.config/systemd/user with this
repository's voxd.py and the Kokoro bundle's Python filled in (from research/voice.json unless
--python), then reloads systemd and enables the socket. Standard library only.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", help="the Python voxd runs under (default: the Kokoro bundle's)")
    ap.add_argument("--no-enable", action="store_true", help="write the units only")
    args = ap.parse_args()
    bundle = os.path.expanduser(json.load(open(os.environ.get("CLAWED_VOICE_CONFIG") or os.path.join(REPO, "research", "voice.json")))["kokoro"]["bundle"])
    python = args.python or os.path.join(bundle, "python", "bin", "python3")
    if not os.access(python, os.X_OK):
        sys.exit(f"no Python at {python}; build the Kokoro bundle first, or pass --python")
    config = os.path.abspath(os.environ.get("CLAWED_VOICE_CONFIG") or os.path.join(REPO, "research", "voice.json"))
    for name, value in (("python", python), ("repo", REPO), ("config", config)):
        if '"' in value or "\\" in value or "%" in value:
            sys.exit(f"the {name} path has a character a unit file can't quote: {value}")
    dest = os.path.expanduser("~/.config/systemd/user")
    os.makedirs(dest, exist_ok=True)
    for unit in ("clawed-voice.socket", "clawed-voice.service"):
        text = open(os.path.join(HERE, "units", unit)).read()
        text = text.replace("@PYTHON@", python).replace("@VOXD@", os.path.join(HERE, "voxd.py")).replace("@CONFIG@", config)
        with open(os.path.join(dest, unit), "w") as f:
            f.write(text)
        print("wrote", os.path.join(dest, unit))
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    if not args.no_enable:
        subprocess.run(["systemctl", "--user", "enable", "--now", "clawed-voice.socket"], check=True)
        print("enabled clawed-voice.socket; voxd starts on the first connection")


if __name__ == "__main__":
    main()
