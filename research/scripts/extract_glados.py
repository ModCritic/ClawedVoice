"""Copy GLaDOS's voice lines and the English caption text out of a Portal 2 install.

Usage: extract_glados.py <Portal 2 folder> <out folder>

Reads sound/vo/glados/*.wav from portal2/pak01_dir.vpk and portal2_dlc1/pak01_dir.vpk (the
Peer Review DLC), skipping the PotatOS lines (file names starting "potatos"). Writes
  <out>/wav/<pack>/<name>.wav       the files byte for byte as stored in the archive
  <out>/text/<pack>/closecaption_english.txt, subtitles_english.txt   from each pack's
                                    resource/ folder, where present (the DLC has its own)
  <out>/text/scripts/<pack>/*.txt   every soundscript that names a vo/glados/ wave
  <out>/extract_manifest.tsv        pack, name, bytes, crc32 from the archive's index
Everything written is Valve's and stays on this machine.
"""
import os
import re
import shutil
import sys
import zlib

import vpk

PACKS = ("portal2", "portal2_dlc1")


def main(game, out):
    os.makedirs(os.path.join(out, "text", "scripts"), exist_ok=True)
    rows, skipped = [], 0
    for pack in PACKS:
        archive = vpk.open(os.path.join(game, pack, "pak01_dir.vpk"))
        dest = os.path.join(out, "wav", pack)
        os.makedirs(dest, exist_ok=True)
        for path in sorted(p for p in archive if p.startswith("sound/vo/glados/")):
            name = os.path.basename(path)
            if name.lower().startswith("potatos"):
                skipped += 1
                continue
            data = archive.get_file(path).read()
            info = archive.get_file_meta(path)
            if zlib.crc32(data) != info["crc32"]:
                raise SystemExit(f"CRC mismatch on {pack}/{path}")
            with open(os.path.join(dest, name), "wb") as f:
                f.write(data)
            rows.append((pack, name, len(data), info["crc32"]))
        scripts = os.path.join(game, pack, "scripts")
        sdest = os.path.join(out, "text", "scripts", pack)
        os.makedirs(sdest, exist_ok=True)
        for s in sorted(os.listdir(scripts)) if os.path.isdir(scripts) else []:
            p = os.path.join(scripts, s)
            if s.endswith(".txt") and re.search(rb"vo[/\\]glados[/\\]", open(p, "rb").read(), re.I):
                shutil.copy2(p, sdest)
        tdest = os.path.join(out, "text", pack)
        os.makedirs(tdest, exist_ok=True)
        for name in ("closecaption_english.txt", "subtitles_english.txt"):
            p = os.path.join(game, pack, "resource", name)
            if os.path.exists(p):
                shutil.copy2(p, tdest)
    with open(os.path.join(out, "extract_manifest.tsv"), "w") as f:
        f.write("pack\tname\tbytes\tcrc32\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    total = sum(r[2] for r in rows)
    print(f"extracted {len(rows)} lines ({total/1e6:.1f} MB), skipped {skipped} PotatOS lines, "
          f"CRC checked against the archive index")


if __name__ == "__main__":
    main(*sys.argv[1:3])
