# Quarantine: Demucs v4.1.0 (htdemucs), 2026-11-21

**Passed**, and used only inside the VM: the song's vocal was separated there and copied out; the
model has never loaded on the host.

Approved by the author on 2026-11-20 for a one-time local separation of the song, knowing that
Demucs's own README calls its weights' license "not clear" (trained partly on research-only MusDB
data and on Meta's internal data). The weights repo, `adefossez/HTDemucs` on Hugging Face, carries
no license tag. Nothing from Demucs ships.

The bundle (`tools/quarantine/demucs/build_bundle.sh`): portable CPython 3.12.14, PyTorch 2.15.0
CPU-only (no CUDA), demucs 4.1.0 (MIT code) with only the five packages its inference imports
(einops, julius, PyYAML, safetensors, tqdm) plus numpy, the htdemucs weights, and the song as
a 44.1 kHz WAV. `huggingface-hub` is deliberately left out, so no download path exists.

Static checks before the run:
- Demucs 4.1's loader takes a class path and its arguments from the safetensors metadata, so a
  doctored file could call any importable function. `tools/quarantine/check_demucs_safetensors.py`
  reads only the header: `955717e8.safetensors` (84,025,440 bytes, SHA-256
  `d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd`) names
  `demucs.htdemucs.HTDemucs`, no nested classes, empty positional arguments and plain keyword
  values. A copy with the class swapped to `os.system` is refused (the negative control).
- Demucs's network paths are `hf.py` (`hf_hub_download`) and `repo.py`
  (`torch.hub.load_state_dict_from_url`); the workload calls neither, loading the local file with
  `load_safetensors_model`.

The run, through `netwatch.py` on `fedora-45`, 3 boots, 2 runs each, 180 s idle baseline
per boot. Each run separated the whole song (318 s for 320 s of audio), wrote the vocal once, and
stayed loaded until about 13.5 minutes, separating one second of audio every 2 minutes.

| Check | Result, every run |
|---|---|
| Packets sent as the test user (firewall count) | 0 (and 0 logged on every boot) |
| strace network calls naming any address | 0 |
| Files written outside the bundle | 0 (the vocal goes to the run folder, which is excluded) |
| Exit status | 0 |

**Correction, 2026-11-27:** the file check above ran `find / -xdev`, which on the Fedora test VM never looked in the home folder (its own btrfs subvolume) or `/tmp` (tmpfs). The Kokoro probe showed it missing canary files in both (`research/quarantine/kokoro-knnvc/README.md`). So the 0 above covers only the root and `/var`; writes to `~/.cache`, `~/.config` or `/tmp` would not have shown. The network results are unaffected. The check is fixed in `tools/quarantine/run_workload.sh`; this model hasn't been rerun with it.

As with Parakeet, netwatch's 8 "network calls" per run are strace's thread-exit and signal lines.

`report-2026-11-21.txt` is netwatch's report without the raw strace lines; the full run, including
`vocals.wav`, is in `runs/netwatch-2026-11-20-2345/`, from which
the vocal was copied out.
