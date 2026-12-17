# Quarantine: Montreal Forced Aligner 3.4.4 with the english_us_arpa v3.0.0 model, 2026-11-21

**Passed.** MFA 3.4.4 installs only through conda-forge (its own docs, read 2026-11-21), so the
bundle (`tools/quarantine/mfa/build_bundle.sh`) carries a conda-pack archive of an environment
built here with micromamba 2.10.0: MFA 3.4.4, kalpy 0.10.5, Kaldi 5.5.1172 (CPU), OpenFst 1.8.4,
Python 3.14.10. Plus the CC BY 4.0 acoustic model, a public-domain LibriSpeech sample (the one that
ships with Parakeet) with Parakeet's transcript, and a CMUdict dictionary for it.

Static checks on MFA's code before the run:
- Database: SQLite by default (`config.py:179`, `use_postgres: bool = False`), no local server.
- Automatic network use: one GitHub request for the latest release, only in verbose mode
  (`abc.py:820`). Verbose is off by default (`config.py:141`) and the workload passes `--no_verbose`.
- Model downloads (GitHub, Hugging Face) happen only when asked; the workload passes the local zip.
- YAML goes through `MfaYamlLoader`, a `SafeLoader` subclass (`helper.py:78`).
- Working files go to `MFA_ROOT_DIR` (default `~/Documents/MFA`, `config.py:62`); the workload sets it.

The run, through `netwatch.py` on `fedora-45` with a 4 GiB VM, 3 boots, 2 runs each.
Each run unpacked the environment onto the VM's own disk and aligned the sample over and over for
about 12 minutes: 139 alignments in all (21 to 24 per run).

| Check | Result, every run |
|---|---|
| Packets sent as the test user (firewall count) | 0 (and 0 logged on every boot) |
| connect, send or listen on an internet address family | 0 |
| Files written outside the bundle (scratch area excluded and deleted) | 0 |
| Exit status | 0, a TextGrid produced |

**Correction, 2026-11-27:** the file check above ran `find / -xdev`, which on the Fedora test VM never looked in the home folder (its own btrfs subvolume) or `/tmp` (tmpfs). The Kokoro probe showed it missing canary files in both (`research/quarantine/kokoro-knnvc/README.md`). So the 0 above covers only the root and `/var`; writes to `~/.cache`, `~/.config` or `/tmp` would not have shown. The network results are unaffected. The check is fixed in `tools/quarantine/run_workload.sh`; this model hasn't been rerun with it.

The trace does hold internet-family calls: 139 pairs of `socket(AF_INET6)` and
`bind("::1", port 0)`, one per alignment. That is urllib3 2.8.0 checking whether IPv6 works when it
is imported (`urllib3/util/connection.py`, `HAS_IPV6 = _has_ipv6("::1")` at line 137, the bind at
lines 126-127); MFA imports `requests`, which imports urllib3, and each `mfa align` is a new process.
It binds a throwaway socket to the machine's own loopback address and never connects or sends.
The 27 "local" calls per run are lookups in systemd's user database over Unix sockets (by `runuser`
and `find`).

Two failed attempts came first, both on 2026-11-21:
1. The workload stopped in conda-pack's `activate` script (an unset variable under `set -u`), and
   unpacking 1.8 GB into the shared folder overran netwatch's 15-minute limit; the VM's memory slice,
   shared with another session's mutation sweep, then hit its 10 GiB cap and the VM was killed.
   The workload now unpacks onto the VM's disk and skips `activate`.
2. The rerun was killed at 12:23 when another session's APK build started in the same slice. That
   session moved the VM daemon into its own slice (20 GiB cap). Its three finished runs
   matched the passing run above.

`report-2026-11-21.txt` is netwatch's report without the raw strace lines; the full run is in
`runs/netwatch-2026-11-21-1226/`.
