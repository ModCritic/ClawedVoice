# Quarantine: sherpa-onnx's English punctuation model (online-punct-en-2024-08-06, int8), 2026-11-29

**Passed.** No packets, no network calls and no stray files in any of the six runs. On the author's
recorded takes it doesn't help, though: it puts back 1 of the 11 marks Parakeet drops and adds 27
marks where the script has none (the measurement is below). Not wired into anything.

The author approved the download on 2026-11-29, as the fix to try for the commas Parakeet drops in
dictation.

## What went in

| File | Bytes | SHA-256 |
|---|---|---|
| `sherpa-onnx-online-punct-en-2024-08-06.tar.bz2` | 30,667,839 | `9f5e5a72c7d2829635bd074fce92b6bbd5b78da8a52e7ad8ed1be933f366b99d` |
| `model.int8.onnx` (in the bundle) | 7,490,500 | `9d611f445fe4a46186080fe161be6059d87d72eb88d3a8cb00c1a06e83a6067e` |
| `bpe.vocab` (in the bundle) | 149,430 | `e118b7ad88c54db562517df49e1cffd4836d166c34fb190fd311d7f34eb238f5` |
| `model.onnx` (fp32, left out) | 29,662,269 | `0d777c5f0c9c42ebd5f706715311388882a1cd381b24b997c3abcd853fbf5cf4` |
| `README.md` (left out) | 244 | `9963c9b161b436463e418f1831dd367557f48a0f031e160d34058ec4ba7a469b` |

The archive came from
`https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/sherpa-onnx-online-punct-en-2024-08-06.tar.bz2`
on 2026-11-30 03:31 UTC (2026-11-29 evening, local time), into an empty folder,
`~/.local/share/clawed-voice/quarantine/downloads/punct-en/`, and was extracted into `extracted/`
beside it after `tar -t` showed four regular files in one folder (no links, no `..` paths).

The bundle (`tools/quarantine/punct-en/build_bundle.sh`, built at
`~/.local/share/clawed-voice/quarantine/punct-en/`): the Python and packages of the Parakeet bundle
(CPython 3.12, sherpa-onnx 2.0.1, numpy 2.5.5), which passed on 2026-11-20, by hard link; the two
model files; `tools/quarantine/punct-en/workload.py`; and `tools/quarantine/run_workload.sh`.
Nothing was installed in the VM, and nothing new was installed on the host.

## License, as read from the archive

The archive holds no license file. Its `README.md` is the only text in it, and says, in full:

    # Introduction

    Files are downloaded from
    https://huggingface.co/frankyoujian/Edge-Punct-Casing/resolve/main/sherpa-onnx-cnn-bilstm-unigram-bpe-en.7z

    See also
    https://github.com/frankyoujian/Edge-Punct-Casing/blob/main/onnx_decode_sentence.py

Neither ONNX file names a license: their metadata holds only the label maps (below) and, in the
int8 file, `onnx.infer = onnxruntime.quant` [2, read with `check_onnx.py`].

Outside the archive, level [3] only: GitHub's API lists github.com/frankyoujian/Edge-Punct-Casing as
Apache-2.0 (`api.github.com/repos/frankyoujian/Edge-Punct-Casing`, `license.spdx_id`, read
2026-11-29), and Hugging Face's API gives the model card `license: apache-2.0`
(`huggingface.co/api/models/frankyoujian/Edge-Punct-Casing`, read 2026-11-29). Neither listing is the
file that ships. Nothing ships now; a release that told users to fetch this model would first need
the license from a file in the repository itself.

## Static checks before the run

- `tools/quarantine/punct-en/check_onnx.py` reads the ONNX protobuf with the standard library
  (nothing in it runs) and refuses a tensor stored outside the file (onnxruntime would open the
  path the model names) or an operator in a domain onnxruntime doesn't build in (that would need a
  custom-op library, which is code). Its `--self-test` is the negative control: of four hand-built
  models it accepts the clean one and refuses external data, a custom domain, and external data
  hidden in an `If` subgraph [1].
- `model.int8.onnx`: 74 tensors, all inside the file (7,456,864 bytes of data); opset 13 plus
  `com.microsoft` for 3 `DynamicQuantizeLSTM` operators, which onnxruntime builds in; every other
  operator is standard. Accepted [1]. `model.onnx` (not used) is accepted too.
- The model's outputs, from its metadata: punctuation `NO_PUNCT, COMMA, PERIOD, QUESTION` and case
  `LOWER, UPPER, CAP, MIX_CASE` [2]. So it can't write a semicolon, colon or exclamation mark.
- `bpe.vocab`: plain UTF-8 text with CRLF line ends, 5,000 lines, each a token, a tab and a score [1].
- The runtime: the onnxruntime inside sherpa-onnx 2.0.1 (1.28.2) has no `mobile.events`,
  `OneCollector` or `telemetry_1ds` string, unlike the pip onnxruntime that phoned home in Kokoro's
  quarantine [2, `strings`]. The workload sets `ORT_DISABLE_TELEMETRY=1` before importing anyway.
- `OnlinePunctuationModelConfig(cnn_bilstm, bpe_vocab, num_threads, debug, provider)` and
  `OnlinePunctuation.add_punctuation_with_case(text)` are the binding's own signatures [1, read with
  `__doc__` inside `unshare --net` before the model was on the host].

## The run

`netwatch.py` on `fedora-45`, 3 boots, 2 runs each, 180 s idle baseline per boot, as for
Parakeet; the temporary VM had 4 GiB (Parakeet's 6), to leave the host room, which changes nothing
netwatch watches. Each run loaded the model, punctuated four lowercase sentences written for this
(no game dialogue), then stayed loaded about 12.5 minutes, punctuating them again every 2 minutes
(7 passes).

    cd <netwatch's folder>
    limited 2G python3 netwatch.py ~/.local/share/clawed-voice/quarantine/punct-en \
        'sh run_workload.sh workload.py' --boots 3 --runs 2 --idle 180 --memory 4

| Check | Result, every run |
|---|---|
| Packets sent as the test user (firewall count) | 0 (and 0 logged on every boot) |
| strace network calls naming any address | 0 (the 8 per run are strace's thread-exit and signal lines) |
| TLS ClientHellos in the capture while a run was going | 0 |
| DNS names in the capture while a run was going | only `fedoraproject.org` (NetworkManager's connectivity check, also in every idle baseline) and the reverse lookup of the VM's own 10.0.2.15 |
| DNS names or TLS SNI with microsoft, azure, github, huggingface, hf.co, k2-fsa or modelscope anywhere in the capture, idle time included | 0 |
| Files written outside the bundle, every filesystem but /proc and /sys | 1: netwatch's own strace log in `/tmp` |
| Exit status | 0; the same output on all 7 passes and in all 6 runs; all 4 sentences changed |

The DNS and TLS rows come from `tools/quarantine/pcap_names.py` on the capture [1]. The negative
controls: netwatch sees a program's DNS lookup and HTTPS request (`research/quarantine/netwatch-control/`);
the file check lists files in the home folder and `/tmp` (the canary probe of 2026-11-27, and
netwatch's own log in `/tmp` in every run here); the workload exits 1 when the model changes nothing
(run on the host with the model swapped for one that returns its input: exit 1; with the real model:
exit 0) [1].

The VM's own traffic (Fedora's mirrors and `dnf install strace` on boot 1, DNS, NTP) shows in the
idle baselines and the whole-VM lists, apart from the program's. `report-2026-11-29.txt` is netwatch's
report without the raw strace lines; the full run is in
`runs/netwatch-2026-11-29-2134/`. netwatch's own report step peaked
at 3.8 GB reading the 1.9 GB capture, so cap it at 4.5G next time, not 2G.

In the VM the model loaded in 0.15-0.56 s and took a median 5-6 ms per test sentence [1]. On the
host, inside `unshare --map-current-user --net`, its output for the four sentences is identical to
the VM's [1].

## On the author's recorded takes

The takes are the author reading a written script aloud, each line twice. A local check script ran
with the bundle's Python, inside `unshare --map-current-user --net`, capped at 2G [1]. The model
gets each take's Parakeet words, lowercased with the marks at their ends stripped, and its output is
lined up with them (every one of the 1,416 words lined up). Then the same 1,208 boundaries an
earlier pause measurement used (57 lines, 116 takes), compared three ways. "Other" is a comma where
the script has a sentence end, or the reverse; a [pN] counts as kept with any mark.

| | Script commas (87): right / other / missed | Sentence ends (4): right / other / missed | [pN] breaks (18): kept / missed | Marks at the 1,099 bare boundaries |
|---|---|---|---|---|
| (a) Parakeet | 73 / 9 / 5 | 3 / 0 / 1 | 13 / 5 | 8 (all commas) |
| (b) the model alone | 57 / 8 / 22 | 2 / 0 / 2 | 10 / 8 | 34 (28 commas, 6 ends) |
| (c) Parakeet, gaps filled by the model | 74 / 9 / 4 | 3 / 0 / 1 | 13 / 5 | 35 (29 commas, 6 ends) |
| control: the script's own marks | 87 / 0 / 0 | 4 / 0 / 0 | 18 / 0 | 0 |
| control: no marks | 0 / 0 / 87 | 0 / 0 / 4 | 0 / 18 | 0 |

- Parakeet's row matches that pause measurement (82 of 87 commas, 3 of 4 ends, 13 of 18 breaks, 8 bare).
  The 9 "other" are Parakeet writing a period where the script has a semicolon (5 of the script's
  8), a colon (2 of 4) or a comma (2 of 75).
- Alone, the model does worse than Parakeet everywhere: it misses 22 commas to Parakeet's 5 and adds
  more than four times the marks the script doesn't have.
- As a gap filler, it puts back 1 of the 11 marks Parakeet drops (one of the 5 commas; none of the
  5 bare [pN] breaks, not the 1 sentence end) for 27 new marks the script doesn't have. Not worth it.
- Speed: loaded in 0.10 s; 4.1 ms median per take (1-59 words, median 10), 8.1 ms at most, 0.50 s
  for all 116 takes, on one thread.
- It capitalized the first word of all 116 takes and ended only 19 with a sentence mark.

Not tried: the archive's fp32 `model.onnx` (it would need its own quarantine run; whether int8 costs
accuracy here is unknown [4]) and longer stretches of text than one take.

The model's output for each take (the author's own words, so it stays outside git) is in
`~/.local/share/clawed-voice/quarantine/punct-en-check/model_check.json`, with the printout beside it
in `model_check.txt`.
