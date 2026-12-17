"""The picked neural voice as one long-lived object: load once, then say text sentence by sentence.

The voice's whole chain, with its settings from research/voice.json (or the config
CLAWED_VOICE_CONFIG names), kept in memory so a sentence costs only its own rendering:
1. the engine's front end, mapped to Kokoro's symbols (misaki.py), split into sentences;
2. PyTorch Kokoro, rendered once, then again with lengths.py's edits (its pauses inside phrases
   out, short full vowels and final stops held, [i] words longer and higher);
3. the phrases trimmed and joined (joins.py), [i] words tracked through it;
4. kNN-VC against her 80 minutes, each voiced frame blended with a softer voice (the softness setting);
5. the song-matched EQ and Kokoro's band above 7 kHz (tone.py), +5.5 dB on [i] words;
6. the GLaDOS pass (tune.py) at the chosen strength and pitch, then leveled like the engine.

Runs under the Kokoro bundle's Python (torch, safetensors) with pyworld beside it; see
service/units/voxd.service. Settings are the service's (service/README.md); each render reads
the ones it's given, so a change applies from the next sentence.

device: "cpu", "gpu" or "auto" (the default; CLAWED_VOICE_DEVICE overrides it). With a GPU build of
torch that sees a device (a ROCm build calls it "cuda"), Kokoro's decoder, WavLM, the kNN match
and HiFi-GAN run there; Kokoro's text side, which sets the durations and pitch, stays on the CPU,
and so does its decoder's harmonic source (kokoro_torch.place_decoder), so the GPU gets the CPU's
inputs exactly and differs only in the convolutions' float rounding. Convolutions use torch's own
kernels, not MIOpen's, which compiled for minutes on new lengths and were slower even after.
If a GPU render fails, the voice moves to the CPU for good and says so.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
# The voice's settings and paths: research/voice.json on the machine it was made on, or the
# voice.json setup writes into its folder (CLAWED_VOICE_CONFIG names it).
def config_path():
    return os.environ.get("CLAWED_VOICE_CONFIG") or os.path.join(REPO, "research", "voice.json")


TOKENIZER = os.path.expanduser("~/.local/share/clawed-voice/quarantine/downloads/kokoro/tokenizer.json")
SR = 24000
SHARE = None      # read from the config

# The ROCm runtime's environment, set before torch loads (voxd.py and the unit set the same).
# HSA_TOOLS_DISABLE_REGISTER: without it, ROCm's event thread polls a CPU core nonstop.
# GPU_PINNED_MIN_XFER_SIZE (MiB): above this size HIP locks a pageable tensor's own pages and lets
# the GPU's copy engine read or write them in place; at the default, every copy over 1 MiB does.
# On 2026-12-03 that read faulted under memory pressure while voxd moved its weights to the GPU,
# and the runtime aborted the process. Set past any copy voxd makes, every copy goes through the
# runtime's own pinned staging buffers instead, and the GPU never touches pageable memory
# (tests/test_gpu_copies.py).
GPU_ENV = {"HSA_TOOLS_DISABLE_REGISTER": "1", "GPU_PINNED_MIN_XFER_SIZE": "65536"}


def gpu_env(environ=os.environ):
    """GPU_ENV into environ, keeping any value already there. Call before torch is imported."""
    for key, value in GPU_ENV.items():
        environ.setdefault(key, value)


def _trim(x, sr, floor_db=-50.0):
    """A phrase's leading and trailing near-silence cut (10 ms frames); returns (audio, start)."""
    hop = sr // 100
    m = len(x) // hop
    if m == 0:
        return x, 0
    db = 20 * np.log10(np.sqrt(np.mean(x[: m * hop].reshape(m, hop) ** 2, 1)) + 1e-9)
    loud = np.flatnonzero(db > max(floor_db, db.max() - 45))
    if not len(loud):
        return x, 0
    a = max(loud[0] - 2, 0) * hop
    return x[a: min(loud[-1] + 3, m) * hop], a


def use_cudnn(torch, device):
    """False only on a ROCm GPU: there torch's cuDNN calls go to MIOpen, whose kernel compiles made
    the first renders slow. NVIDIA's cuDNN and the CPU keep the default."""
    return device == "cpu" or not getattr(torch.version, "hip", None)


def pick_device(want, torch, log=print):
    """"cuda" when want is "gpu" or "auto" and torch has a device that adds two numbers right,
    else "cpu"; a "gpu" asked for and not found is logged."""
    if want not in ("auto", "gpu", "cpu"):
        raise ValueError(f"device must be auto, gpu or cpu, not {want!r}")
    if want == "cpu":
        return "cpu"
    try:
        if torch.cuda.is_available() and float((torch.ones(8, device="cuda") * 2).sum()) == 16.0:
            log(f"GPU: {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
            return "cuda"
        why = "torch sees no GPU"
    except Exception as exc:              # a driver or kernel problem: the CPU still works
        why = f"the GPU failed a test: {exc!r}"
    if want == "gpu":
        log(f"asked for the GPU, but {why}; on the CPU")
    return "cpu"


def torch_threads(device, environ=os.environ, cores=None):
    """Torch's CPU threads: CLAWED_TORCH_THREADS when set, else 3 with the voice on the GPU and up to
    6 on the CPU. On the GPU only Kokoro's text side and harmonic source use the CPU, and beside
    another job using every core, 6 threads made Kokoro's lap 3-12 s against 1-2.6 s with 3; idle,
    3 is as fast and sounds the same (0.00 dB; 3 picked after listening, 2026-12-03). On the CPU
    the decoder is there too, and 6 beat 4, 8 and 12."""
    if environ.get("CLAWED_TORCH_THREADS"):
        return int(environ["CLAWED_TORCH_THREADS"])
    cores = cores or os.cpu_count() or 1
    return min(3 if device != "cpu" else 6, cores)


class NeuralVoice:
    def __init__(self, config=None, log=print, device=None):
        cfg = json.load(open(config or config_path()))
        x = os.path.expanduser
        models = x(cfg.get("models", "~/.local/share/clawed-voice/models"))
        k, v, s = cfg["kokoro"], cfg["knnvc"], cfg["song"]
        gpu_env()
        import torch                     # first, so it comes from the build voxd put on the path
        self.device = pick_device(device or os.environ.get("CLAWED_VOICE_DEVICE", "auto"), torch, log)
        sys.path.insert(0, os.path.join(REPO, "research", "scripts"))
        import knnvc_song as ks
        self.ks = ks
        self.knn = ks.load(x(k["bundle"]), os.path.join(models, "knnvc"), device=self.device)
        import kokoro_torch as kt
        self.torch, self.kt = torch, kt
        kt.install_stubs(os.path.join(REPO, "src"))
        torch.set_num_threads(torch_threads(self.device))
        self.model, _ = kt.build(os.path.join(x(k["torch_dir"]), "kokoro_code"),
                                 json.load(open(os.path.join(x(k["torch_dir"]), "weights", "config.json"))),
                                 os.path.join(models, "kokoro", "kokoro_v1_0.safetensors"))
        if not use_cudnn(torch, self.device):
            torch.backends.cudnn.enabled = False     # torch's own convolutions, not MIOpen's
        kt.place_decoder(self.model, self.device)
        self.style = np.fromfile(os.path.join(x(k["bundle"]), "weights", "voices", k["voice"] + ".bin"),
                                 dtype=np.float32).reshape(-1, 1, 256)
        log(f"kokoro loaded, its decoder on the {self.device}")
        ref = x(v["her_ref"])
        self.her = ks.her_set(self.knn, ref, cache=os.path.join(ref, "her_feats.safetensors"))
        # The softness pool: a pool file of cluster averages when there is one (no audio needed;
        # k-means over the vocal's WavLM frames), else every loud frame of the soft voice's vocal
        pool_file = os.environ.get("CLAWED_VOICE_SOFTNESS_POOL") or (x(s["pool"]) if s.get("pool") else "")
        if pool_file and os.path.exists(pool_file):
            from safetensors.torch import load_file
            t = load_file(pool_file)
            self.pools = {True: t["low"].float(), False: t["as_is"].float()}
            log(f"softness pool: {os.path.basename(pool_file)}, {len(t['low'])} frames each")
        else:
            self.pools = {down: ks.song_set(self.knn, x(s[key]), cache=os.path.splitext(x(s[key]))[0] + "_feats.safetensors")[0]
                          for down, key in ((True, "vocal_down"), (False, "vocal"))}
        self.her = self.her.to(self.device)
        self.pools = {down: p.to(self.device) for down, p in self.pools.items()}
        self.norms = {"her": self.her.norm(dim=-1), True: self.pools[True].norm(dim=-1),
                      False: self.pools[False].norm(dim=-1)}
        self.share = v["share"]
        self.curve = np.load(x(s["eq_curve"]))
        log(f"kNN-VC loaded: her {len(self.her)} frames")
        from clawed_voice import frontend, joins, lengths, misaki, tone, tune
        from clawed_voice.engine import normalize
        from clawed_voice.lts import LTS
        self.joins, self.lengths, self.misaki, self.tone, self.tune, self.normalize = joins, lengths, misaki, tone, tune, normalize
        lts_path = x(cfg.get("lts", frontend.DEFAULT_LTS))
        lts = LTS.load(lts_path) if os.path.exists(lts_path) else None
        self.fe = frontend.FrontEnd(prefs=frontend.load_prefs(frontend.SHIPPED_PREFS), lts=lts)
        self.frontend, self.lts, self.stamp, self.log = frontend, lts, frontend.lexicon_stamp(), log
        tok = x(cfg.get("tokenizer", TOKENIZER))
        if os.path.exists(tok):
            self.vocab = json.load(open(tok))["model"]["vocab"]
        else:   # Kokoro's config.json has the same ids for every symbol, all but the pad "$"
            self.vocab = json.load(open(os.path.join(x(k["torch_dir"]), "weights", "config.json")))["vocab"]
        self.FUNCTION_WORDS = frontend.FUNCTION_WORDS
        log("front end loaded")

    def sentences(self, text):
        """[(sentence text, [phrase entries], pause after it in ms)], and the tags it dropped."""
        stamp = self.frontend.lexicon_stamp()
        if stamp != self.stamp:          # a lexicon file changed (the person's own, say): load them again
            f = self.frontend
            self.fe = f.FrontEnd(prefs=f.load_prefs(f.SHIPPED_PREFS), lts=self.lts)
            self.stamp = stamp
            self.log("a lexicon file changed; loaded them again")
        self.fe.unknown_tags = []
        out, cur, words = [], [], []
        for ph in self.fe.phrases(text):
            if not ph.words:
                continue
            cur.append(self._entry(ph))
            words += [w.text for w in ph.words]
            if ph.sentence_end:
                out.append((" ".join(words), cur, ph.pause_ms))
                cur, words = [], []
        if cur:
            out.append((" ".join(words), cur, cur[-1]["pause_ms"]))
        shown = self.frontend.display_sentences(text)
        if len(shown) == len(out):          # the sentences as written, for the band; else the words
            out = [(shown[i], entries, pause) for i, (_, entries, pause) in enumerate(out)]
        return out, list(getattr(self.fe, "unknown_tags", []))

    def _entry(self, ph):
        m = self.misaki
        s = m.phrase(ph)
        return {"phonemes": s, "ids": m.tokens(s, self.vocab)[:500], "pause_ms": ph.pause_ms, "layout": m.layout(ph),
                "words": [{"text": w.text, "function": bool(w.function or w.text.lower() in self.FUNCTION_WORDS),
                           "syllables": sum(m.is_vowel(p) for p in w.phones), "emphasis": bool(w.emphasis),
                           "spelled": w.source in ("acronym", "spelled", "hex")}
                          for w in ph.words]}

    def _phrase(self, ph, speed):
        torch, kt, L = self.torch, self.kt, self.lengths
        ids = ph["ids"]
        ref = torch.from_numpy(self.style[len(ids)])
        torch.manual_seed(0)
        audio, d, _ = kt.synthesize(self.model, ids, ref, speed=speed)
        quiet = L.quiet_frames(audio.numpy(), d.numpy())
        silent = L.quiet_frames(audio.numpy(), d.numpy(), below_db=L.SILENT_BELOW_DB)
        if len(ph["layout"]) + 2 == len(d):
            new, _ = L.edit(d.numpy(), ph["layout"], ph["words"], quiet, symbols=ph["phonemes"], silent=silent)
            new, spans = L.emphasize(new, ph["layout"], ph["words"])
        else:                           # a phrase cut at 500 tokens: no edits, it's rare
            new, spans = d.numpy(), []
        torch.manual_seed(0)
        audio, d2, _ = kt.synthesize(self.model, ids, ref, speed=speed, edit_durations=lambda dd, r: torch.from_numpy(new),
                                     edit_f0=lambda f0, dur: L.lift_f0(f0, dur.numpy(), spans))
        return audio.numpy().astype(np.float64), L.token_samples(d2.numpy(), spans)

    def render(self, phrases, settings):
        """One sentence's audio at 24 kHz, float, leveled. self.timings has each stage's seconds."""
        try:
            line, spans, t = self.kokoro(phrases, settings)
            y, t2 = self.convert(line, spans, settings)
        except RuntimeError as exc:
            if self.device == "cpu":
                raise
            self.log(f"a GPU render failed ({exc!r}); the voice moves to the CPU")
            self.to_cpu()
            line, spans, t = self.kokoro(phrases, settings)
            y, t2 = self.convert(line, spans, settings)
        self.timings = {**t, **t2}
        return y

    def to_cpu(self):
        """Everything that was on the GPU, on the CPU from now on."""
        self.device = "cpu"
        self.torch.set_num_threads(torch_threads("cpu"))   # the decoder is on the CPU now too
        self.kt.place_decoder(self.model, "cpu")
        self.knn.wavlm.to("cpu")
        self.knn.hifigan.to("cpu")
        self.knn.device = self.torch.device("cpu")
        self.knn.weighting = self.knn.weighting.cpu()
        self.her = self.her.cpu()
        self.pools = {down: p.cpu() for down, p in self.pools.items()}
        self.norms = {key: n.cpu() for key, n in self.norms.items()}

    def kokoro(self, phrases, settings):
        """Stages 1-3: the sentence from Kokoro, phrases joined; (audio, [i] spans, timings). Safe to
        run in one thread while convert() runs in another: they share no state."""
        j = self.joins
        t0 = time.perf_counter()
        parts, all_spans = [], []
        for ph in phrases:
            y, spans = self._phrase(ph, settings["rate"])
            y, a = _trim(y, SR)
            y, cut = j.shorten_inner_pauses(y, SR)
            for at_s, was_ms in cut:
                gone = int((was_ms - j.KEEP_INNER_MS) * 24)
                spans = [(s - gone, e - gone) if s - a > at_s * SR else (s, e) for s, e in spans]
            parts.append(y)
            all_spans.append([(s - a, e - a) for s, e in spans])
        line, starts = j.join(parts, [ph["pause_ms"] for ph in phrases], SR, offsets=True)
        spans = [(int(st + s), int(st + e)) for st, sp in zip(starts, all_spans) for s, e in sp]
        return line, spans, {"kokoro": round(time.perf_counter() - t0, 3)}

    def convert(self, line, spans, settings):
        """Stages 4-6: kNN-VC with the song, the tone, the GLaDOS pass; (audio, timings)."""
        L, tone, ks = self.lengths, self.tone, self.ks
        timings, last = {}, [time.perf_counter()]

        def lap(stage):
            now = time.perf_counter()
            timings[stage] = round(now - last[0], 3)
            last[0] = now
        q16 = tone.resample_fft(line, SR, 16000).astype(np.float32)
        q = ks.feats(self.knn, q16)
        lap("wavlm")
        if settings["softness"] > 0:
            down = bool(settings["softness_low"])
            f, _ = ks.blend(q, ks.voiced_frames(q16, len(q)), self.her, self.pools[down], settings["softness"],
                            share=self.share, her_norms=self.norms["her"], song_norms=self.norms[down])
        else:
            f = ks.nearest(q, self.her, norms=self.norms["her"])[0]
        lap("match")
        y16 = ks.vocode(self.knn, f).astype(np.float64)
        lap("hifigan")
        if settings["brightness"]:
            y16 = tone.apply_curve(y16, 16000, *self.curve)
        if settings["air"]:
            y, _, _ = tone.air_splice(y16, 16000, line, SR)
        else:
            y = tone.resample_fft(y16, 16000, SR)
        y = y * L.gain_envelope(len(y), spans)
        lap("tone")
        if settings["glados"] > 0 or settings["pitch"] != 0:
            y, _, _ = self.tune.tune(y, SR, settings["glados"], semitones=int(settings["pitch"]))
        lap("glados")
        return self.normalize(y), timings
