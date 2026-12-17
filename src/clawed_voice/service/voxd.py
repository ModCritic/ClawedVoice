"""voxd: the speech service. The API is service/README.md.

Run by systemd (service/units/voxd.service) under the Kokoro bundle's Python, with pyworld beside it:
  <kokoro bundle>/python/bin/python3 -I voxd.py
or by hand the same way for testing (VOXD_SOCKET overrides the socket path). It loads the voice
(neural.NeuralVoice) and Parakeet (stt_worker.py, as a child) in the background, so the socket
answers at once and /status says when they're ready.

Speaking: each /speak is split into sentences; one thread renders the next sentence while another
plays the current one through pw-cat, so the first word comes one sentence's render after the
request. Stop (and barge-in, when listening starts) bumps a generation counter: whatever was
rendered or queued under the old one is dropped, and the playing pw-cat is killed.

Listening: pw-cat records 16 kHz mono from the chosen PipeWire source into memory; about once a
second the whole take so far goes to Parakeet for a partial transcript, and /listen/stop
transcribes it once more and hands back the text.

No network: the socket is a Unix one, and the unit allows only AF_UNIX and gives the service a
network namespace of its own. After IDLE_EXIT_S without a request it exits; the socket unit starts
it again on the next connection.
"""
import collections
import http.server
import io
import json
import os
import signal
import queue
import re
import socket
import socketserver
import subprocess
import sys
import threading
import time
import uuid
import wave

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")   # before anything can import onnxruntime
# ROCm's runtime registers profiling-tool hooks unless told not to, and with them, after torch's
# first GPU operation, its event thread polls a full CPU core for as long as the process lives
# (measured 2026-11-30: 1.98 CPU s per idle 2 s; 0.00 with this set). Before torch loads.
os.environ.setdefault("HSA_TOOLS_DISABLE_REGISTER", "1")
# Every copy to or from the GPU through the runtime's own pinned buffers, never by locking a
# tensor's pageable pages in place: that faulted under memory pressure (neural.GPU_ENV says more).
os.environ.setdefault("GPU_PINNED_MIN_XFER_SIZE", "65536")
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))           # src/, which holds clawed_voice
REPO = os.path.dirname(SRC)


# Where the voice renders: "cpu", "gpu" or "auto" (neural.pick_device). Not "cpu", with a GPU build of
# torch in GPU_SITE (the config's "gpu_site"; on this machine the quarantined ROCm build) and a GPU
# device node usable, torch comes from that build; a voice that finds no GPU there still runs on the
# CPU. /dev/kfd is AMD's (ROCm), /dev/nvidia0 NVIDIA's (CUDA; untested here, no NVIDIA card).
DEVICE = os.environ.get("CLAWED_VOICE_DEVICE", "cpu")
GPU_SITE = os.path.expanduser(json.load(open(os.environ.get("CLAWED_VOICE_CONFIG") or os.path.join(REPO, "research", "voice.json"))).get(
    "gpu_site", "~/.local/share/clawed-voice/quarantine/rocm-torch/site"))
GPU_NODES = ("/dev/kfd", "/dev/nvidia0")


def torch_site(bundle_site, device=DEVICE, gpu_site=GPU_SITE, nodes=GPU_NODES):
    """The site folder torch is imported from: the GPU build's when the GPU may be used."""
    if (device != "cpu" and os.path.isdir(os.path.join(gpu_site, "torch"))
            and any(os.access(n, os.R_OK | os.W_OK) for n in nodes)):
        return gpu_site
    return bundle_site


def add_paths():
    """The bundle's packages (torch, numpy, safetensors), then pyworld copied beside them, then
    ours. Only main() calls it, so a test can import this module without the bundle's numpy."""
    bundle = json.load(open(os.environ.get("CLAWED_VOICE_CONFIG") or os.path.join(REPO, "research", "voice.json")))["kokoro"]["bundle"]
    sys.path[:0] = [torch_site(os.path.join(os.path.expanduser(bundle), "site")),
                    os.path.expanduser("~/.local/share/clawed-voice/runtime/site"), SRC]


RUN = os.path.join(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"), "clawed-voice")
SOCK = os.environ.get("VOXD_SOCKET", os.path.join(RUN, "voxd.sock"))
SETTINGS_PATH = os.path.expanduser("~/.config/clawed-voice/settings.json")
PARAKEET = os.path.expanduser(json.load(open(os.environ.get("CLAWED_VOICE_CONFIG") or os.path.join(REPO, "research", "voice.json"))).get(
    "parakeet", "~/.local/share/clawed-voice/quarantine/parakeet"))
IDLE_EXIT_S = int(os.environ.get("VOXD_IDLE_EXIT_S", "1800"))
PING_S = 15
PARTIAL_S = 1.0
SR_OUT, SR_IN = 24000, 16000
SENTENCE_GAP_EXTRA_MS = 45       # joins.MEASURED_EXTRA_MS: pauses measure like the engine's
ENVELOPE_HZ = 20                 # the loudness sent with each sentence, for the Voice pane's visualizer
WAVE_HZ = 100                    # the low end's loudness, for the visualizer's spikes
WAVE_FLOOR = 0.05                # the quietest sentence peak scaled to full (the voice's is 0.16-0.22)
BANDS_HZ, BANDS = 20, 60         # the spectrum, for the visualizer's other look: 60 bands, 80 Hz to 10 kHz
MAX_HOLD_S = 1.0                 # the longest the first sentence waits so the second won't be late

DEFAULTS = {"rate": 1.0, "pitch": -2, "glados": 1.0, "softness": 0.5, "softness_low": True, "brightness": True,
            "air": True, "read_aloud": "speak", "talk": "tap", "after": "fill", "mic": "default"}
RANGES = {"rate": (0.75, 1.25), "pitch": (-5, 2), "glados": (0.0, 1.0), "softness": (0.0, 1.0)}
CHOICES = {"read_aloud": ("off", "speak", "all"), "talk": ("tap", "hold"), "after": ("fill", "send")}
BOOLS = ("softness_low", "brightness", "air")
# Names the settings had before 2026-12-02; a settings file that still uses them is read with the new ones.
RENAMED = {"singer": "softness", "song_down": "softness_low", "song_eq": "brightness"}
PLAY = ["pw-cat", "--playback", "--raw", "--rate", str(SR_OUT), "--channels", "1", "--format", "s16",
        "--media-role", "Communication",
        *(["--target", os.environ["VOXD_PLAY_TARGET"]] if os.environ.get("VOXD_PLAY_TARGET") else []), "-"]
RECORD = ["pw-cat", "--record", "--raw", "--rate", str(SR_IN), "--channels", "1", "--format", "s16"]


def envelope(y):
    """A sentence's loudness, ENVELOPE_HZ times a second, 0 at -45 dBFS or under, 1 at -10 or over."""
    import numpy as np
    hop = SR_OUT // ENVELOPE_HZ
    n = len(y) // hop
    if n == 0:
        return []
    rms = np.sqrt(np.mean(np.asarray(y[: n * hop], dtype=np.float64).reshape(n, hop) ** 2, axis=1))
    db = 20 * np.log10(rms + 1e-9)
    return [round(float(v), 2) for v in np.clip((db + 45) / 35, 0, 1)]


def loudness_wave(y):
    """How loud the sentence's low end is, WAVE_HZ times a second, as whole numbers 0 to 100: the
    audio under about 300 Hz (a Hann window 81 samples long), scaled so its 99.5th percentile is
    100 (that peak never under WAVE_FLOOR, so a near-silent sentence stays small), compressed to
    the power 0.7, the highest value in each 10 ms, smoothed over three. The same steps as the
    visualizer mockup chosen for the Voice pane."""
    import numpy as np
    x = np.asarray(y, dtype=np.float64)
    hop = SR_OUT // WAVE_HZ
    n = len(x) // hop
    if n == 0:
        return []
    k = np.hanning(81)
    low = np.abs(np.convolve(x, k / k.sum(), mode="same"))
    peak = max(float(np.percentile(low, 99.5)), WAVE_FLOOR)
    v = np.clip(low / peak, 0, 1) ** 0.7
    block = v[: n * hop].reshape(n, hop).max(axis=1)
    smooth = np.convolve(np.pad(block, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return [int(round(100 * float(s))) for s in smooth]


def band_levels(y):
    """The sentence's spectrum, BANDS_HZ times a second: for each moment, a 2048-point FFT of the
    audio up to it (Hann window), the mean magnitude in each of BANDS log-spaced bands from 80 Hz
    to 10 kHz, in dB with the top band lifted about 6 dB, then 0 at -10 dB and 100 at 35 dB, as
    whole numbers. Raw: the pane adds the quick rise and slow fall. The mockups' steps."""
    import numpy as np
    x = np.asarray(y, dtype=np.float64)
    hop = SR_OUT // BANDS_HZ
    n = len(x) // hop
    if n == 0:
        return []
    size = 2048
    padded = np.concatenate([np.zeros(size), x])
    starts = (np.arange(n) + 1) * hop                       # the window ends where hop n ends
    frames = np.stack([padded[s:s + size] for s in starts])
    spec = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1))
    edges = np.geomspace(80, 10000, BANDS + 1)
    freqs = np.fft.rfftfreq(size, 1 / SR_OUT)
    cols = []
    for b in range(BANDS):
        ix = np.flatnonzero((freqs >= edges[b]) & (freqs < edges[b + 1]))
        if len(ix) == 0:                                    # bands narrower than a bin take the nearest
            ix = np.array([np.argmin(np.abs(freqs - edges[b]))])
        cols.append(spec[:, ix].mean(axis=1))
    db = 20 * np.log10(np.stack(cols, axis=1) + 1e-9) + 6 * np.log2(edges[:-1] / 80) / 7
    level = np.clip((db + 10) / 45, 0, 1)
    return [[int(round(100 * float(v))) for v in row] for row in level]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Settings:
    def __init__(self, path=SETTINGS_PATH):
        self.path, self.lock = path, threading.Lock()
        self.values = dict(DEFAULTS)
        try:
            stored = json.load(open(path))
            self.values.update(self.check({RENAMED.get(k, k): v for k, v in stored.items()}))
        except (OSError, ValueError) as exc:
            if os.path.exists(path):
                log("settings file ignored:", exc)

    @staticmethod
    def check(changes):
        """The changes, validated and typed; raises ValueError naming the first bad one."""
        out = {}
        for k, v in changes.items():
            if k not in DEFAULTS:
                raise ValueError(f"unknown setting {k!r}")
            if k in RANGES:
                lo, hi = RANGES[k]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                    raise ValueError(f"{k} must be a number from {lo} to {hi}")
                if k == "pitch" and float(v) != int(v):
                    raise ValueError("pitch must be a whole number of semitones")
                v = int(v) if k == "pitch" else float(v)
            elif k in CHOICES:
                if v not in CHOICES[k]:
                    raise ValueError(f"{k} must be one of {', '.join(CHOICES[k])}")
            elif k in BOOLS:
                if not isinstance(v, bool):
                    raise ValueError(f"{k} must be true or false")
            elif not isinstance(v, str) or not v:
                raise ValueError(f"{k} must be a non-empty string")
            out[k] = v
        return out

    def update(self, changes):
        checked = self.check(changes)
        with self.lock:
            self.values.update(checked)
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.values, f, indent=1)
            os.replace(tmp, self.path)
            return dict(self.values)

    def snapshot(self):
        with self.lock:
            return dict(self.values)


class Events:
    def __init__(self):
        self.lock, self.subs = threading.Lock(), []

    def subscribe(self):
        q = queue.Queue(maxsize=500)
        with self.lock:
            self.subs.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subs:
                self.subs.remove(q)

    def publish(self, event):
        with self.lock:
            for q in list(self.subs):
                try:
                    q.put_nowait(event)
                except queue.Full:       # a client that stopped reading: drop it
                    self.subs.remove(q)


class Speaker:
    def __init__(self, svc):
        self.svc = svc
        self.lock = threading.Lock()
        self.front_lock = threading.Lock()
        self.render_lock = threading.Lock()   # the voice seeds torch's global generator: one render at a time
        self.speeds = collections.deque(maxlen=40)   # (tokens, render seconds) of recent sentences
        self.gen = 0
        self.jobs = queue.Queue()
        self.play_q = queue.Queue(maxsize=2)
        self.proc = None
        self.now = None              # {id, index, count, sentence} while a sentence plays
        self.pending = 0
        self.unpaused = threading.Event()   # cleared while paused
        self.unpaused.set()
        for loop in (self._render_loop, self._play_loop):
            threading.Thread(target=loop, daemon=True).start()

    def say(self, text, mode="queue", source="mcp"):
        aloud = self.svc.settings.snapshot()["read_aloud"]
        if (source == "mcp" and aloud == "off") or (source == "reply" and aloud != "all"):
            return {"id": None, "sentences": 0, "est_seconds": 0, "dropped_tags": [], "muted": True}
        if mode == "replace":
            self.stop()
        if source in ("reply", "read"):     # a reply in Markdown: code, URLs and markers go
            from clawed_voice.clean import for_speech
            text = for_speech(text)
        if not self.svc.voice_ready.wait(180):
            raise RuntimeError("the voice is still loading")
        with self.front_lock:               # the front end keeps per-call state
            sents, dropped = self.svc.voice.sentences(text)
        job = {"id": uuid.uuid4().hex[:12], "sentences": sents, "gen": self.gen}
        if sents:
            with self.lock:
                self.pending += 1
            self.jobs.put(job)
        words = sum(len(s.split()) for s, _, _ in sents)
        return {"id": job["id"], "sentences": len(sents), "est_seconds": round(words / 2.6 + 0.5 * len(sents), 1),
                "dropped_tags": dropped}

    def render_wav(self, text, source="test"):
        """The whole text rendered with the current settings, pauses included, as WAV bytes,
        without playing it (POST /render)."""
        if source in ("reply", "read"):
            from clawed_voice.clean import for_speech
            text = for_speech(text)
        if not self.svc.voice_ready.wait(180):
            raise RuntimeError("the voice is still loading")
        with self.front_lock:
            sents, _ = self.svc.voice.sentences(text)
        pcm = bytearray()
        for i, (_, phrases, pause) in enumerate(sents):
            t0 = time.time()
            with self.render_lock:
                y = self.svc.voice.render(phrases, self.svc.settings.snapshot())
            log(f"render {i + 1}/{len(sents)}: {len(y) / SR_OUT:.2f} s of audio in {time.time() - t0:.2f} s;", self.svc.voice.timings)
            pcm += (y.clip(-1, 1) * 32767).astype("<i2").tobytes()
            if i < len(sents) - 1:
                pcm += b"\0\0" * int(SR_OUT * (pause + SENTENCE_GAP_EXTRA_MS) / 1000)
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR_OUT)
            w.writeframes(bytes(pcm))
        return out.getvalue()

    def pause(self):
        """Holds playback where it is: the playing sentence's player is stopped mid-word (SIGSTOP;
        on SIGCONT pw-cat goes on from the same sample, checked 2026-12-03: 2 s of audio with a
        1.5 s stop took 4.1 s and exited 0), and no next sentence starts until resume(). False when
        nothing is playing or it's paused already."""
        with self.lock:
            if not (self.now is not None or self.pending > 0) or not self.unpaused.is_set():
                return False
            self.unpaused.clear()
            self._signal(signal.SIGSTOP)
        self.svc.events.publish({"type": "paused"})
        return True

    def resume(self):
        with self.lock:
            if self.unpaused.is_set():
                return False
            self.unpaused.set()
            self._signal(signal.SIGCONT)
        self.svc.events.publish({"type": "resumed"})
        return True

    def _signal(self, sig):
        """Sends sig to the playing player, if there is one (the lock held)."""
        if self.proc and self.proc.poll() is None:
            try:
                os.kill(self.proc.pid, sig)
            except ProcessLookupError:
                pass

    @property
    def paused(self):
        return not self.unpaused.is_set()

    def stop(self):
        with self.lock:
            was = self.now is not None or self.pending > 0 or not self.jobs.empty()
            self.unpaused.set()          # a paused queue is dropped, not left waiting
            self.gen += 1
            self.pending = 0
            for q in (self.jobs, self.play_q):
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
            self.now = None
        if was:
            self.svc.events.publish({"type": "stopped"})
        return was

    def _render_loop(self):
        """Renders a sentence at a time into play_q while the player plays the one before. One
        thread on purpose: Kokoro and kNN-VC side by side on two threads were slower than one after
        the other (two torch thread teams on six cores, 2026-11-29). A render runs at about real
        time or a little faster, so a short first sentence before a long one would leave a gap;
        the first sentence carries `hold`, how long the player waits before starting it, predicted
        from this sentence's own render speed and the next one's length (capped at MAX_HOLD_S)."""
        while True:
            job = self.jobs.get()
            if job["gen"] != self.gen:
                continue
            sents = job["sentences"]
            count = len(sents)
            for i, (sentence, phrases, pause) in enumerate(sents):
                if job["gen"] != self.gen:
                    break
                try:
                    t0 = time.time()
                    with self.render_lock:
                        y = self.svc.voice.render(phrases, self.svc.settings.snapshot())
                    took = time.time() - t0
                    log(f"sentence {i + 1}/{count}: {len(y) / SR_OUT:.2f} s of audio in {took:.2f} s;", self.svc.voice.timings)
                except Exception as exc:
                    log("render failed:", repr(exc))
                    self.svc.events.publish({"type": "error", "id": job["id"], "message": f"render failed: {exc}"})
                    continue
                pcm = (y.clip(-1, 1) * 32767).astype("<i2").tobytes()
                shape = {"envelope": envelope(y), "seconds": round(len(y) / SR_OUT, 2),
                         "wave": loudness_wave(y), "wave_hz": WAVE_HZ, "bands": band_levels(y), "bands_hz": BANDS_HZ}
                gap = b"\0\0" * int(SR_OUT * (pause + SENTENCE_GAP_EXTRA_MS) / 1000) if i < count - 1 else b""
                size = lambda ph: sum(len(p["ids"]) for p in ph)
                self.speeds.append((size(phrases), took))
                hold = 0.0
                if i == 0 and count > 1:
                    next_render = self._predict(size(sents[1][1]), size(phrases), took)
                    hold = min(MAX_HOLD_S, max(0.0, next_render - (len(y) / SR_OUT + (pause + SENTENCE_GAP_EXTRA_MS) / 1000)))
                    if hold:
                        log(f"holding the start {hold:.2f} s so the next sentence is ready in time")
                self.play_q.put((job["gen"], job["id"], i, count, sentence, pcm + gap, hold, shape))
            self.play_q.put((job["gen"], job["id"], None, count, None, None, 0.0, None))

    def _predict(self, ids, ids_now, took_now):
        """Seconds a sentence of `ids` tokens should take to render: a line fit to the last renders
        (a fixed cost per sentence plus a cost per token), or, before there are enough, this
        sentence's time scaled by length, which overestimates a longer one."""
        import numpy as np
        pts = list(self.speeds)
        if len(pts) >= 4 and len({n for n, _ in pts}) >= 3:
            b, a = np.polyfit([n for n, _ in pts], [t for _, t in pts], 1)
            if b > 0:
                return max(0.0, a) + b * ids
        return took_now * ids / max(1, ids_now)

    def _play_loop(self):
        while True:
            gen, jid, index, count, sentence, pcm, hold, shape = self.play_q.get()
            if gen != self.gen:
                continue
            if hold:
                time.sleep(hold)
                if gen != self.gen:
                    continue
            while not self.unpaused.wait(0.25) and gen == self.gen:
                pass                      # paused between sentences: the next waits for resume()
            if gen != self.gen:
                continue
            if index is None:
                with self.lock:
                    self.now = None
                    self.pending = max(0, self.pending - 1)
                self.svc.events.publish({"type": "spoken", "id": jid})
                continue
            with self.lock:
                self.now = {"id": jid, "index": index, "count": count, "sentence": sentence}
            self.svc.events.publish({"type": "speaking", **self.now, **(shape or {})})
            try:
                with self.lock:
                    if gen != self.gen:
                        continue
                    self.proc = subprocess.Popen(PLAY, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    proc = self.proc
                step = SR_OUT // 10 * 2
                for at in range(0, len(pcm), step):
                    if gen != self.gen:
                        break
                    proc.stdin.write(pcm[at:at + step])
                proc.stdin.close()
                proc.wait()
            except (BrokenPipeError, OSError) as exc:
                if gen == self.gen:
                    log("playback failed:", repr(exc))

    def status(self):
        with self.lock:
            return dict(self.now) if self.now else None, self.pending


class SttWorker:
    def __init__(self):
        py = os.path.join(PARAKEET, "python", "bin", "python3")
        self.proc = subprocess.Popen([py, "-I", os.path.join(HERE, "stt_worker.py"), PARAKEET], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)
        self.lock = threading.Lock()
        self.n = 0
        line = self.proc.stdout.readline()
        if not json.loads(line or "{}").get("ready"):
            raise RuntimeError("the speech-to-text worker didn't start")

    def transcribe(self, pcm):
        with self.lock:
            self.n += 1
            path = os.path.join(RUN, f"stt-{self.n % 2}.wav")
            try:
                with wave.open(path, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SR_IN)
                    w.writeframes(pcm)
                self.proc.stdin.write(json.dumps({"id": self.n, "path": path}) + "\n")
                self.proc.stdin.flush()
                reply = json.loads(self.proc.stdout.readline() or "{}")
            finally:
                # The recording is the speaker's own voice: gone as soon as the worker has read it,
                # not left in the runtime folder until a reboot (found on the 3090 Ti test, 2026-12-16).
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply.get("text", "")


class Listener:
    def __init__(self, svc):
        self.svc = svc
        self.lock = threading.Lock()
        self.proc = None
        self.buf = bytearray()
        self.session = None
        self.partial = ""

    @property
    def active(self):
        return self.proc is not None

    def start(self, session=None):
        self.svc.speaker.stop()
        with self.lock:
            if self.proc is not None:
                return
            mic = self.svc.settings.snapshot()["mic"]
            argv = RECORD + (["--target", mic] if mic != "default" else [])
            self.proc = subprocess.Popen(argv + ["-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.buf = bytearray()
            self.partial = ""
            self.session = session or self.svc.last_session
            proc = self.proc
        threading.Thread(target=self._read, args=(proc,), daemon=True).start()
        threading.Thread(target=self._partials, args=(proc,), daemon=True).start()
        self.svc.events.publish({"type": "listening", "session": self.session})

    def _read(self, proc):
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
            if not chunk:
                break
            with self.lock:
                if self.proc is proc:
                    self.buf += chunk

    def _partials(self, proc):
        while True:
            time.sleep(PARTIAL_S)
            with self.lock:
                if self.proc is not proc:
                    return
                pcm = bytes(self.buf)
            if len(pcm) < SR_IN or not self.svc.stt_ready.is_set():
                continue
            try:
                text = self.svc.stt.transcribe(pcm)
            except Exception as exc:
                log("partial failed:", repr(exc))
                continue
            with self.lock:
                if self.proc is not proc:
                    return
                if text != self.partial:
                    self.partial = text
                    self.svc.events.publish({"type": "partial", "text": text})

    def _end(self):
        with self.lock:
            proc, self.proc = self.proc, None
            pcm, session = bytes(self.buf), self.session
            self.buf, self.partial = bytearray(), ""
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(2)
            except subprocess.TimeoutExpired:
                proc.kill()
        return proc, pcm, session

    def stop(self):
        proc, pcm, session = self._end()
        if proc is None:
            return ""
        text = ""
        if len(pcm) >= SR_IN // 4 and self.svc.stt_ready.wait(60):
            t0 = time.time()
            text = self.svc.stt.transcribe(pcm)
            import numpy as np
            x = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
            log(f"heard {len(x) / SR_IN:.1f} s, peak {20 * np.log10(np.abs(x).max() + 1e-9):.0f} dBFS, "
                f"transcribed in {time.time() - t0:.2f} s: {text!r}")
        self.svc.events.publish({"type": "transcript", "text": text, "session": session})
        return text

    def cancel(self):
        proc, _, _ = self._end()
        if proc is not None:
            self.svc.events.publish({"type": "cancelled"})


def load_voice(device=None):
    from clawed_voice.neural import NeuralVoice
    return NeuralVoice(log=lambda m: log("voice:", m), device=device or DEVICE)


# A crash in the GPU runtime aborts the process, so voxd can't catch it or tell the client that
# asked. Instead: voxd keeps what it's doing in RUN/state.json; the unit's ExecStopPost runs
# `voxd.py --after-exit`, which saves how it ended (systemd's SERVICE_RESULT, EXIT_CODE and
# EXIT_STATUS) with that phase to RUN/last-exit.json; the next voxd reads it, logs it, puts it in
# /status as last_crash and sends it as an error event once the voice is ready.
STATE_FILE, LAST_EXIT_FILE = "state.json", "last-exit.json"
LOADING = "loading the voice"
ENDINGS = {"core-dump": "crashed", "signal": "was killed", "oom-kill": "ran out of memory and was killed",
           "exit-code": "exited with an error", "timeout": "didn't stop in time", "watchdog": "hung"}


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def set_phase(phase, device=None):
    """What voxd is doing now, for --after-exit to report if voxd dies."""
    try:
        _write_json(os.path.join(RUN, STATE_FILE), {"pid": os.getpid(), "phase": phase, "device": device, "since": time.time()})
    except OSError as exc:
        log("couldn't write the state file:", repr(exc))


def after_exit(environ=os.environ):
    """The unit's ExecStopPost: how voxd ended and what it was doing, into RUN/last-exit.json."""
    os.makedirs(RUN, mode=0o700, exist_ok=True)
    state_path = os.path.join(RUN, STATE_FILE)
    try:
        state = json.load(open(state_path))
    except (OSError, ValueError):
        state = {}
    _write_json(os.path.join(RUN, LAST_EXIT_FILE), {
        "result": environ.get("SERVICE_RESULT", ""), "code": environ.get("EXIT_CODE", ""),
        "status": environ.get("EXIT_STATUS", ""), "at": time.time(),
        "phase": state.get("phase"), "device": state.get("device")})
    try:
        os.remove(state_path)
    except OSError:
        pass


def last_crash():
    """The last voxd's end as after_exit saved it, with a message, when it wasn't a clean one (an
    idle exit or a stop is "success"). Reading it removes it: one crash, one report."""
    path = os.path.join(RUN, LAST_EXIT_FILE)
    try:
        rec = json.load(open(path))
    except (OSError, ValueError):
        return None
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if not isinstance(rec, dict) or rec.get("result") in ("success", "", None):
        return None
    when = time.strftime("%H:%M:%S", time.localtime(rec.get("at") or 0))
    what = f" while {rec['phase']}" if rec.get("phase") else ""
    where = " on the GPU" if rec.get("phase") == LOADING and rec.get("device") not in (None, "cpu") else ""
    how = " ".join(str(rec.get(k) or "") for k in ("code", "status")).strip()
    rec["message"] = (f"the last voxd {ENDINGS.get(rec['result'], rec['result'])} at {when}{what}{where}"
                      + (f" ({how})" if how else ""))
    return rec


def trace_crashes():
    """On a fatal signal (the GPU runtime's abort, a segfault), every thread's Python stack goes
    to stderr, so the journal shows where voxd was. The unit keeps no core file."""
    import faulthandler
    faulthandler.enable(file=sys.stderr, all_threads=True)


class Service:
    """voxd's state. load_voice and load_stt make the two models (tests pass stand-ins); with
    idle_exit the process ends after IDLE_EXIT_S without a request."""

    def __init__(self, settings_path=SETTINGS_PATH, load_voice=load_voice, load_stt=None, idle_exit=True):
        self.load_voice, self.load_stt = load_voice, load_stt or SttWorker
        self.settings = Settings(settings_path)
        self.events = Events()
        self.voice = None
        self.stt = None
        self.voice_ready, self.stt_ready = threading.Event(), threading.Event()
        self.speaker = Speaker(self)
        self.listener = Listener(self)
        self.last_session = None
        self.last_activity = time.time()
        crash = self.last_crash = last_crash()
        # A GPU crash while loading would likely come back on the next try and loop (Restart=on-
        # failure), so this voxd loads on the CPU, as a GPU render that fails already does (neural.py).
        # Running out of memory isn't the GPU's doing: that one retries as it was.
        self.voice_on_cpu = bool(crash and crash.get("phase") == LOADING and crash.get("device") not in (None, "cpu")
                                 and crash.get("result") != "oom-kill")
        if self.voice_on_cpu:
            crash["message"] += "; this voxd loads the voice on the CPU, the next one tries the GPU again"
        if crash:
            log(crash["message"])
        threading.Thread(target=self._load, daemon=True).start()
        if idle_exit:
            threading.Thread(target=self._idle_watch, daemon=True).start()

    def _load(self):
        set_phase("loading dictation")
        try:
            self.stt = self.load_stt()
            self.stt_ready.set()
            log("speech-to-text ready")
        except Exception as exc:
            log("speech-to-text failed:", repr(exc))
            self.events.publish({"type": "error", "message": f"dictation isn't available: {exc}"})
        cpu = self.voice_on_cpu
        set_phase(LOADING, "cpu" if cpu else DEVICE)
        try:
            self.voice = self.load_voice(device="cpu") if cpu else self.load_voice()
            self.voice_ready.set()
            set_phase("running", getattr(self.voice, "device", None))
            log("voice ready")
        except Exception as exc:
            set_phase("running without the voice")
            log("voice failed:", repr(exc))
            self.events.publish({"type": "error", "message": f"the voice didn't load: {exc}"})
        self.events.publish({"type": "hello", "status": self.status()})
        if self.last_crash:
            self.events.publish({"type": "error", "message": self.last_crash["message"]})

    def _idle_watch(self):
        while True:
            time.sleep(60)
            now_speaking, pending = self.speaker.status()
            busy = now_speaking is not None or pending or self.listener.active
            if not busy and time.time() - self.last_activity > IDLE_EXIT_S:
                log(f"idle for {IDLE_EXIT_S} s, exiting; the socket starts me again")
                os._exit(0)

    def touch(self):
        self.last_activity = time.time()

    def status(self):
        speaking, pending = self.speaker.status()
        state = "listening" if self.listener.active else ("speaking" if speaking or pending else "idle")
        return {"state": state, "speaking": speaking, "paused": self.speaker.paused, "listening": self.listener.active,
                "partial": self.listener.partial, "settings": self.settings.snapshot(),
                "ready": {"voice": self.voice_ready.is_set(), "stt": self.stt_ready.is_set()}, "queue": pending,
                "last_crash": self.last_crash}

    def lexicon(self, body):
        """POST /lexicon: {word, say} saves a word in the person's own lexicon ("say" a respelling like
        "JAY-sun", or "letters" to spell it); {word, remove: true} takes it out. The voice picks the
        change up on its next sentence."""
        from clawed_voice import frontend
        word = body.get("word")
        if not isinstance(word, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9'.-]{0,63}", word):
            raise ValueError("word must be letters (digits, ' . - allowed after the first)")
        if body.get("remove"):
            frontend.save_user_word(word, None)
            return {"word": word.lower(), "removed": True}
        say = body.get("say")
        if not isinstance(say, str) or not say.strip():
            raise ValueError("say is required: a respelling like JAY-sun, or letters")
        if say.strip().lower() in ("letters", "spell", "spell it", "spelled"):
            phones = frontend.spell(re.sub(r"[^A-Za-z]", "", word))[0]
        else:
            phones = frontend.respell_to_phones(say)
        if not phones:
            raise ValueError(f"couldn't read {say!r} as a respelling: write it like sis-temm-DEE")
        frontend.save_user_word(word, phones)
        return {"word": word.lower(), "phones": " ".join(phones), "say": frontend.phones_to_respelling(phones)}

    def devices(self):
        try:
            out = subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=5).stdout
            nodes = json.loads(out)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return {"sources": []}
        default = ""
        for n in nodes:
            if n.get("type") == "PipeWire:Interface:Metadata":
                for m in n.get("metadata", []):
                    if m.get("key") == "default.audio.source":
                        default = (m.get("value") or {}).get("name", "")
        sources = []
        for n in nodes:
            props = (n.get("info") or {}).get("props") or {}
            if props.get("media.class") == "Audio/Source":
                name = props.get("node.name", "")
                sources.append({"id": name, "name": props.get("node.description") or name, "isDefault": name == default})
        return {"sources": sources}


SVC = None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "voxd/0.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        data = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("the body must be a JSON object")
        return data

    def do_GET(self):
        if self.path == "/events":
            return self._events()
        if self.path not in ("/status",):
            SVC.touch()
        if self.path == "/status":
            return self._json(200, SVC.status())
        if self.path == "/settings":
            return self._json(200, SVC.settings.snapshot())
        if self.path == "/devices":
            return self._json(200, SVC.devices())
        if self.path == "/lexicon":
            from clawed_voice import frontend
            return self._json(200, {"words": [{"word": w.lower(), "phones": " ".join(p), "say": frontend.phones_to_respelling(p)}
                                              for w, p in sorted(frontend.user_words().items())]})
        self._json(404, {"error": f"no such path: {self.path}"})

    def do_POST(self):
        SVC.touch()
        try:
            body = self._body()
            if self.path == "/speak":
                text = body.get("text")
                if not isinstance(text, str) or not text.strip():
                    return self._json(400, {"error": "text is required"})
                if body.get("session"):
                    SVC.last_session = body["session"]
                return self._json(200, SVC.speaker.say(text, body.get("mode", "queue"), body.get("source", "mcp")))
            if self.path == "/render":
                text = body.get("text")
                if not isinstance(text, str) or not text.strip():
                    return self._json(400, {"error": "text is required"})
                wav = SVC.speaker.render_wav(text, body.get("source", "test"))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.end_headers()
                self.wfile.write(wav)
                return None
            if self.path == "/lexicon":
                return self._json(200, SVC.lexicon(body))
            if self.path == "/stop":
                return self._json(200, {"stopped": SVC.speaker.stop()})
            if self.path == "/pause":
                return self._json(200, {"paused": SVC.speaker.pause()})
            if self.path == "/resume":
                return self._json(200, {"resumed": SVC.speaker.resume()})
            if self.path == "/listen/start":
                if body.get("session"):
                    SVC.last_session = body["session"]
                SVC.listener.start(body.get("session"))
                return self._json(200, {"ok": True})
            if self.path == "/listen/stop":
                return self._json(200, {"text": SVC.listener.stop()})
            if self.path == "/listen/cancel":
                SVC.listener.cancel()
                return self._json(200, {"ok": True})
            if self.path == "/session":
                SVC.last_session = body.get("session") or SVC.last_session
                return self._json(200, {"ok": True})
            if self.path == "/settings":
                values = SVC.settings.update(body)
                SVC.events.publish({"type": "settings", "settings": values})
                return self._json(200, values)
            return self._json(404, {"error": f"no such path: {self.path}"})
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except RuntimeError as exc:
            return self._json(503, {"error": str(exc)})

    def _events(self):
        q = SVC.events.subscribe()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write((json.dumps({"type": "hello", "status": SVC.status()}) + "\n").encode())
            self.wfile.flush()
            while True:
                try:
                    ev = q.get(timeout=PING_S)
                except queue.Empty:
                    ev = {"type": "ping"}
                self.wfile.write((json.dumps(ev) + "\n").encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            SVC.events.unsubscribe(q)


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):   # a client that hung up: not voxd's fault
            return
        super().handle_error(request, client_address)


def make_server(path):
    """The server on systemd's socket (fd 3) when it passed one, else bound to path (0600)."""
    if os.environ.get("LISTEN_FDS") == "1" and os.environ.get("LISTEN_PID") == str(os.getpid()):
        server = Server(path, Handler, bind_and_activate=False)
        server.socket.close()
        server.socket = socket.socket(fileno=3)
        log("socket from systemd:", server.socket.getsockname())
        return server
    if os.path.exists(path):
        os.unlink(path)
    old = os.umask(0o177)               # the socket is never group- or world-writable, even briefly
    try:
        server = Server(path, Handler)
    finally:
        os.umask(old)
    log("listening on", path)
    return server


def main():
    global SVC
    if sys.argv[1:] == ["--after-exit"]:
        return after_exit()
    trace_crashes()
    add_paths()
    os.makedirs(RUN, mode=0o700, exist_ok=True)
    server = make_server(SOCK)
    SVC = Service()
    server.serve_forever()


if __name__ == "__main__":
    main()
