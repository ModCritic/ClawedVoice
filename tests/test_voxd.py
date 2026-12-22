"""voxd over its real socket, with stand-ins for the models and for pw-cat: settings checks and
storage, speaking in order, stop, muting, dictation and cancel. Each check has a negative control."""
import http.client
import io
import json
import os
import socket
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "clawed_voice", "service"))
import voxd  # noqa: E402

SENT_S = 0.2


class FakeVoice:
    """Splits at periods; each sentence is SENT_S of a tone. renders: what it was asked for."""

    def __init__(self):
        self.renders = []
        self.texts = []
        self.timings = {}

    def sentences(self, text):
        self.texts.append(text)
        out = [s.strip() for s in text.split(".") if s.strip()]
        return [(s, [{"ids": [0] * (4 * len(s))}], 300) for s in out], []

    def render(self, phrases, settings):
        self.renders.append(settings)
        return 0.3 * np.sin(np.arange(int(voxd.SR_OUT * SENT_S)) * 0.05)


class FakeStt:
    def transcribe(self, pcm):
        return f"{len(pcm)} bytes"


class UnixConn(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("voxd", timeout=10)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(10)
        self.sock.connect(self.path)


class Client:
    def __init__(self, path):
        self.path = path

    def call(self, method, url, body=None):
        c = UnixConn(self.path)
        c.request(method, url, json.dumps(body) if body is not None else None,
                  {"Content-Type": "application/json"} if body is not None else {})
        r = c.getresponse()
        data = json.loads(r.read())
        c.close()
        return r.status, data

    def events(self):
        """A thread collecting /events into a list; returns (list, stop function)."""
        got, sock = [], socket.socket(socket.AF_UNIX)
        sock.connect(self.path)
        sock.sendall(b"GET /events HTTP/1.1\r\nHost: voxd\r\n\r\n")
        f = sock.makefile("rb")
        hello = threading.Event()

        def read():
            for line in f:
                if line.startswith(b"{"):
                    got.append(json.loads(line))
                    hello.set()
        threading.Thread(target=read, daemon=True).start()
        assert hello.wait(5)
        return got, lambda: sock.close()


def wait_for(cond, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def svc(tmp_path, monkeypatch):
    played = tmp_path / "played.raw"
    monkeypatch.setattr(voxd, "PLAY", ["sh", "-c", f"cat >> {played}"])
    take = tmp_path / "take.raw"
    take.write_bytes(b"\1\0" * voxd.SR_IN)          # one second of near-silence
    monkeypatch.setattr(voxd, "RECORD", ["sh", "-c", f"cat {take}; exec sleep 60"])
    monkeypatch.setattr(voxd, "RUN", str(tmp_path))
    service = voxd.Service(str(tmp_path / "settings.json"), load_voice=FakeVoice, load_stt=FakeStt, idle_exit=False)
    assert service.voice_ready.wait(5) and service.stt_ready.wait(5)
    voxd.SVC = service
    path = str(tmp_path / "v.sock")
    server = voxd.make_server(path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    service.client, service.played, service.tmp = Client(path), played, tmp_path
    yield service
    server.shutdown()
    service.speaker.stop()
    service.listener.cancel()


def test_settings_are_checked_typed_and_kept(tmp_path):
    path = tmp_path / "s.json"
    s = voxd.Settings(str(path))
    assert s.snapshot() == voxd.DEFAULTS
    for bad in ({"rate": 3}, {"rate": True}, {"pitch": -1.5}, {"pitch": 9}, {"brightness": "yes"},
                {"read_aloud": "loud"}, {"mic": ""}, {"bogus": 1}):
        with pytest.raises(ValueError):
            s.update(bad)
    assert not path.exists()                      # nothing refused was written
    # negative control: good values pass, typed, and a new Settings reads them back
    got = s.update({"rate": 1, "pitch": -3.0, "brightness": False, "read_aloud": "all", "mic": "x"})
    assert got["rate"] == 1.0 and isinstance(got["rate"], float) and got["pitch"] == -3 and isinstance(got["pitch"], int)
    assert voxd.Settings(str(path)).snapshot() == got
    # a damaged file falls back to the defaults
    path.write_text("{not json")
    assert voxd.Settings(str(path)).snapshot() == voxd.DEFAULTS


def test_http_errors(svc):
    c = svc.client
    assert c.call("POST", "/settings", {"rate": 3})[0] == 400
    assert c.call("POST", "/settings", [1])[0] == 400
    assert c.call("POST", "/speak", {"text": "  "})[0] == 400
    assert c.call("GET", "/nope")[0] == 404
    # negative control: the same routes answer 200 with good bodies
    assert c.call("POST", "/settings", {"rate": 0.9})[1]["rate"] == 0.9
    assert c.call("GET", "/status")[1]["state"] == "idle"


def test_speaks_every_sentence_in_order(svc):
    events, close = svc.client.events()
    status, r = svc.client.call("POST", "/speak", {"text": "One. Two. Three.", "source": "test"})
    assert status == 200 and r["sentences"] == 3
    assert wait_for(lambda: any(e["type"] == "spoken" for e in events))
    close()
    kinds = [(e["type"], e.get("index")) for e in events if e["type"] != "hello"]
    assert kinds == [("speaking", 0), ("speaking", 1), ("speaking", 2), ("spoken", None)]
    # every sample reached the player, with the pause after each sentence but the last
    gap = int(voxd.SR_OUT * (300 + voxd.SENTENCE_GAP_EXTRA_MS) / 1000)
    assert svc.played.stat().st_size == 2 * (3 * int(voxd.SR_OUT * SENT_S) + 2 * gap)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_speaking_carries_the_sentence_s_loudness(svc):
    events, close = svc.client.events()
    svc.client.call("POST", "/speak", {"text": "One. Two.", "source": "test"})
    assert wait_for(lambda: any(e["type"] == "spoken" for e in events))
    close()
    first = [e for e in events if e["type"] == "speaking"][0]
    env, secs = first["envelope"], first["seconds"]
    assert secs == SENT_S and len(env) == round(SENT_S * voxd.ENVELOPE_HZ)
    assert all(0 <= x <= 1 for x in env) and max(env) > 0.5        # the fake voice's tone is loud
    # negative control: silence has an envelope of zeros
    import numpy as np
    assert set(voxd.envelope(np.zeros(voxd.SR_OUT))) == {0.0}


def test_speaking_carries_the_visualizer_s_wave_and_bands(svc):
    events, close = svc.client.events()
    svc.client.call("POST", "/speak", {"text": "One. Two.", "source": "test"})
    assert wait_for(lambda: any(e["type"] == "spoken" for e in events))
    close()
    first = [e for e in events if e["type"] == "speaking"][0]
    assert first["wave_hz"] == voxd.WAVE_HZ and len(first["wave"]) == round(SENT_S * voxd.WAVE_HZ)
    assert first["bands_hz"] == voxd.BANDS_HZ and len(first["bands"]) == round(SENT_S * voxd.BANDS_HZ)
    assert all(len(row) == voxd.BANDS for row in first["bands"])
    assert all(isinstance(x, int) and 0 <= x <= 100 for x in first["wave"])
    assert max(first["wave"]) > 80                                  # the fake voice's tone is loud


def tone(hz, amp, seconds=1.0):
    t = np.arange(int(voxd.SR_OUT * seconds)) / voxd.SR_OUT
    return amp * np.sin(2 * np.pi * hz * t)


def test_the_wave_follows_the_low_end_and_keeps_quiet_sentences_small(monkeypatch):
    loud = voxd.loudness_wave(tone(190, 0.3))
    assert len(loud) == voxd.WAVE_HZ and min(loud[2:-2]) > 90
    assert set(voxd.loudness_wave(np.zeros(voxd.SR_OUT))) == {0}     # silence is zero
    # a 4 kHz tone is far above the ~300 Hz cut, so once it's on (its first 10 ms is a click that
    # does pass) it barely registers
    assert max(voxd.loudness_wave(tone(4000, 0.3))[2:-2]) < 5
    quiet = voxd.loudness_wave(tone(190, 0.005))
    assert max(quiet) < 40                                         # the floor keeps it small
    # negative control: with no floor the same quiet tone is scaled up to full
    monkeypatch.setattr(voxd, "WAVE_FLOOR", 0.0)
    assert max(voxd.loudness_wave(tone(190, 0.005))) > 90


def test_bands_put_a_tone_in_its_own_band():
    def top_band(hz):
        rows = voxd.band_levels(tone(hz, 0.3))
        assert len(rows) == voxd.BANDS_HZ and all(len(r) == voxd.BANDS for r in rows)
        mid = np.array(rows[5:15]).mean(axis=0)
        return int(np.argmax(mid)), mid
    edges = np.geomspace(80, 10000, voxd.BANDS + 1)
    for hz in (200, 1000, 3000):
        band, mid = top_band(hz)
        assert edges[band] <= hz < edges[band + 1] * 1.09, (hz, band)  # its band, or the next by a hair
        assert mid[band] > 60
    # negative control: two tones far apart don't land in the same band
    assert top_band(200)[0] != top_band(3000)[0]
    assert np.array(voxd.band_levels(np.zeros(voxd.SR_OUT))).max() == 0   # silence is zero


def test_stop_cuts_playback_and_drops_the_queue(svc, monkeypatch):
    pidfile = svc.tmp / "player.pid"                 # a sentence that never ends, and its pid
    monkeypatch.setattr(voxd, "PLAY", ["sh", "-c", f"echo $$ > {pidfile}; exec sleep 30"])
    events, close = svc.client.events()
    svc.client.call("POST", "/speak", {"text": "One. Two. Three.", "source": "test"})
    assert wait_for(lambda: any(e["type"] == "speaking" for e in events))
    # negative control: while it plays, nothing has ended it
    time.sleep(0.5)
    assert not any(e["type"] in ("spoken", "stopped") for e in events)
    pid = int(pidfile.read_text())
    assert alive(pid)
    t = time.time()
    assert svc.client.call("POST", "/stop", {})[1] == {"stopped": True}
    assert wait_for(lambda: any(e["type"] == "stopped" for e in events), 2) and time.time() - t < 2
    assert wait_for(lambda: not alive(pid), 1)       # the sound itself ends, not just the events
    time.sleep(0.5)
    close()
    assert [e.get("index") for e in events if e["type"] == "speaking"] == [0]
    assert svc.client.call("GET", "/status")[1]["state"] == "idle"
    assert svc.client.call("POST", "/stop", {})[1] == {"stopped": False}


def test_read_aloud_mutes_by_source(svc):
    c = svc.client
    c.call("POST", "/settings", {"read_aloud": "off"})
    assert c.call("POST", "/speak", {"text": "Hi.", "source": "mcp"})[1].get("muted") is True
    assert c.call("POST", "/speak", {"text": "Hi.", "source": "reply"})[1].get("muted") is True
    assert "muted" not in c.call("POST", "/speak", {"text": "Hi.", "source": "test"})[1]
    c.call("POST", "/settings", {"read_aloud": "speak"})
    assert "muted" not in c.call("POST", "/speak", {"text": "Hi.", "source": "mcp"})[1]
    assert c.call("POST", "/speak", {"text": "Hi.", "source": "reply"})[1].get("muted") is True
    # negative control: with "all", replies play too
    c.call("POST", "/settings", {"read_aloud": "all"})
    assert "muted" not in c.call("POST", "/speak", {"text": "Hi.", "source": "reply"})[1]


def test_render_returns_a_wav_and_plays_nothing(svc):
    import wave as wavemod
    c = UnixConn(svc.client.path)
    c.request("POST", "/render", json.dumps({"text": "One. Two."}), {"Content-Type": "application/json"})
    r = c.getresponse()
    body = r.read()
    assert r.status == 200 and r.getheader("Content-Type") == "audio/wav"
    w = wavemod.open(io.BytesIO(body))
    gap = int(voxd.SR_OUT * (300 + voxd.SENTENCE_GAP_EXTRA_MS) / 1000)
    assert (w.getframerate(), w.getnframes()) == (voxd.SR_OUT, 2 * int(voxd.SR_OUT * SENT_S) + gap)
    assert not svc.played.exists()                       # nothing went to the player
    # negative control: no text, no audio
    assert svc.client.call("POST", "/render", {"text": " "})[0] == 400


def test_read_is_cleaned_and_never_muted(svc):
    c = svc.client
    c.call("POST", "/settings", {"read_aloud": "off"})
    r = c.call("POST", "/speak", {"text": "The **build** is `green`.", "source": "read"})[1]
    assert "muted" not in r and svc.voice.texts[-1] == "The build is green."
    # negative control: "cli" text goes to the voice as it was sent
    c.call("POST", "/speak", {"text": "The **build** is `green`.", "source": "cli"})
    assert svc.voice.texts[-1] == "The **build** is `green`."


def test_dictation_round_trip_and_barge_in(svc, monkeypatch):
    monkeypatch.setattr(voxd, "PLAY", ["sh", "-c", "exec sleep 30"])
    events, close = svc.client.events()
    svc.client.call("POST", "/speak", {"text": "Long. Reply.", "source": "test"})
    assert wait_for(lambda: any(e["type"] == "speaking" for e in events))
    svc.client.call("POST", "/listen/start", {"session": "abc"})
    # listening stops the speech (barge-in)
    assert wait_for(lambda: any(e["type"] == "stopped" for e in events), 2)
    assert svc.client.call("GET", "/status")[1]["state"] == "listening"
    assert wait_for(lambda: any(e["type"] == "partial" for e in events), 5)
    status, r = svc.client.call("POST", "/listen/stop", {})
    assert r["text"] == f"{2 * voxd.SR_IN} bytes"
    assert wait_for(lambda: any(e["type"] == "transcript" for e in events))
    tr = [e for e in events if e["type"] == "transcript"][0]
    assert tr == {"type": "transcript", "text": r["text"], "session": "abc"}
    # negative control: a cancelled take is never transcribed
    svc.client.call("POST", "/listen/start", {})
    time.sleep(0.3)
    svc.client.call("POST", "/listen/cancel", {})
    assert wait_for(lambda: any(e["type"] == "cancelled" for e in events))
    close()
    assert len([e for e in events if e["type"] == "transcript"]) == 1
    # the session falls back to the last one that asked
    assert [e["session"] for e in events if e["type"] == "listening"] == ["abc", "abc"]


def test_settings_reach_the_next_render(svc):
    svc.client.call("POST", "/settings", {"pitch": -4, "softness": 0.0})
    svc.client.call("POST", "/speak", {"text": "Hi.", "source": "test"})
    assert wait_for(lambda: svc.voice.renders)
    assert svc.voice.renders[-1]["pitch"] == -4 and svc.voice.renders[-1]["softness"] == 0.0
    # negative control: the defaults went into a render made before the change
    svc.client.call("POST", "/settings", {"pitch": -2})
    svc.client.call("POST", "/speak", {"text": "Again.", "source": "test"})
    assert wait_for(lambda: len(svc.voice.renders) == 2)
    assert svc.voice.renders[-1]["pitch"] == -2


def test_hold_prediction():
    sp = voxd.Speaker.__new__(voxd.Speaker)
    import collections
    sp.speeds = collections.deque(maxlen=40)
    # too few renders: this sentence's time scaled by length
    assert sp._predict(200, 100, 2.0) == pytest.approx(4.0)
    for n, t in ((50, 1.5), (100, 2.0), (150, 2.5), (200, 3.0)):
        sp.speeds.append((n, t))
    # with them, the fitted line: 1 s plus 0.01 s per token
    assert sp._predict(300, 100, 2.0) == pytest.approx(4.0)
    # negative control: the scaled guess would have said 6 s
    assert sp._predict(300, 100, 2.0) != pytest.approx(6.0)


def test_socket_is_private(svc):
    mode = os.stat(svc.client.path).st_mode & 0o777
    assert mode == 0o600


def test_the_person_teaches_a_word(svc, monkeypatch):
    from clawed_voice import frontend
    mine = svc.tmp / "lexicon.txt"
    monkeypatch.setattr(frontend, "USER_LEXICON", str(mine))
    c = svc.client
    status, r = c.call("POST", "/lexicon", {"word": "voxd", "say": "VOKS-dee"})
    assert status == 200 and r["phones"] == "V AA1 K S D IY0" and r["say"].startswith("VAHKS")
    assert frontend.user_words(str(mine))["voxd"] == ["V", "AA1", "K", "S", "D", "IY0"]
    c.call("POST", "/lexicon", {"word": "voxd", "say": "letters"})            # replaced, not added
    assert open(mine).read().count("VOXD") == 1
    assert c.call("GET", "/lexicon")[1]["words"][0]["word"] == "voxd"
    assert c.call("POST", "/lexicon", {"word": "voxd", "remove": True})[1]["removed"] is True
    assert "voxd" not in frontend.user_words(str(mine))
    # negative controls: a bad word, an unreadable respelling, nothing to say
    assert c.call("POST", "/lexicon", {"word": "rm -rf", "say": "x"})[0] == 400
    assert c.call("POST", "/lexicon", {"word": "zz", "say": "zz-xx"})[0] == 400
    assert c.call("POST", "/lexicon", {"word": "zz"})[0] == 400


def test_torch_comes_from_the_gpu_build_only_when_the_gpu_may_be_used(tmp_path):
    cpu, rocm = tmp_path / "cpu", tmp_path / "rocm"
    (rocm / "torch").mkdir(parents=True)
    cpu.mkdir()
    kfd, nvidia = tmp_path / "kfd", tmp_path / "nvidia0"
    kfd.write_text("")
    nvidia.write_text("")
    missing = str(tmp_path / "no-node")
    pick = lambda device, nodes=(str(kfd), missing), rocm=str(rocm): voxd.torch_site(
        str(cpu), device=device, gpu_site=rocm, nodes=nodes)
    assert pick("auto") == str(rocm) and pick("gpu") == str(rocm)
    assert pick("auto", nodes=(missing, str(nvidia))) == str(rocm)   # NVIDIA's node alone does too
    assert pick("cpu") == str(cpu)                                   # the control: asked for the CPU
    assert pick("auto", nodes=(missing,)) == str(cpu)                # no GPU device node
    assert pick("auto", rocm=str(tmp_path / "missing")) == str(cpu)  # no GPU build
    assert voxd.DEVICE == os.environ.get("CLAWED_VOICE_DEVICE", "cpu")


def test_the_voice_takes_the_gpu_only_when_it_works():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from clawed_voice.neural import pick_device

    class FakeTorch:
        def __init__(self, available, broken=False):
            self.available, self.broken, self.__version__ = available, broken, "test"
            self.cuda = self

        def is_available(self):
            return self.available

        def get_device_name(self, i):
            return "fake GPU"

        def ones(self, n, device):
            if self.broken:
                raise RuntimeError("HIP error: invalid device function")
            return np.ones(n)

    said = []
    assert pick_device("auto", FakeTorch(True), said.append) == "cuda"
    assert pick_device("gpu", FakeTorch(True), said.append) == "cuda"
    assert pick_device("cpu", FakeTorch(True), said.append) == "cpu"     # the control
    assert pick_device("auto", FakeTorch(False), said.append) == "cpu"
    assert pick_device("gpu", FakeTorch(True, broken=True), said.append) == "cpu"
    assert any("invalid device function" in m for m in said)
    with pytest.raises(ValueError):
        pick_device("rocm", FakeTorch(True))


def test_a_settings_file_with_the_old_names_still_loads(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"singer": 0.25, "song_down": False, "song_eq": False, "rate": 0.9}))
    got = voxd.Settings(str(path)).snapshot()
    assert (got["softness"], got["softness_low"], got["brightness"], got["rate"]) == (0.25, False, False, 0.9)
    # negative control: a name that was never a setting still makes the file be ignored
    path.write_text(json.dumps({"bogus": 1, "rate": 0.9}))
    assert voxd.Settings(str(path)).snapshot() == voxd.DEFAULTS


def end_with(run, result, code, status, phase=None, device=None):
    """What the unit's ExecStopPost leaves after a voxd that was in `phase` ends this way."""
    if phase:
        voxd.set_phase(phase, device)
    voxd.after_exit({"SERVICE_RESULT": result, "EXIT_CODE": code, "EXIT_STATUS": status})
    assert not (run / voxd.STATE_FILE).exists()


def test_the_next_voxd_reads_how_the_last_one_ended(tmp_path, monkeypatch):
    monkeypatch.setattr(voxd, "RUN", str(tmp_path))
    end_with(tmp_path, "core-dump", "dumped", "ABRT", voxd.LOADING, "gpu")
    crash = voxd.last_crash()
    assert crash["result"] == "core-dump" and crash["device"] == "gpu"
    assert crash["message"].startswith("the last voxd crashed at ")
    assert crash["message"].endswith("while loading the voice on the GPU (dumped ABRT)")
    assert voxd.last_crash() is None                    # read once: one crash, one report
    end_with(tmp_path, "oom-kill", "killed", "KILL", "running", "cuda")
    assert "ran out of memory and was killed" in voxd.last_crash()["message"]
    # the controls: an idle exit or a stop ends in "success", and nothing is reported
    end_with(tmp_path, "success", "exited", "0", "running", "cuda")
    assert voxd.last_crash() is None
    assert voxd.last_crash() is None                    # and no file at all


class Gate:
    """load_stt for a Service: waits until the test has subscribed to its events."""

    def __init__(self):
        self.open = threading.Event()

    def __call__(self):
        assert self.open.wait(5)
        return FakeStt()


@pytest.mark.parametrize("result, phase, device, on_cpu", [
    ("core-dump", voxd.LOADING, "gpu", True),
    ("signal", voxd.LOADING, "auto", True),
    ("oom-kill", voxd.LOADING, "gpu", False),          # the controls: not the GPU's doing,
    ("core-dump", "running", "cuda", False),           # not while loading,
    ("core-dump", voxd.LOADING, "cpu", False),         # already on the CPU,
    ("success", voxd.LOADING, "gpu", False),           # or a clean stop
])
def test_after_a_crash_loading_on_the_gpu_the_voice_loads_on_the_cpu(tmp_path, monkeypatch, result, phase, device, on_cpu):
    monkeypatch.setattr(voxd, "RUN", str(tmp_path))
    end_with(tmp_path, result, "dumped", "ABRT", phase, device)
    asked = []

    def load_voice(**kw):
        asked.append(kw)
        return FakeVoice()
    gate = Gate()
    svc = voxd.Service(str(tmp_path / "settings.json"), load_voice=load_voice, load_stt=gate, idle_exit=False)
    events = svc.events.subscribe()
    gate.open.set()
    assert svc.voice_ready.wait(5)
    hello = events.get(timeout=5)
    assert hello["type"] == "hello"
    assert asked == ([{"device": "cpu"}] if on_cpu else [{}])
    crash = svc.status()["last_crash"]
    if result == "success":
        assert crash is None and events.empty()
        return
    assert hello["status"]["last_crash"] == crash
    assert events.get(timeout=5) == {"type": "error", "message": crash["message"]}
    assert ("this voxd loads the voice on the CPU" in crash["message"]) == on_cpu
    assert json.load(open(tmp_path / voxd.STATE_FILE))["phase"] == "running"


def test_a_crash_prints_every_thread_s_python_stack(tmp_path):
    import subprocess
    code = ("import os, resource, sys, threading, time; sys.path.insert(0, sys.argv[1]); import voxd\n"
            "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"       # no core file from the test
            "if sys.argv[2] == 'on': voxd.trace_crashes()\n"
            "def loading_the_voice(): time.sleep(30)\n"
            "threading.Thread(target=loading_the_voice, daemon=True).start(); time.sleep(0.2)\n"
            "os.abort()\n")
    service = os.path.join(os.path.dirname(__file__), "..", "src", "clawed_voice", "service")

    def run(mode):
        r = subprocess.run([sys.executable, "-I", "-c", code, service, mode], capture_output=True, text=True, timeout=30)
        assert r.returncode == -6                       # still dies of the abort
        return r.stderr
    err = run("on")
    assert "Fatal Python error: Aborted" in err and "in loading_the_voice" in err
    assert "Fatal Python error" not in run("off")       # the control: without it, nothing


def test_pause_holds_the_sentence_mid_word_and_resume_goes_on(svc, monkeypatch):
    # a player that writes a line every 0.1 s while it runs: a stopped one writes nothing
    ticks = svc.tmp / "ticks"
    monkeypatch.setattr(voxd, "PLAY", ["sh", "-c", f"while true; do echo t >> {ticks}; sleep 0.1; done"])
    events, close = svc.client.events()
    svc.client.call("POST", "/speak", {"text": "One. Two.", "source": "test"})
    assert wait_for(lambda: any(e["type"] == "speaking" for e in events))
    time.sleep(0.4)
    count = lambda: len(ticks.read_text().splitlines()) if ticks.exists() else 0
    assert svc.client.call("POST", "/pause", {})[1] == {"paused": True}
    assert wait_for(lambda: any(e["type"] == "paused" for e in events), 2)
    assert svc.client.call("GET", "/status")[1]["paused"] is True
    time.sleep(0.2)
    held = count()
    time.sleep(0.6)
    assert count() == held                              # the player is stopped, not just muted
    assert svc.client.call("POST", "/pause", {})[1] == {"paused": False}   # paused already
    assert svc.client.call("POST", "/resume", {})[1] == {"resumed": True}
    assert wait_for(lambda: count() > held + 2, 2)      # and goes on
    assert svc.client.call("GET", "/status")[1]["paused"] is False
    # negative control: Stop ends it whether paused or not, and nothing is left waiting
    svc.client.call("POST", "/pause", {})
    assert svc.client.call("POST", "/stop", {})[1] == {"stopped": True}
    assert wait_for(lambda: svc.client.call("GET", "/status")[1]["state"] == "idle", 2)
    holds = lambda: [e["type"] for e in events if e["type"] in ("paused", "resumed")]
    wait_for(lambda: len(holds()) >= 3)                 # the events come on a connection of their own
    close()
    assert holds() == ["paused", "resumed", "paused"]
    assert svc.client.call("POST", "/resume", {})[1] == {"resumed": False}


def test_pause_between_sentences_holds_the_next_one(svc, monkeypatch):
    # each sentence plays at once, but renders in 0.3 s, so a pause sent with the request lands
    # while the sentences are still queued: the play loop's own wait has to hold them
    monkeypatch.setattr(voxd, "PLAY", ["sh", "-c", "cat > /dev/null"])
    render = svc.voice.render
    monkeypatch.setattr(svc.voice, "render", lambda *a: (time.sleep(0.3), render(*a))[1])
    events, close = svc.client.events()
    svc.client.call("POST", "/speak", {"text": "One. Two. Three.", "source": "test"})
    assert svc.client.call("POST", "/pause", {})[1] == {"paused": True}
    time.sleep(1.5)                                     # all three are rendered by now
    assert not any(e["type"] == "speaking" for e in events)
    svc.client.call("POST", "/resume", {})
    assert wait_for(lambda: any(e["type"] == "spoken" for e in events), 5)
    close()
    assert sum(e["type"] == "speaking" for e in events) == 3


def test_torch_threads_follow_where_the_voice_runs():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from clawed_voice.neural import torch_threads
    assert torch_threads("cuda", {}, cores=12) == 3
    assert torch_threads("cpu", {}, cores=12) == 6           # the control: the decoder is on the CPU
    assert torch_threads("cuda", {}, cores=2) == 2           # never more than the cores
    assert torch_threads("cuda", {"CLAWED_TORCH_THREADS": "5"}, cores=12) == 5
    assert torch_threads("cpu", {"CLAWED_TORCH_THREADS": ""}, cores=12) == 6   # empty means unset


def test_cudnn_is_turned_off_only_on_rocm():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from types import SimpleNamespace
    from clawed_voice import neural
    rocm = SimpleNamespace(version=SimpleNamespace(hip="7.14", cuda=None))
    cuda = SimpleNamespace(version=SimpleNamespace(hip=None, cuda="12.8"))
    assert neural.use_cudnn(rocm, "cuda") is False                   # MIOpen's compiles are slow
    assert neural.use_cudnn(cuda, "cuda") is True                    # NVIDIA keeps cuDNN
    assert neural.use_cudnn(rocm, "cpu") is True                     # the control: no GPU in use


def test_a_dictation_recording_is_gone_once_transcribed(tmp_path, monkeypatch):
    # The recording is the speaker's own voice; on the 3090 Ti test (2026-12-16) the last two were
    # still in the runtime folder after voxd stopped.
    import threading
    monkeypatch.setattr(voxd, "RUN", str(tmp_path))
    seen = []

    class Worker:
        def __init__(self, reply):
            self.reply, self.asked = reply, None
            self.stdin, self.stdout = self, self

        def write(self, line):
            self.asked = json.loads(line)["path"]

        def flush(self):
            pass

        def readline(self):
            seen.append(os.path.exists(self.asked))                    # the worker can read it
            return json.dumps(self.reply) + "\n"

    stt = object.__new__(voxd.SttWorker)
    stt.lock, stt.n = threading.Lock(), 0
    stt.proc = Worker({"text": "hello"})
    assert stt.transcribe(b"\0\0" * 1600) == "hello"
    stt.proc = Worker({"error": "parakeet failed"})
    with pytest.raises(RuntimeError):
        stt.transcribe(b"\0\0" * 1600)
    assert seen == [True, True]
    assert list(tmp_path.glob("stt-*.wav")) == []                       # gone, even after an error
