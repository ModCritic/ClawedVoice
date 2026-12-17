"""voxctl, the command-line client, against a fake voxd on a Unix socket in a temp dir. FakeVoxd
is a threading Unix-socket HTTP server that answers the contract's endpoints with canned JSON and
records what it got; test_mcp_shim.py uses it too. Each check has a negative control."""
import json
import os
import queue
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler

import pytest

SERVICE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "src", "clawed_voice", "service")
VOXCTL = os.path.join(SERVICE, "voxctl.py")
sys.path.insert(0, SERVICE)
import voxctl  # noqa: E402

SETTINGS = {"rate": 1.0, "pitch": -2, "glados": 1.0, "softness": 0.5, "softness_low": True,
            "brightness": True, "air": True, "read_aloud": "speak", "talk": "tap", "after": "fill",
            "mic": "default"}
STATUS = {"state": "idle", "speaking": None, "listening": False, "partial": "",
          "settings": SETTINGS, "ready": {"voice": True, "stt": True}, "queue": 0}
SPOKEN = {"id": "s1", "sentences": 2, "est_seconds": 3.5, "dropped_tags": ["[b]"]}


class FakeVoxd:
    """A stand-in for voxd. `answers` maps (method, path) to (status, JSON or a function of the
    request body); `received` lists (method, path, body) in arrival order; `stream(send)` writes
    /events, one send(event) per line, chunked or close-delimited, and the stream closes when it
    returns."""

    def __init__(self, path, chunked=True):
        self.path = path
        self.chunked = chunked
        self.received = []
        self.cond = threading.Condition()
        self.gate = threading.Event()
        self.answers = {
            ("GET", "/status"): (200, STATUS),
            ("POST", "/speak"): (200, lambda body: dict(SPOKEN, extra="not for Claude")),
            ("POST", "/stop"): (200, {"stopped": True}),
            ("POST", "/listen/start"): (200, {"ok": True}),
            ("POST", "/listen/stop"): (200, {"text": "hello world"}),
            ("POST", "/listen/cancel"): (200, {"ok": True}),
            ("GET", "/settings"): (200, SETTINGS),
            ("POST", "/settings"): (200, lambda body: dict(SETTINGS, **body)),
            ("GET", "/devices"): (200, {"sources": [{"id": "default", "name": "Default",
                                                     "isDefault": True}]}),
        }
        self.stream = lambda send: send({"type": "hello", "status": STATUS})
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                fake._serve(self, "GET")

            def do_POST(self):
                fake._serve(self, "POST")

        self.server = socketserver.ThreadingUnixStreamServer(path, Handler)
        self.server.daemon_threads = True
        self.server.block_on_close = False
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.gate.set()
        self.server.shutdown()
        self.server.server_close()
        if os.path.exists(self.path):
            os.unlink(self.path)

    def requests(self, method=None, path=None):
        with self.cond:
            return [r for r in self.received
                    if (method is None or r[0] == method) and (path is None or r[1] == path)]

    def wait_for(self, method, path, timeout=5.0):
        with self.cond:
            ok = self.cond.wait_for(lambda: any(r[:2] == (method, path) for r in self.received),
                                    timeout)
        assert ok, f"voxd never got {method} {path}"

    def _serve(self, h, method):
        n = int(h.headers.get("Content-Length") or 0)
        raw = h.rfile.read(n) if n else b""
        body = json.loads(raw) if raw else None
        with self.cond:
            self.received.append((method, h.path, body))
            self.cond.notify_all()
        if (method, h.path) == ("GET", "/events"):
            return self._events(h)
        status, answer = self.answers.get((method, h.path), (404, {"error": "no such endpoint"}))
        if callable(answer):
            answer = answer(body)
        raw = isinstance(answer, bytes)          # a WAV, for /render
        data = answer if raw else json.dumps(answer).encode()
        h.send_response(status)
        h.send_header("Content-Type", "audio/wav" if raw else "application/json")
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def _events(self, h):
        h.send_response(200)
        h.send_header("Content-Type", "application/x-ndjson")
        h.send_header("Transfer-Encoding" if self.chunked else "Connection",
                      "chunked" if self.chunked else "close")
        h.end_headers()

        def send(event):
            line = (json.dumps(event) + "\n").encode()
            h.wfile.write(b"%x\r\n%s\r\n" % (len(line), line) if self.chunked else line)
            h.wfile.flush()

        try:
            self.stream(send)
            if self.chunked:
                h.wfile.write(b"0\r\n\r\n")
        except OSError:
            pass                    # the client went away first
        h.close_connection = True


@pytest.fixture
def tmp():
    d = tempfile.mkdtemp(prefix="vox")     # short: a Unix socket path has a 108-byte limit
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def voxd(tmp):
    fake = FakeVoxd(os.path.join(tmp, "voxd.sock"))
    yield fake
    fake.close()


def run(fake_or_path, *argv):
    path = fake_or_path if isinstance(fake_or_path, str) else fake_or_path.path
    return voxctl.main(["--socket", path, *argv])


def test_speak_posts_cli_text_and_prints_the_answer(voxd, capsys):
    assert run(voxd, "speak", "Hello", "there.") == 0
    out, err = capsys.readouterr()
    assert voxd.requests("POST", "/speak") == [("POST", "/speak", {"text": "Hello there.",
                                                                   "source": "cli"})]
    assert json.loads(out) == dict(SPOKEN, extra="not for Claude") and out.count("\n") == 1
    assert err == ""
    # negative control: when voxd refuses it, the error goes to stderr and the status is 1
    voxd.answers[("POST", "/speak")] = (400, {"error": "text is empty"})
    assert run(voxd, "speak", " ") == 1
    out, err = capsys.readouterr()
    assert out == "" and "text is empty" in err


def test_render_writes_the_wav_voxd_sends(voxd, capsys, tmp_path):
    out_file = tmp_path / "out.wav"
    voxd.answers[("POST", "/render")] = (200, b"RIFF....WAVEfake")
    assert run(voxd, "render", str(out_file), "Hello", "there.") == 0
    assert out_file.read_bytes() == b"RIFF....WAVEfake"
    assert voxd.requests("POST", "/render") == [("POST", "/render", {"text": "Hello there.", "source": "cli"})]
    capsys.readouterr()
    # negative control: a refusal writes no file and exits 1
    other = tmp_path / "other.wav"
    voxd.answers[("POST", "/render")] = (400, {"error": "text is required"})
    assert run(voxd, "render", str(other), " ") == 1
    assert not other.exists() and "text is required" in capsys.readouterr()[1]


def test_status_is_pretty(voxd, capsys):
    assert run(voxd, "status") == 0
    out = capsys.readouterr().out
    assert json.loads(out) == STATUS and out == json.dumps(STATUS, indent=2) + "\n"
    # negative control: an action's answer is one compact line, so the check above can tell
    assert run(voxd, "stop") == 0
    assert capsys.readouterr().out == '{"stopped": true}\n'
    assert voxd.requests("POST", "/stop") == [("POST", "/stop", {})]


@pytest.mark.parametrize("listening", [False, True])
def test_toggle(voxd, capsys, listening):
    voxd.answers[("GET", "/status")] = (200, dict(STATUS, listening=listening,
                                                  state="listening" if listening else "idle"))
    assert run(voxd, "toggle") == 0
    out = capsys.readouterr().out
    posted = [r[1] for r in voxd.requests("POST")]
    if listening:
        assert posted == ["/listen/stop"] and out == "hello world\n"
    else:
        # the shortcut sends no session: voxd gives the text to the last session that asked
        assert voxd.requests("POST") == [("POST", "/listen/start", {})] and out == ""
    # negative control: each state leads to the other call, so a toggle stuck on one fails here
    assert ("/listen/start" in posted) != listening


def test_toggle_reads_state_too(voxd, capsys):
    # `listening` isn't spelled out in the contract; state "listening" alone must count
    voxd.answers[("GET", "/status")] = (200, dict(STATUS, state="listening", listening=None))
    assert run(voxd, "toggle") == 0
    assert capsys.readouterr().out == "hello world\n"
    # negative control: state idle with listening null starts instead
    voxd.answers[("GET", "/status")] = (200, dict(STATUS, state="idle", listening=None))
    assert run(voxd, "toggle") == 0
    assert [r[1] for r in voxd.requests("POST")] == ["/listen/stop", "/listen/start"]


def test_listen_start_stop_cancel(voxd, capsys):
    assert run(voxd, "listen-start") == 0
    assert run(voxd, "listen-stop") == 0
    assert run(voxd, "cancel") == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ['{"ok": true}', "hello world", '{"ok": true}']
    assert voxd.requests("POST") == [("POST", "/listen/start", {}), ("POST", "/listen/stop", {}),
                                     ("POST", "/listen/cancel", {})]
    # negative control: an empty transcript prints an empty line, not the last one
    voxd.answers[("POST", "/listen/stop")] = (200, {"text": ""})
    assert run(voxd, "listen-stop") == 0
    assert capsys.readouterr().out == "\n"


def test_settings(voxd, capsys):
    assert run(voxd, "settings") == 0
    assert json.loads(capsys.readouterr().out) == SETTINGS
    assert voxd.requests() == [("GET", "/settings", None)]
    assert run(voxd, "settings", "rate=0.9", "pitch=-2", "softness_low=false", "air=True",
               "mic=alsa_input.usb-1", "read_aloud=all", "glados=1", "talk=0.9x") == 0
    sent = voxd.requests("POST", "/settings")[0][2]
    assert sent == {"rate": 0.9, "pitch": -2, "softness_low": False, "air": True,
                    "mic": "alsa_input.usb-1", "read_aloud": "all", "glados": 1, "talk": "0.9x"}
    assert type(sent["glados"]) is int and type(sent["rate"]) is float
    assert json.loads(capsys.readouterr().out)["mic"] == "alsa_input.usb-1"
    # negative controls: voxd's 400 is exit 1 with its error; a pair without "=" sends nothing
    voxd.answers[("POST", "/settings")] = (400, {"error": "unknown key: loud"})
    assert run(voxd, "settings", "loud=11") == 1
    assert "unknown key: loud" in capsys.readouterr().err
    before = len(voxd.requests())
    with pytest.raises(SystemExit) as e:
        run(voxd, "settings", "rate")
    assert e.value.code == 64 and len(voxd.requests()) == before


def test_devices(voxd, capsys):
    assert run(voxd, "devices") == 0
    out = capsys.readouterr().out
    assert json.loads(out)["sources"][0]["isDefault"] is True and "\n  " in out
    # negative control: an endpoint voxd doesn't have is an error, not an empty success
    del voxd.answers[("GET", "/devices")]
    assert run(voxd, "devices") == 1


def _voxctl(*argv, env=None, cwd=None):
    return subprocess.run([sys.executable, "-I", VOXCTL, *argv], capture_output=True, text=True,
                          env=env, cwd=cwd, timeout=20)


@pytest.mark.parametrize("command", ["status", "speak", "events", "toggle"])
def test_not_running(tmp, command):
    args = [command] + (["hi"] if command == "speak" else [])
    missing = os.path.join(tmp, "nothing.sock")
    r = _voxctl("--socket", missing, *args, cwd="/")
    assert r.returncode == 2 and r.stderr == f"voxd isn't running: {missing}\n" and r.stdout == ""
    # a socket file with nobody listening (voxd crashed without cleaning up) is the same
    dead = os.path.join(tmp, "dead.sock")
    s = socket.socket(socket.AF_UNIX)
    s.bind(dead)
    s.close()
    r = _voxctl("--socket", dead, *args, cwd="/")
    assert r.returncode == 2 and r.stderr == f"voxd isn't running: {dead}\n"
    # negative control: with voxd there, the same command works
    fake = FakeVoxd(os.path.join(tmp, "voxd.sock"))
    try:
        r = _voxctl("--socket", fake.path, *args, cwd="/")
    finally:
        fake.close()
    assert r.returncode == 0 and r.stderr == ""


def test_default_socket_is_under_xdg_runtime_dir(tmp):
    os.mkdir(os.path.join(tmp, "clawed-voice"))
    fake = FakeVoxd(os.path.join(tmp, "clawed-voice", "voxd.sock"))
    try:
        r = _voxctl("status", env=dict(os.environ, XDG_RUNTIME_DIR=tmp))
        # negative control: another runtime dir finds no voxd, and says where it looked
        other = os.path.join(tmp, "other")
        r2 = _voxctl("status", env=dict(os.environ, XDG_RUNTIME_DIR=other))
    finally:
        fake.close()
    assert r.returncode == 0 and json.loads(r.stdout) == STATUS
    assert r2.returncode == 2 and r2.stderr.strip().endswith(
        os.path.join(other, "clawed-voice", "voxd.sock"))


EVENTS = [{"type": "hello", "status": STATUS},
          {"type": "speaking", "id": "s1", "index": 0, "count": 2, "sentence": "Hi."},
          {"type": "spoken", "id": "s1"},
          {"type": "ping"}]

# a copier that reads the same stream but lets stdout buffer, as print() does into a pipe
BUFFERED = f"""
import sys
sys.path.insert(0, {SERVICE!r})
import voxctl
stream = voxctl.open_events(sys.argv[1])
while line := stream.readline():
    sys.stdout.write(line.decode())
"""


def _lines_before_release(cmd, fake, wait_s):
    """Start cmd against a stream that sends two lines and then holds the rest until released;
    return the lines cmd printed before the release, then everything it printed in all."""
    def stream(send):
        send(EVENTS[0])
        send(EVENTS[1])
        fake.gate.wait(20)
        send(EVENTS[2])
        send(EVENTS[3])

    fake.stream = stream
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd="/")
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(x) for x in proc.stdout], daemon=True).start()
    early = []
    try:
        while len(early) < 2:
            early.append(lines.get(timeout=wait_s))
    except queue.Empty:
        pass
    fake.gate.set()
    assert proc.wait(timeout=20) == 0, proc.stderr.read()
    rest = []
    while True:
        try:
            rest.append(lines.get(timeout=1))
        except queue.Empty:
            break
    return early, early + rest


@pytest.mark.parametrize("chunked", [True, False], ids=["chunked", "close-delimited"])
def test_events_copies_each_line_as_it_arrives(tmp, chunked):
    fake = FakeVoxd(os.path.join(tmp, "voxd.sock"), chunked=chunked)
    try:
        early, every = _lines_before_release([sys.executable, "-I", VOXCTL, "--socket", fake.path,
                                              "events"], fake, wait_s=10)
        assert [json.loads(x) for x in early] == EVENTS[:2]
        assert [json.loads(x) for x in every] == EVENTS
        assert all(x.endswith(b"\n") for x in every)
        # negative control: a copier that buffers its stdout shows nothing until the end
        fake.gate.clear()
        early, every = _lines_before_release([sys.executable, "-I", "-c", BUFFERED, fake.path],
                                             fake, wait_s=1.5)
        assert early == [] and [json.loads(x) for x in every] == EVENTS
    finally:
        fake.close()


def test_events_ends_when_voxd_hangs_up_mid_chunk(tmp):
    fake = FakeVoxd(os.path.join(tmp, "voxd.sock"))

    def stream(send):
        send(EVENTS[0])
        raise OSError("voxd died")      # no closing chunk: the stream just stops

    fake.stream = stream
    try:
        r = _voxctl("--socket", fake.path, "events")
        # negative control: the whole stream with its closing chunk gives the same status
        fake.stream = lambda send: [send(e) for e in EVENTS]
        r2 = _voxctl("--socket", fake.path, "events")
    finally:
        fake.close()
    assert r.returncode == 0 and [json.loads(x) for x in r.stdout.splitlines()] == EVENTS[:1]
    assert r2.returncode == 0 and [json.loads(x) for x in r2.stdout.splitlines()] == EVENTS
