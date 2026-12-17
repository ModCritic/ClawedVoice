"""voxctl: the command-line client for voxd, the speech service. Standard library only.

It talks HTTP/1.1 to voxd over voxd's Unix socket, $XDG_RUNTIME_DIR/clawed-voice/voxd.sock (the
contract is README.md in this folder), never over TCP. Run it with any Python 3.12:

    python3 voxctl.py speak Hello there.          # POST /speak, prints voxd's JSON answer
    python3 voxctl.py stop | status | devices
    python3 voxctl.py toggle                      # the KDE global shortcut: start or stop dictation
    python3 voxctl.py listen-start | listen-stop | cancel
    python3 voxctl.py settings                    # the settings, or change some:
    python3 voxctl.py settings rate=0.9 softness_low=false mic=default
    python3 voxctl.py events                      # one JSON event per line until voxd hangs up
    python3 voxctl.py --socket /path/to/voxd.sock status

Exit status: 0 when it worked, 1 when voxd answered with an error, 2 when voxd can't be reached
(one line on stderr: "voxd isn't running: <path>"), 64 for a bad command line.

mcp_shim.py imports this file for its connection code (socket_path, request, open_events).
"""
import argparse
import http.client
import json
import os
import re
import socket
import sys

TIMEOUT_S = 30.0
RENDER_TIMEOUT_S = 600.0   # a render takes about as long as the audio it makes   # /listen/stop waits for Parakeet's last pass, so not much shorter than this


def socket_path(override=None):
    """The socket to talk to: the override if given, else the contract's path under
    $XDG_RUNTIME_DIR (systemd's /run/user/<uid> when that isn't set)."""
    if override:
        return override
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return os.path.join(runtime, "clawed-voice", "voxd.sock")


class VoxdDown(Exception):
    """voxd couldn't be reached at `path`: no socket, nobody listening, or it hung up before
    answering (`hangup` true: it may have crashed mid-request). `waited` is set instead when it
    didn't answer within that many seconds."""

    def __init__(self, path, waited=None, hangup=False):
        super().__init__(path)
        self.path = path
        self.waited = waited
        self.hangup = hangup

    def line(self):
        if self.waited is not None:
            return f"voxd didn't answer within {self.waited:g} s: {self.path}"
        return f"voxd isn't running: {self.path}"


class UnixHTTPConnection(http.client.HTTPConnection):
    """http.client over an AF_UNIX stream socket. The Host header says "localhost"."""

    def __init__(self, path, timeout=TIMEOUT_S):
        super().__init__("localhost", timeout=timeout)
        self.socket_path = path
        self.unix_sock = None   # kept here too: http.client drops self.sock for a close-delimited answer

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(self.timeout)
            s.connect(self.socket_path)
        except BaseException:
            s.close()
            raise
        self.sock = self.unix_sock = s


def _connect(path, timeout):
    conn = UnixHTTPConnection(path, timeout)
    try:
        conn.connect()
    except TimeoutError:
        conn.close()
        raise VoxdDown(path, timeout) from None
    except OSError:
        conn.close()
        raise VoxdDown(path) from None
    return conn


def request(method, path, body=None, sock=None, timeout=TIMEOUT_S):
    """One request to voxd. Returns (HTTP status, decoded JSON answer, or None for an empty body).
    Raises VoxdDown when voxd can't be reached or hangs up before answering."""
    status, data, _ = request_raw(method, path, body, sock, timeout)
    return status, decode_body(data)


def request_raw(method, path, body=None, sock=None, timeout=TIMEOUT_S):
    """request() without the decoding: (HTTP status, the body's bytes, its Content-Type)."""
    where = socket_path(sock)
    conn = _connect(where, timeout)
    try:
        payload = None if body is None else json.dumps(body).encode()
        headers = {} if payload is None else {"Content-Type": "application/json"}
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
    except TimeoutError:
        raise VoxdDown(where, timeout) from None
    except (http.client.RemoteDisconnected, http.client.IncompleteRead, ConnectionError):
        # With systemd's socket unit the connect works even when voxd fails to start; systemd then
        # drops the connection, so a hangup here means much the same as no socket at all, or voxd
        # died while answering.
        raise VoxdDown(where, hangup=True) from None
    finally:
        conn.close()
    return resp.status, data, resp.getheader("Content-Type") or ""


def decode_body(data):
    """An answer's JSON; text that isn't JSON comes back as {error: the text}."""
    try:
        return json.loads(data) if data.strip() else None
    except ValueError:
        return {"error": data.decode("utf-8", "replace").strip()}


class Events:
    """voxd's /events stream, open. readline() returns each line as soon as it arrives, whether
    voxd sends the stream chunked or close-delimited (http.client's HTTPResponse.readline handles
    both: Lib/http/client.py, readline and _peek_chunked, Python 3.12.14); b"" means voxd hung up.
    """

    def __init__(self, conn, resp):
        self.conn = conn
        self.resp = resp
        self.status = resp.status

    def readline(self):
        return self.resp.readline()

    def read(self):
        return self.resp.read()

    def settimeout(self, seconds):
        self.conn.unix_sock.settimeout(seconds)

    def shutdown(self):
        """End the stream from another thread: a readline waiting on it returns b"" at once."""
        try:
            self.conn.unix_sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def close(self):
        # the response holds its own reference to the socket, so close both
        self.resp.close()
        self.conn.close()
        self.conn.unix_sock.close()


def open_events(sock=None, timeout=None):
    """GET /events. Returns an open Events; close it when done."""
    where = socket_path(sock)
    conn = _connect(where, timeout)
    try:
        conn.request("GET", "/events")
        resp = conn.getresponse()
    except TimeoutError:
        conn.close()
        raise VoxdDown(where, timeout) from None
    except (http.client.RemoteDisconnected, ConnectionError):
        conn.close()
        raise VoxdDown(where, hangup=True) from None
    return Events(conn, resp)


def parse_value(text):
    """A settings value from the command line: true/false, an int, a float, else the string."""
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?", text):
        return float(text)
    return text


def parse_settings(pairs):
    out = {}
    for pair in pairs:
        key, eq, value = pair.partition("=")
        if not eq or not key:
            raise ValueError(f"expected key=value, got {pair!r}")
        out[key] = parse_value(value)
    return out


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's own status is 2, which here means voxd isn't running
        self.print_usage(sys.stderr)
        self.exit(64, f"{self.prog}: {message}\n")


def _parser():
    p = _Parser(prog="voxctl", description="Talk to voxd, the clawed-voice speech service.")
    p.add_argument("--socket", metavar="PATH", help="voxd's socket (default: %(default)s)",
                   default=socket_path())
    sub = p.add_subparsers(dest="command", required=True, metavar="command")
    speak = sub.add_parser("speak", help="say some text (POST /speak)")
    speak.add_argument("text", nargs="+")
    sub.add_parser("stop", help="stop speaking and drop the queue")
    sub.add_parser("pause", help="hold speaking where it is, mid-word")
    sub.add_parser("resume", help="go on speaking from where it was paused")
    render = sub.add_parser("render", help="render text to a WAV file without playing it (POST /render)")
    render.add_argument("out", help="the WAV file to write")
    render.add_argument("text", nargs="+")
    sub.add_parser("status", help="voxd's state, as pretty JSON")
    sub.add_parser("toggle", help="stop dictation and print the text if listening, else start it")
    sub.add_parser("listen-start", help="start dictation")
    sub.add_parser("listen-stop", help="stop dictation and print the transcript")
    sub.add_parser("cancel", help="stop dictation without transcribing")
    settings = sub.add_parser("settings", help="show the settings, or change some with key=value")
    settings.add_argument("pairs", nargs="*", metavar="key=value")
    sub.add_parser("devices", help="the PipeWire inputs voxd can listen to")
    sub.add_parser("events", help="copy voxd's event stream to stdout, one JSON line at a time")
    return p


def _print(obj, pretty=False):
    print(json.dumps(obj, indent=2) if pretty else json.dumps(obj), flush=True)


def _answer(status, answer, pretty=False):
    """Print an answer; an error status goes to stderr instead and gives exit status 1."""
    if 200 <= status < 300:
        _print(answer, pretty)
        return 0
    msg = answer.get("error") if isinstance(answer, dict) else None
    print(f"voxd: {msg or json.dumps(answer)} (HTTP {status})", file=sys.stderr)
    return 1


def _transcript(status, answer):
    if not 200 <= status < 300:
        return _answer(status, answer)
    print(answer.get("text", ""), flush=True)
    return 0


def _events(sock):
    stream = open_events(sock)
    try:
        if stream.status != 200:
            return _answer(stream.status, decode_body(stream.read()))
        out = sys.stdout.buffer
        while True:
            try:
                line = stream.readline()
            except (http.client.IncompleteRead, OSError):
                break            # voxd went away mid-chunk: the stream is over all the same
            if not line:
                break
            out.write(line if line.endswith(b"\n") else line + b"\n")
            out.flush()          # the Claude mod reads this through a pipe: never hold a line back
        return 0
    finally:
        stream.close()


def run(args):
    s = args.socket
    c = args.command
    if c == "speak":
        return _answer(*request("POST", "/speak", {"text": " ".join(args.text), "source": "cli"}, s))
    if c == "stop":
        return _answer(*request("POST", "/stop", {}, s))
    if c in ("pause", "resume"):
        return _answer(*request("POST", "/" + c, {}, s))
    if c == "render":
        status, data, kind = request_raw("POST", "/render", {"text": " ".join(args.text), "source": "cli"}, s,
                                         timeout=RENDER_TIMEOUT_S)
        if status != 200 or kind != "audio/wav":
            return _answer(status, decode_body(data))
        with open(args.out, "wb") as f:
            f.write(data)
        print(args.out)
        return 0
    if c == "status":
        return _answer(*request("GET", "/status", None, s), pretty=True)
    if c == "toggle":
        status, st = request("GET", "/status", None, s)
        if not 200 <= status < 300:
            return _answer(status, st)
        if st.get("state") == "listening" or st.get("listening"):
            return _transcript(*request("POST", "/listen/stop", {}, s))
        status, answer = request("POST", "/listen/start", {}, s)
        return 0 if 200 <= status < 300 else _answer(status, answer)
    if c == "listen-start":
        return _answer(*request("POST", "/listen/start", {}, s))
    if c == "listen-stop":
        return _transcript(*request("POST", "/listen/stop", {}, s))
    if c == "cancel":
        return _answer(*request("POST", "/listen/cancel", {}, s))
    if c == "settings":
        if not args.pairs:
            return _answer(*request("GET", "/settings", None, s), pretty=True)
        return _answer(*request("POST", "/settings", parse_settings(args.pairs), s), pretty=True)
    if c == "devices":
        return _answer(*request("GET", "/devices", None, s), pretty=True)
    if c == "events":
        return _events(s)
    raise AssertionError(c)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except ValueError as e:
        parser.error(str(e))
    except VoxdDown as e:
        print(e.line(), file=sys.stderr)
        return 2
    except BrokenPipeError:
        # whoever read our stdout has gone; keep Python from complaining about it at exit
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
