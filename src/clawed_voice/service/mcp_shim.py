"""mcp_shim: the MCP server that gives Claude its `speak` tool. Standard library only.

Claude Code starts one per session and talks JSON-RPC 2.0 to it over stdio, one message per line
on stdin and stdout; logs go to stderr only. Each tool call becomes a request to voxd, the speech
service, over its Unix socket (README.md in this folder is the contract), through voxctl.py's
connection code. The tools:

    speak         say text aloud (POST /speak, source "mcp", mode "queue"); with wait, follow
                  /events until it has been spoken or stopped, at most 120 s
    stop          stop speaking and drop the queue (POST /stop)
    voice_status  voxd's state (GET /status), as compact JSON

Run it the way Claude Code does, with any Python 3.12:

    python3 -I /path/to/mcp_shim.py [--socket PATH]

or register it once: claude mcp add clawed-voice -- python3 -I /path/to/mcp_shim.py
"""
import argparse
import http.client
import json
import os
import sys
import threading
import time

# -I leaves this file's folder off sys.path, and voxctl.py lives beside it
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voxctl  # noqa: E402

PROTOCOL = "2025-06-18"
SERVER = {"name": "clawed-voice", "version": "0.1.0"}
WAIT_CAP_S = 120.0
CRASH_ASK_S = 20.0    # after a hangup: how long to wait for the restarted voxd to say why (RestartSec is 5)

SPEAK_DESCRIPTION = """\
Say something aloud to the person through their local speech service, in your own voice. Speak \
only what they should hear, not a reading of your reply: one to four short sentences, \
conversational, the way you would say it out loud. No Markdown, no code, no lists, and no file \
paths, URLs or long numbers spelled out unless they need to hear them; say "the config file", not \
its path.

Markup: [i]word[/i] stresses the words inside it (held longer, a little higher and louder); save \
it for the word that carries the meaning. [p1], [p2] and [p3] are pauses of about a quarter \
second, half a second and almost a full second. Any other tag is dropped, never spoken, and listed \
in dropped_tags.

Speech queues behind anything already playing. The call returns as soon as the text is queued, \
with {id, sentences, est_seconds, dropped_tags}; muted: true means the person has turned \
read-aloud off, so nothing plays and you shouldn't keep calling speak. It doesn't wait for playback unless you set wait \
to true; then it returns once this text has been spoken or stopped (at most 120 seconds), with \
ended saying which."""

TOOLS = [
    {
        "name": "speak",
        "description": SPEAK_DESCRIPTION,
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string",
                         "description": "What to say, with [i]...[/i] and [p1] to [p3] if wanted."},
                "wait": {"type": "boolean", "default": False,
                         "description": "Return only after it has been spoken or stopped."},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        # Claude Code puts this tool in every session's prompt instead of behind tool search
        "_meta": {"anthropic/alwaysLoad": True},
    },
    {
        "name": "stop",
        "description": "Stop speaking right away and drop anything still queued. Returns "
                       "{stopped}: true if anything was playing or queued.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "voice_status",
        "description": "The speech service's state as JSON: idle, speaking or listening, the "
                       "sentence being said, how many requests wait in the queue, the settings, "
                       "and whether the voice and dictation models are loaded.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


def log(*parts):
    print("clawed-voice mcp:", *parts, file=sys.stderr, flush=True)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class Shim:
    def __init__(self, sock, out):
        self.sock = sock            # voxd's socket path
        self.out = out              # binary stdout
        self.lock = threading.Lock()
        self.inflight = set()       # ids of tools/call requests not answered yet
        self.cancelled = set()      # of those, the ones the client cancelled
        self.streams = {}           # id -> the /events stream a waiting speak reads
        self.threads = []

    # JSON-RPC

    def send(self, msg):
        data = compact(msg).encode() + b"\n"
        with self.lock:
            self.out.write(data)
            self.out.flush()

    def reply(self, rid, result):
        self.send({"jsonrpc": "2.0", "id": rid, "result": result})

    def fail(self, rid, code, message):
        self.send({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}})

    def handle(self, line):
        try:
            msg = json.loads(line)
        except ValueError:
            return self.fail(None, -32700, "Parse error")
        if not isinstance(msg, dict):
            return self.fail(None, -32600, "Invalid Request")
        method = msg.get("method")
        if not isinstance(method, str):
            return None             # a response to us; this server never sends requests
        params = msg.get("params") or {}
        if "id" not in msg:         # a notification: never answered
            if method == "notifications/cancelled" and isinstance(params, dict):
                self.cancel(params.get("requestId"))
            return None
        rid = msg["id"]
        if method == "initialize":
            return self.reply(rid, {"protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
                                    "serverInfo": SERVER})
        if method == "ping":
            return self.reply(rid, {})
        if method == "tools/list":
            return self.reply(rid, {"tools": TOOLS})
        if method == "tools/call":
            if not isinstance(params, dict):
                return self.fail(rid, -32602, "Invalid params")
            with self.lock:
                self.inflight.add(rid)
            # its own thread: a speak that waits for playback mustn't hold up pings or a stop
            t = threading.Thread(target=self.call, args=(rid, params), daemon=True)
            self.threads = [x for x in self.threads if x.is_alive()] + [t]
            t.start()
            return None
        return self.fail(rid, -32601, f"Method not found: {method}")

    def drain(self, seconds):
        """Give calls still running up to `seconds` to answer (stdin closed after a request)."""
        end = time.monotonic() + seconds
        for t in self.threads:
            t.join(max(0.0, end - time.monotonic()))

    def cancel(self, rid):
        with self.lock:
            if rid not in self.inflight:
                return
            self.cancelled.add(rid)
            stream = self.streams.get(rid)
        if stream is not None:
            stream.shutdown()       # ends the waiting readline at once

    # tools

    def call(self, rid, params):
        name = params.get("name")
        args = params.get("arguments") or {}
        tool = {"speak": self.speak, "stop": self.stop, "voice_status": self.status}.get(name)
        try:
            if tool is None:
                return self.fail(rid, -32602, f"Unknown tool: {name}")
            if not isinstance(args, dict):
                text, is_error = "The arguments must be an object.", True
            else:
                try:
                    text, is_error = tool(args, rid)
                except voxctl.VoxdDown as e:
                    text, is_error = self.down(e), True
                except Exception as e:     # report it to Claude rather than lose the call
                    log(f"{name} failed:", repr(e))
                    text, is_error = f"The voice tool failed: {e}", True
            with self.lock:
                gone = rid in self.cancelled
            if not gone:
                self.reply(rid, {"content": [{"type": "text", "text": text}], "isError": is_error})
        finally:
            with self.lock:
                self.inflight.discard(rid)
                self.cancelled.discard(rid)

    def down(self, e):
        if e.waited is not None:
            return f"The voice service didn't answer within {e.waited:g} s (voxd, socket {e.path})."
        crash = self.crash_note() if e.hangup else None
        if crash:
            return (f"The voice service stopped before answering: {crash}. systemd started it again; "
                    "the voice takes about 15 s to load (voice_status says when it's ready), then try again.")
        return f"The voice service isn't running (voxd, socket {e.path})."

    def crash_note(self):
        """After voxd hung up mid-request: why, from the voxd systemd started next (its /status
        last_crash message), or None."""
        try:
            status, answer = voxctl.request("GET", "/status", None, self.sock, timeout=CRASH_ASK_S)
        except voxctl.VoxdDown:
            return None
        crash = answer.get("last_crash") if 200 <= status < 300 and isinstance(answer, dict) else None
        return crash.get("message") if isinstance(crash, dict) else None

    @staticmethod
    def refused(status, answer):
        msg = answer.get("error") if isinstance(answer, dict) else None
        return f"voxd refused it (HTTP {status}): {msg or compact(answer)}", True

    def speak(self, args, rid):
        text = args.get("text")
        wait = args.get("wait", False)
        if not isinstance(text, str) or not text.strip():
            return "speak needs text: what to say, as a string.", True
        if not isinstance(wait, bool):
            return "wait is true or false.", True
        body = {"text": text, "source": "mcp", "mode": "queue"}
        if not wait:
            status, answer = voxctl.request("POST", "/speak", body, self.sock)
            if not 200 <= status < 300:
                return self.refused(status, answer)
            return compact(self.queued(answer)), False

        # Subscribe before queueing, or a short line could finish before we're listening.
        deadline = time.monotonic() + WAIT_CAP_S
        stream = voxctl.open_events(self.sock, timeout=WAIT_CAP_S)
        with self.lock:
            self.streams[rid] = stream
            gone = rid in self.cancelled
        try:
            if gone:
                return "Cancelled.", True
            if stream.status != 200:
                return self.refused(stream.status, voxctl.decode_body(stream.read()))
            try:
                hello = stream.readline()    # the hello line: from here on we see every event
            except (http.client.IncompleteRead, OSError):
                hello = b""
            if not hello:
                return self.down(voxctl.VoxdDown(self.sock, hangup=True)), True
            status, answer = voxctl.request("POST", "/speak", body, self.sock)
            if not 200 <= status < 300:
                return self.refused(status, answer)
            result = self.queued(answer)
            result["ended"] = self.follow(stream, answer.get("id"), deadline)
            if result["ended"] == "disconnected":     # voxd went away mid-speech: say why if it can
                crash = self.crash_note()
                if crash:
                    result["crash"] = crash
            return compact(result), False
        finally:
            with self.lock:
                self.streams.pop(rid, None)
            stream.close()

    @staticmethod
    def queued(answer):
        answer = answer if isinstance(answer, dict) else {}
        out = {k: answer.get(k) for k in ("id", "sentences", "est_seconds", "dropped_tags")}
        if answer.get("muted"):     # the person set read-aloud to off: nothing will play
            out["muted"] = True
        return out

    @staticmethod
    def follow(stream, sid, deadline):
        """Read events until this request is spoken ("spoken"), playback stops ("stopped"), voxd
        reports a render of it failed ("failed"), the cap runs out ("timeout") or the stream ends
        ("disconnected")."""
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return "timeout"
            stream.settimeout(left)
            try:
                line = stream.readline()
            except TimeoutError:
                return "timeout"
            except (http.client.IncompleteRead, OSError):
                return "disconnected"
            if not line:
                return "disconnected"
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "spoken" and event.get("id") == sid:
                return "spoken"
            if event.get("type") == "error" and event.get("id") == sid:
                return "failed"
            if event.get("type") == "stopped":
                return "stopped"

    def stop(self, args, rid):
        status, answer = voxctl.request("POST", "/stop", {}, self.sock)
        if not 200 <= status < 300:
            return self.refused(status, answer)
        return compact(answer), False

    def status(self, args, rid):
        status, answer = voxctl.request("GET", "/status", None, self.sock)
        if not 200 <= status < 300:
            return self.refused(status, answer)
        return compact(answer), False


def main(argv=None):
    p = argparse.ArgumentParser(prog="mcp_shim", description="clawed-voice's MCP server (stdio).")
    p.add_argument("--socket", metavar="PATH", help="voxd's socket (default: the contract's path)")
    args = p.parse_args(argv)
    out = sys.stdout.buffer
    sys.stdout = sys.stderr         # a stray print must never land in the protocol stream
    shim = Shim(voxctl.socket_path(args.socket), out)
    for line in sys.stdin.buffer:
        if line.strip():
            shim.handle(line)
    shim.drain(10.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
