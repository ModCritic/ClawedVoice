"""mcp_shim, Claude's MCP server for the voice, run the way Claude Code runs it (python3 -I, JSON-RPC
over stdio) against the fake voxd from test_voxctl.py. Each check has a negative control."""
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading

import pytest

from test_voxctl import SERVICE, SPOKEN, STATUS, FakeVoxd

SHIM = os.path.join(SERVICE, "mcp_shim.py")
DOWN = "The voice service isn't running (voxd, socket {})."


class Client:
    """Claude Code's side of the pipe. Every line the shim writes to stdout must be JSON."""

    def __init__(self, sock=None, env=None, cwd="/"):
        argv = [sys.executable, "-I", SHIM] + (["--socket", sock] if sock else [])
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, env=env, cwd=cwd)
        self.inbox = queue.Queue()
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                self.inbox.put({"not json": line.decode("utf-8", "replace")})

    def send(self, msg):
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        self.proc.stdin.flush()

    def ask(self, method, params=None):
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        return self.next_id

    def notify(self, method, params=None):
        self.send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def recv(self, timeout=10.0):
        msg = self.inbox.get(timeout=timeout)
        assert "not json" not in msg, msg
        return msg

    def nothing_for(self, seconds):
        try:
            msg = self.inbox.get(timeout=seconds)
        except queue.Empty:
            return True
        self.inbox.put(msg)
        return False

    def call(self, method, params=None):
        rid = self.ask(method, params)
        msg = self.recv()
        assert msg["id"] == rid and msg["jsonrpc"] == "2.0", msg
        return msg

    def tool(self, name, arguments=None):
        return self.call("tools/call", {"name": name, "arguments": arguments or {}})["result"]

    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait(timeout=10) == 0
        return self.proc.stderr.read().decode()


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


@pytest.fixture
def shim(voxd):
    c = Client(voxd.path)
    yield c
    c.close()


def test_initialize_then_no_reply_to_initialized(shim):
    r = shim.call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "claude-code", "version": "2"}})
    assert r["result"] == {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                           "serverInfo": {"name": "clawed-voice", "version": "0.1.0"}}
    shim.notify("notifications/initialized")
    # negative control: a ping right after gets its own answer, so had the notification been
    # answered, that answer would be what arrived here
    assert shim.call("ping")["result"] == {}


def test_unknown_methods(shim):
    r = shim.call("resources/list")
    assert r["error"]["code"] == -32601 and "result" not in r
    shim.notify("notifications/whatever")          # unknown notifications get nothing either
    # negative control: a known method in the same spot answers with a result
    assert shim.call("ping") == {"jsonrpc": "2.0", "id": shim.next_id, "result": {}}


def teaches(description):
    """What the speak tool's description has to tell Claude."""
    return all(s in description for s in ("[i]", "[/i]", "[p1]", "[p2]", "[p3]", "dropped_tags",
                                          "Markdown", "one to four", "wait", "queued"))


def test_tools_list(shim):
    tools = {t["name"]: t for t in shim.call("tools/list")["result"]["tools"]}
    assert set(tools) == {"speak", "stop", "voice_status"}
    speak = tools["speak"]["inputSchema"]
    assert speak["required"] == ["text"] and speak["properties"]["text"]["type"] == "string"
    assert speak["properties"]["wait"] == dict(speak["properties"]["wait"], type="boolean",
                                               default=False)
    assert teaches(tools["speak"]["description"])
    assert "\u2014" not in tools["speak"]["description"] and "\u2013" not in tools["speak"]["description"]
    for name in ("stop", "voice_status"):
        assert tools[name]["inputSchema"] == {"type": "object", "properties": {},
                                              "additionalProperties": False}
    # negative control: the check fails on a description that doesn't teach the markup
    assert not teaches(tools["stop"]["description"])


def test_only_speak_is_always_loaded(shim):
    tools = {t["name"]: t for t in shim.call("tools/list")["result"]["tools"]}
    always = {n for n, t in tools.items() if t.get("_meta", {}).get("anthropic/alwaysLoad") is True}
    assert always == {"speak"}
    # Claude Code cuts the description of a tool it loads upfront at 4,096 characters (its MCP docs,
    # 2026-12-22)
    assert len(tools["speak"]["description"]) < 4096


def test_speak_queues_and_returns_at_once(voxd, shim):
    voxd.gate.clear()      # nothing is ever spoken: the call must not wait for it
    r = shim.tool("speak", {"text": "Tests pass. [p1] All [i]sixteen[/i] of them."})
    assert r["isError"] is False
    assert json.loads(r["content"][0]["text"]) == SPOKEN     # no "extra": four keys only
    assert r["content"][0]["type"] == "text"
    assert voxd.requests() == [("POST", "/speak", {
        "text": "Tests pass. [p1] All [i]sixteen[/i] of them.", "source": "mcp", "mode": "queue"})]
    # negative control: with voxd gone the same call is a tool error naming the socket
    voxd.close()
    r = shim.tool("speak", {"text": "Hello."})
    assert r == {"content": [{"type": "text", "text": DOWN.format(voxd.path)}], "isError": True}


def test_muted_reaches_claude(voxd, shim):
    voxd.answers[("POST", "/speak")] = (200, lambda body: {"id": None, "sentences": 0, "est_seconds": 0,
                                                           "dropped_tags": [], "muted": True})
    r = shim.tool("speak", {"text": "Hello."})
    assert json.loads(r["content"][0]["text"])["muted"] is True
    # negative control: a false or missing muted adds no key
    voxd.answers[("POST", "/speak")] = (200, lambda body: dict(SPOKEN, muted=False))
    assert json.loads(shim.tool("speak", {"text": "Hello."})["content"][0]["text"]) == SPOKEN


def test_server_down_is_a_tool_result_not_a_protocol_error(tmp):
    missing = os.path.join(tmp, "nothing.sock")
    c = Client(missing)
    try:
        for name, args in (("speak", {"text": "Hi.", "wait": True}), ("stop", {}),
                           ("voice_status", {})):
            msg = c.call("tools/call", {"name": name, "arguments": args})
            assert "error" not in msg and msg["result"]["isError"] is True
            assert msg["result"]["content"][0]["text"] == DOWN.format(missing)
        # negative control: an unknown tool is a protocol error, so the two are told apart
        msg = c.call("tools/call", {"name": "sing", "arguments": {}})
        assert msg["error"]["code"] == -32602 and "result" not in msg
    finally:
        c.close()


@pytest.mark.parametrize("last, ended", [({"type": "spoken", "id": "s1"}, "spoken"),
                                         ({"type": "stopped"}, "stopped"),
                                         ({"type": "error", "id": "s1", "message": "render failed"}, "failed"),
                                         (None, "disconnected")])
def test_speak_wait_follows_events(voxd, shim, last, ended):
    def stream(send):
        send({"type": "hello", "status": STATUS})
        voxd.wait_for("POST", "/speak")
        # none of these ends the wait: another request finishing, a sentence, a partial
        send({"type": "speaking", "id": "s1", "index": 0, "count": 2, "sentence": "Hi."})
        send({"type": "spoken", "id": "s0"})
        send({"type": "partial", "text": "uh"})
        # nor an error about another request, or one about the service as a whole
        send({"type": "error", "id": "s0", "message": "render failed"})
        send({"type": "error", "message": "dictation isn't available"})
        voxd.gate.wait(20)
        if last:
            send(last)

    voxd.stream = stream
    rid = shim.ask("tools/call", {"name": "speak", "arguments": {"text": "Hi. Bye.", "wait": True}})
    voxd.wait_for("POST", "/speak")
    # subscribed before queueing, so a short line can't finish unseen
    assert [r[1] for r in voxd.requests()] == ["/events", "/speak"]
    # negative control: nothing comes back while the line is still playing...
    assert shim.nothing_for(0.7)
    # ...and the shim still answers other requests meanwhile
    assert shim.call("ping")["result"] == {}
    voxd.gate.set()
    msg = shim.recv()
    assert msg["id"] == rid and msg["result"]["isError"] is False
    assert json.loads(msg["result"]["content"][0]["text"]) == dict(SPOKEN, ended=ended)


def test_cancelled_wait_sends_nothing(voxd, shim):
    def stream(send):
        send({"type": "hello", "status": STATUS})
        voxd.gate.wait(20)
        send({"type": "spoken", "id": "s1"})

    voxd.stream = stream
    rid = shim.ask("tools/call", {"name": "speak", "arguments": {"text": "Hi.", "wait": True}})
    voxd.wait_for("POST", "/speak")
    shim.notify("notifications/cancelled", {"requestId": rid, "reason": "user pressed Esc"})
    assert shim.call("ping")["result"] == {}
    voxd.gate.set()
    assert shim.nothing_for(1.0)
    # negative control: the same wait, not cancelled, answers once the line is spoken
    voxd.gate.clear()
    rid = shim.ask("tools/call", {"name": "speak", "arguments": {"text": "Hi.", "wait": True}})
    assert shim.nothing_for(0.5)
    voxd.gate.set()
    msg = shim.recv()
    assert msg["id"] == rid and json.loads(msg["result"]["content"][0]["text"])["ended"] == "spoken"


def test_stop_and_voice_status(voxd, shim):
    r = shim.tool("stop")
    assert r == {"content": [{"type": "text", "text": '{"stopped":true}'}], "isError": False}
    assert voxd.requests() == [("POST", "/stop", {})]
    text = shim.tool("voice_status")["content"][0]["text"]
    assert json.loads(text) == STATUS
    # negative control: compact means no indentation and no spaces after separators
    assert text != json.dumps(STATUS, indent=2) and "\n" not in text and ": " not in text
    assert text == json.dumps(STATUS, separators=(",", ":"))


def test_bad_arguments_are_tool_errors(voxd, shim):
    for args in ({}, {"text": ""}, {"text": 5}, {"text": "Hi.", "wait": "yes"}):
        r = shim.tool("speak", args)
        assert r["isError"] is True and r["content"][0]["text"]
    assert voxd.requests() == []
    # negative control: good arguments go through
    assert shim.tool("speak", {"text": "Hi.", "wait": False})["isError"] is False
    assert len(voxd.requests("POST", "/speak")) == 1


def test_voxd_refusing_is_a_tool_error(voxd, shim):
    voxd.answers[("POST", "/speak")] = (400, {"error": "too long"})
    r = shim.tool("speak", {"text": "Hi."})
    assert r["isError"] is True and "too long" in r["content"][0]["text"]
    # negative control: the same call is fine once voxd takes it
    voxd.answers[("POST", "/speak")] = (200, SPOKEN)
    assert shim.tool("speak", {"text": "Hi."})["isError"] is False


def test_default_socket_and_isolated_run(tmp):
    os.mkdir(os.path.join(tmp, "clawed-voice"))
    fake = FakeVoxd(os.path.join(tmp, "clawed-voice", "voxd.sock"))
    try:
        c = Client(env=dict(os.environ, XDG_RUNTIME_DIR=tmp), cwd="/")
        assert json.loads(c.tool("voice_status")["content"][0]["text"]) == STATUS
        c.close()
        # negative control: another runtime dir is a different socket, named in the error
        other = os.path.join(tmp, "other")
        c = Client(env=dict(os.environ, XDG_RUNTIME_DIR=other), cwd="/")
        r = c.tool("voice_status")
        c.close()
    finally:
        fake.close()
    assert r["isError"] and r["content"][0]["text"] == DOWN.format(
        os.path.join(other, "clawed-voice", "voxd.sock"))
    # and under -I, Python alone can't find voxctl even from its own folder, so the shim's
    # sys.path line is what lets it import
    r = subprocess.run([sys.executable, "-I", "-c", "import voxctl"], cwd=SERVICE,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "ModuleNotFoundError" in r.stderr


def test_bad_input_gets_json_rpc_errors_on_stdout_only(shim):
    shim.proc.stdin.write(b"this is not json\n[1, 2]\n\n")
    shim.proc.stdin.flush()
    assert shim.recv() == {"jsonrpc": "2.0", "id": None,
                           "error": {"code": -32700, "message": "Parse error"}}
    assert shim.recv()["error"]["code"] == -32600
    # negative control: the blank line got nothing, and a good request after all that works
    assert shim.call("ping")["result"] == {}
    assert shim.nothing_for(0.3)


def test_calls_still_answer_after_stdin_closes(voxd):
    session = [{"jsonrpc": "2.0", "id": 1, "method": "ping"},
               {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "voice_status", "arguments": {}}}]
    r = subprocess.run([sys.executable, "-I", SHIM, "--socket", voxd.path], cwd="/",
                       input="".join(json.dumps(m) + "\n" for m in session).encode(),
                       capture_output=True, timeout=20)
    answers = [json.loads(x) for x in r.stdout.splitlines()]
    assert r.returncode == 0 and [a["id"] for a in answers] == [1, 2]
    assert json.loads(answers[1]["result"]["content"][0]["text"]) == STATUS
    # negative control: with voxd gone the same piped session still gets both answers, the
    # second an error, so the check above isn't passing on an empty or partial stdout by luck
    voxd.close()
    r = subprocess.run([sys.executable, "-I", SHIM, "--socket", voxd.path], cwd="/",
                       input="".join(json.dumps(m) + "\n" for m in session).encode(),
                       capture_output=True, timeout=20)
    answers = [json.loads(x) for x in r.stdout.splitlines()]
    assert [a["id"] for a in answers] == [1, 2] and answers[1]["result"]["isError"] is True


CRASH = "the last voxd crashed at 06:19:04 while loading the voice on the GPU (dumped ABRT)"


def hang_up(body):
    raise ConnectionAbortedError("voxd died mid-request")     # the fake drops the connection


def test_a_hangup_says_why_voxd_ended(voxd, shim):
    voxd.answers[("POST", "/speak")] = (200, hang_up)
    voxd.answers[("GET", "/status")] = (200, dict(STATUS, last_crash={"message": CRASH}))
    r = shim.tool("speak", {"text": "Hi."})
    assert r["isError"] is True and r["content"][0]["text"].startswith(f"The voice service stopped before answering: {CRASH}.")
    # the control: the same hangup with no crash on record reads as before
    voxd.answers[("GET", "/status")] = (200, STATUS)
    r = shim.tool("speak", {"text": "Hi."})
    assert r["isError"] is True and r["content"][0]["text"] == DOWN.format(voxd.path)


@pytest.mark.parametrize("crash", [CRASH, None])
def test_a_wait_cut_off_says_why(voxd, shim, crash):
    def stream(send):
        send({"type": "hello", "status": STATUS})
        voxd.wait_for("POST", "/speak")              # then the stream ends: voxd went away
    voxd.stream = stream
    voxd.answers[("GET", "/status")] = (200, dict(STATUS, last_crash={"message": crash}) if crash else STATUS)
    r = shim.tool("speak", {"text": "Hi.", "wait": True})
    want = dict(SPOKEN, ended="disconnected", **({"crash": crash} if crash else {}))   # None: the control
    assert r["isError"] is False and json.loads(r["content"][0]["text"]) == want
