"""
Drive the real server over stdio, the way an MCP client does.

Each test spawns ``python -c "from etzah.main import main; main()"`` with
``HOME`` pointed at a pytest tmp dir, so nothing under the real home (log dir,
sessions file, credentials) is read or written. Every read carries a deadline
and every process is killed when its test ends.
"""

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from model_api import model_api

# tests/integration/<this file> -> tests/integration -> tests -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
MODERN_VERSION = "2026-07-28"
LEGACY_VERSION = "2024-11-05"
PARSE_ERROR = -32700
INVALID_PARAMS = -32602
UNSUPPORTED_PROTOCOL_VERSION = -32022

# Generous: process start imports the whole package before the first read.
READ_TIMEOUT = 20.0
EXIT_TIMEOUT = 5.0


class _StdioServer:
    """One spawned server process. ``response()`` never blocks past a deadline."""

    def __init__(
        self, home: Path, env_overrides: dict[str, str] | None = None, prelude: str = ""
    ) -> None:
        assert (REPO_ROOT / "src" / "etzah" / "main.py").is_file(), REPO_ROOT
        env = dict(os.environ)
        # No stored key reaches the child, and no .env up the tree is loaded.
        env.pop("OPENROUTER_API_KEY", None)
        env["PYTHON_DOTENV_DISABLED"] = "1"
        # Left unset so LC_ALL decides the child's locale (the C-locale scenario).
        env.pop("PYTHONUTF8", None)
        env.pop("PYTHONIOENCODING", None)
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(REPO_ROOT / "src"), env.get("PYTHONPATH")) if part
        )
        env["HOME"] = str(home)
        env["ETZAH_SESSIONS_FILE"] = ""
        env.update(env_overrides or {})

        self.home = home
        # stderr goes to a file: the server logs there, and a full pipe would block it.
        self._stderr = (home / "stderr.log").open("wb")
        self.proc = subprocess.Popen(
            [sys.executable, "-c", f"{prelude}\nfrom etzah.main import main; main()"],
            cwd=REPO_ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
        )
        self._lines: queue.Queue[str] = queue.Queue()
        self.stdout_lines: list[str] = []
        self._reader = threading.Thread(target=self._pump_stdout, daemon=True)
        self._reader.start()

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            self.stdout_lines.append(line)
            self._lines.put(line)

    def close(self) -> None:
        """Stop the process (kill it if it is still running) and release the pipes."""
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=EXIT_TIMEOUT)
        finally:
            self._reader.join(timeout=EXIT_TIMEOUT)
            self._stderr.close()

    def send_raw(self, payload: bytes) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def response(self, timeout: float = READ_TIMEOUT) -> dict[str, Any]:
        """The next stdout line, parsed; fails instead of hanging."""
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(
                f"no stdout line within {timeout:.0f}s "
                f"(server exit code so far: {self.proc.poll()})"
            ) from None
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            raise AssertionError(f"non-JSON line on stdout: {line!r}") from None

    def request(
        self, method: str, request_id: int, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Send one request and return the response that carries its id."""
        self.send_raw(
            json.dumps(
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
            ).encode("utf-8")
            + b"\n"
        )
        response = self.response()
        assert response.get("id") == request_id, response
        return response

    def close_stdin(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()


def _meta(version: str) -> dict[str, str]:
    return {"_meta": {VERSION_KEY: version}}


@pytest.fixture
def spawn(tmp_path):
    """Start servers under isolated HOMEs; the fixture's teardown is the ``finally``
    that stops every process a test started."""
    started: list[_StdioServer] = []

    def _spawn(prelude: str = "", **env_overrides: str) -> _StdioServer:
        home = tmp_path / f"home-{len(started)}"
        home.mkdir()
        server = _StdioServer(home, env_overrides, prelude)
        started.append(server)
        return server

    yield _spawn

    for server in started:
        server.close()


def _modern_round_trip(server: _StdioServer) -> None:
    """discover, then tools/list, with no initialize: the modern client's first two calls."""
    discover = server.request("server/discover", 1, _meta(MODERN_VERSION))
    assert discover["result"]["resultType"] == "complete"
    assert MODERN_VERSION in discover["result"]["supportedVersions"]

    listing = server.request("tools/list", 2, _meta(MODERN_VERSION))
    tools = listing["result"]["tools"]
    assert tools
    assert {"ask", "server_info"} <= {tool["name"] for tool in tools}


def test_modern_round_trip_needs_no_initialize(spawn):
    server = spawn()
    _modern_round_trip(server)

    # HOME isolation positive control: the log dir landed under the tmp home.
    assert (server.home / ".claude-mcp-servers" / "etzah" / "logs").is_dir()


def test_stdout_carries_only_json_lines(spawn):
    server = spawn()
    _modern_round_trip(server)

    assert server.stdout_lines
    for line in server.stdout_lines:
        parsed = json.loads(line)
        assert parsed["jsonrpc"] == "2.0"


def test_unknown_tool_over_the_wire_is_invalid_params(spawn):
    server = spawn()
    response = server.request(
        "tools/call", 3, {"name": "no_such_tool", "arguments": {}, **_meta(MODERN_VERSION)}
    )

    assert response["error"]["code"] == INVALID_PARAMS
    assert "no_such_tool" in response["error"]["message"]


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("server/discover", {}),
        ("tools/list", {}),
        ("ping", {}),
        ("tools/call", {"name": "ask"}),
    ],
)
def test_unsupported_version_over_the_wire_is_32022(spawn, method, params):
    server = spawn()
    response = server.request(method, 4, {**params, **_meta("1900-01-01")})

    assert response["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION
    assert response["error"]["data"] == {
        "supported": [MODERN_VERSION],
        "requested": "1900-01-01",
    }


def test_legacy_initialize_is_served_for_fallback(spawn):
    """A legacy client's era probe falls back to initialize and gets 2024-11-05."""
    server = spawn()
    response = server.request(
        "initialize",
        1,
        {
            "protocolVersion": LEGACY_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "legacy-client", "version": "1.0"},
        },
    )

    result = response["result"]
    assert result["protocolVersion"] == LEGACY_VERSION
    assert result["serverInfo"]["name"] == "etzah-mcp-server"
    assert result["serverInfo"]["version"]
    assert result["capabilities"] == {"tools": {}}


def test_non_ascii_request_decodes_under_c_locale(spawn):
    """LC_ALL=C and a non-ASCII client name: the UTF-8 stdin pin keeps the request intact."""
    server = spawn(LC_ALL="C", LANG="C")
    client_info = {
        VERSION_KEY: MODERN_VERSION,
        "io.modelcontextprotocol/clientInfo": {"name": "Étienne", "version": "1.0"},
    }
    discover = server.request("server/discover", 1, {"_meta": client_info})
    assert discover["result"]["resultType"] == "complete"

    # The name comes back through the server, so a mis-decode would show here.
    echoed = server.request(
        "tools/call", 2, {"name": "Étienne-tool", "arguments": {}, **_meta(MODERN_VERSION)}
    )

    assert echoed["error"]["code"] == INVALID_PARAMS
    assert "Étienne-tool" in echoed["error"]["message"]


def test_invalid_utf8_line_is_a_parse_error_not_eof(spawn):
    """A line that is not UTF-8 gets -32700, and the server keeps serving."""
    server = spawn()
    server.send_raw(b"\xff\xfe not json\n")
    parse_error = server.response()

    assert parse_error["error"]["code"] == PARSE_ERROR

    assert server.request("ping", 5, _meta(MODERN_VERSION))["result"] == {}


def test_invalid_utf8_inside_a_string_value_parses_and_is_served(spawn):
    """Bad bytes inside a string value don't break the request: the line still
    parses and the corrupted (U+FFFD-bearing) name is answered, not a -32700.
    Counterpart of test_invalid_utf8_line_is_a_parse_error_not_eof: there the
    bad bytes break the JSON structure, here they only spoil a value."""
    server = spawn()
    server.send_raw(
        b'{"jsonrpc":"2.0","id":6,"method":"tools/call","params":'
        b'{"name":"t\xe9st","arguments":{},'
        b'"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28"}}}\n'
    )
    response = server.response()

    assert response["id"] == 6
    assert response["error"]["code"] == INVALID_PARAMS
    assert "t\ufffdst" in response["error"]["message"]

    # The server stayed alive and keeps serving.
    assert server.request("ping", 7, _meta(MODERN_VERSION))["result"] == {}


def test_ping_with_explicit_null_params_is_invalid_params(spawn):
    """Explicit ``params: null`` over the wire is -32602, not an internal error."""
    server = spawn()
    server.send_raw(
        json.dumps({"jsonrpc": "2.0", "id": 6, "method": "ping", "params": None}).encode("utf-8")
        + b"\n"
    )
    response = server.response()

    assert response["id"] == 6
    assert response["error"]["code"] == INVALID_PARAMS


def test_ping_without_a_params_key_is_served(spawn):
    """A request with no params key at all stays served: omitted params means {}."""
    server = spawn()
    server.send_raw(
        json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8") + b"\n"
    )
    response = server.response()

    assert response["id"] == 7
    assert response["result"] == {}


def test_eof_on_stdin_exits_within_the_deadline(spawn):
    server = spawn()
    server.close_stdin()
    # TimeoutExpired (not a hang) when the server fails to exit.
    returncode = server.proc.wait(timeout=EXIT_TIMEOUT)

    assert returncode == 0


@pytest.fixture
def asking(spawn):
    """A server whose OpenRouter is on this machine, with an `ask` call in flight."""
    with model_api() as api:
        prelude = (
            "import etzah.providers.openrouter as openrouter\n"
            f"openrouter.OPENROUTER_BASE_URL = {api.url!r}"
        )
        server = spawn(prelude, OPENROUTER_API_KEY="test-key", ZAI_CODING_API_KEY="")
        call = {"name": "ask", "arguments": {"question": "Why?", "model": "test/model"}}
        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {**call, **_meta(MODERN_VERSION)},
        }
        server.send_raw(json.dumps(message).encode() + b"\n")
        assert api.wait_for(lambda: api.requests)
        yield server, api


def test_a_cancelled_call_hangs_up_on_the_provider_and_gets_no_reply(asking):
    server, api = asking
    cancel = {"method": "notifications/cancelled", "params": {"requestId": 1, "reason": "stop"}}
    server.send_raw(json.dumps({"jsonrpc": "2.0", **cancel}).encode() + b"\n")

    assert api.wait_for(lambda: api.hung_up)
    # The next line on stdout answers the next request
    assert server.request("ping", 2, _meta(MODERN_VERSION))["result"] == {}

    server.close_stdin()
    assert server.proc.wait(timeout=EXIT_TIMEOUT) == 0
    assert len(server.stdout_lines) == 1
    assert len(api.requests) == 1
    logs = server.home / ".claude-mcp-servers" / "etzah" / "logs"
    assert '"CallCancelled"' in (logs / "tool-calls.log").read_text()
    assert "may still be billed" in (logs / "etzah-mcp-server.log").read_text()


def test_a_call_that_is_not_cancelled_is_answered(asking):
    """The control for the tests beside it."""
    server, api = asking
    api.answer.set()

    response = server.response()

    assert response["id"] == 1
    assert "the answer" in response["result"]["content"][0]["text"]
    assert api.hung_up == []


def test_eof_ends_a_call_in_flight_and_the_server_exits(asking):
    server, api = asking
    server.close_stdin()

    assert server.proc.wait(timeout=EXIT_TIMEOUT) == 0
    assert api.wait_for(lambda: api.hung_up)
    assert server.stdout_lines == []
