"""
In-process tests for the modern (2026-07-28) protocol era: server/discover,
the per-request ``_meta`` protocol version check (-32022), tool discovery
without initialize, and the legacy initialize handshake left as it was.

Wire values are pinned as literals on purpose (the version date, -32022): they
are what a client sees, whatever the constants are named.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from etzah import __version__
from etzah.main import EtzahMCPServer
from etzah.tools.base import MCPTool, ToolOutput

VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
MODERN_VERSION = "2026-07-28"
LEGACY_VERSION = "2024-11-05"
UNSUPPORTED_PROTOCOL_VERSION = -32022

# Every handler that serves modern clients: the version check runs first in each.
GATED_HANDLERS = [
    ("handle_discover", {}),
    ("handle_tools_list", {}),
    ("handle_tool_call", {"name": "test_tool"}),
    ("handle_ping", {}),
]


def _register_registry_tool(server: EtzahMCPServer, name: str = "test_tool") -> None:
    """Register a named stub with the server's registry, the way discovery does."""

    class _RegistryStubTool(MCPTool):
        @property
        def name(self) -> str:
            return name

        @property
        def description(self) -> str:
            return "test stub registered for the registry lookup"

        @property
        def input_schema(self) -> dict:
            return {"type": "object", "properties": {}, "required": []}

        async def execute(self, parameters: dict) -> ToolOutput:
            return ToolOutput(success=True, result="ok")

    server.tool_registry._register_tool_class(_RegistryStubTool)


def _mock_orchestrator(server: EtzahMCPServer) -> AsyncMock:
    """Give the server an orchestrator whose execute_tool is an AsyncMock."""
    output = MagicMock()
    output.success = True
    output.result = "Tool result"
    server.orchestrator = MagicMock()
    server.orchestrator.execute_tool = AsyncMock(return_value=output)
    return server.orchestrator.execute_tool


@pytest.fixture
def server():
    """A server with env and credential loading mocked (as tests/unit/test_main.py does)."""
    with (
        patch.object(EtzahMCPServer, "_load_env_file"),
        patch.object(EtzahMCPServer, "_load_credentials"),
    ):
        yield EtzahMCPServer()


class TestServerDiscover:
    """The server/discover handler returns the spec's DiscoverResult."""

    def test_discover_returns_the_modern_shape(self, server):
        response = server.handle_discover(1, {})

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 1
        result = response["result"]
        assert set(result) == {
            "resultType",
            "supportedVersions",
            "capabilities",
            "_meta",
            "instructions",
        }
        assert result["resultType"] == "complete"
        assert result["supportedVersions"] == ["2026-07-28"]
        assert result["capabilities"] == {"tools": {}}
        server_info = result["_meta"]["io.modelcontextprotocol/serverInfo"]
        assert server_info["name"] == "etzah-mcp-server"
        assert server_info["version"] == __version__
        assert isinstance(result["instructions"], str) and result["instructions"]
        # The instructions open with the pinned tool-list lead-in.
        assert result["instructions"].startswith("Tools: ")
        # The instructions name every tool the registry serves (the old hardcoded
        # paragraph named only a subset, so this pins the registry source).
        names = {t["name"] for t in server.tool_registry.get_mcp_tool_definitions()}
        assert names and all(name in result["instructions"] for name in names)

    def test_server_discover_is_routed_by_method_name(self, server):
        """A client reaches the handler through the JSON-RPC method name."""
        request = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "server/discover",
            "params": {"_meta": {VERSION_KEY: MODERN_VERSION}},
        }

        response = server.server._process_request(json.dumps(request))

        assert response["id"] == 2
        assert response["result"]["resultType"] == "complete"


class TestProtocolVersionCheck:
    """A request's ``_meta`` protocol version is checked before anything else."""

    @pytest.mark.parametrize(("handler_name", "params"), GATED_HANDLERS)
    def test_unsupported_version_is_rejected(self, server, handler_name, params):
        execute_tool = _mock_orchestrator(server)
        _register_registry_tool(server)
        request = {"_meta": {VERSION_KEY: "1900-01-01"}, **params}

        response = getattr(server, handler_name)(7, request)

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 7
        assert response["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION
        assert response["error"]["message"] == "Unsupported protocol version"
        assert response["error"]["data"] == {
            "supported": ["2026-07-28"],
            "requested": "1900-01-01",
        }
        execute_tool.assert_not_awaited()

    @pytest.mark.parametrize("bad_params", [None, [1, 2]], ids=["null-params", "list-params"])
    @pytest.mark.parametrize(("handler_name", "_params"), GATED_HANDLERS)
    def test_non_object_params_are_invalid_params(self, server, handler_name, _params, bad_params):
        """Explicit non-object params are a -32602 protocol error, not a crash."""
        execute_tool = _mock_orchestrator(server)
        _register_registry_tool(server)

        response = getattr(server, handler_name)(7, bad_params)

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 7
        assert response["error"]["code"] == -32602
        assert response["error"]["message"] == "params must be an object when present"
        execute_tool.assert_not_awaited()

    @pytest.mark.parametrize(
        ("requested", "expected_echo"),
        [
            (123, "<int>"),
            ({"deep": [1]}, "<dict>"),
            ("x" * 200, "x" * 128),
        ],
        ids=["int-requested", "dict-requested", "overlong-requested"],
    )
    def test_requested_echo_is_bounded_and_typed(self, server, requested, expected_echo):
        """The error's ``requested`` echo is bounded to 128 chars; a non-string
        renders as a <type-name> tag."""
        response = server.handle_tool_call(
            7, {"name": "test_tool", "_meta": {VERSION_KEY: requested}}
        )

        assert response["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION
        assert response["error"]["data"] == {
            "supported": ["2026-07-28"],
            "requested": expected_echo,
        }

    def test_unsupported_version_error_data_renders_typed_tag(self, server):
        """A non-string requested version renders as a <type-name> tag in the
        error's data, so int 5 is never mistaken for the client-sent string "int"."""
        response = server.handle_tool_call(7, {"name": "test_tool", "_meta": {VERSION_KEY: 5}})

        assert response["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION
        assert response["error"]["data"] == {
            "supported": ["2026-07-28"],
            "requested": "<int>",
        }

    def test_supported_modern_version_is_served(self, server):
        execute_tool = _mock_orchestrator(server)
        _register_registry_tool(server)
        request = {"_meta": {VERSION_KEY: MODERN_VERSION}, "name": "test_tool"}

        response = server.handle_tool_call(8, request)

        assert response["result"]["isError"] is False
        execute_tool.assert_awaited_once()
        assert execute_tool.await_args.kwargs["tool_name"] == "test_tool"

    @pytest.mark.parametrize(
        "params",
        [
            {"name": "test_tool"},
            {"name": "test_tool", "_meta": {}},
            {"name": "test_tool", "_meta": {"progressToken": 1}},
            {"name": "test_tool", "_meta": "not an object"},
            {"name": "test_tool", "_meta": None},
        ],
        ids=["no-meta", "empty-meta", "meta-without-version", "non-dict-meta", "null-meta"],
    )
    def test_request_without_a_version_is_served(self, server, params):
        execute_tool = _mock_orchestrator(server)
        _register_registry_tool(server)

        response = server.handle_tool_call(9, params)

        assert response["result"]["isError"] is False
        execute_tool.assert_awaited_once()

    @pytest.mark.parametrize(
        "handler_name", ["handle_discover", "handle_tools_list", "handle_ping"]
    )
    def test_supported_version_passes_the_read_only_handlers(self, server, handler_name):
        response = getattr(server, handler_name)(10, {"_meta": {VERSION_KEY: MODERN_VERSION}})

        assert response["id"] == 10
        assert "result" in response


class TestLazyDiscovery:
    """Tools are discovered at construction: a modern client never sends initialize."""

    def test_tools_list_before_initialize_is_not_empty(self, server):
        assert server.orchestrator is None  # no initialize, no tool call

        response = server.handle_tools_list(11, {})

        tools = response["result"]["tools"]
        assert tools
        assert {"ask", "server_info", "list_conversations"} <= {tool["name"] for tool in tools}


class TestLegacyInitialize:
    """initialize stays the legacy (2024-11-05) channel."""

    def test_initialize_echoes_legacy_version_and_server_info(self, server, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with patch.object(server, "_initialize_model_manager", return_value=True):
            response = server.handle_initialize(12, {"protocolVersion": LEGACY_VERSION})

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 12
        assert response["result"] == {
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "etzah-mcp-server", "version": __version__},
            "capabilities": {"tools": {}},
        }

    def test_initialize_does_not_run_the_meta_version_check(self, server, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with patch.object(server, "_initialize_model_manager", return_value=True):
            response = server.handle_initialize(
                13, {"protocolVersion": LEGACY_VERSION, "_meta": {VERSION_KEY: "1900-01-01"}}
            )

        assert "error" not in response
        assert response["result"]["protocolVersion"] == "2024-11-05"


class TestNoParamToolSchemas:
    """A tool that takes no parameters must reject unknown arguments."""

    def test_tools_without_parameters_reject_unknown_arguments(self, server):
        no_param_tools = {
            name: tool.input_schema
            for name, tool in server.tool_registry.get_all_tools().items()
            if not tool.input_schema.get("properties")
        }

        # Positive control: the sweep must reach the no-parameter tools.
        assert {"server_info", "list_conversations"} <= set(no_param_tools)
        offenders = {
            name: schema.get("additionalProperties", "<absent>")
            for name, schema in no_param_tools.items()
            if schema.get("additionalProperties") is not False
        }
        assert offenders == {}
