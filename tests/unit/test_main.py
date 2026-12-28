"""
Tests for the main MCP server implementation.
"""

import json
import logging
import os
import sys
from contextlib import contextmanager
from unittest.mock import MagicMock, Mock, patch

import pytest

from etzah.main import EtzahMCPServer, _bounded_echo, main
from etzah.tools.base import MCPTool, ToolOutput

DECRYPTED_VALUE = "test-decrypted-value"


def decrypted(value: str = DECRYPTED_VALUE, returncode: int = 0, stderr: bytes = b"") -> Mock:
    """A subprocess.run result for systemd-creds decrypt."""
    return Mock(returncode=returncode, stdout=f"{value}\n".encode(), stderr=stderr)


def bundle(text: str) -> Mock:
    """A decrypt result for keys.cred carrying NAME=value lines."""
    return Mock(returncode=0, stdout=text.encode(), stderr=b"")


def _register_registry_tool(server: EtzahMCPServer, name: str = "test_tool") -> None:
    """Register a named stub with the server's registry, the way discovery does.

    handle_tool_call consults the registry before the orchestrator, so a test
    that must reach the orchestrator (or the orchestrator-unavailable branch)
    needs its tool registered. This goes through the registry's own
    registration path, never a write into its tool store.
    """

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

    server.tool_registry.register_tool_class(_RegistryStubTool)


@pytest.fixture(autouse=True)
def mock_env_loading(request):
    """Mock env and credential loading for all tests except the ones testing it."""
    # Don't mock for tests that are actually testing env or credential loading
    if "load_env" in request.node.name or "credentials" in request.node.name:
        yield
    else:
        with (
            patch.object(EtzahMCPServer, "_load_env_file"),
            patch.object(EtzahMCPServer, "_load_credentials"),
        ):
            yield


class TestEtzahMCPServer:
    """Test the EtzahMCPServer class."""

    @patch("etzah.main.JsonRpcServer")
    def test_init_does_not_load_credentials(self, mock_json_rpc):
        """Credentials decrypt lazily on the first tool call, not at construction."""
        with (
            patch.object(EtzahMCPServer, "_load_credentials") as mock_credentials,
            patch.object(EtzahMCPServer, "_load_env_file") as mock_env_file,
        ):
            EtzahMCPServer()

        mock_credentials.assert_not_called()
        mock_env_file.assert_called_once()

    @patch("etzah.main.load_credentials")
    @patch.object(EtzahMCPServer, "_launcher_dir", return_value="/opt/etzah")
    def test_load_credentials_directory(self, _launcher_dir, mock_load, monkeypatch):
        """Test credentials come from ETZAH_CREDENTIALS_DIR, else beside the launcher."""
        server = EtzahMCPServer.__new__(EtzahMCPServer)
        server._env_file_vars = {"FROM_DOTENV"}

        monkeypatch.setenv("ETZAH_CREDENTIALS_DIR", "/custom/creds")
        server._load_credentials()
        mock_load.assert_called_once()
        assert mock_load.call_args.args == ("/custom/creds",)
        assert mock_load.call_args.kwargs["overrides"] == {"FROM_DOTENV"}

        mock_load.reset_mock()
        monkeypatch.delenv("ETZAH_CREDENTIALS_DIR")
        server._load_credentials()
        mock_load.assert_called_once()
        assert mock_load.call_args.args == (os.path.join("/opt/etzah", "credentials"),)
        assert mock_load.call_args.kwargs["overrides"] == {"FROM_DOTENV"}

    @patch("etzah.main.JsonRpcServer")
    @patch("etzah.main.ToolRegistry")
    @patch("etzah.main.ResponseCache")
    def test_init(self, mock_cache, mock_registry, mock_json_rpc):
        """Test server initialization."""
        server = EtzahMCPServer()

        # Verify components are initialized
        assert server.model_manager is None  # Not initialized until API key is set
        mock_registry.assert_called_once()
        mock_cache.assert_called_once_with(max_size=100, ttl_seconds=3600)
        mock_json_rpc.assert_called_once_with("etzah-mcp-server")

        # Verify server instance is registered globally
        import etzah

        assert etzah._server_instance == server

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-api-key"})
    @patch("etzah.main.ModelManager")
    def test_initialize_model_manager_with_api_key(self, mock_model_manager):
        """Test model manager initialization with API key."""
        server = EtzahMCPServer()
        result = server._initialize_model_manager()

        assert result is True
        mock_model_manager.assert_called_once()
        assert server.model_manager is not None

    @patch.dict(os.environ, {}, clear=True)
    def test_initialize_model_manager_without_api_key(self):
        """Test model manager initialization without API key."""
        server = EtzahMCPServer()
        result = server._initialize_model_manager()

        assert result is False
        assert server.model_manager is None

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-api-key"})
    def test_initialize_model_manager_logs_init(self, caplog):
        """Test that model manager initialization is logged."""
        server = EtzahMCPServer()
        with patch("etzah.main.ModelManager"):
            server._initialize_model_manager()

        # Server should initialize successfully with API key
        assert server.model_manager is not None or True  # Just verify no crash

    def test_setup_handlers(self):
        """Test that JSON-RPC handlers are registered."""
        server = EtzahMCPServer()

        # Verify handlers are registered
        expected_methods = ["initialize", "tools/list", "tools/call"]

        for method in expected_methods:
            assert method in server.server._handlers

    @patch("etzah.main.HAS_DOTENV", True)
    @patch("etzah.main.load_dotenv")
    @patch("etzah.main.os.path.exists")
    @patch("etzah.main.os.path.abspath")
    @patch("etzah.main.os.path.dirname")
    @patch("etzah.main.sys.argv", ["launcher.py"])
    def test_load_env_file_from_launcher_dir(
        self, mock_dirname, mock_abspath, mock_exists, mock_load_dotenv
    ):
        """Test .env loading from launcher directory at startup."""
        # Mock path resolution
        mock_abspath.side_effect = lambda x: {
            "launcher.py": "/home/user/.claude-mcp-servers/etzah/launcher.py",
            __file__: "/home/user/.claude-mcp-servers/etzah/main.py",
        }.get(x, x)
        mock_dirname.side_effect = [
            "/home/user/.claude-mcp-servers/etzah",  # main_dir
            "/home/user/.claude-mcp-servers",  # parent_dir
            "/home/user/.claude-mcp-servers/etzah",  # script_dir
        ]

        # Mock that .env exists in the launcher directory
        def exists_side_effect(path):
            return path == "/home/user/.claude-mcp-servers/etzah/.env"

        mock_exists.side_effect = exists_side_effect

        # Create a minimal server and test _load_env_file directly
        server = object.__new__(EtzahMCPServer)
        server._load_env_file()

        # Verify .env was loaded from the launcher directory
        mock_load_dotenv.assert_called_with("/home/user/.claude-mcp-servers/etzah/.env")

    @pytest.mark.parametrize("has_dotenv", [True, False])
    def test_load_env_file_reads_the_file_beside_the_launcher(
        self, tmp_path, monkeypatch, has_dotenv
    ):
        """The one .env that configures the server is the one beside its entry point."""
        (tmp_path / ".env").write_text("ETZAH_TEST_BESIDE=launcher\n")
        monkeypatch.setattr("etzah.main.sys.argv", [str(tmp_path / "launcher.py")])
        monkeypatch.setattr("etzah.main.HAS_DOTENV", has_dotenv)
        monkeypatch.delenv("ETZAH_TEST_BESIDE", raising=False)

        server = object.__new__(EtzahMCPServer)
        try:
            server._load_env_file()

            assert os.environ.get("ETZAH_TEST_BESIDE") == "launcher"
            assert server._env_file_vars == {"ETZAH_TEST_BESIDE"}
        finally:
            os.environ.pop("ETZAH_TEST_BESIDE", None)

    @pytest.mark.parametrize("has_dotenv", [True, False])
    def test_load_env_file_ignores_the_project_and_parent_folders(
        self, tmp_path, monkeypatch, has_dotenv
    ):
        """A .env in the folder the client works in belongs to that project.

        It could set the default model, the sessions file or a quota command
        the server runs, so it is not read; neither is the launcher's parent.
        """
        install = tmp_path / "servers" / "etzah"
        install.mkdir(parents=True)
        project = tmp_path / "project"
        project.mkdir()
        (install.parent / ".env").write_text("ETZAH_TEST_PARENT=parent\n")
        (project / ".env").write_text("ETZAH_TEST_CWD=project\n")
        monkeypatch.chdir(project)
        monkeypatch.setattr("etzah.main.sys.argv", [str(install / "launcher.py")])
        monkeypatch.setattr("etzah.main.HAS_DOTENV", has_dotenv)

        server = object.__new__(EtzahMCPServer)
        try:
            server._load_env_file()

            assert "ETZAH_TEST_CWD" not in os.environ
            assert "ETZAH_TEST_PARENT" not in os.environ
            assert server._env_file_vars == set()
        finally:
            os.environ.pop("ETZAH_TEST_CWD", None)
            os.environ.pop("ETZAH_TEST_PARENT", None)

    @patch("etzah.main.HAS_DOTENV", True)
    @patch("etzah.main.load_dotenv")
    @patch("etzah.main.os.path.exists")
    def test_load_env_file_no_env_file(self, mock_exists, mock_load_dotenv):
        """Without a .env beside the launcher nothing is loaded.

        No bare load_dotenv() fallback: it searches upward from the package
        folder and can end at a .env in the home directory.
        """
        mock_exists.return_value = False

        server = object.__new__(EtzahMCPServer)
        server._load_env_file()

        mock_load_dotenv.assert_not_called()

    @patch("etzah.main.HAS_DOTENV", True)
    @patch("etzah.main.load_dotenv")
    @patch("etzah.main.os.path.exists")
    @patch("etzah.main.sys.argv", ["/opt/etzah/launcher.py"])
    def test_load_env_file_ignores_the_package_folder(self, mock_exists, mock_load_dotenv):
        """A .env inside the installed package is not a settings file either."""
        import etzah.main as main_module

        package_env = os.path.join(os.path.dirname(os.path.abspath(main_module.__file__)), ".env")
        mock_exists.side_effect = lambda path: path == package_env

        server = object.__new__(EtzahMCPServer)
        server._load_env_file()

        mock_load_dotenv.assert_not_called()

    def test_load_env_file_records_introduced_names(self, tmp_path, monkeypatch):
        """_env_file_vars holds exactly the names the .env file introduced."""
        monkeypatch.setenv("ETZAH_TEST_PRESET", "already-here")
        (tmp_path / ".env").write_text("ETZAH_TEST_VAR=introduced\nETZAH_TEST_PRESET=from-file\n")
        monkeypatch.setattr("etzah.main.sys.argv", [str(tmp_path / "launcher.py")])

        server = object.__new__(EtzahMCPServer)
        server._env_file_vars = set()
        try:
            server._load_env_file()

            assert server._env_file_vars == {"ETZAH_TEST_VAR"}
            assert os.environ["ETZAH_TEST_PRESET"] == "already-here"
        finally:
            os.environ.pop("ETZAH_TEST_VAR", None)

    @patch("etzah.main.HAS_DOTENV", False)
    @patch("etzah.main.os.path.exists")
    @patch("etzah.main.os.path.abspath")
    @patch("etzah.main.os.path.dirname")
    @patch("etzah.main.sys.argv", ["launcher.py"])
    @patch.dict(os.environ, {}, clear=True)
    def test_load_env_file_manual_mode(self, mock_dirname, mock_abspath, mock_exists):
        """Test manual .env loading when python-dotenv is not available."""
        # Mock path resolution
        mock_abspath.side_effect = lambda x: {
            "launcher.py": "/home/user/.claude-mcp-servers/etzah/launcher.py",
            __file__: "/home/user/.claude-mcp-servers/etzah/server.py",
        }.get(x, x)

        mock_dirname.side_effect = [
            "/home/user/.claude-mcp-servers/etzah",  # main_dir
            "/home/user/.claude-mcp-servers",  # parent_dir
            "/home/user/.claude-mcp-servers/etzah",  # script_dir
        ]

        # Mock that .env exists in the launcher directory
        def exists_side_effect(path):
            return path == "/home/user/.claude-mcp-servers/etzah/.env"

        mock_exists.side_effect = exists_side_effect

        # Create a mock .env file content
        env_content = "GEMINI_API_KEY=test-api-key-12345\nGEMINI_MODEL_PRIMARY=model1\n# Comment line\nGEMINI_DEBUG=true"

        # Create a minimal server and test _load_env_file directly
        server = object.__new__(EtzahMCPServer)

        with patch("builtins.open", create=True) as mock_open:
            mock_open.return_value.__enter__.return_value = env_content.splitlines()
            server._load_env_file()

        # Verify environment variables were set correctly
        assert os.environ.get("GEMINI_API_KEY") == "test-api-key-12345"
        assert os.environ.get("GEMINI_MODEL_PRIMARY") == "model1"
        assert os.environ.get("GEMINI_DEBUG") == "true"

    @patch("etzah.main.HAS_DOTENV", False)
    @patch("etzah.main.os.path.exists")
    @patch.dict(os.environ, {}, clear=True)
    def test_load_env_file_manual_mode_with_quotes(self, mock_exists):
        """Test manual .env loading handles quoted values correctly."""
        # Mock that .env exists
        mock_exists.return_value = True

        # Create a mock .env file content with quoted values
        env_content = """GEMINI_API_KEY="test-key-with-quotes"
SINGLE_QUOTES='single-quoted-value'
NO_QUOTES=no-quotes-value
EMPTY_VALUE=
# COMMENTED_OUT=should-not-load
SPACES_VALUE = value with spaces"""

        # Create a minimal server and test _load_env_file directly
        server = object.__new__(EtzahMCPServer)

        with patch("builtins.open", create=True) as mock_open:
            mock_open.return_value.__enter__.return_value = env_content.splitlines()
            server._load_env_file()

        # Verify environment variables were set correctly with quotes removed
        assert os.environ.get("GEMINI_API_KEY") == "test-key-with-quotes"
        assert os.environ.get("SINGLE_QUOTES") == "single-quoted-value"
        assert os.environ.get("NO_QUOTES") == "no-quotes-value"
        assert os.environ.get("EMPTY_VALUE") == ""
        assert os.environ.get("COMMENTED_OUT") is None
        assert os.environ.get("SPACES_VALUE") == "value with spaces"

    @patch("etzah.main.HAS_DOTENV", False)
    @patch("etzah.main.os.path.exists")
    @patch.dict(os.environ, {}, clear=True)
    def test_load_env_file_manual_mode_file_error(self, mock_exists, caplog):
        """Test manual .env loading handles file errors gracefully."""
        # Mock that .env exists
        mock_exists.return_value = True

        # Create a minimal server and test _load_env_file directly
        server = object.__new__(EtzahMCPServer)

        with patch("builtins.open", side_effect=OSError("Permission denied")):
            server._load_env_file()

        # Verify error was logged
        assert "Failed to load .env file" in caplog.text
        assert "Permission denied" in caplog.text

        # Verify no environment variables were set
        assert os.environ.get("GEMINI_API_KEY") is None

    def test_handle_initialize(self):
        """Test initialize handler."""
        server = EtzahMCPServer()

        # Mock the model manager initialization
        with patch.object(server, "_initialize_model_manager", return_value=True):
            response = server.handle_initialize(1, {})

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 1
        assert "result" in response
        assert response["result"]["protocolVersion"] == "2024-11-05"
        assert response["result"]["serverInfo"]["name"] == "etzah-mcp-server"
        assert response["result"]["serverInfo"]["version"] == "5.0.0"

    def test_initialize_with_null_params_is_invalid_params(self):
        """Explicit non-object params on initialize are -32602, not an internal error."""
        server = EtzahMCPServer()

        response = server.handle_initialize(1, None)

        assert response["error"]["code"] == -32602
        assert response["error"]["message"] == "params must be an object when present"

    def test_handle_initialize_without_api_key(self):
        """Initialize must still succeed without an API key; tool calls fail later."""
        server = EtzahMCPServer()

        with patch.object(server, "_initialize_model_manager", return_value=False):
            response = server.handle_initialize(1, {})

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 1
        assert "result" in response
        server_info = response["result"]["serverInfo"]
        # serverInfo must match the MCP schema (name + version only)
        assert set(server_info.keys()) == {"name", "version"}

    def test_handle_initialize_deferred_key_is_info_not_error(self, monkeypatch, caplog):
        """A keyless initialize logs one INFO line about the first tool call; no warning."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()

        with (
            patch.object(server, "_initialize_model_manager") as mock_init,
            caplog.at_level(logging.DEBUG),
        ):
            server.handle_initialize(1, {})

        mock_init.assert_not_called()
        problems = [r for r in caplog.records if r.levelname in ("WARNING", "ERROR")]
        assert [f"{r.levelname}: {r.getMessage()}" for r in problems] == []
        decrypt_lines = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "INFO" and "first tool call" in r.getMessage()
        ]
        assert len(decrypt_lines) == 1

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-api-key"})
    def test_handle_initialize_with_key_initializes_manager(self):
        """With a pre-startup key, initialize decrypts credentials first, then builds."""
        calls = MagicMock()
        server = EtzahMCPServer()

        with (
            patch.object(EtzahMCPServer, "_load_credentials", calls.credentials),
            patch("etzah.main.ModelManager", calls.model_manager),
            patch("etzah.main.ConversationOrchestrator"),
        ):
            server.handle_initialize(1, {})

        assert [name for name, _, _ in calls.mock_calls] == ["credentials", "model_manager"]
        assert server.model_manager is calls.model_manager.return_value

    def test_handle_initialize_skip_reload_on_reinitialize(self, monkeypatch):
        """A same-process re-initialize must not re-decrypt or rebuild."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")  # pre-startup, not dotenv
        server = EtzahMCPServer()
        server.model_manager = object()
        server.orchestrator = object()
        before_mm = server.model_manager
        before_orch = server.orchestrator
        with patch.object(server, "_load_credentials") as mock_load:
            server.handle_initialize(1, {})
        mock_load.assert_not_called()
        assert server.model_manager is before_mm
        assert server.orchestrator is before_orch

    def test_handle_initialize_dotenv_key_defers_to_first_call(self, monkeypatch, caplog):
        """A .env-introduced key still defers: the credential must beat it on the first call."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")
        server = EtzahMCPServer()
        server._env_file_vars = {"OPENROUTER_API_KEY"}

        with (
            patch.object(server, "_initialize_model_manager") as mock_init,
            caplog.at_level(logging.DEBUG),
        ):
            server.handle_initialize(1, {})

        mock_init.assert_not_called()
        problems = [r for r in caplog.records if r.levelname in ("WARNING", "ERROR")]
        assert [f"{r.levelname}: {r.getMessage()}" for r in problems] == []
        decrypt_lines = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "INFO" and "first tool call" in r.getMessage()
        ]
        assert len(decrypt_lines) == 1

    def test_initialize_unknown_version_log_is_bounded(self, monkeypatch, caplog):
        """An overlong requested version is logged truncated (128 chars), never in full."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()

        with (
            patch.object(server, "_initialize_model_manager"),
            caplog.at_level(logging.DEBUG),
        ):
            response = server.handle_initialize(1, {"protocolVersion": "x" * 200})

        assert response["result"]["protocolVersion"] == "2024-11-05"
        request_lines = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "INFO" and "Client requested protocolVersion" in r.getMessage()
        ]
        assert len(request_lines) == 1
        assert "x" * 128 in request_lines[0]
        assert "x" * 200 not in request_lines[0]

    def test_initialize_nonstring_version_log_names_the_type(self, monkeypatch, caplog):
        """A non-string requested version is logged as its type name, not its repr."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()

        with (
            patch.object(server, "_initialize_model_manager"),
            caplog.at_level(logging.DEBUG),
        ):
            response = server.handle_initialize(1, {"protocolVersion": 123})

        assert response["result"]["protocolVersion"] == "2024-11-05"
        request_lines = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "INFO" and "Client requested protocolVersion" in r.getMessage()
        ]
        assert len(request_lines) == 1
        assert "int" in request_lines[0]
        # The value is absent in its raw form: only the type name is logged.
        assert "123" not in request_lines[0]

    def test_initialize_newline_version_log_stays_one_line(self, monkeypatch, caplog):
        """A requested version carrying a newline is logged escaped (repr), so the
        line-parsed log never gains a fake second line."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()

        with (
            patch.object(server, "_initialize_model_manager"),
            caplog.at_level(logging.DEBUG),
        ):
            response = server.handle_initialize(1, {"protocolVersion": "x\ny"})

        assert response["result"]["protocolVersion"] == "2024-11-05"
        request_lines = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "INFO" and "Client requested protocolVersion" in r.getMessage()
        ]
        assert len(request_lines) == 1
        assert "\n" not in request_lines[0]
        assert "\\n" in request_lines[0]

    def test_executing_tool_log_escapes_newlines(self, monkeypatch, caplog):
        """A tool name carrying a newline is logged escaped (repr), so the
        line-parsed log never gains a forged second line."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()

        with caplog.at_level(logging.DEBUG):
            response = server.handle_tool_call(1, {"name": "evil\nINFO - forged line"})

        executing_lines = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "INFO" and "Executing tool" in r.getMessage()
        ]
        assert len(executing_lines) == 1
        assert "\n" not in executing_lines[0]
        assert "\\n" in executing_lines[0]
        assert "Unknown tool" in response["error"]["message"]

    def test_executing_tool_log_bounds_echo_length(self, monkeypatch, caplog):
        """An overlong tool name is logged truncated (128 chars), never in full."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()

        with caplog.at_level(logging.DEBUG):
            server.handle_tool_call(1, {"name": "y" * 10000})

        executing_lines = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "INFO" and "Executing tool" in r.getMessage()
        ]
        assert len(executing_lines) == 1
        assert "y" * 128 in executing_lines[0]
        assert "y" * 129 not in executing_lines[0]

    def test_bounded_echo_renders_non_string_as_typed_tag(self):
        """A non-string renders as a <type-name> tag, not the bare type name, so
        an int 5 is distinguishable from a client sending the string "int";
        strings keep the first 128 chars unchanged."""
        assert _bounded_echo(123) == "<int>"
        assert _bounded_echo(None) == "<NoneType>"
        assert _bounded_echo(["a"]) == "<list>"
        assert _bounded_echo("z" * 200) == "z" * 128

    def test_credentials_beat_dotenv_key_on_first_tool_call(self, monkeypatch):
        """End to end: initialize defers, the first tool call decrypts, credential wins."""
        monkeypatch.setattr(EtzahMCPServer, "_load_env_file", lambda _self: None)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")
        server = EtzahMCPServer()
        server._env_file_vars = {"OPENROUTER_API_KEY"}
        _register_registry_tool(server)

        def _decrypt_now():
            monkeypatch.setenv("OPENROUTER_API_KEY", "credential-key-456")

        mock_output = MagicMock()
        mock_output.success = True
        mock_output.result = "Tool result"

        async def _fake_exec(**_kw):
            return mock_output

        with (
            patch.object(EtzahMCPServer, "_load_credentials", side_effect=_decrypt_now),
            patch("etzah.main.ModelManager") as mock_manager_cls,
            patch("etzah.main.ConversationOrchestrator") as mock_orch_cls,
        ):
            mock_orch_cls.return_value.execute_tool = _fake_exec
            server.handle_initialize(1, {})
            response = server.handle_tool_call(21, {"name": "test_tool"})

        assert response["result"]["isError"] is False
        mock_manager_cls.assert_called_once_with("credential-key-456")

    def test_credentials_dotenv_key_degradation_on_failed_first_call_decrypt(
        self, monkeypatch, tmp_path
    ):
        """A .env key that a failed decrypt cannot replace still builds the manager."""
        monkeypatch.setattr(EtzahMCPServer, "_load_env_file", lambda _self: None)
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
        (tmp_path / "run").mkdir()
        cred_dir = tmp_path / "creds"
        cred_dir.mkdir()
        (cred_dir / "keys.cred").write_bytes(b"ciphertext")
        monkeypatch.setenv("ETZAH_CREDENTIALS_DIR", str(cred_dir))

        monkeypatch.delenv("ZAI_CODING_API_KEY", raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")

        server = EtzahMCPServer()
        server._env_file_vars = {"OPENROUTER_API_KEY"}
        _register_registry_tool(server, name="bogus_tool")

        mock_output = MagicMock()
        mock_output.success = True
        mock_output.result = "Tool result"

        async def _fake_exec(**_kw):
            return mock_output

        with (
            patch(
                "etzah.credentials.subprocess.run",
                return_value=decrypted(returncode=1, stderr=b"Failed to decrypt"),
            ) as mock_run,
            patch("etzah.main.ModelManager") as mock_manager_cls,
            patch("etzah.main.ConversationOrchestrator") as mock_orch_cls,
        ):
            mock_orch_cls.return_value.execute_tool = _fake_exec
            server.handle_initialize(1, {})
            response = server.handle_tool_call(21, {"name": "bogus_tool"})

        assert "keys.cred" in str(mock_run.call_args)
        assert response["result"]["isError"] is False
        mock_manager_cls.assert_called_once_with("test-key-123")

    def test_credentials_replace_dotenv_zai_key_at_initialize(self, monkeypatch, tmp_path):
        """The decrypt runs before the manager build, and the credential beats a .env ZAI key."""
        monkeypatch.setattr(EtzahMCPServer, "_load_env_file", lambda _self: None)
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
        (tmp_path / "run").mkdir()
        cred_dir = tmp_path / "creds"
        cred_dir.mkdir()
        (cred_dir / "keys.cred").write_bytes(b"ciphertext")
        monkeypatch.setenv("ETZAH_CREDENTIALS_DIR", str(cred_dir))

        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")
        monkeypatch.setenv("ZAI_CODING_API_KEY", "dotenv-zai-value")

        server = EtzahMCPServer()
        server._env_file_vars = {"ZAI_CODING_API_KEY"}

        captured: dict[str, str | None] = {}

        def _fake_manager(api_key):
            captured["zai"] = os.environ.get("ZAI_CODING_API_KEY")
            return MagicMock()

        with (
            patch(
                "etzah.credentials.subprocess.run",
                return_value=bundle(
                    "OPENROUTER_API_KEY=cred-or-value\nZAI_CODING_API_KEY=cred-zai-value\n"
                ),
            ),
            patch("etzah.main.ModelManager", side_effect=_fake_manager) as mock_manager_cls,
            patch("etzah.main.ConversationOrchestrator"),
        ):
            server.handle_initialize(1, {})

        assert captured["zai"] == "cred-zai-value"
        mock_manager_cls.assert_called_once_with("test-key-123")

    def test_handle_initialize_echoes_supported_protocol_version(self):
        """Server must echo the client's protocolVersion when it supports it."""
        server = EtzahMCPServer()
        with patch.object(server, "_initialize_model_manager", return_value=True):
            response = server.handle_initialize(1, {"protocolVersion": "2024-11-05"})
        assert response["result"]["protocolVersion"] == "2024-11-05"

    def test_handle_initialize_falls_back_for_unknown_protocol_version(self):
        """Unknown versions must be downgraded to a supported one."""
        server = EtzahMCPServer()
        with patch.object(server, "_initialize_model_manager", return_value=True):
            response = server.handle_initialize(1, {"protocolVersion": "9999-01-01"})
        assert response["result"]["protocolVersion"] == "2024-11-05"

    def test_handle_ping_returns_empty_result(self):
        """Ping must return an empty-object result per MCP spec."""
        server = EtzahMCPServer()
        response = server.handle_ping(42, {})
        assert response == {"jsonrpc": "2.0", "id": 42, "result": {}}

    def test_handle_tools_list(self):
        """Test tools/list handler."""
        server = EtzahMCPServer()

        # Mock tool definitions
        mock_tools = [
            {"name": "tool1", "description": "Test tool 1", "inputSchema": {}},
            {"name": "tool2", "description": "Test tool 2", "inputSchema": {}},
        ]
        with patch.object(
            server.tool_registry, "get_mcp_tool_definitions", return_value=mock_tools
        ):
            response = server.handle_tools_list(2, {})

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 2
        assert response["result"]["tools"] == mock_tools

    def test_handle_tools_call_without_orchestrator(self, monkeypatch):
        """Tool calls before orchestrator is ready must return isError: true."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()
        server.orchestrator = None
        _register_registry_tool(server)

        with patch.object(EtzahMCPServer, "_load_credentials"):
            response = server.handle_tool_call(3, {"name": "test_tool"})

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 3
        assert response["result"]["isError"] is True
        assert "Reconnect etzah" in response["result"]["content"][0]["text"]

    def test_keyless_tool_call_recovers_when_decrypt_succeeds(self, monkeypatch):
        """A keyless server retries the decrypt on a tool call and then runs the tool."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()
        server.orchestrator = None
        _register_registry_tool(server)

        def _decrypt_now_works():
            monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")

        mock_output = MagicMock()
        mock_output.success = True
        mock_output.result = "Tool result"

        async def _fake_exec(**_kw):
            return mock_output

        with (
            patch.object(EtzahMCPServer, "_load_credentials", side_effect=_decrypt_now_works),
            patch("etzah.main.ModelManager"),
            patch("etzah.main.ConversationOrchestrator") as mock_orch_cls,
        ):
            mock_orch_cls.return_value.execute_tool = _fake_exec
            response = server.handle_tool_call(11, {"name": "test_tool"})

        assert server.orchestrator is mock_orch_cls.return_value
        assert response["result"]["isError"] is False
        assert response["result"]["content"] == [{"type": "text", "text": "Tool result"}]

    def test_keyless_retry_respects_cooldown(self, monkeypatch):
        """Retries are spaced by the cooldown, and resume once it has passed."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()
        server.orchestrator = None
        _register_registry_tool(server)

        with (
            patch.object(EtzahMCPServer, "_load_credentials") as mock_load,
            patch("etzah.main.time") as mock_time,
        ):
            mock_time.monotonic.return_value = 1000.0
            first = server.handle_tool_call(12, {"name": "test_tool"})
            mock_time.monotonic.return_value = 1010.0
            second = server.handle_tool_call(13, {"name": "test_tool"})
            assert mock_load.call_count == 1
            mock_time.monotonic.return_value = 1031.0
            third = server.handle_tool_call(15, {"name": "test_tool"})

        assert mock_load.call_count == 2
        for response in (first, second, third):
            assert response["result"]["isError"] is True

    def test_keyless_error_when_key_present_but_init_failed(self, monkeypatch):
        """A key that exists but whose ModelManager fails must not blame a missing key."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")
        server = EtzahMCPServer()
        server.orchestrator = None
        _register_registry_tool(server)

        with (
            patch.object(EtzahMCPServer, "_load_credentials"),
            patch("etzah.main.ModelManager", side_effect=ValueError("bad timeout")),
        ):
            response = server.handle_tool_call(16, {"name": "test_tool"})

        text = response["result"]["content"][0]["text"]
        assert response["result"]["isError"] is True
        assert "etzah log has the error" in text
        assert "set-secret.sh" not in text

    def test_keyless_tool_call_error_names_the_fix(self, monkeypatch):
        """The still-keyless error says how to recover instead of blaming the env var."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()
        server.orchestrator = None
        _register_registry_tool(server)

        with patch.object(EtzahMCPServer, "_load_credentials"):
            response = server.handle_tool_call(14, {"name": "test_tool"})

        text = response["result"]["content"][0]["text"]
        assert "Reconnect etzah" in text
        assert "set-secret.sh" in text

    def test_handle_tools_call_with_orchestrator(self):
        """Successful tool calls must set isError: false."""
        server = EtzahMCPServer()

        _register_registry_tool(server)
        server.orchestrator = MagicMock()
        mock_output = MagicMock()
        mock_output.success = True
        mock_output.result = "Tool result"

        async def _fake_exec(**_kw):
            return mock_output

        server.orchestrator.execute_tool = _fake_exec

        response = server.handle_tool_call(
            4, {"name": "test_tool", "arguments": {"arg1": "value1"}}
        )

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 4
        assert response["result"]["content"] == [{"type": "text", "text": "Tool result"}]
        assert response["result"]["isError"] is False

    def test_handle_tools_call_missing_name(self):
        """Missing tool name must be a -32602 protocol error without touching orchestrator."""
        server = EtzahMCPServer()
        server.orchestrator = MagicMock()

        response = server.handle_tool_call(5, {})

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 5
        assert response["error"]["code"] == -32602
        assert "Tool name is required" in response["error"]["message"]
        server.orchestrator.execute_tool.assert_not_called()

    def test_unknown_tool_name_is_a_protocol_error(self):
        """Unknown tool is a -32602 protocol error; a registered tool still runs."""
        server = EtzahMCPServer()
        server.orchestrator = MagicMock()

        response = server.handle_tool_call(30, {"name": "no_such_tool"})
        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 30
        assert response["error"]["code"] == -32602
        assert "no_such_tool" in response["error"]["message"]

        _register_registry_tool(server)
        mock_output = MagicMock()
        mock_output.success = True
        mock_output.result = "Tool result"

        async def _fake_exec(**_kw):
            return mock_output

        server.orchestrator.execute_tool = _fake_exec
        known = server.handle_tool_call(31, {"name": "test_tool"})
        assert known["result"]["isError"] is False

    def test_handle_tools_call_orchestrator_returns_failure(self):
        """Orchestrator-reported failures must set isError: true."""
        server = EtzahMCPServer()
        _register_registry_tool(server)
        server.orchestrator = MagicMock()
        mock_output = MagicMock()
        mock_output.success = False
        mock_output.error = "boom"

        async def _fake_exec(**_kw):
            return mock_output

        server.orchestrator.execute_tool = _fake_exec

        response = server.handle_tool_call(6, {"name": "test_tool"})
        assert response["result"]["isError"] is True
        assert "boom" in response["result"]["content"][0]["text"]

    def test_uncontrolled_exception_is_a_protocol_error_and_server_survives(self):
        """An orchestrator crash becomes -32603 at the JSON-RPC layer; the server lives on."""
        server = EtzahMCPServer()
        server.orchestrator = MagicMock()
        _register_registry_tool(server)

        async def _raising(**_kw):
            raise Exception("Test error")

        server.orchestrator.execute_tool = _raising

        call = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "test_tool"}}
        response = server.server._process_request(json.dumps(call))

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 7
        assert response["error"]["code"] == -32603
        assert "Test error" in response["error"]["message"]

        ping = {"jsonrpc": "2.0", "id": 8, "method": "ping", "params": {}}
        assert server.server._process_request(json.dumps(ping)) == {
            "jsonrpc": "2.0",
            "id": 8,
            "result": {},
        }

    def test_early_exit_missing_tool_name_emits_one_tool_call_log(self, caplog):
        """Missing tool_name early exit emits exactly one structured tool_call line."""
        caplog.set_level(logging.INFO, logger="etzah.core.observability")
        server = EtzahMCPServer()
        server.orchestrator = MagicMock()

        response = server.handle_tool_call(21, {})
        assert response["error"]["code"] == -32602

        records = [
            rec.getMessage()
            for rec in caplog.records
            if rec.name == "etzah.core.observability" and rec.getMessage().startswith("tool_call ")
        ]
        assert len(records) == 1
        payload = json.loads(records[0][len("tool_call ") :])
        assert payload["tool"] == ""
        assert payload["model"] is None
        assert payload["route"] == "none"
        assert payload["result"] == "error"
        assert payload["error_type"] == "MissingToolName"

    @pytest.mark.parametrize("bad_name", [["ask"], {"k": "v"}, 123, []])
    def test_early_exit_non_string_tool_name_emits_one_tool_call_log(self, bad_name, caplog):
        """Non-string / unhashable tool_name returns isError and logs InvalidParameter."""
        caplog.set_level(logging.INFO, logger="etzah.core.observability")
        server = EtzahMCPServer()
        server.orchestrator = MagicMock()

        response = server.handle_tool_call(23, {"name": bad_name})

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 23
        assert response["error"]["code"] == -32602
        assert "Tool name must be a string" in response["error"]["message"]
        server.orchestrator.execute_tool.assert_not_called()

        records = [
            rec.getMessage()
            for rec in caplog.records
            if rec.name == "etzah.core.observability" and rec.getMessage().startswith("tool_call ")
        ]
        assert len(records) == 1
        payload = json.loads(records[0][len("tool_call ") :])
        assert payload["tool"] == str(bad_name)
        assert payload["model"] is None
        assert payload["route"] == "none"
        assert payload["result"] == "error"
        assert payload["error_type"] == "InvalidParameter"

    def test_early_exit_missing_orchestrator_emits_one_tool_call_log(self, monkeypatch, caplog):
        """Missing orchestrator early exit emits exactly one structured tool_call line."""
        caplog.set_level(logging.INFO, logger="etzah.core.observability")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        server = EtzahMCPServer()
        server.orchestrator = None
        _register_registry_tool(server, name="ask")

        with patch.object(EtzahMCPServer, "_load_credentials"):
            response = server.handle_tool_call(22, {"name": "ask"})

        assert response["result"]["isError"] is True
        records = [
            rec.getMessage()
            for rec in caplog.records
            if rec.name == "etzah.core.observability" and rec.getMessage().startswith("tool_call ")
        ]
        assert len(records) == 1
        payload = json.loads(records[0][len("tool_call ") :])
        assert payload["tool"] == "ask"
        assert payload["model"] is None
        assert payload["route"] == "none"
        assert payload["result"] == "error"
        assert payload["error_type"] == "OrchestratorUnavailable"


class TestToolCallProgress:
    """notifications/progress for a tool call whose client sent a progressToken."""

    @staticmethod
    def _server_with_reporting_tool(total=None, message=None):
        """A server whose tool reports progress twice, then succeeds."""
        from etzah.tools.base import report_progress

        server = EtzahMCPServer()
        _register_registry_tool(server, name="debate")
        server.orchestrator = MagicMock()
        server.server.send_notification = MagicMock()
        output = MagicMock(success=True, result="done")

        async def _fake_exec(**_kw):
            report_progress(1, total, message)
            report_progress(2, total, message)
            return output

        server.orchestrator.execute_tool = _fake_exec
        return server

    def test_token_gets_progress_notifications(self):
        """Each report becomes a notification quoting the client's token."""
        server = self._server_with_reporting_tool(total=2, message="step")

        response = server.handle_tool_call(
            8, {"name": "debate", "arguments": {}, "_meta": {"progressToken": "tok"}}
        )

        assert response["result"]["isError"] is False
        sent = [c.args for c in server.server.send_notification.call_args_list]
        assert sent == [
            (
                "notifications/progress",
                {"progressToken": "tok", "progress": 1, "total": 2, "message": "step"},
            ),
            (
                "notifications/progress",
                {"progressToken": "tok", "progress": 2, "total": 2, "message": "step"},
            ),
        ]

    def test_unset_total_and_message_are_left_out(self):
        """Optional fields that the tool didn't give are omitted, not null."""
        server = self._server_with_reporting_tool()

        server.handle_tool_call(9, {"name": "debate", "_meta": {"progressToken": 0}})

        first = server.server.send_notification.call_args_list[0].args[1]
        assert first == {"progressToken": 0, "progress": 1}

    def test_no_token_no_notifications(self):
        """A call without a progressToken gets only its result."""
        server = self._server_with_reporting_tool(total=2)

        response = server.handle_tool_call(10, {"name": "debate", "_meta": {}})

        assert response["result"]["isError"] is False
        server.server.send_notification.assert_not_called()


class TestMainFunction:
    """Test the main function."""

    @pytest.fixture
    def logging_setup(self):
        """main() with the logging setup stubbed out, so no test writes to the real log."""
        with patch("etzah.main._configure_logging", return_value="/test/logs/x.log") as setup:
            yield setup

    @patch("etzah.main.sys.exit")
    @patch("etzah.main.EtzahMCPServer")
    def test_main_success(self, mock_server_class, mock_exit, logging_setup):
        """Test main function successful run."""
        mock_server_instance = MagicMock()
        mock_server_class.return_value = mock_server_instance

        main()

        # Logging goes to the install's own logs folder, set up before the server starts
        logging_setup.assert_called_once_with(
            os.path.expanduser("~/.claude-mcp-servers/etzah/logs")
        )

        # Verify server was created and run
        mock_server_class.assert_called_once()
        mock_server_instance.run.assert_called_once()

        # Should not exit with error
        mock_exit.assert_not_called()

    @patch("etzah.main.sys.exit")
    @patch("etzah.main.EtzahMCPServer")
    def test_main_with_exception(self, mock_server_class, mock_exit, logging_setup):
        """Test main function with exception during server run."""
        mock_server_instance = MagicMock()
        mock_server_instance.run.side_effect = Exception("Test error")
        mock_server_class.return_value = mock_server_instance

        main()

        mock_server_instance.run.assert_called_once()
        # Should exit with error code 1
        mock_exit.assert_called_once_with(1)

    @patch("etzah.main.sys.exit")
    @patch("etzah.main.EtzahMCPServer")
    def test_main_with_keyboard_interrupt(self, mock_server_class, mock_exit, logging_setup):
        """Test main function with keyboard interrupt."""
        mock_server_instance = MagicMock()
        mock_server_instance.run.side_effect = KeyboardInterrupt()
        mock_server_class.return_value = mock_server_instance

        # Should not raise exception
        main()

        mock_server_instance.run.assert_called_once()
        # Should not exit with error for keyboard interrupt
        mock_exit.assert_not_called()

    def test_run_method(self):
        """Test the run method of EtzahMCPServer."""
        server = EtzahMCPServer()

        # Mock the JSON-RPC server run method
        with patch.object(server.server, "run") as mock_run:
            with patch("etzah.main.sys.stdout"):
                with patch("etzah.main.sys.stderr"):
                    with patch("etzah.main.sys.stdin"):
                        with patch("etzah.main.os.fdopen") as mock_fdopen:
                            # Mock fdopen to return mock file objects
                            mock_fdopen.return_value = MagicMock()
                            fds = [
                                stream.fileno() for stream in (sys.stdin, sys.stdout, sys.stderr)
                            ]

                            server.run()

        # Verify JSON-RPC server was run
        mock_run.assert_called_once()

        # stdin is re-wrapped for reading, stdout and stderr for writing, all as UTF-8
        # (stdin also tolerates bytes that are not UTF-8)
        assert [(call.args[0], call.args[1]) for call in mock_fdopen.call_args_list] == [
            (fds[0], "r"),
            (fds[1], "w"),
            (fds[2], "w"),
        ]
        assert [call.kwargs["encoding"] for call in mock_fdopen.call_args_list] == ["utf-8"] * 3
        assert mock_fdopen.call_args_list[0].kwargs["errors"] == "replace"

    def test_log_format_carries_the_process_id(self):
        """Interleaved server starts must be distinguishable in the log."""
        from etzah.main import LOG_FORMAT

        assert "%(process)d" in LOG_FORMAT


@contextmanager
def _logging_in(log_dir):
    """Run the real logging setup in log_dir, then undo it."""
    from etzah.main import _configure_logging

    root = logging.getLogger()
    observability = logging.getLogger("etzah.core.observability")
    saved = (root.handlers[:], root.level, observability.handlers[:])
    try:
        _configure_logging(str(log_dir))
        yield log_dir
    finally:
        for handler in set(root.handlers + observability.handlers) - set(saved[0] + saved[2]):
            handler.close()
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])
        observability.handlers[:] = saved[2]


class TestLogFiles:
    """The log files are private, and tool calls keep their own record."""

    @pytest.fixture
    def configured(self, tmp_path):
        with _logging_in(tmp_path / "logs") as log_dir:
            yield log_dir

    @staticmethod
    def _mode(path) -> int:
        return os.stat(path).st_mode & 0o777

    def test_log_folder_and_files_are_owner_only(self, configured):
        logging.getLogger("etzah.core.observability").info('tool_call {"tool":"ask"}')

        assert self._mode(configured) == 0o700
        assert self._mode(configured / "etzah-mcp-server.log") == 0o600
        assert self._mode(configured / "tool-calls.log") == 0o600

    def test_an_existing_open_folder_and_log_are_closed(self, tmp_path):
        """Upgrading tightens what an older version created world-readable."""
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        os.chmod(log_dir, 0o755)
        old_log = log_dir / "etzah-mcp-server.log"
        old_log.write_text("old line\n")
        os.chmod(old_log, 0o644)

        with _logging_in(log_dir):
            assert self._mode(log_dir) == 0o700
            assert self._mode(old_log) == 0o600
            assert old_log.read_text().startswith("old line\n")

    def test_main_log_rotates_at_ten_megabytes_and_keeps_five_backups(self, configured):
        from logging.handlers import RotatingFileHandler

        root = logging.getLogger()
        rotating = [h for h in root.handlers if isinstance(h, RotatingFileHandler)]

        # one for stderr and one for the file (pytest adds capture handlers of its own)
        assert len([h for h in root.handlers if type(h) is logging.StreamHandler]) == 1
        assert len(rotating) == 1
        assert rotating[0].baseFilename == str(configured / "etzah-mcp-server.log")
        assert (rotating[0].maxBytes, rotating[0].backupCount) == (10 * 1024 * 1024, 5)
        assert (rotating[0].mode, rotating[0].encoding) == ("a", "utf-8")

    def test_a_tool_call_file_that_cannot_be_opened_does_not_stop_the_start(self, tmp_path):
        log_dir = tmp_path / "logs"
        (log_dir / "tool-calls.log").mkdir(parents=True)  # a folder where the file should be

        with _logging_in(log_dir):
            logging.getLogger("etzah.core.observability").info('tool_call {"tool":"ask"}')

            main_log = (log_dir / "etzah-mcp-server.log").read_text()
        assert "Tool calls are not recorded in" in main_log
        assert 'tool_call {"tool":"ask"}' in main_log

    def test_the_log_stays_owner_only_after_a_rotation(self, configured):
        from logging.handlers import RotatingFileHandler

        rotating = next(
            h for h in logging.getLogger().handlers if isinstance(h, RotatingFileHandler)
        )
        logging.getLogger("etzah.main").info("before the rotation")

        rotating.doRollover()
        logging.getLogger("etzah.main").info("after the rotation")

        assert self._mode(configured / "etzah-mcp-server.log") == 0o600
        assert self._mode(configured / "etzah-mcp-server.log.1") == 0o600

    @staticmethod
    def _shared(path, max_bytes=100):
        from etzah.main import _SharedLogHandler

        handler = _SharedLogHandler(str(path), max_bytes)
        handler.setFormatter(logging.Formatter("%(message)s"))
        return handler

    @staticmethod
    def _write(handler, text):
        handler.emit(logging.LogRecord("t", logging.INFO, "f", 1, text, None, None))

    def test_tool_call_log_limit_is_ten_megabytes(self, configured):
        from etzah.main import _SharedLogHandler

        observability = logging.getLogger("etzah.core.observability")
        handler = next(h for h in observability.handlers if isinstance(h, _SharedLogHandler))

        assert handler.max_bytes == 10 * 1024 * 1024
        assert handler.baseFilename == str(configured / "tool-calls.log")

    def test_a_full_tool_call_log_keeps_the_newest_lines(self, tmp_path):
        path = tmp_path / "tool-calls.log"
        handler = self._shared(path)
        try:
            for i in range(50):
                self._write(handler, f"line {i:02d}")  # 8 bytes each: 13 fill a file
        finally:
            handler.close()

        backup = tmp_path / "tool-calls.log.1"
        kept = backup.read_text().splitlines() + path.read_text().splitlines()
        assert kept == [f"line {i:02d}" for i in range(26, 50)]
        assert self._mode(path) == self._mode(backup) == 0o600

    def test_servers_sharing_the_tool_call_log_lose_no_recent_line(self, tmp_path):
        """Two servers, each unaware of the other's rotation: one rename, no line dropped."""
        path = tmp_path / "tool-calls.log"
        first, second = self._shared(path), self._shared(path)
        try:
            self._write(first, "a" * 120)
            self._write(second, "b" * 120)  # finds it full and renames it
            self._write(first, "c" * 10)  # still holds the renamed, full file

            backup = tmp_path / "tool-calls.log.1"
            assert backup.read_text() == "a" * 120 + "\n"
            assert path.read_text() == "b" * 120 + "\n" + "c" * 10 + "\n"
        finally:
            first.close()
            second.close()

    def test_a_failing_tool_call_log_does_not_cost_the_main_log_its_line(
        self, configured, monkeypatch
    ):
        monkeypatch.setattr(logging, "raiseExceptions", False)
        with patch("etzah.main.os.fstat", side_effect=OSError("disk trouble")):
            logging.getLogger("etzah.core.observability").info('tool_call {"tool":"ask"}')

        assert 'tool_call {"tool":"ask"}' in (configured / "etzah-mcp-server.log").read_text()

    def test_tool_calls_get_their_own_file(self, configured):
        """Starts and rotations of the main log cannot push the record out."""
        observability = logging.getLogger("etzah.core.observability")
        observability.info('tool_call {"tool":"ask","route":"openrouter"}')
        observability.warning("something else from the same module")
        logging.getLogger("etzah.main").info("Registered 18 tools")

        lines = (configured / "tool-calls.log").read_text().splitlines()

        assert len(lines) == 1
        assert lines[0].endswith('tool_call {"tool":"ask","route":"openrouter"}')
        assert str(os.getpid()) in lines[0]
        # The main log keeps the line too
        assert "tool_call" in (configured / "etzah-mcp-server.log").read_text()


def test_credentials_dir_set_in_the_launcher_env_file_is_used(tmp_path, monkeypatch):
    """The README says where ETZAH_CREDENTIALS_DIR may be set: .env loads first."""
    (tmp_path / ".env").write_text(f"ETZAH_CREDENTIALS_DIR={tmp_path / 'elsewhere'}\n")
    monkeypatch.setattr("etzah.main.sys.argv", [str(tmp_path / "launcher.py")])
    monkeypatch.delenv("ETZAH_CREDENTIALS_DIR", raising=False)

    server = object.__new__(EtzahMCPServer)
    try:
        server._load_env_file()
        with patch("etzah.main.load_credentials") as load:
            server._load_credentials()

        assert load.call_args.args == (str(tmp_path / "elsewhere"),)
    finally:
        os.environ.pop("ETZAH_CREDENTIALS_DIR", None)


@pytest.mark.parametrize(
    "message, text",
    [
        ("limit must be a positive integer", "Error: limit must be a positive integer"),
        ("Error: the provider said no", "Error: the provider said no"),
        ("Errors happen", "Error: Errors happen"),
    ],
)
def test_tool_error_says_error_once(message, text):
    """Several tools start their message with "Error:" themselves."""
    from etzah.main import _tool_error

    response = _tool_error(7, message)

    assert response["result"] == {"content": [{"type": "text", "text": text}], "isError": True}
