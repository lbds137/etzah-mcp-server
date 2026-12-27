"""Tests for conversation tools."""

import logging
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from etzah.tools.conversation import (
    ContinueConversationTool,
    EndConversationTool,
    GetConversationHistoryTool,
    ListConversationsTool,
    StartConversationTool,
    _default_sessions_path,
    get_session_manager,
)


class TestGetSessionManager:
    """Tests for get_session_manager function."""

    def test_get_session_manager_creates_instance(self):
        """Test that get_session_manager creates a singleton."""
        # Reset the global
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        manager = get_session_manager()

        assert manager is not None
        # Calling again should return same instance
        manager2 = get_session_manager()
        assert manager is manager2


class TestStartConversationTool:
    """Tests for StartConversationTool."""

    @pytest.fixture
    def tool(self):
        """Create tool instance."""
        return StartConversationTool()

    def test_name(self, tool):
        """Test tool name."""
        assert tool.name == "start_conversation"

    def test_description(self, tool):
        """Test tool description."""
        assert "multi-turn" in tool.description.lower()
        assert "session" in tool.description.lower()

    def test_input_schema_structure(self, tool):
        """Test input schema structure."""
        schema = tool.input_schema

        assert schema["type"] == "object"
        assert "model" in schema["properties"]
        assert "system_prompt" in schema["properties"]
        assert "initial_message" in schema["properties"]
        assert schema["required"] == ["model"]

    @pytest.mark.asyncio
    async def test_execute_creates_session(self, tool):
        """Test execute creates a new session."""
        # Reset session manager
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        result = await tool.execute({"model": "google/gemini-3-pro-preview"})

        assert result.success is True
        assert "Session ID" in result.result
        assert "sess_" in result.result
        assert "google/gemini-3-pro-preview" in result.result

    @pytest.mark.asyncio
    async def test_execute_with_system_prompt(self, tool):
        """Test execute with system prompt."""
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        result = await tool.execute(
            {
                "model": "test-model",
                "system_prompt": "You are a Python expert",
            }
        )

        assert result.success is True
        assert "System Prompt" in result.result

    @pytest.mark.asyncio
    async def test_execute_without_model(self, tool):
        """Test execute fails without model."""
        result = await tool.execute({})

        assert result.success is False
        assert "required" in result.error.lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_message", ["   ", "", 7, ["hello"]])
    async def test_invalid_first_message_is_refused_before_a_session_exists(
        self, tool, bad_message
    ):
        """Creating a session can evict someone else's: validate the input first."""
        session_manager = Mock()

        with (
            patch("etzah.tools.conversation.get_session_manager", return_value=session_manager),
            patch("etzah.tools.conversation.get_model_manager", return_value=Mock()),
        ):
            result = await tool.execute({"model": "test-model", "initial_message": bad_message})

        assert result.success is False
        assert result.error == "initial_message must be a non-empty string"
        session_manager.create_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_missing_model_manager_is_refused_before_a_session_exists(self, tool):
        """A first message that cannot be sent must not cost anyone a conversation."""
        session_manager = Mock()

        with (
            patch("etzah.tools.conversation.get_session_manager", return_value=session_manager),
            patch("etzah.tools.conversation.get_model_manager", return_value=None),
        ):
            result = await tool.execute({"model": "test-model", "initial_message": "hello"})

        assert result.success is False
        assert result.error == "Model manager not available"
        session_manager.create_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_invalid_first_message_at_capacity_evicts_nothing(self, tool, monkeypatch):
        """The full store keeps every conversation when the new one is refused."""
        import etzah.tools.conversation as conv_module
        from etzah.services.session_manager import SessionManager

        manager = SessionManager(max_sessions=1)
        kept = manager.create_session(model="test-model")
        monkeypatch.setattr(conv_module, "_session_manager", manager)

        with patch("etzah.tools.conversation.get_model_manager", return_value=Mock()):
            result = await tool.execute({"model": "test-model", "initial_message": "  "})

        assert result.success is False
        assert list(manager.sessions) == [kept]

    @pytest.mark.asyncio
    async def test_first_reply_shows_the_route_that_answered(self, tool):
        """The first reply names its route like every later one does."""
        session_manager = Mock()
        session_manager.create_session.return_value = "sess_route"
        session_manager.send_message.return_value = (
            "the answer",
            "glm-5.3 · OpenRouter (Z.ai failed: quota window exhausted)",
        )

        with (
            patch("etzah.tools.conversation.get_session_manager", return_value=session_manager),
            patch("etzah.tools.conversation.get_model_manager", return_value=Mock()),
        ):
            result = await tool.execute({"model": "glm-5.3", "initial_message": "hello"})

        assert result.success is True
        assert (
            "[Model: glm-5.3 · OpenRouter (Z.ai failed: quota window exhausted)]" in result.result
        )
        assert result.result.index("the answer") < result.result.index("[Model: ")

    @pytest.mark.asyncio
    async def test_no_route_line_without_a_first_message(self, tool):
        """Nothing was sent, so there is no route to show."""
        session_manager = Mock()
        session_manager.create_session.return_value = "sess_quiet"

        with (
            patch("etzah.tools.conversation.get_session_manager", return_value=session_manager),
            patch("etzah.tools.conversation.get_model_manager", return_value=Mock()),
        ):
            result = await tool.execute({"model": "test-model"})

        assert result.success is True
        assert "[Model:" not in result.result

    @pytest.mark.asyncio
    async def test_execute_send_failure_survives_end_session_valueerror(self, tool):
        """A ValueError from end_session cleanup must not mask a send_message failure."""
        session_manager = Mock()
        session_manager.create_session.return_value = "sess_test2"
        session_manager.end_session.side_effect = ValueError("Session sess_test2 not found")
        session_manager.send_message.side_effect = RuntimeError("model exploded")

        with (
            patch("etzah.tools.conversation.get_session_manager", return_value=session_manager),
            patch("etzah.tools.conversation.get_model_manager", return_value=Mock()),
        ):
            result = await tool.execute({"model": "test-model", "initial_message": "hello"})

        assert result.success is False
        assert result.error == "Initial message failed: model exploded"
        session_manager.end_session.assert_called_once_with("sess_test2")

    @pytest.mark.asyncio
    async def test_execute_cleanup_oserror_logs_warning_and_preserves_error(self, tool, caplog):
        """A non-ValueError from end_session cleanup logs a warning without masking the tool error."""
        session_manager = Mock()
        session_manager.create_session.return_value = "sess_cleanup_err"
        session_manager.end_session.side_effect = OSError("disk locked")
        session_manager.send_message.side_effect = RuntimeError("model exploded")

        with (
            caplog.at_level(logging.WARNING),
            patch("etzah.tools.conversation.get_session_manager", return_value=session_manager),
            patch("etzah.tools.conversation.get_model_manager", return_value=Mock()),
        ):
            result = await tool.execute({"model": "test-model", "initial_message": "hello"})

        assert result.success is False
        assert result.error == "Initial message failed: model exploded"
        session_manager.end_session.assert_called_once_with("sess_cleanup_err")
        assert any(
            "Failed to clean up session sess_cleanup_err" in rec.message
            and "disk locked" in rec.message
            for rec in caplog.records
        )


class TestContinueConversationTool:
    """Tests for ContinueConversationTool."""

    @pytest.fixture
    def tool(self):
        """Create tool instance."""
        return ContinueConversationTool()

    def test_name(self, tool):
        """Test tool name."""
        assert tool.name == "continue_conversation"

    def test_description(self, tool):
        """Test tool description."""
        assert "existing" in tool.description.lower()
        assert "context" in tool.description.lower()

    def test_input_schema(self, tool):
        """Test input schema."""
        schema = tool.input_schema

        assert "session_id" in schema["properties"]
        assert "message" in schema["properties"]
        assert "session_id" in schema["required"]
        assert "message" in schema["required"]

    @pytest.mark.asyncio
    async def test_execute_without_session_id(self, tool):
        """Test execute fails without session_id."""
        result = await tool.execute({"message": "Hello"})

        assert result.success is False
        assert "session_id" in result.error.lower()

    @pytest.mark.asyncio
    async def test_execute_without_message(self, tool):
        """Test execute fails without message."""
        result = await tool.execute({"session_id": "sess_test123"})

        assert result.success is False
        assert "message" in result.error.lower()

    @pytest.mark.asyncio
    async def test_execute_session_not_found(self, tool):
        """Test execute with non-existent session."""
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        result = await tool.execute(
            {
                "session_id": "sess_nonexistent",
                "message": "Hello",
            }
        )

        assert result.success is False
        assert "not found" in result.error.lower()


class TestListConversationsTool:
    """Tests for ListConversationsTool."""

    @pytest.fixture
    def tool(self):
        """Create tool instance."""
        return ListConversationsTool()

    def test_name(self, tool):
        """Test tool name."""
        assert tool.name == "list_conversations"

    def test_description(self, tool):
        """Test tool description."""
        assert "list" in tool.description.lower()
        assert "active" in tool.description.lower()

    def test_input_schema(self, tool):
        """Test input schema has no required params."""
        schema = tool.input_schema

        assert schema["required"] == []

    @pytest.mark.asyncio
    async def test_execute_empty(self, tool):
        """Test execute with no sessions."""
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        result = await tool.execute({})

        assert result.success is True
        assert "No active conversations" in result.result

    @pytest.mark.asyncio
    async def test_execute_with_sessions(self, tool):
        """Test execute with existing sessions."""
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        # Create a session first
        start_tool = StartConversationTool()
        await start_tool.execute({"model": "test-model"})

        result = await tool.execute({})

        assert result.success is True
        assert "Active Conversations" in result.result
        assert "test-model" in result.result


class TestEndConversationTool:
    """Tests for EndConversationTool."""

    @pytest.fixture
    def tool(self):
        """Create tool instance."""
        return EndConversationTool()

    def test_name(self, tool):
        """Test tool name."""
        assert tool.name == "end_conversation"

    def test_description(self, tool):
        """Test tool description."""
        assert "end" in tool.description.lower()

    def test_input_schema(self, tool):
        """Test input schema."""
        schema = tool.input_schema

        assert "session_id" in schema["properties"]
        assert "summarize" in schema["properties"]
        assert schema["properties"]["summarize"]["default"] is True
        assert schema["required"] == ["session_id"]

    @pytest.mark.asyncio
    async def test_execute_without_session_id(self, tool):
        """Test execute fails without session_id."""
        result = await tool.execute({})

        assert result.success is False
        assert "session_id" in result.error.lower()

    @pytest.mark.asyncio
    async def test_execute_session_not_found(self, tool):
        """Test execute with non-existent session."""
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        result = await tool.execute({"session_id": "sess_nonexistent"})

        assert result.success is False
        assert "not found" in result.error.lower()

    @pytest.mark.asyncio
    async def test_execute_success(self, tool):
        """Test successfully ending a session."""
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        # Create session first
        start_tool = StartConversationTool()
        start_result = await start_tool.execute({"model": "test-model"})

        # Extract session ID from result
        import re

        match = re.search(r"sess_[a-f0-9]+", start_result.result)
        session_id = match.group(0)

        # End the session
        result = await tool.execute(
            {
                "session_id": session_id,
                "summarize": False,
            }
        )

        assert result.success is True
        assert "Ended" in result.result


class TestGetConversationHistoryTool:
    """Tests for GetConversationHistoryTool."""

    @pytest.fixture
    def tool(self):
        """Create tool instance."""
        return GetConversationHistoryTool()

    def test_name(self, tool):
        """Test tool name."""
        assert tool.name == "get_conversation_history"

    def test_description(self, tool):
        """Test tool description."""
        assert "history" in tool.description.lower()

    def test_input_schema(self, tool):
        """Test input schema."""
        schema = tool.input_schema

        assert "session_id" in schema["properties"]
        assert "limit" in schema["properties"]
        assert schema["required"] == ["session_id"]

    @pytest.mark.asyncio
    async def test_execute_without_session_id(self, tool):
        """Test execute fails without session_id."""
        result = await tool.execute({})

        assert result.success is False
        assert "session_id" in result.error.lower()

    @pytest.mark.asyncio
    async def test_execute_session_not_found(self, tool):
        """Test execute with non-existent session."""
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        result = await tool.execute({"session_id": "sess_nonexistent"})

        assert result.success is False
        assert "not found" in result.error.lower()

    @pytest.mark.asyncio
    async def test_execute_success(self, tool):
        """Test getting history for existing session."""
        import etzah.tools.conversation as conv_module

        conv_module._session_manager = None

        # Create session with system prompt
        start_tool = StartConversationTool()
        start_result = await start_tool.execute(
            {
                "model": "test-model",
                "system_prompt": "You are helpful",
            }
        )

        # Extract session ID
        import re

        match = re.search(r"sess_[a-f0-9]+", start_result.result)
        session_id = match.group(0)

        result = await tool.execute({"session_id": session_id})

        assert result.success is True
        assert "History" in result.result
        assert "test-model" in result.result


class TestConversationPersistenceAcrossReconnect:
    """Tests for session path resolution and tool-level persistence across reconnects."""

    def test_default_sessions_path_resolution(self, monkeypatch, tmp_path):
        """Test _default_sessions_path for unset, custom, and empty ETZAH_SESSIONS_FILE."""
        monkeypatch.delenv("ETZAH_SESSIONS_FILE", raising=False)
        assert (
            _default_sessions_path()
            == Path.home() / ".claude-mcp-servers" / "etzah" / "sessions.json"
        )

        custom = tmp_path / "custom-sessions.json"
        monkeypatch.setenv("ETZAH_SESSIONS_FILE", str(custom))
        assert _default_sessions_path() == custom

        monkeypatch.setenv("ETZAH_SESSIONS_FILE", "")
        assert _default_sessions_path() is None

        monkeypatch.setenv("ETZAH_SESSIONS_FILE", "   ")
        assert _default_sessions_path() is None

    @pytest.mark.asyncio
    async def test_end_to_end_reconnect_through_conversation_tools(self, monkeypatch, tmp_path):
        """Test conversations survive a simulated server reconnect via conversation tools."""
        import etzah.tools.conversation as conv_module

        sessions_file = tmp_path / "sessions.json"
        monkeypatch.setenv("ETZAH_SESSIONS_FILE", str(sessions_file))
        conv_module._session_manager = None

        mock_model_manager = Mock()
        mock_model_manager.generate_content.side_effect = [
            ("First answer", "openai/gpt-5"),
            ("Second answer after reconnect", "openai/gpt-5"),
        ]

        start_tool = StartConversationTool()
        continue_tool = ContinueConversationTool()
        list_tool = ListConversationsTool()
        history_tool = GetConversationHistoryTool()
        end_tool = EndConversationTool()

        with patch("etzah._server_instance", SimpleNamespace(model_manager=mock_model_manager)):
            started = await start_tool.execute(
                {
                    "model": "~openai/gpt-sol-latest",
                    "system_prompt": "Be brief.",
                }
            )
            assert started.success is True
            match = re.search(r"sess_[a-f0-9]+", started.result)
            assert match is not None
            session_id = match.group(0)

            turn1 = await continue_tool.execute(
                {"session_id": session_id, "message": "First question"}
            )
            assert turn1.success is True
            assert "**Turn 1**" in turn1.result

            # Simulate server reconnect by dropping the in-memory singleton
            conv_module._session_manager = None

            listed = await list_tool.execute({})
            assert listed.success is True
            assert session_id in listed.result
            assert "~openai/gpt-sol-latest" in listed.result

            history = await history_tool.execute({"session_id": session_id})
            assert history.success is True
            assert "First question" in history.result
            assert "First answer" in history.result

            turn2 = await continue_tool.execute(
                {"session_id": session_id, "message": "Follow-up after reconnect"}
            )
            assert turn2.success is True
            assert "**Turn 2**" in turn2.result
            assert "Second answer after reconnect" in turn2.result

            ended = await end_tool.execute({"session_id": session_id, "summarize": False})
            assert ended.success is True

            # Reconnect again and verify the ended session stays gone
            conv_module._session_manager = None
            listed_after_end = await list_tool.execute({})
            assert listed_after_end.success is True
            assert "No active conversations" in listed_after_end.result


class TestConversationsBelongToAProjectFolder:
    """The tools reach the conversations of the folder the server runs in."""

    @pytest.fixture
    def store(self, monkeypatch, tmp_path):
        import etzah.tools.conversation as conv_module

        monkeypatch.setenv("ETZAH_SESSIONS_FILE", str(tmp_path / "sessions.json"))
        monkeypatch.delenv("ETZAH_SESSIONS_ALL_PROJECTS", raising=False)
        monkeypatch.setattr(conv_module, "_session_manager", None)
        return conv_module

    def _serve_from(self, store, monkeypatch, folder: Path):
        """A fresh server process whose working directory is folder."""
        folder.mkdir(exist_ok=True)
        monkeypatch.chdir(folder)
        monkeypatch.setattr(store, "_session_manager", None)

    def test_session_manager_is_scoped_to_the_working_directory(self, store, monkeypatch, tmp_path):
        self._serve_from(store, monkeypatch, tmp_path / "a")

        manager = get_session_manager()

        assert manager.project_dir == str((tmp_path / "a").resolve())
        assert manager.all_projects is False

    @pytest.mark.parametrize(("value", "expected"), [("1", True), ("true", True), ("0", False)])
    def test_all_projects_is_an_environment_switch(
        self, store, monkeypatch, tmp_path, value, expected
    ):
        monkeypatch.setenv("ETZAH_SESSIONS_ALL_PROJECTS", value)

        assert get_session_manager().all_projects is expected

    @pytest.mark.asyncio
    async def test_tools_only_reach_this_folders_conversations(self, store, monkeypatch, tmp_path):
        self._serve_from(store, monkeypatch, tmp_path / "a")
        started = await StartConversationTool().execute({"model": "test-model"})
        sid = re.search(r"sess_[0-9a-f]{12}", started.result).group(0)

        self._serve_from(store, monkeypatch, tmp_path / "b")
        listed = await ListConversationsTool().execute({})
        history = await GetConversationHistoryTool().execute({"session_id": sid})
        with patch("etzah.tools.conversation.get_model_manager", return_value=Mock()) as getter:
            continued = await ContinueConversationTool().execute(
                {"session_id": sid, "message": "hello"}
            )
        ended = await EndConversationTool().execute({"session_id": sid})

        assert "No active conversations" in listed.result
        assert sid not in listed.result
        assert "1 in other project folders" in listed.result
        for refused in (history, continued, ended):
            assert refused.success is False
            assert "not found" in refused.error
        getter.return_value.generate_content.assert_not_called()

        self._serve_from(store, monkeypatch, tmp_path / "a")
        assert sid in (await ListConversationsTool().execute({})).result

    @pytest.mark.asyncio
    async def test_list_header_counts_this_folder_against_the_shared_cap(
        self, store, monkeypatch, tmp_path
    ):
        self._serve_from(store, monkeypatch, tmp_path / "a")
        await StartConversationTool().execute({"model": "test-model"})
        self._serve_from(store, monkeypatch, tmp_path / "b")
        await StartConversationTool().execute({"model": "test-model"})

        listed = await ListConversationsTool().execute({})

        assert "(1 in this project folder; 2/20 in the shared store)" in listed.result


def test_system_prompt_description_says_how_it_is_sent():
    """It travels as text at the top of the prompt, not as a system-role message."""
    description = StartConversationTool().input_schema["properties"]["system_prompt"]["description"]

    assert "'System: ...' text" in description
    assert "not as a separate system-role message" in description


class TestHistoryLimit:
    """limit means "the last N turns", so it starts at 1."""

    def test_schema_states_the_minimum(self):
        limit = GetConversationHistoryTool().input_schema["properties"]["limit"]
        assert limit["minimum"] == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [0, -1])
    async def test_a_limit_below_one_is_an_error_not_a_different_slice(self, bad, tmp_path):
        from etzah.services.session_manager import SessionManager

        manager = SessionManager(storage_path=tmp_path / "sessions.json")
        sid = manager.create_session(model="test-model")
        model_manager = Mock()
        model_manager.generate_content.return_value = ("answer", "test-model")
        manager.send_message(sid, "hello", model_manager)
        manager.send_message(sid, "again", model_manager)

        with patch("etzah.tools.conversation.get_session_manager", return_value=manager):
            result = await GetConversationHistoryTool().execute({"session_id": sid, "limit": bad})

        assert result.success is False
        assert result.error == "limit must be a positive integer"
