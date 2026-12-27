"""Unit tests for the tool registry."""

import logging
from pathlib import Path
from typing import Any
from unittest.mock import patch

from etzah.core.registry import ToolRegistry
from etzah.tools.base import MCPTool, ToolOutput


class MockTool(MCPTool):
    """Mock tool for testing."""

    @property
    def name(self) -> str:
        return "mock_tool"

    @property
    def description(self) -> str:
        return "Mock tool for testing"

    @property
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        return ToolOutput(success=True, result="mock result")


class TestToolRegistry:
    """Test suite for ToolRegistry."""

    def test_init(self):
        """Test registry initialization."""
        registry = ToolRegistry()
        assert len(registry._tools) == 0
        assert len(registry._tool_classes) == 0

    def test_register_tool_class(self):
        """Registering through the public API lists the tool and serves its instance and class."""
        registry = ToolRegistry()
        registry.register_tool_class(MockTool)

        assert registry.list_tools() == ["mock_tool"]
        assert isinstance(registry.get_tool("mock_tool"), MockTool)
        assert registry.get_tool_class("mock_tool") is MockTool

    def test_register_tool_class_duplicate_warns_and_skips(self, caplog):
        """A duplicate registration logs a warning and keeps the first instance."""
        registry = ToolRegistry()
        registry.register_tool_class(MockTool)
        first = registry.get_tool("mock_tool")
        registry.register_tool_class(MockTool)

        assert registry.list_tools() == ["mock_tool"]
        assert registry.get_tool_class("mock_tool") is MockTool
        assert registry.get_tool("mock_tool") is first
        assert any(
            r.levelno == logging.WARNING and "already registered" in r.getMessage()
            for r in caplog.records
        )

    def test_register_tool_class_logs_and_skips_on_name_failure(self, caplog):
        """A tool whose name lookup fails is logged and not registered."""

        class BadNameTool(MockTool):
            @property
            def name(self) -> str:
                raise RuntimeError("boom")

        registry = ToolRegistry()
        registry.register_tool_class(BadNameTool)

        assert registry.list_tools() == []
        # Neither half is written: a reorder that stores the class before the
        # name is read would leave an entry here
        assert registry._tool_classes == {}
        assert any(
            r.levelno == logging.ERROR and "Failed to register tool" in r.getMessage()
            for r in caplog.records
        )

    def test_register_tool_class_logs_and_skips_when_the_constructor_fails(self, caplog):
        """A tool that cannot be built is logged by class name and not registered."""

        class BrokenInitTool(MockTool):
            def __init__(self):
                raise RuntimeError("boom")

        registry = ToolRegistry()
        registry.register_tool_class(BrokenInitTool)
        registry.register_tool_class(MockTool)

        assert registry.list_tools() == ["mock_tool"]
        assert list(registry._tool_classes) == ["mock_tool"]
        assert any(
            r.levelno == logging.ERROR
            and "Failed to register tool BrokenInitTool: boom" in r.getMessage()
            for r in caplog.records
        )

    def test_registration_is_logged_at_debug_not_info(self, caplog):
        """One INFO line per tool on every start buried the log's useful lines."""
        with caplog.at_level(logging.DEBUG, logger="etzah.core.registry"):
            ToolRegistry().register_tool_class(MockTool)

        registered = [r for r in caplog.records if "Registered tool: mock_tool" in r.getMessage()]
        assert [r.levelno for r in registered] == [logging.DEBUG]

    def test_discover_tools_finds_the_real_tools(self):
        """Test discovery from source registers every concrete tool."""
        registry = ToolRegistry()
        registry.discover_tools()

        tools = registry.list_tools()
        assert len(tools) >= 17
        for name in ("ask", "set_model", "debug", "start_conversation", "server_info"):
            assert name in tools

    def test_discovering_twice_skips_duplicates(self):
        """Test a second discovery warns about each tool and registers nothing new."""
        registry = ToolRegistry()
        registry.discover_tools()
        count = len(registry.list_tools())

        with patch("etzah.core.registry.logger") as mock_logger:
            registry.discover_tools()

        assert len(registry.list_tools()) == count
        assert mock_logger.warning.call_count == count

    def test_get_tool(self):
        """Test getting a tool by name."""
        registry = ToolRegistry()

        # Register tool
        tool = MockTool()
        registry._tools[tool.name] = tool
        registry._tool_classes[tool.name] = MockTool

        retrieved_tool = registry.get_tool("mock_tool")
        assert retrieved_tool is not None
        assert isinstance(retrieved_tool, MockTool)

        # Test non-existent tool
        assert registry.get_tool("non_existent") is None

    def test_get_tool_and_class_reject_non_string_names(self):
        """Non-string / unhashable names return None without raising TypeError."""
        registry = ToolRegistry()
        tool = MockTool()
        registry._tools[tool.name] = tool
        registry._tool_classes[tool.name] = MockTool

        for bad_name in (["mock_tool"], {"name": "mock_tool"}, 123, None):
            assert registry.get_tool(bad_name) is None
            assert registry.get_tool_class(bad_name) is None

    def test_list_tools(self):
        """Test listing all tool names."""
        registry = ToolRegistry()

        # Register multiple tools
        class Tool1(MockTool):
            @property
            def name(self) -> str:
                return "tool1"

            @property
            def description(self) -> str:
                return "Tool 1"

        class Tool2(MockTool):
            @property
            def name(self) -> str:
                return "tool2"

            @property
            def description(self) -> str:
                return "Tool 2"

        tool1 = Tool1()
        tool2 = Tool2()
        registry._tools[tool1.name] = tool1
        registry._tools[tool2.name] = tool2

        tools = registry.list_tools()
        assert len(tools) == 2
        assert "tool1" in tools
        assert "tool2" in tools

    def test_get_mcp_tool_definitions(self):
        """Test getting MCP definitions for all tools."""
        registry = ToolRegistry()

        # Register tool
        tool = MockTool()
        registry._tools[tool.name] = tool

        definitions = registry.get_mcp_tool_definitions()
        assert len(definitions) == 1
        assert definitions[0]["name"] == "mock_tool"
        assert definitions[0]["description"] == "Mock tool for testing"
        assert "inputSchema" in definitions[0]

    def test_discover_tools_handles_errors(self):
        """Test that discovery handles import errors gracefully."""
        with patch("etzah.core.registry.logger") as mock_logger:
            with patch("pathlib.Path.glob") as mock_glob:
                with patch("importlib.import_module") as mock_import:
                    mock_glob.return_value = [Path("bad_tool.py")]
                    mock_import.side_effect = ImportError("Test error")

                    registry = ToolRegistry()
                    registry.discover_tools()

                    # Should log error but not crash
                    mock_logger.error.assert_called()

    def test_register_tool_with_invalid_metadata(self):
        """Test registering a tool with empty name."""

        class BadTool(MCPTool):
            @property
            def name(self) -> str:
                return ""  # Invalid empty name

            @property
            def description(self) -> str:
                return "Bad tool"

            @property
            def input_schema(self) -> dict[str, Any]:
                return {}

            async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
                return ToolOutput(success=True, result="bad")

        registry = ToolRegistry()

        # Try to register bad tool
        bad_tool = BadTool()
        registry._tools[bad_tool.name] = bad_tool

        # Tool with empty name can still be registered (no validation in new API)
        assert "" in registry._tools
