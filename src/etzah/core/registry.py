"""Tool registry for dynamic tool discovery and management."""

import importlib
import inspect
import logging
from pathlib import Path

from ..tools.base import MCPTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Registry for discovering and managing tools."""

    def __init__(self):
        self._tools: dict[str, MCPTool] = {}
        self._tool_classes: dict[str, type[MCPTool]] = {}

    def discover_tools(self, tools_path: Path | None = None) -> None:
        """Discover and register all tools in the tools directory."""
        if tools_path is None:
            # Default to the tools package
            tools_path = Path(__file__).parent.parent / "tools"

        logger.info(f"Discovering tools in {tools_path}")

        # Get all Python files in the tools directory
        tool_files = list(tools_path.glob("*.py"))
        logger.debug(f"Found {len(tool_files)} Python files in {tools_path}")

        for tool_file in tool_files:
            if tool_file.name.startswith("_") or tool_file.name == "base.py":
                continue

            # Try both import paths
            module_names = [
                f"etzah.tools.{tool_file.stem}",
                f"src.etzah.tools.{tool_file.stem}",
            ]

            module = None
            for module_name in module_names:
                try:
                    logger.debug(f"Attempting to import {module_name}")
                    module = importlib.import_module(module_name)
                    break
                except ImportError:
                    continue

            if module is None:
                logger.error(f"Failed to import tool from {tool_file}")
                continue

            try:
                # Concrete tools defined in this module, not ones it imports
                for name, obj in inspect.getmembers(module, inspect.isclass):
                    if (
                        issubclass(obj, MCPTool)
                        and not inspect.isabstract(obj)
                        and obj.__module__ == module.__name__
                    ):
                        logger.debug(f"Found tool class: {name}")
                        self.register_tool_class(obj)

            except Exception as e:
                logger.error(f"Failed to import tool from {tool_file}: {e}")

    def register_tool_class(self, tool_class: type[MCPTool]) -> None:
        """Register a tool class (public API; a duplicate name logs a warning and is skipped).

        A failure instantiating the class or reading its ``name`` is logged and the tool is
        skipped: discovery relies on log-and-continue.
        """
        try:
            # Instantiate the tool to get its metadata
            tool_instance = tool_class()
            # Use property-based access for compatibility
            tool_name = tool_instance.name

            if tool_name in self._tools:
                logger.warning(f"Tool {tool_name} already registered, skipping")
                return

            self._tools[tool_name] = tool_instance
            self._tool_classes[tool_name] = tool_class
            logger.debug(f"Registered tool: {tool_name}")

        except Exception as e:
            logger.error(f"Failed to register tool {tool_class.__name__}: {e}")

    def get_tool(self, name: object) -> MCPTool | None:
        """Get a tool instance by name."""
        if not isinstance(name, str):
            return None
        return self._tools.get(name)

    def get_tool_class(self, name: object) -> type[MCPTool] | None:
        """Get a tool class by name."""
        if not isinstance(name, str):
            return None
        return self._tool_classes.get(name)

    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return list(self._tools.keys())

    def get_all_tools(self) -> dict[str, MCPTool]:
        """Get all registered tools."""
        return self._tools.copy()

    def get_mcp_tool_definitions(self) -> list[dict]:
        """Get MCP tool definitions for all registered tools."""
        definitions = []
        for tool in self._tools.values():
            try:
                definitions.append(tool.get_mcp_definition())
            except Exception as e:
                # Use property-based access for error logging
                tool_name = getattr(tool, "name", tool.__class__.__name__)
                logger.error(f"Failed to get MCP definition for {tool_name}: {e}")
        return definitions
