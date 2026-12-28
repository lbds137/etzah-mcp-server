"""Integration tests for the orchestrator."""

import json
import logging
from typing import Any
from unittest.mock import patch

import pytest

from etzah.core.observability import MAX_LOGGED_TOOL_LEN, LLMCallRecord, record_llm_call
from etzah.core.orchestrator import ConversationOrchestrator
from etzah.core.registry import ToolRegistry
from etzah.services.cache import ResponseCache
from etzah.tools.base import MCPTool, ToolOutput
from tests.fixtures import create_mock_model_manager


class MockTestTool(MCPTool):
    """Mock tool for integration tests."""

    def __init__(self, tool_name: str = "test_tool", cacheable: bool = True):
        self._name = tool_name
        self.cacheable = cacheable
        self.call_count = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Test tool {self._name}"

    @property
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    def is_cacheable(self, parameters: dict[str, Any]) -> bool:
        return self.cacheable

    async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
        self.call_count += 1
        # In the new architecture, model_manager is injected globally
        # For testing, we'll return a simple result
        return ToolOutput(success=True, result=f"Executed {self._name} with {parameters}")


class TestConversationOrchestrator:
    """Integration tests for ConversationOrchestrator."""

    @pytest.fixture
    def setup_orchestrator(self):
        """Set up orchestrator with dependencies."""
        registry = ToolRegistry()
        model_manager = create_mock_model_manager()
        cache = ResponseCache()

        # Register test tools
        test_tool = MockTestTool("test_tool")
        registry._tools["test_tool"] = test_tool

        orchestrator = ConversationOrchestrator(
            tool_registry=registry, model_manager=model_manager, cache=cache
        )

        return orchestrator, registry, model_manager, cache

    @pytest.mark.asyncio
    async def test_execute_tool_success(self, setup_orchestrator):
        """Test successful tool execution."""
        orchestrator, registry, model_manager, cache = setup_orchestrator

        result = await orchestrator.execute_tool(
            "test_tool", {"param": "value"}, request_id="test-123"
        )

        assert result.success is True
        assert "Executed test_tool with {'param': 'value'}" in result.result

        assert orchestrator.total_executions == 1
        assert orchestrator.successful_executions == 1
        assert result.execution_time_ms is not None

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self, setup_orchestrator):
        """Test executing an unknown tool."""
        orchestrator, _, _, _ = setup_orchestrator

        result = await orchestrator.execute_tool("unknown_tool", {"param": "value"})

        assert result.success is False
        assert "Unknown tool: unknown_tool" in result.error

    @pytest.mark.asyncio
    async def test_cache_integration(self, setup_orchestrator):
        """Test that caching works correctly."""
        orchestrator, registry, _, cache = setup_orchestrator

        # First execution
        result1 = await orchestrator.execute_tool("test_tool", {"param": "value"})

        # Check tool was called
        tool = registry.get_tool("test_tool")
        assert tool.call_count == 1

        # Second execution with same parameters
        result2 = await orchestrator.execute_tool("test_tool", {"param": "value"})

        # Should return cached result
        assert tool.call_count == 1  # Not called again
        assert result2.result == result1.result

        # Check cache stats
        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1

    @pytest.mark.asyncio
    async def test_a_result_can_veto_its_own_caching(self, setup_orchestrator):
        """Test a result flagged cacheable=False (e.g. a partial debate) is not cached."""
        orchestrator, registry, _, cache = setup_orchestrator

        class PartialTool(MockTestTool):
            async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
                self.call_count += 1
                output = ToolOutput(success=True, result="partial")
                output.metadata["cacheable"] = False
                return output

        partial = PartialTool("partial_tool")
        registry._tools["partial_tool"] = partial

        await orchestrator.execute_tool("partial_tool", {"q": 1})
        await orchestrator.execute_tool("partial_tool", {"q": 1})

        assert partial.call_count == 2
        assert cache.get_stats()["size"] == 0

    @pytest.mark.asyncio
    async def test_a_cut_off_answer_is_never_cached(self, setup_orchestrator, caplog):
        """Test a reply that hit the output limit is asked again, and logged as cut off."""
        caplog.set_level(logging.INFO, logger="etzah.core.observability")
        orchestrator, registry, _, cache = setup_orchestrator

        class CutOffTool(MockTestTool):
            async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
                self.call_count += 1
                record_llm_call(
                    LLMCallRecord(
                        model="openai/gpt-6-sol",
                        route="openrouter",
                        duration_ms=1.0,
                        result="ok",
                        truncated=True,
                    )
                )
                return ToolOutput(success=True, result="Partial ans")

        cut_off = CutOffTool("cut_off_tool")
        registry._tools["cut_off_tool"] = cut_off

        await orchestrator.execute_tool("cut_off_tool", {"q": 1})
        await orchestrator.execute_tool("cut_off_tool", {"q": 1})

        assert cut_off.call_count == 2
        assert cache.get_stats()["size"] == 0
        logged = [
            json.loads(rec.getMessage()[len("tool_call ") :])
            for rec in caplog.records
            if rec.getMessage().startswith("tool_call ")
        ]
        assert [entry.get("truncated") for entry in logged] == [True, True]

    @pytest.mark.asyncio
    async def test_tool_call_log_line_totals_the_tokens(self, setup_orchestrator, caplog):
        """Test the log line says what the tool call used, summed over its model calls."""
        caplog.set_level(logging.INFO, logger="etzah.core.observability")
        orchestrator, registry, _, _ = setup_orchestrator

        class TwoCallTool(MockTestTool):
            async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
                for tokens_in, tokens_out in ((100, 20), (30, None), (None, 4)):
                    record_llm_call(
                        LLMCallRecord(
                            model="openai/gpt-6-sol",
                            route="openrouter",
                            duration_ms=1.0,
                            result="ok",
                            tokens_in=tokens_in,
                            tokens_out=tokens_out,
                        )
                    )
                return ToolOutput(success=True, result="done")

        registry._tools["two_call_tool"] = TwoCallTool("two_call_tool")

        await orchestrator.execute_tool("two_call_tool", {})
        await orchestrator.execute_tool("test_tool", {})

        logged = [
            json.loads(rec.getMessage()[len("tool_call ") :])
            for rec in caplog.records
            if rec.getMessage().startswith("tool_call ")
        ]
        assert (logged[0]["tokens_in"], logged[0]["tokens_out"]) == (130, 24)
        assert logged[0]["calls"][0]["tokens_in"] == 100
        assert "tokens_out" not in logged[0]["calls"][1]
        # A tool call that reached no model reports no tokens at all
        assert "tokens_in" not in logged[1] and "tokens_out" not in logged[1]

    @pytest.mark.asyncio
    async def test_tools_that_do_not_opt_in_are_never_cached(self, setup_orchestrator):
        """Test a state-changing tool runs on every call, even with the same input."""
        orchestrator, registry, _, cache = setup_orchestrator
        stateful = MockTestTool("set_something", cacheable=False)
        registry._tools["set_something"] = stateful

        await orchestrator.execute_tool("set_something", {"model": "x"})
        await orchestrator.execute_tool("set_something", {"model": "x"})

        assert stateful.call_count == 2
        assert cache.get_stats()["size"] == 0

    @pytest.mark.asyncio
    async def test_switching_the_active_model_misses_the_cache(self, setup_orchestrator):
        """Test an answer cached under one active model isn't served for another."""
        orchestrator, registry, model_manager, _ = setup_orchestrator
        tool = registry.get_tool("test_tool")

        model_manager.active_model = "model-a"
        await orchestrator.execute_tool("test_tool", {"question": "hi"})
        model_manager.active_model = "model-b"
        await orchestrator.execute_tool("test_tool", {"question": "hi"})
        model_manager.active_model = "model-a"
        await orchestrator.execute_tool("test_tool", {"question": "hi"})

        assert tool.call_count == 2

    @pytest.mark.asyncio
    async def test_model_override_is_part_of_the_cache_key(self, setup_orchestrator):
        """Test the same question to two override models runs twice."""
        orchestrator, registry, _, _ = setup_orchestrator
        tool = registry.get_tool("test_tool")

        await orchestrator.execute_tool("test_tool", {"question": "hi", "model": "a"})
        await orchestrator.execute_tool("test_tool", {"question": "hi", "model": "b"})

        assert tool.call_count == 2

    @pytest.mark.asyncio
    async def test_context_injection(self, setup_orchestrator):
        """Test that global model_manager is set for tools."""
        orchestrator, registry, model_manager, _ = setup_orchestrator

        # Create a tool that uses global model_manager
        class ContextAwareTool(MCPTool):
            @property
            def name(self) -> str:
                return "context_tool"

            @property
            def description(self) -> str:
                return "Test"

            @property
            def input_schema(self) -> dict[str, Any]:
                return {"type": "object"}

            async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
                # Verify the orchestrator was given the manager
                assert orchestrator.model_manager is not None
                return ToolOutput(success=True, result="Context verified")

        # Register and execute
        context_tool = ContextAwareTool()
        registry._tools["context_tool"] = context_tool

        result = await orchestrator.execute_tool("context_tool", {})
        assert result.success is True
        assert result.result == "Context verified"

    @pytest.mark.asyncio
    async def test_failed_tool_not_cached(self, setup_orchestrator):
        """Test that failed tool executions are not cached."""
        orchestrator, registry, _, cache = setup_orchestrator

        # Create a failing tool
        class FailingTool(MockTestTool):
            async def execute(self, parameters: dict[str, Any]) -> ToolOutput:
                self.call_count += 1
                return ToolOutput(success=False, error="Tool failed")

        failing_tool = FailingTool("failing_tool")
        registry._tools["failing_tool"] = failing_tool

        # Execute twice
        result1 = await orchestrator.execute_tool("failing_tool", {})
        result2 = await orchestrator.execute_tool("failing_tool", {})

        # Both should fail
        assert result1.success is False
        assert result2.success is False

        # Tool should be called twice (not cached)
        assert failing_tool.call_count == 2

        # Cache should have no hits
        stats = cache.get_stats()
        assert stats["hits"] == 0

    def test_get_execution_stats(self, setup_orchestrator):
        """Test execution statistics."""
        orchestrator, _, _, _ = setup_orchestrator

        orchestrator.total_executions = 3
        orchestrator.successful_executions = 2
        orchestrator.total_execution_ms = 35.0

        stats = orchestrator.get_execution_stats()

        assert stats["total_executions"] == 3
        assert stats["successful"] == 2
        assert stats["failed"] == 1
        assert stats["success_rate"] == 2 / 3
        assert stats["average_execution_time_ms"] == 35 / 3  # (10+20+5)/3
        assert "cache_stats" in stats

    @pytest.mark.asyncio
    async def test_orchestrator_emits_structured_tool_call_logs(self, setup_orchestrator, caplog):
        """Live execution, cache hit, and unknown tool each emit one tool_call JSON record."""
        caplog.set_level(logging.INFO, logger="etzah.core.observability")
        orchestrator, _, _, _ = setup_orchestrator

        await orchestrator.execute_tool("test_tool", {"param": "v"})
        await orchestrator.execute_tool("test_tool", {"param": "v"})
        await orchestrator.execute_tool("missing_tool", {})

        records = [
            json.loads(rec.getMessage()[len("tool_call ") :])
            for rec in caplog.records
            if rec.name == "etzah.core.observability" and rec.getMessage().startswith("tool_call ")
        ]
        assert len(records) == 3
        assert (records[0]["tool"], records[0]["route"], records[0]["result"]) == (
            "test_tool",
            "none",
            "ok",
        )
        assert (records[1]["tool"], records[1]["route"], records[1]["result"]) == (
            "test_tool",
            "cache",
            "ok",
        )
        assert (
            records[2]["tool"],
            records[2]["route"],
            records[2]["result"],
            records[2]["error_type"],
        ) == ("missing_tool", "none", "error", "UnknownTool")

    @pytest.mark.asyncio
    async def test_execute_tool_handles_unhashable_tool_names(self, setup_orchestrator, caplog):
        """Direct calls with non-string/unhashable tool names log InvalidParameter."""
        caplog.set_level(logging.INFO, logger="etzah.core.observability")
        orchestrator, _, _, _ = setup_orchestrator

        res_list = await orchestrator.execute_tool(["bad"], {})
        res_dict = await orchestrator.execute_tool({"k": "v"}, {})

        for res, expected_name in ((res_list, "['bad']"), (res_dict, "{'k': 'v'}")):
            assert isinstance(res, ToolOutput)
            assert res.success is False
            assert res.tool_name == expected_name
            assert res.error == "Tool name must be a string"

        records = [
            json.loads(rec.getMessage()[len("tool_call ") :])
            for rec in caplog.records
            if rec.name == "etzah.core.observability" and rec.getMessage().startswith("tool_call ")
        ]
        assert len(records) == 2
        assert (
            records[0]["tool"],
            records[0]["route"],
            records[0]["result"],
            records[0]["error_type"],
        ) == ("['bad']", "none", "error", "InvalidParameter")
        assert (
            records[1]["tool"],
            records[1]["route"],
            records[1]["result"],
            records[1]["error_type"],
        ) == ("{'k': 'v'}", "none", "error", "InvalidParameter")

    @pytest.mark.asyncio
    async def test_execute_tool_truncates_oversized_unknown_and_non_string_tool_names(
        self, setup_orchestrator, caplog
    ):
        """Oversized unknown or non-string tool names are truncated in ToolOutput, error text, and logs."""
        caplog.set_level(logging.INFO, logger="etzah.core.observability")
        orchestrator, _, _, _ = setup_orchestrator

        long_unknown = "x" * 400
        res_unknown = await orchestrator.execute_tool(long_unknown, {})
        assert res_unknown.success is False
        assert res_unknown.tool_name == "x" * MAX_LOGGED_TOOL_LEN
        assert res_unknown.error == f"Unknown tool: {'x' * MAX_LOGGED_TOOL_LEN}"

        long_non_str = {"k": "v" * 400}
        res_non_str = await orchestrator.execute_tool(long_non_str, {})
        assert res_non_str.success is False
        assert res_non_str.tool_name == str(long_non_str)[:MAX_LOGGED_TOOL_LEN]
        assert res_non_str.error == "Tool name must be a string"

        records = [
            json.loads(rec.getMessage()[len("tool_call ") :])
            for rec in caplog.records
            if rec.name == "etzah.core.observability" and rec.getMessage().startswith("tool_call ")
        ]
        assert len(records) == 2
        assert (records[0]["tool"], records[0]["error_type"]) == (
            "x" * MAX_LOGGED_TOOL_LEN,
            "UnknownTool",
        )
        assert (records[1]["tool"], records[1]["error_type"]) == (
            str(long_non_str)[:MAX_LOGGED_TOOL_LEN],
            "InvalidParameter",
        )


class TypedTool(MockTestTool):
    """A tool whose schema names types, as the real tools' schemas do."""

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1},
                "ratio": {"type": "number"},
                "flag": {"type": "boolean"},
                "items": {"type": "array", "items": {"type": "string"}},
                "anything": {"description": "no type given"},
            },
        }


class TestArgumentTypes:
    """Arguments of the wrong JSON type are refused before the tool runs."""

    @pytest.fixture
    def run(self):
        registry = ToolRegistry()
        tool = TypedTool("typed", cacheable=False)
        registry._tools["typed"] = tool
        orchestrator = ConversationOrchestrator(
            tool_registry=registry, model_manager=create_mock_model_manager()
        )

        async def call(parameters):
            return await orchestrator.execute_tool("typed", parameters), tool

        return call

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "parameters, error",
        [
            ({"model": 5}, "'model' must be a string"),
            ({"model": ["a"]}, "'model' must be a string"),
            ({"limit": "3"}, "'limit' must be an integer"),
            ({"limit": 2.5}, "'limit' must be an integer"),
            ({"limit": True}, "'limit' must be an integer"),
            ({"limit": 0}, "'limit' must be at least 1"),
            ({"limit": -3}, "'limit' must be at least 1"),
            ({"ratio": "high"}, "'ratio' must be a number"),
            ({"ratio": False}, "'ratio' must be a number"),
            ({"flag": "yes"}, "'flag' must be a boolean"),
            ({"flag": 1}, "'flag' must be a boolean"),
            ({"items": "one"}, "'items' must be an array"),
            ({"items": ["one", 2]}, "every item of 'items' must be a string"),
        ],
    )
    async def test_wrong_type_is_refused_before_the_tool_runs(self, run, parameters, error, caplog):
        with caplog.at_level(logging.INFO, logger="etzah.core.observability"):
            output, tool = await run(parameters)

        assert output.success is False
        assert output.error == error
        assert tool.call_count == 0
        assert '"error_type":"InvalidParameter"' in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "parameters",
        [
            {},
            {"model": "vendor/model", "limit": 1, "ratio": 2, "flag": False, "items": []},
            {"ratio": 0.5, "items": ["a", "b"]},
            # null means "not given": tools read arguments with .get()
            {"model": None, "limit": None, "items": None},
            {"anything": 5, "not_in_the_schema": {"x": 1}},
        ],
    )
    async def test_well_typed_arguments_reach_the_tool(self, run, parameters):
        output, tool = await run(parameters)

        assert output.success is True
        assert tool.call_count == 1

    @pytest.mark.asyncio
    async def test_a_whole_float_for_an_integer_reaches_the_tool_as_an_int(self, run):
        """JSON Schema counts 5.0 as an integer; a slice by 5.0 would crash the tool."""
        with patch.object(TypedTool, "execute", autospec=True) as execute:
            execute.return_value = ToolOutput(success=True, result="ok")
            output, _ = await run({"limit": 5.0, "ratio": 2.0})

        assert output.success is True
        received = execute.call_args.args[1]
        assert (received["limit"], type(received["limit"])) == (5, int)
        assert type(received["ratio"]) is float

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "value, error",
        [
            (0.0, "'limit' must be at least 1"),
            (float("inf"), "'limit' must be an integer"),
            (float("nan"), "'limit' must be an integer"),
        ],
    )
    async def test_other_floats_for_an_integer_are_refused(self, run, value, error):
        output, tool = await run({"limit": value})

        assert output.error == error
        assert tool.call_count == 0
