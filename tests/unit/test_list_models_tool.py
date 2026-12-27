"""Tests for the ListModelsTool class."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from etzah.providers.base import LLMProviderError, ModelInfo
from etzah.tools.list_models import ListModelsTool

MODELS = [
    ModelInfo(
        id="~openai/gpt-sol-latest",
        name="OpenAI: GPT Sol",
        provider="openai",
        context_length=1_050_000,
        capabilities=["vision", "function_calling"],
    ),
    ModelInfo(
        id="~z-ai/glm-latest",
        name="Z.ai: GLM",
        provider="z-ai",
        context_length=200_000,
        capabilities=["code"],
    ),
    ModelInfo(
        id="meta-llama/llama-4-scout:free",
        name="Meta: Llama 4 Scout (free)",
        provider="meta-llama",
        context_length=512,
        is_free=True,
    ),
    ModelInfo(
        id="~moonshotai/kimi-latest",
        name="MoonshotAI: Kimi",
        provider="moonshotai",
        context_length=256_000,
        capabilities=["code", "function_calling"],
    ),
]


@pytest.fixture
def manager():
    """A model manager whose list_models returns a fixed catalogue."""
    mgr = Mock()
    mgr.list_models.return_value = list(MODELS)
    return mgr


@pytest.fixture
def server(manager):
    """Install a fake server instance exposing model_manager (as main.py does)."""
    instance = SimpleNamespace(model_manager=manager)
    with patch("etzah._server_instance", instance):
        yield instance


def _model_lines(text):
    """Return the bullet lines of a list_models result."""
    return [line for line in text.splitlines() if line.startswith("• ")]


class TestListModelsToolMetadata:
    """Test the static properties of ListModelsTool."""

    def test_name(self):
        """The tool registers as list_models."""
        assert ListModelsTool().name == "list_models"

    def test_description(self):
        """The description says what the tool does."""
        assert "List available LLM models" in ListModelsTool().description

    def test_input_schema(self):
        """All filters are optional; free_only defaults to False and limit to 20."""
        schema = ListModelsTool().input_schema
        assert schema["required"] == []
        props = schema["properties"]
        for prop in ("provider", "capability", "free_only", "search", "limit"):
            assert prop in props
        assert props["free_only"]["default"] is False
        assert props["limit"]["default"] == 20


class TestListModelsToolExecute:
    """Test ListModelsTool.execute."""

    @pytest.mark.asyncio
    async def test_lists_all_models(self, server, manager):
        """With no filters every model is listed, with a count header and legend."""
        result = await ListModelsTool().execute({})
        assert result.success is True
        assert result.result.startswith("📋 Found 4 models:")
        assert len(_model_lines(result.result)) == 4
        assert "Legend: [FLASH] Fast/cheap | [PRO] Balanced | [DEEP] Max quality" in result.result
        assert "recommend_model" in result.result

    @pytest.mark.asyncio
    async def test_line_formatting(self, server, manager):
        """Each line shows registry class, free tag, context size and capabilities."""
        result = await ListModelsTool().execute({})
        lines = _model_lines(result.result)
        assert "• ~openai/gpt-sol-latest [PRO] - 1M context (vision, function_calling)" in lines
        assert "• ~z-ai/glm-latest [PRO] - 200K context (code)" in lines
        assert "• meta-llama/llama-4-scout:free [FREE] - 512 context" in lines

    @pytest.mark.asyncio
    async def test_provider_filter(self, server, manager):
        """The provider filter keeps only that provider's models."""
        result = await ListModelsTool().execute({"provider": "z-ai"})
        lines = _model_lines(result.result)
        assert len(lines) == 1
        assert lines[0].startswith("• ~z-ai/glm-latest")

    @pytest.mark.asyncio
    async def test_capability_filter(self, server, manager):
        """The capability filter keeps only models advertising it."""
        result = await ListModelsTool().execute({"capability": "code"})
        text = result.result
        assert "Found 2 models" in text
        assert "~z-ai/glm-latest" in text
        assert "~moonshotai/kimi-latest" in text
        assert "~openai/gpt-sol-latest" not in text

    @pytest.mark.asyncio
    async def test_free_only_filter(self, server, manager):
        """free_only keeps only free-tier models."""
        result = await ListModelsTool().execute({"free_only": True})
        lines = _model_lines(result.result)
        assert len(lines) == 1
        assert "[FREE]" in lines[0]

    @pytest.mark.asyncio
    async def test_search_filter_matches_name(self, server, manager):
        """search matches against the model name as well as the ID."""
        result = await ListModelsTool().execute({"search": "kimi"})
        lines = _model_lines(result.result)
        assert len(lines) == 1
        assert "~moonshotai/kimi-latest" in lines[0]

    @pytest.mark.asyncio
    async def test_limit(self, server, manager):
        """limit caps the number of listed models."""
        result = await ListModelsTool().execute({"limit": 2})
        assert "Found 2 models" in result.result
        assert len(_model_lines(result.result)) == 2

    @pytest.mark.asyncio
    async def test_combined_filters(self, server, manager):
        """Filters combine: provider plus capability narrows to the intersection."""
        result = await ListModelsTool().execute(
            {"provider": "openai", "capability": "function_calling"}
        )
        lines = _model_lines(result.result)
        assert len(lines) == 1
        assert "~openai/gpt-sol-latest" in lines[0]

    @pytest.mark.asyncio
    async def test_no_matches(self, server, manager):
        """When nothing matches, the tool succeeds with a no-results message."""
        result = await ListModelsTool().execute({"provider": "nonexistent"})
        assert result.success is True
        assert result.result == "No models found matching the criteria."

    @pytest.mark.asyncio
    async def test_list_models_error_is_not_reported_as_empty(self, server, manager, caplog):
        """A failure to fetch the catalogue is an error, not "No models found"."""
        manager.list_models.side_effect = LLMProviderError(
            "Could not fetch the OpenRouter model list", provider="openrouter"
        )
        with caplog.at_level(logging.ERROR):
            result = await ListModelsTool().execute({})
        assert result.success is False
        assert "Could not fetch the OpenRouter model list" in result.error
        assert result.result != "No models found matching the criteria."
        assert "Could not fetch the OpenRouter model list" in caplog.text

    @pytest.mark.asyncio
    async def test_manager_without_list_models(self):
        """A manager that cannot list models is reported as unsupported."""
        with patch("etzah._server_instance", SimpleNamespace(model_manager=object())):
            result = await ListModelsTool().execute({})
        assert result.success is False
        assert result.error == "Manager does not support listing models"

    @pytest.mark.asyncio
    async def test_manager_unavailable(self):
        """With no server instance, the tool reports it."""
        with patch("etzah._server_instance", None):
            result = await ListModelsTool().execute({})
        assert result.success is False
        assert result.error == "Model manager not available"

    @pytest.mark.asyncio
    async def test_works_without_registry(self, server, manager):
        """If the model registry cannot be imported, lines omit the class tag."""
        with patch.dict("sys.modules", {"etzah.discovery.model_registry": None}):
            result = await ListModelsTool().execute({"provider": "openai"})
        assert result.success is True
        lines = _model_lines(result.result)
        assert lines == ["• ~openai/gpt-sol-latest - 1M context (vision, function_calling)"]


def _priced(pricing):
    return ModelInfo(
        id="somevendor/model-a",
        name="Some Vendor: Model A",
        provider="somevendor",
        context_length=1000,
        pricing=pricing,
    )


class TestListModelsPrices:
    """The price is printed where the model data carries one."""

    @pytest.mark.asyncio
    async def test_price_is_shown_per_million_tokens(self, server, manager):
        """OpenRouter gives dollars per token as strings; the line shows dollars per 1M."""
        manager.list_models.return_value = [
            ModelInfo.from_openrouter(
                {
                    "id": "somevendor/model-a",
                    "context_length": 400_000,
                    "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                }
            ),
            ModelInfo(
                id="somevendor/model-b",
                name="b",
                provider="somevendor",
                context_length=1000,
                capabilities=["code"],
                pricing={"prompt": 0.000000075, "completion": 0.0000003},
            ),
            ModelInfo(
                id="somevendor/model-c",
                name="c",
                provider="somevendor",
                context_length=1000,
                pricing={"prompt": "0.00125", "completion": "0.01"},
            ),
        ]

        lines = _model_lines((await ListModelsTool().execute({})).result)

        assert lines == [
            "• somevendor/model-a - 400K context - $3 in / $15 out per 1M tokens",
            "• somevendor/model-b - 1K context (code) - $0.075 in / $0.3 out per 1M tokens",
            "• somevendor/model-c - 1K context - $1,250 in / $10,000 out per 1M tokens",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "pricing",
        [
            {},
            {"prompt": "0", "completion": "0"},
            {"prompt": 0, "completion": 0},
            {"prompt": "-1", "completion": "-1"},
            {"prompt": "n/a", "completion": None},
            {"prompt": float("nan"), "completion": float("inf")},
            {"prompt": True, "completion": ["0.1"]},
            None,
        ],
    )
    async def test_no_price_is_printed_when_the_data_has_none(self, server, manager, pricing):
        manager.list_models.return_value = [_priced(pricing)]

        lines = _model_lines((await ListModelsTool().execute({})).result)

        assert lines == ["• somevendor/model-a - 1K context"]

    @pytest.mark.asyncio
    async def test_a_one_sided_price_shows_the_side_it_has(self, server, manager):
        manager.list_models.return_value = [_priced({"prompt": "0.000001", "completion": "0"})]

        lines = _model_lines((await ListModelsTool().execute({})).result)

        assert lines == ["• somevendor/model-a - 1K context - $1 in per 1M tokens"]

    def test_description_does_not_promise_a_price_filter(self):
        description = ListModelsTool().description
        assert "free tier" in description
        assert "price per 1M tokens where known" in description


class TestListModelsLimit:
    """A limit that is not a positive integer used to list the whole catalogue."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [0, -1, "5", 2.5, True])
    async def test_a_limit_that_is_not_a_positive_integer_is_refused(self, server, manager, bad):
        result = await ListModelsTool().execute({"limit": bad})

        assert result.success is False
        assert result.error == "limit must be a positive integer"

    @pytest.mark.asyncio
    async def test_a_null_limit_is_the_default_of_twenty(self, server, manager):
        manager.list_models.return_value = [
            ModelInfo(id=f"somevendor/model-{n}", name="m", provider="somevendor", context_length=1)
            for n in range(25)
        ]

        result = await ListModelsTool().execute({"limit": None})

        assert len(_model_lines(result.result)) == 20

    def test_schema_states_the_minimum(self):
        assert ListModelsTool().input_schema["properties"]["limit"]["minimum"] == 1
