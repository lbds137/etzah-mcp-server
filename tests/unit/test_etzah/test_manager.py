"""Tests for ModelManager."""

import os
from unittest.mock import Mock, patch

import pytest

from etzah.core.observability import tool_call_trace
from etzah.manager import ModelManager
from etzah.providers.base import (
    LLMProviderError,
    LLMResponse,
    ModelInfo,
    ProviderTimeoutError,
    RateLimitError,
)
from etzah.providers.cli_sub import CLITimeoutError


class TestModelManagerInit:
    """Tests for ModelManager initialization."""

    def test_init_with_api_key(self):
        """Test initialization with explicit API key."""
        manager = ModelManager(api_key="test-key")

        assert manager.api_key == "test-key"
        assert manager.default_model == "~openai/gpt-sol-latest"
        assert manager.timeout == 600.0
        assert manager.total_calls == 0
        assert manager.successful_calls == 0
        assert manager.failed_calls == 0

    def test_init_with_custom_model(self):
        """Test initialization with custom default model."""
        manager = ModelManager(
            api_key="test-key",
            default_model="anthropic/claude-3-opus",
        )

        assert manager.default_model == "anthropic/claude-3-opus"
        assert manager.active_model == "anthropic/claude-3-opus"

    def test_init_with_custom_timeout(self):
        """Test initialization with custom timeout."""
        manager = ModelManager(
            api_key="test-key",
            timeout=120.0,
        )

        assert manager.timeout == 120.0

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "env-key"})
    def test_init_from_env(self):
        """Test initialization from environment variable."""
        manager = ModelManager()

        assert manager.api_key == "env-key"

    @patch.dict(
        "os.environ",
        {
            "ETZAH_DEFAULT_MODEL": "openai/gpt-4",
            "ETZAH_TIMEOUT": "300000",
        },
    )
    def test_init_from_etzah_env_vars(self):
        """Test initialization from ETZAH_* environment variables."""
        manager = ModelManager(api_key="test-key")

        assert manager.default_model == "openai/gpt-4"
        assert manager.timeout == 300.0  # 300000ms / 1000


class TestModelManagerSetModel:
    """Tests for model switching."""

    def test_set_model(self):
        """Test setting active model."""
        manager = ModelManager(api_key="test-key")

        result = manager.set_model("anthropic/claude-3-opus")

        assert result is True
        assert manager.active_model == "anthropic/claude-3-opus"

    def test_set_model_multiple_times(self):
        """Test changing model multiple times."""
        manager = ModelManager(api_key="test-key")

        manager.set_model("model-1")
        assert manager.active_model == "model-1"

        manager.set_model("model-2")
        assert manager.active_model == "model-2"


class TestModelManagerGenerateContent:
    """Tests for generate_content method (backward compatible API)."""

    @pytest.fixture
    def manager(self):
        """Create a manager with mocked provider."""
        return ModelManager(api_key="test-key")

    @pytest.fixture
    def mock_response(self):
        """Create a mock LLM response."""
        return LLMResponse(
            content="Test response",
            model="google/gemini-3-pro-preview",
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        )

    @patch("etzah.manager.OpenRouterProvider")
    def test_generate_content_success(self, mock_provider_class, mock_response):
        """Test successful content generation."""
        mock_provider = Mock()
        mock_provider.generate.return_value = mock_response
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        content, model = manager.generate_content("Hello")

        assert content == "Test response"
        assert model == "google/gemini-3-pro-preview · tokens 10 in / 20 out"
        assert manager.total_calls == 1
        assert manager.successful_calls == 1
        assert manager.failed_calls == 0

    @patch("etzah.manager.OpenRouterProvider")
    def test_generate_content_with_model_override(self, mock_provider_class, mock_response):
        """Test content generation with model override."""
        mock_response.model = "anthropic/claude-3-opus"
        mock_provider = Mock()
        mock_provider.generate.return_value = mock_response
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        content, model = manager.generate_content("Hello", model="anthropic/claude-3-opus")

        mock_provider.generate.assert_called_once()
        call_args = mock_provider.generate.call_args
        assert call_args[1]["model"] == "anthropic/claude-3-opus"

    @patch("etzah.manager.OpenRouterProvider")
    def test_generate_content_uses_active_model(self, mock_provider_class, mock_response):
        """Test that generate_content uses the active model."""
        mock_response.model = "openai/gpt-4"
        mock_provider = Mock()
        mock_provider.generate.return_value = mock_response
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        manager.set_model("openai/gpt-4")
        manager.generate_content("Hello")

        call_args = mock_provider.generate.call_args
        assert call_args[1]["model"] == "openai/gpt-4"

    @patch("etzah.manager.OpenRouterProvider")
    def test_generate_content_failure(self, mock_provider_class):
        """Test failed content generation."""
        mock_provider = Mock()
        mock_provider.generate.side_effect = LLMProviderError("API Error")
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")

        with pytest.raises(LLMProviderError):
            manager.generate_content("Hello")

        assert manager.total_calls == 1
        assert manager.successful_calls == 0
        assert manager.failed_calls == 1


class TestModelManagerGenerate:
    """Tests for generate method (returns full response)."""

    @pytest.fixture
    def mock_response(self):
        """Create a mock LLM response."""
        return LLMResponse(
            content="Test response",
            model="google/gemini-3-pro-preview",
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            metadata={"id": "test-123"},
        )

    @patch("etzah.manager.OpenRouterProvider")
    def test_generate_returns_full_response(self, mock_provider_class, mock_response):
        """Test that generate returns the full LLMResponse object."""
        mock_provider = Mock()
        mock_provider.generate.return_value = mock_response
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        response = manager.generate("Hello")

        assert isinstance(response, LLMResponse)
        assert response.content == "Test response"
        assert response.model == "google/gemini-3-pro-preview"
        assert response.usage["total_tokens"] == 30
        assert response.metadata["id"] == "test-123"


class TestModelManagerListModels:
    """Tests for list_models method."""

    @patch("etzah.manager.OpenRouterProvider")
    def test_list_models(self, mock_provider_class):
        """Test listing models."""
        mock_models = [
            ModelInfo(id="google/gemini-3-pro-preview", name="Gemini 2.5 Pro", provider="google"),
            ModelInfo(id="anthropic/claude-3-opus", name="Claude 3 Opus", provider="anthropic"),
        ]
        mock_provider = Mock()
        mock_provider.list_models.return_value = mock_models
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        models = manager.list_models()

        assert len(models) == 2
        assert models[0].id == "google/gemini-3-pro-preview"

    @patch("etzah.manager.OpenRouterProvider")
    def test_list_models_force_refresh(self, mock_provider_class):
        """Test force refresh on list_models."""
        mock_provider = Mock()
        mock_provider.list_models.return_value = []
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        manager.list_models(force_refresh=True)

        mock_provider.list_models.assert_called_once_with(force_refresh=True)


class TestModelManagerGetModelInfo:
    """Tests for get_model_info method."""

    @patch("etzah.manager.OpenRouterProvider")
    def test_get_model_info_found(self, mock_provider_class):
        """Test getting info for existing model."""
        mock_info = ModelInfo(
            id="google/gemini-3-pro-preview",
            name="Gemini 2.5 Pro",
            provider="google",
        )
        mock_provider = Mock()
        mock_provider.get_model_info.return_value = mock_info
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        info = manager.get_model_info("google/gemini-3-pro-preview")

        assert info is not None
        assert info.id == "google/gemini-3-pro-preview"

    @patch("etzah.manager.OpenRouterProvider")
    def test_get_model_info_not_found(self, mock_provider_class):
        """Test getting info for non-existent model."""
        mock_provider = Mock()
        mock_provider.get_model_info.return_value = None
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        info = manager.get_model_info("nonexistent/model")

        assert info is None


class TestModelManagerIsAvailable:
    """Tests for is_available method."""

    @patch("etzah.manager.OpenRouterProvider")
    def test_is_available_true(self, mock_provider_class):
        """Test is_available returns True when provider is available."""
        mock_provider = Mock()
        mock_provider.is_available.return_value = True
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        assert manager.is_available() is True

    @patch("etzah.manager.OpenRouterProvider")
    def test_is_available_false(self, mock_provider_class):
        """Test is_available returns False when provider is unavailable."""
        mock_provider = Mock()
        mock_provider.is_available.return_value = False
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        assert manager.is_available() is False


class TestModelManagerStats:
    """Tests for get_stats method."""

    @patch("etzah.manager.OpenRouterProvider")
    def test_get_stats_initial(self, mock_provider_class):
        """Test initial stats."""
        manager = ModelManager(api_key="test-key")
        stats = manager.get_stats()

        assert stats["provider"] == "openrouter"
        assert stats["active_model"] == "~openai/gpt-sol-latest"
        assert stats["default_model"] == "~openai/gpt-sol-latest"
        assert stats["total_calls"] == 0
        assert stats["successful_calls"] == 0
        assert stats["failed_calls"] == 0
        assert stats["success_rate"] == "0.0%"

    @patch("etzah.manager.OpenRouterProvider")
    def test_get_stats_after_calls(self, mock_provider_class):
        """Test stats after making calls."""
        mock_response = LLMResponse(content="Test", model="test")
        mock_provider = Mock()
        mock_provider.generate.return_value = mock_response
        mock_provider_class.return_value = mock_provider

        manager = ModelManager(api_key="test-key")
        manager.generate_content("Test 1")
        manager.generate_content("Test 2")

        stats = manager.get_stats()
        assert stats["total_calls"] == 2
        assert stats["successful_calls"] == 2
        assert stats["success_rate"] == "100.0%"


class TestModelManagerZaiRouting:
    """Tests for routing GLM models to the Z.ai coding plan."""

    def response(self, model: str) -> LLMResponse:
        """A provider response from the given model."""
        return LLMResponse(content=f"from {model}", model=model)

    @pytest.fixture
    def providers(self):
        """Patched OpenRouter and Z.ai providers, with a Z.ai key configured."""
        with (
            patch.dict("os.environ", {"ZAI_CODING_API_KEY": "zai-key"}),
            patch("etzah.manager.OpenRouterProvider") as openrouter_class,
            patch("etzah.manager.ZaiCodingProvider") as zai_class,
        ):
            openrouter = openrouter_class.return_value
            zai = zai_class.return_value
            zai.resolve.side_effect = lambda model: "glm-5.3" if "glm" in model else None
            zai.list_error = None
            yield openrouter, zai

    def test_plan_model_goes_to_zai(self, providers):
        """Test a GLM model the plan carries is served there and labelled."""
        openrouter, zai = providers
        zai.generate.return_value = self.response("z-ai/glm-5.3")

        content, model_used = ModelManager(api_key="or-key").generate_content(
            "Hi", model="~z-ai/glm-latest"
        )

        zai.generate.assert_called_once_with("Hi", model="glm-5.3")
        openrouter.generate.assert_not_called()
        assert content == "from z-ai/glm-5.3"
        assert model_used == "z-ai/glm-5.3 · Z.ai plan"

    def test_other_models_stay_on_openrouter(self, providers):
        """Test non-GLM models never touch the plan."""
        openrouter, zai = providers
        openrouter.generate.return_value = self.response("openai/gpt-6-sol")

        _, model_used = ModelManager(api_key="or-key").generate_content("Hi")

        zai.generate.assert_not_called()
        assert model_used == "openai/gpt-6-sol"

    def test_unreachable_plan_is_named_in_the_label(self, providers):
        """Test a configured key the plan rejects doesn't silently bill OpenRouter."""
        openrouter, zai = providers
        zai.resolve.side_effect = None
        zai.resolve.return_value = None
        zai.list_error = "model list returned HTTP 401"
        zai.is_candidate.return_value = True
        openrouter.generate.return_value = self.response("z-ai/glm-5.3")

        manager = ModelManager(api_key="or-key")
        _, model_used = manager.generate_content("Hi", model="~z-ai/glm-latest")

        assert model_used == (
            "z-ai/glm-5.3 · OpenRouter (Z.ai unavailable: model list returned HTTP 401)"
        )
        stats = manager.get_stats()
        assert (stats["zai_unavailable"], stats["zai_fallbacks"]) == (1, 0)

    def test_label_uses_the_reason_from_this_calls_resolve(self, providers):
        """Test a parallel call changing list_error mid-request doesn't change this label."""
        openrouter, zai = providers
        zai.resolve.side_effect = None
        zai.resolve.return_value = None
        zai.list_error = "model list returned HTTP 401"
        zai.is_candidate.return_value = True

        def generate_while_another_call_refetches(*args, **kwargs):
            zai.list_error = None  # another thread's fetch succeeded meanwhile
            return self.response("z-ai/glm-5.3")

        openrouter.generate.side_effect = generate_while_another_call_refetches

        _, model_used = ModelManager(api_key="or-key").generate_content(
            "Hi", model="~z-ai/glm-latest"
        )

        assert model_used.endswith("(Z.ai unavailable: model list returned HTTP 401)")

    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_plan_uses_the_etzah_timeout(self, _openrouter_class, zai_class):
        """Test the plan gets ETZAH_TIMEOUT, not a shorter default of its own."""
        with patch.dict("os.environ", {"ZAI_CODING_API_KEY": "zai-key"}):
            manager = ModelManager(api_key="or-key", timeout=600.0)
            assert manager.zai_provider is not None

        zai_class.assert_called_once_with(api_key="zai-key", timeout=600.0)

    def test_plan_failure_retries_once_on_openrouter(self, providers):
        """Test a Z.ai failure falls back to OpenRouter with the original ID."""
        openrouter, zai = providers
        zai.generate.side_effect = RateLimitError("quota window exhausted (Z.ai code 1308)")
        openrouter.generate.return_value = self.response("z-ai/glm-5.3")

        manager = ModelManager(api_key="or-key")
        _, model_used = manager.generate_content("Hi", model="~z-ai/glm-latest")

        openrouter.generate.assert_called_once_with("Hi", model="~z-ai/glm-latest")
        assert model_used == (
            "z-ai/glm-5.3 · OpenRouter (Z.ai failed: quota window exhausted (Z.ai code 1308))"
        )
        stats = manager.get_stats()
        assert (stats["zai_calls"], stats["zai_fallbacks"]) == (1, 1)
        assert manager.successful_calls == 1

    def test_both_routes_failing_raises_with_both_errors(self, providers):
        """Test the raised error names the plan failure and the fallback failure."""
        openrouter, zai = providers
        zai.generate.side_effect = RateLimitError("busy or rate limited")
        openrouter.generate.side_effect = LLMProviderError("upstream 502")

        manager = ModelManager(api_key="or-key")
        with pytest.raises(LLMProviderError) as exc_info:
            manager.generate_content("Hi", model="z-ai/glm-5.3")

        assert "busy or rate limited" in str(exc_info.value)
        assert "upstream 502" in str(exc_info.value)
        assert exc_info.value.is_retryable is True
        assert manager.failed_calls == 1

    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_without_key_bare_glm_ids_get_openrouter_prefix(self, openrouter_class, zai_class):
        """Test no Z.ai key means OpenRouter, with bare GLM IDs made routable."""
        openrouter = openrouter_class.return_value
        openrouter.generate.return_value = self.response("z-ai/glm-5.3")

        with patch.dict("os.environ"):
            os.environ.pop("ZAI_CODING_API_KEY", None)
            manager = ModelManager(api_key="or-key")
            manager.generate_content("Hi", model="glm-5.3")

        zai_class.assert_not_called()
        openrouter.generate.assert_called_once_with("Hi", model="z-ai/glm-5.3")
        assert manager.get_stats()["zai_configured"] is False


class TestModelManagerCliAndPrivacyRouting:
    """Tests for subscription CLI routing and private_only enforcement."""

    def response(self, model: str) -> LLMResponse:
        return LLMResponse(content=f"from {model}", model=model)

    def test_cli_timeout_defaults_to_etzah_timeout_and_invalid_env_warns(self, caplog):
        with patch.dict("os.environ", {}, clear=True):
            default_mgr = ModelManager(api_key="or-key")
            assert default_mgr.timeout == 600.0
            assert default_mgr.cli_timeout == 600.0

        with patch.dict("os.environ", {"ETZAH_CLI_TIMEOUT": "240"}, clear=True):
            override_mgr = ModelManager(api_key="or-key")
            assert override_mgr.cli_timeout == 240.0

        for bad_val in ("180s", "-10", "0", "nan", "inf"):
            caplog.clear()
            with patch.dict("os.environ", {"ETZAH_CLI_TIMEOUT": bad_val}, clear=True):
                fallback_mgr = ModelManager(api_key="or-key", timeout=420.0)
                assert fallback_mgr.cli_timeout == 420.0
            assert "Invalid ETZAH_CLI_TIMEOUT" in caplog.text

    @patch("etzah.manager.AgyCliProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_agy_cli_serves_gemini_and_falls_back_once(self, openrouter_class, agy_class):
        agy_class.is_enabled.return_value = True
        agy = agy_class.return_value
        agy.name = "agy-cli"
        agy.resolve.side_effect = lambda m: (
            "gemini-pro-sub" if m.lstrip("~").startswith(("google/", "gemini-")) else None
        )
        agy.generate.return_value = self.response("google/gemini-pro-sub")
        openrouter = openrouter_class.return_value

        manager = ModelManager(api_key="or-key")
        content, model_used = manager.generate_content("Hi", model="~google/gemini-pro-latest")

        assert content == "from google/gemini-pro-sub"
        assert model_used == "google/gemini-pro-sub · Antigravity CLI"
        openrouter.generate.assert_not_called()
        assert manager.get_stats()["agy_calls"] == 1

        # Now simulate quota gate failure -> single OpenRouter fallback
        agy.generate.side_effect = RateLimitError("subscription quota gate closed")
        openrouter.generate.return_value = self.response("google/gemini-2.5-pro")
        _, fallback_used = manager.generate_content("Hi", model="gemini-pro-latest")

        # Gemini is Gemini 4 only: the bare Pro alias falls back to the pinned Gemini 4 ID
        openrouter.generate.assert_called_once_with("Hi", model="google/gemini-4-carbon")
        assert "OpenRouter (Antigravity CLI failed:" in fallback_used
        assert manager.get_stats()["agy_fallbacks"] == 1

        # Verify tilde-prefixed bare alias and agy effort suffix normalize cleanly on fallback
        assert ModelManager._openrouter_id("~gemini-pro-latest") == "google/gemini-4-carbon"
        assert ModelManager._openrouter_id("~google/gemini-pro-latest") == "google/gemini-4-carbon"
        assert ModelManager._openrouter_id("gemini-flash") == "google/gemini-4-hydrogen"
        assert ModelManager._openrouter_id("~google/gemini-flash-latest") == (
            "google/gemini-4-hydrogen"
        )
        assert (
            ModelManager._openrouter_id("~claude-sonnet-latest")
            == "~anthropic/claude-sonnet-latest"
        )
        assert (
            ModelManager._openrouter_id("google/gemini-4-carbon-high") == "google/gemini-4-carbon"
        )
        assert ModelManager._openrouter_id("gemini-3.8-flash-high") == "google/gemini-3.8-flash"
        # Round 2: the bare and google/ Pro/Flash spellings pin to Gemini 4 too
        assert ModelManager._openrouter_id("google/gemini-pro") == "google/gemini-4-carbon"
        assert ModelManager._openrouter_id("~google/gemini-pro") == "google/gemini-4-carbon"
        assert ModelManager._openrouter_id("google/gemini-flash") == "google/gemini-4-hydrogen"
        assert ModelManager._openrouter_id("~google/gemini-flash") == "google/gemini-4-hydrogen"
        # Returned IDs are lowercase, since OpenRouter's IDs are
        assert (
            ModelManager._openrouter_id("Google/Gemini-4-Carbon-HIGH") == "google/gemini-4-carbon"
        )
        assert ModelManager._openrouter_id("GLM-5.2") == "z-ai/glm-5.2"
        assert ModelManager._openrouter_id("~Claude-Sonnet-4-6") == ("~anthropic/claude-sonnet-4-6")
        # Pinned non-latest Gemini IDs drop `~`; floating `-latest` Gemini IDs keep it
        assert ModelManager._openrouter_id("~google/gemini-4-carbon") == "google/gemini-4-carbon"
        assert (
            ModelManager._openrouter_id("~google/gemini-4-carbon-high") == "google/gemini-4-carbon"
        )
        assert ModelManager._openrouter_id("~google/gemini-4-latest") == "~google/gemini-4-latest"
        # Fallthrough lowercases non-preset IDs while preserving @preset/ slug case
        assert ModelManager._openrouter_id("~OpenAI/GPT-Sol-Latest") == "~openai/gpt-sol-latest"
        assert (
            ModelManager._openrouter_id("OpenAI/GPT-5@preset/MyCustomPreset")
            == "openai/gpt-5@preset/MyCustomPreset"
        )
        assert ModelManager._openrouter_id("İ/Model@preset/MyCase") == "i\u0307/model@preset/MyCase"

    @patch("etzah.manager.ClaudeCliProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_claude_cli_serves_anthropic_and_dual_failure_raises(
        self, openrouter_class, claude_class
    ):
        claude_class.is_enabled.return_value = True
        claude = claude_class.return_value
        claude.name = "claude-cli"
        claude.resolve.side_effect = lambda m: "sonnet" if "claude" in m else None
        claude.generate.return_value = self.response("anthropic/claude-sonnet")
        openrouter = openrouter_class.return_value

        manager = ModelManager(api_key="or-key")
        content, model_used = manager.generate_content("Hi", model="claude-sonnet")
        assert content == "from anthropic/claude-sonnet"
        assert model_used == "anthropic/claude-sonnet · Claude CLI"

        claude.generate.side_effect = RateLimitError("weekly reserve")
        openrouter.generate.side_effect = LLMProviderError("upstream error")
        with pytest.raises(LLMProviderError) as exc_info:
            manager.generate_content("Hi", model="claude-sonnet")
        assert "weekly reserve" in str(exc_info.value)
        assert "upstream error" in str(exc_info.value)

    @patch("etzah.manager.AgyCliProvider")
    @patch("etzah.manager.ClaudeCliProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_cli_timeout_never_falls_back_to_openrouter_or_bumps_fallbacks(
        self, openrouter_class, claude_class, agy_class
    ):
        claude_class.is_enabled.return_value = True
        claude = claude_class.return_value
        claude.name = "claude-cli"
        claude.resolve.side_effect = lambda m: "sonnet" if "claude" in m else None
        claude.generate.side_effect = CLITimeoutError("CLI timed out after 600s", "claude-cli")

        agy_class.is_enabled.return_value = True
        agy = agy_class.return_value
        agy.name = "agy-cli"
        agy.resolve.side_effect = lambda m: "gemini-4-carbon-high" if "gemini" in m else None
        agy.generate.side_effect = CLITimeoutError("CLI timed out after 600s", "agy-cli")

        openrouter = openrouter_class.return_value

        manager = ModelManager(api_key="or-key")
        for priv in (False, True):
            with pytest.raises(CLITimeoutError):
                manager.generate_content("Slow prompt", model="claude-sonnet", private_only=priv)
            with pytest.raises(CLITimeoutError):
                manager.generate_content(
                    "Slow prompt", model="gemini-pro-latest", private_only=priv
                )

        openrouter.generate.assert_not_called()
        stats = manager.get_stats()
        assert stats["claude_fallbacks"] == 0
        assert stats["agy_fallbacks"] == 0
        assert stats["failed_calls"] == 4

    @patch("etzah.manager.ClaudeCliProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_private_only_cli_quota_fallback_pins_openrouter_and_sanitizes_reason(
        self, openrouter_class, claude_class
    ):
        claude_class.is_enabled.return_value = True
        claude = claude_class.return_value
        claude.name = "claude-cli"
        claude.resolve.return_value = "sonnet"
        claude.generate.side_effect = RateLimitError(
            "sensitive raw stderr path /home/testuser/.secret"
        )
        openrouter = openrouter_class.return_value
        openrouter.generate.return_value = self.response("anthropic/claude-sonnet-4-6")

        manager = ModelManager(api_key="or-key")
        content, used = manager.generate_content(
            "Private", model="claude-sonnet", private_only=True
        )

        assert content == "from anthropic/claude-sonnet-4-6"
        assert (
            used
            == "anthropic/claude-sonnet-4-6 · OpenRouter (Claude CLI failed: quota or rate limit)"
        )
        assert ".secret" not in used
        extra = openrouter.generate.call_args[1]["extra_body"]
        assert extra["provider"] == {
            "data_collection": "deny",
            "only": ["anthropic"],
            "allow_fallbacks": False,
        }

    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_private_only_blocks_unlisted_models_skips_zai_plan_and_pins_allowlist(
        self, openrouter_class, zai_class
    ):
        openrouter = openrouter_class.return_value
        openrouter.generate.return_value = self.response("openai/gpt-5")

        with patch.dict("os.environ", {"ZAI_CODING_API_KEY": "zai-key"}):
            manager = ModelManager(api_key="or-key")

            # Unlisted vendor rejected at privacy-gate (including default active_model when non-private)
            with pytest.raises(LLMProviderError) as exc_info:
                manager.generate_content(
                    "Sensitive", model="~moonshotai/kimi-latest", private_only=True
                )
            assert exc_info.value.provider == "privacy-gate"
            openrouter.generate.assert_not_called()

            manager.set_model("~deepseek/deepseek-pro-latest")
            with pytest.raises(LLMProviderError) as default_exc:
                manager.generate_content("Sensitive default", model=None, private_only=True)
            assert default_exc.value.provider == "privacy-gate"

            # GLM under private_only NEVER touches Z.ai direct plan; routes via OpenRouter pinned to Mistral
            openrouter.generate.return_value = self.response("z-ai/glm-5.3")
            glm_content, glm_used = manager.generate_content(
                "Sensitive GLM", model="~z-ai/glm-latest", private_only=True
            )
            zai_class.assert_not_called()
            assert glm_content == "from z-ai/glm-5.3"
            assert glm_used == "z-ai/glm-5.3"
            glm_extra = openrouter.generate.call_args[1]["extra_body"]
            assert glm_extra["provider"] == {
                "data_collection": "deny",
                "only": ["mistral"],
                "allow_fallbacks": False,
            }

            # OpenAI non-oss pinned to ["openai"]
            openrouter.generate.return_value = self.response("openai/gpt-5")
            content, used = manager.generate_content(
                "Sensitive", model="~openai/gpt-sol-latest", private_only=True
            )
            assert content == "from openai/gpt-5"
            assert used == "openai/gpt-5"
            extra_body = openrouter.generate.call_args[1]["extra_body"]
            assert extra_body["provider"] == {
                "data_collection": "deny",
                "only": ["openai"],
                "allow_fallbacks": False,
            }

            # Google Gemini pinned to ["google-vertex"]
            manager.generate_content(
                "Sensitive Gemini", model="~google/gemini-pro-latest", private_only=True
            )
            assert openrouter.generate.call_args[1]["model"] == "google/gemini-4-carbon"
            g_extra = openrouter.generate.call_args[1]["extra_body"]
            assert g_extra["provider"] == {
                "data_collection": "deny",
                "only": ["google-vertex"],
                "allow_fallbacks": False,
            }

            # Pinned Gemini 4 ID passed directly is pinned to Vertex the same way
            manager.generate_content(
                "Sensitive Gemini direct", model="google/gemini-4-carbon", private_only=True
            )
            direct_extra = openrouter.generate.call_args[1]["extra_body"]
            assert direct_extra["provider"] == {
                "data_collection": "deny",
                "only": ["google-vertex"],
                "allow_fallbacks": False,
            }

            # Global xAI policy gate and NUL byte / empty prompt input gate
            with pytest.raises(LLMProviderError, match="excluded by policy"):
                manager.set_model("x-ai/grok-4")
            with pytest.raises(LLMProviderError, match="NUL byte"):
                manager.generate_content("bad\x00input", model="~openai/gpt-sol-latest")
            with pytest.raises(LLMProviderError, match="Prompt must not be empty"):
                manager.generate_content("   ", model="~openai/gpt-sol-latest")

    @patch("etzah.manager.AgyCliProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_private_only_custom_cli_map_blocks_non_private_target_and_unlisted_fallback(
        self, openrouter_class, agy_class
    ):
        agy_class.is_enabled.return_value = True
        agy = agy_class.return_value
        agy.name = "agy-cli"
        openrouter = openrouter_class.return_value

        manager = ModelManager(api_key="or-key")

        # 1) Custom CLI map resolving to a non-private CLI target (glm-5.3) is blocked BEFORE CLI runs
        agy.resolve.side_effect = lambda m: "glm-5.3" if m == "custom-glm" else None
        assert manager.is_private_allowed_model("custom-glm") is False
        with pytest.raises(LLMProviderError) as glm_exc:
            manager.generate_content("Sensitive", model="custom-glm", private_only=True)
        assert glm_exc.value.provider == "privacy-gate"
        assert "ETZAH_AGY_MODEL_MAP" in str(glm_exc.value)
        agy.generate.assert_not_called()
        openrouter.generate.assert_not_called()

        # 1b) Claude CLI context-window bracket suffix (`claude-opus-4-6[1m]`) is allowed under private_only
        assert manager._is_private_cli_target("claude-opus-4-6[1m]", family="claude") is True
        assert manager._is_private_cli_target("fable", family="claude") is True

        # 2) Custom CLI map resolving to a private CLI target (gemini-4-carbon-high) from an
        # unlisted requested alias ("custom-gemini"): if CLI fails, OpenRouter fallback is
        # re-checked by private_openrouter_extra_body("custom-gemini") and blocked!
        agy.resolve.side_effect = lambda m: "gemini-4-carbon-high" if m == "custom-gemini" else None
        assert manager.is_private_allowed_model("custom-gemini") is True
        agy.generate.side_effect = RateLimitError("quota exhausted")
        with pytest.raises(LLMProviderError) as fb_exc:
            manager.generate_content("Sensitive", model="custom-gemini", private_only=True)
        assert "private_only=True" in str(fb_exc.value)
        assert fb_exc.value.is_retryable is False
        openrouter.generate.assert_not_called()

    @patch("etzah.manager.OpenRouterProvider")
    def test_private_only_mixed_case_allowlisted_ids_route_and_pin_providers(
        self, openrouter_class
    ):
        """Mixed-case allowlisted IDs pass the privacy gate and route lowercased with pinning."""
        openrouter = openrouter_class.return_value

        with patch.dict("os.environ", {}, clear=True):
            manager = ModelManager(api_key="or-key")

            assert manager.is_private_allowed_model("OpenAI/GPT-5") is True
            openrouter.generate.return_value = self.response("openai/gpt-5")
            content, used = manager.generate_content(
                "Sensitive OpenAI", model="OpenAI/GPT-5", private_only=True
            )
            assert content == "from openai/gpt-5"
            assert used == "openai/gpt-5"
            assert openrouter.generate.call_args.kwargs["model"] == "openai/gpt-5"
            assert openrouter.generate.call_args.kwargs["extra_body"]["provider"] == {
                "data_collection": "deny",
                "only": ["openai"],
                "allow_fallbacks": False,
            }

            assert manager.is_private_allowed_model("Google/Gemini-4-Carbon") is True
            openrouter.generate.return_value = self.response("google/gemini-4-carbon")
            g_content, g_used = manager.generate_content(
                "Sensitive Gemini", model="Google/Gemini-4-Carbon", private_only=True
            )
            assert g_content == "from google/gemini-4-carbon"
            assert g_used == "google/gemini-4-carbon"
            assert openrouter.generate.call_args.kwargs["model"] == "google/gemini-4-carbon"
            assert openrouter.generate.call_args.kwargs["extra_body"]["provider"] == {
                "data_collection": "deny",
                "only": ["google-vertex"],
                "allow_fallbacks": False,
            }

    def test_model_cache_filters_excluded_xai_models(self):
        from etzah.discovery.model_cache import ModelCache

        cache = ModelCache(api_key="test-key")
        mock_resp = Mock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "data": [
                {"id": "openai/gpt-5", "name": "GPT-5"},
                {"id": "x-ai/grok-4", "name": "Grok 4"},
                {"id": "openrouter/x-ai/grok-4", "name": "Grok 4 OR"},
            ]
        }
        with patch("etzah.discovery.model_cache.httpx.get", return_value=mock_resp):
            models = cache.get_models()

        assert [m.id for m in models] == ["openai/gpt-5"]
        assert cache.get_model("x-ai/grok-4") is None
        assert cache.get_model("openai/gpt-5") is not None


class TestModelManagerCutOffReplies:
    """Tests for replies that stopped at the model's output limit."""

    CUT_OFF_NOTE = "cut off at the output limit, the answer is incomplete"

    @patch("etzah.manager.OpenRouterProvider")
    def test_cut_off_reply_is_flagged_in_the_label_and_the_trace(self, provider_class):
        """Test a reply with finish_reason "length" is never passed off as whole."""
        provider_class.return_value.generate.return_value = LLMResponse(
            content="Partial ans", model="openai/gpt-6-sol", finish_reason="length"
        )

        with tool_call_trace() as trace:
            content, model_used = ModelManager(api_key="or-key").generate_content("Hi")

        assert content == "Partial ans"
        assert model_used == f"openai/gpt-6-sol · {self.CUT_OFF_NOTE}"
        assert [record.truncated for record in trace.snapshot()] == [True]

    @patch("etzah.manager.OpenRouterProvider")
    def test_whole_reply_carries_no_cut_off_note(self, provider_class):
        """Test a reply that finished normally keeps its plain label."""
        provider_class.return_value.generate.return_value = LLMResponse(
            content="Whole answer", model="openai/gpt-6-sol", finish_reason="stop"
        )

        with tool_call_trace() as trace:
            _, model_used = ModelManager(api_key="or-key").generate_content("Hi")

        assert model_used == "openai/gpt-6-sol"
        assert [record.truncated for record in trace.snapshot()] == [False]

    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_cut_off_note_follows_the_route_note(self, _openrouter_class, zai_class):
        """Test the note is added on the plan route too, after the route."""
        zai = zai_class.return_value
        zai.resolve.return_value = "glm-5.3"
        zai.generate.return_value = LLMResponse(
            content="Partial ans", model="z-ai/glm-5.3", finish_reason="length"
        )

        with patch.dict("os.environ", {"ZAI_CODING_API_KEY": "zai-key"}):
            _, model_used = ModelManager(api_key="or-key").generate_content(
                "Hi", model="z-ai/glm-5.3"
            )

        assert model_used == f"z-ai/glm-5.3 · Z.ai plan · {self.CUT_OFF_NOTE}"


class TestModelManagerTokenUsage:
    """Tests for showing what a call used."""

    @patch("etzah.manager.OpenRouterProvider")
    def test_tokens_are_named_in_the_label_and_the_trace(self, provider_class):
        """Test the label every tool prints says how many tokens the call used."""
        provider_class.return_value.generate.return_value = LLMResponse(
            content="Answer",
            model="openai/gpt-6-sol",
            usage={"prompt_tokens": 1234, "completion_tokens": 567, "total_tokens": 1801},
            finish_reason="length",
        )

        with tool_call_trace() as trace:
            _, model_used = ModelManager(api_key="or-key").generate_content("Hi")

        assert model_used == (
            "openai/gpt-6-sol · tokens 1,234 in / 567 out"
            " · cut off at the output limit, the answer is incomplete"
        )
        assert [(r.tokens_in, r.tokens_out) for r in trace.snapshot()] == [(1234, 567)]

    @patch("etzah.manager.OpenRouterProvider")
    def test_a_reply_without_usage_has_no_token_note(self, provider_class):
        """Test nothing is invented when the provider reports no usage."""
        provider_class.return_value.generate.return_value = LLMResponse(
            content="Answer", model="openai/gpt-6-sol"
        )

        with tool_call_trace() as trace:
            _, model_used = ModelManager(api_key="or-key").generate_content("Hi")

        assert model_used == "openai/gpt-6-sol"
        assert [(r.tokens_in, r.tokens_out) for r in trace.snapshot()] == [(None, None)]


class TestModelManagerPlanTimeout:
    """Tests for a Z.ai plan call that ran out of time."""

    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_plan_timeout_never_falls_back_to_paid_openrouter(self, openrouter_class, zai_class):
        """Test a timed-out plan call is not sent again to a route billed per token."""
        zai = zai_class.return_value
        zai.resolve.return_value = "glm-5.3"
        zai.generate.side_effect = ProviderTimeoutError("no complete reply within 600 s")

        with patch.dict("os.environ", {"ZAI_CODING_API_KEY": "zai-key"}):
            manager = ModelManager(api_key="or-key")
            with tool_call_trace() as trace:
                with pytest.raises(ProviderTimeoutError) as exc_info:
                    manager.generate_content("Hi", model="~z-ai/glm-latest")

        openrouter_class.return_value.generate.assert_not_called()
        message = str(exc_info.value)
        assert "no complete reply within 600 s" in message
        assert "not retried on OpenRouter" in message
        stats = manager.get_stats()
        assert (stats["zai_calls"], stats["zai_fallbacks"]) == (1, 0)
        assert manager.failed_calls == 1
        assert [(r.route, r.result, r.error_type, r.fallback) for r in trace.snapshot()] == [
            ("zai-plan", "error", "ProviderTimeoutError", False)
        ]

    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_quota_fallback_names_openrouter_the_reason_and_the_tokens(
        self, openrouter_class, zai_class
    ):
        """Test a plan quota error may fall back, and the label says all of it."""
        zai = zai_class.return_value
        zai.resolve.return_value = "glm-5.3"
        zai.generate.side_effect = RateLimitError("quota window exhausted (Z.ai code 1308)")
        openrouter_class.return_value.generate.return_value = LLMResponse(
            content="Answer",
            model="z-ai/glm-5.3",
            usage={"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
        )

        with patch.dict("os.environ", {"ZAI_CODING_API_KEY": "zai-key"}):
            _, model_used = ModelManager(api_key="or-key").generate_content(
                "Hi", model="~z-ai/glm-latest"
            )

        assert model_used == (
            "z-ai/glm-5.3 · OpenRouter (Z.ai failed: quota window exhausted (Z.ai code 1308))"
            " · tokens 5 in / 7 out"
        )


class TestModelManagerExclusionPolicy:
    """Tests that the exclusion list holds for routers and for the model that answered."""

    @pytest.mark.parametrize("model_id", ["openrouter/auto", "~openrouter/auto", "OpenRouter/Free"])
    @patch("etzah.manager.OpenRouterProvider")
    def test_router_names_are_refused_before_any_call(self, provider_class, model_id):
        """Test a name that hides the vendor never reaches the provider."""
        manager = ModelManager(api_key="or-key")

        with pytest.raises(LLMProviderError, match="does not name its vendor") as exc_info:
            manager.generate_content("Hi", model=model_id)
        with pytest.raises(LLMProviderError, match="does not name its vendor"):
            manager.set_model(model_id)

        assert exc_info.value.provider == "policy-gate"
        provider_class.return_value.generate.assert_not_called()
        assert manager.active_model == manager.default_model
        assert manager.failed_calls == 1

    @pytest.mark.parametrize(
        ("requested", "served"),
        [
            ("~somevendor/some-latest", "x-ai/grok-5"),
            ("@preset/my-preset", "x-ai/grok-5-fast"),
            ("openai/gpt-6-sol@preset/mine", "xai/grok-5"),
        ],
    )
    @patch("etzah.manager.OpenRouterProvider")
    def test_answer_served_by_an_excluded_model_is_rejected(
        self, provider_class, requested, served
    ):
        """Test an alias or preset that resolved to an excluded vendor yields no answer."""
        provider_class.return_value.generate.return_value = LLMResponse(
            content="An answer that must not be shown", model=served
        )
        manager = ModelManager(api_key="or-key")

        with tool_call_trace() as trace:
            with pytest.raises(LLMProviderError, match="Answer rejected") as exc_info:
                manager.generate_content("Hi", model=requested)

        message = str(exc_info.value)
        assert served in message and requested in message
        assert "must not be shown" not in message
        assert exc_info.value.provider == "policy-gate"
        assert (manager.successful_calls, manager.failed_calls) == (0, 1)
        assert [(r.route, r.result) for r in trace.snapshot()] == [
            ("openrouter", "ok"),
            ("policy-gate", "error"),
        ]

    @patch("etzah.manager.ZaiCodingProvider")
    @patch("etzah.manager.OpenRouterProvider")
    def test_fallback_answer_from_an_excluded_model_is_rejected(self, openrouter_class, zai_class):
        """Test the check covers the fallback route, not only the direct one."""
        zai = zai_class.return_value
        zai.resolve.return_value = "glm-5.3"
        zai.generate.side_effect = RateLimitError("quota window exhausted")
        openrouter_class.return_value.generate.return_value = LLMResponse(
            content="Answer", model="x-ai/grok-5"
        )

        with patch.dict("os.environ", {"ZAI_CODING_API_KEY": "zai-key"}):
            with pytest.raises(LLMProviderError, match="Answer rejected"):
                ModelManager(api_key="or-key").generate_content("Hi", model="~z-ai/glm-latest")

    @patch("etzah.manager.OpenRouterProvider")
    def test_routers_are_left_out_of_the_model_list(self, provider_class):
        """Test list_models does not offer a name the gate refuses."""
        provider_class.return_value.list_models.return_value = [
            ModelInfo(id="openai/gpt-6-sol", name="GPT-6 Sol", provider="openai"),
            ModelInfo(id="openrouter/auto", name="Auto Router", provider="openrouter"),
        ]

        models = ModelManager(api_key="or-key").list_models()

        assert [m.id for m in models] == ["openai/gpt-6-sol"]


class TestNumbersFromTheEnvironment:
    """A bad number in a setting gives a warning and the default, not a dead server."""

    @pytest.mark.parametrize("bad", ["abc", "10min", "0", "-5", "inf", "nan"])
    def test_invalid_timeout_falls_back_to_ten_minutes(self, bad, caplog):
        with patch.dict("os.environ", {"ETZAH_TIMEOUT": bad}, clear=True):
            manager = ModelManager(api_key="or-key")

        assert manager.timeout == 600.0
        assert manager.cli_timeout == 600.0
        assert "Invalid ETZAH_TIMEOUT" in caplog.text

    @pytest.mark.parametrize("empty", ["", "   "])
    def test_empty_timeout_is_unset(self, empty, caplog):
        with patch.dict("os.environ", {"ETZAH_TIMEOUT": empty}, clear=True):
            manager = ModelManager(api_key="or-key")

        assert manager.timeout == 600.0
        assert "Invalid" not in caplog.text

    def test_timeout_is_read_in_milliseconds(self):
        with patch.dict("os.environ", {"ETZAH_TIMEOUT": " 90000 "}, clear=True):
            assert ModelManager(api_key="or-key").timeout == 90.0

    @pytest.mark.parametrize(
        "raw, expected, warned",
        [
            ("120", 120.0, False),
            ("0", 0.0, False),  # no caching is a fair choice
            ("", 3600.0, False),
            ("soon", 3600.0, True),
            ("-1", 3600.0, True),
            ("inf", 3600.0, True),
            ("nan", 3600.0, True),
        ],
    )
    def test_cache_ttl_everywhere_it_is_read(self, raw, expected, warned, caplog):
        from etzah.discovery.model_cache import ModelCache
        from etzah.providers.openrouter import OpenRouterProvider
        from etzah.providers.zai import ZaiCodingProvider

        with patch.dict("os.environ", {"ETZAH_CACHE_TTL": raw}, clear=True):
            read = [
                OpenRouterProvider(api_key="or-key").cache_ttl,
                ZaiCodingProvider(api_key="zai-key").cache_ttl,
                # the cache reads the setting only when it is given no TTL of its own
                ModelCache(api_key="or-key", ttl_seconds=0).ttl_seconds,
            ]

        assert read == [expected] * 3
        assert ("Invalid ETZAH_CACHE_TTL" in caplog.text) is warned
