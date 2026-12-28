"""Tests for OpenRouter LLM provider."""

from unittest.mock import Mock, patch

import httpx
import openai
import pytest

from etzah.providers.base import (
    AuthenticationError,
    LLMProviderError,
    LLMResponse,
    ModelInfo,
    ModelNotFoundError,
    ProviderTimeoutError,
    RateLimitError,
)
from etzah.providers.openrouter import (
    OPENROUTER_BASE_URL,
    OPENROUTER_RETRY_DELAY_SECONDS,
    OpenRouterProvider,
)


class FakeAPIError(Exception):
    """Stands in for the OpenAI SDK's APIStatusError, which carries status_code."""

    def __init__(self, message: str, status_code=None):
        super().__init__(message)
        self.status_code = status_code


@pytest.fixture(autouse=True)
def no_retry_delay():
    """Keep the pause before a retry out of the test run."""
    with patch("etzah.providers.openrouter.time.sleep") as sleep:
        yield sleep


class TestModelInfo:
    """Tests for ModelInfo dataclass."""

    def test_from_openrouter_basic(self):
        """Test creating ModelInfo from OpenRouter API response."""
        data = {
            "id": "google/gemini-3-pro-preview",
            "name": "Gemini 2.5 Pro",
            "context_length": 1000000,
            "pricing": {"prompt": 0.001, "completion": 0.002},
        }
        info = ModelInfo.from_openrouter(data)

        assert info.id == "google/gemini-3-pro-preview"
        assert info.name == "Gemini 2.5 Pro"
        assert info.provider == "google"
        assert info.context_length == 1000000
        assert info.pricing == {"prompt": 0.001, "completion": 0.002}
        assert info.is_free is False

    def test_from_openrouter_alias_provider_drops_tilde(self):
        """Test a floating alias reports its vendor, so provider filters include it."""
        info = ModelInfo.from_openrouter({"id": "~z-ai/glm-latest", "name": "GLM Latest"})

        assert info.provider == "z-ai"

    def test_from_openrouter_free_model(self):
        """Test detecting free tier models."""
        data = {
            "id": "google/gemini-2.5-flash:free",
            "name": "Gemini 2.5 Flash (free)",
        }
        info = ModelInfo.from_openrouter(data)

        assert info.is_free is True
        assert info.provider == "google"

    def test_from_openrouter_with_vision(self):
        """Test detecting vision capability."""
        data = {
            "id": "openai/gpt-4-vision",
            "name": "GPT-4 Vision",
            "architecture": {"modality": "text+image->text"},
        }
        info = ModelInfo.from_openrouter(data)

        assert "vision" in info.capabilities

    def test_from_openrouter_with_code(self):
        """Test detecting code capability from description."""
        data = {
            "id": "anthropic/claude-3-opus",
            "name": "Claude 3 Opus",
            "description": "Advanced reasoning and code generation",
        }
        info = ModelInfo.from_openrouter(data)

        assert "code" in info.capabilities

    def test_from_openrouter_no_provider_slash(self):
        """Test handling model ID without provider prefix."""
        data = {
            "id": "standalone-model",
            "name": "Standalone Model",
        }
        info = ModelInfo.from_openrouter(data)

        assert info.provider == "unknown"


class TestOpenRouterProviderInit:
    """Tests for OpenRouterProvider initialization."""

    def test_init_with_api_key(self):
        """Test initialization with explicit API key."""
        provider = OpenRouterProvider(api_key="test-key")

        assert provider.api_key == "test-key"
        assert provider.default_model == "~openai/gpt-sol-latest"
        assert provider.timeout == 600.0
        assert provider.name == "openrouter"

    def test_init_with_custom_model(self):
        """Test initialization with custom default model."""
        provider = OpenRouterProvider(
            api_key="test-key",
            default_model="anthropic/claude-3-opus",
        )

        assert provider.default_model == "anthropic/claude-3-opus"

    def test_init_with_custom_timeout(self):
        """Test initialization with custom timeout."""
        provider = OpenRouterProvider(
            api_key="test-key",
            timeout=120.0,
        )

        assert provider.timeout == 120.0

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "env-key"})
    def test_init_from_env(self):
        """Test initialization from environment variable."""
        provider = OpenRouterProvider()

        assert provider.api_key == "env-key"

    def test_is_available_with_key(self):
        """Test is_available returns True when API key is set."""
        provider = OpenRouterProvider(api_key="test-key")

        assert provider.is_available() is True

    def test_is_available_without_key(self):
        """Test is_available returns False when API key is not set."""
        provider = OpenRouterProvider(api_key=None)
        provider.api_key = None  # Ensure no env var fallback

        assert provider.is_available() is False


class TestOpenRouterProviderClient:
    """Tests for OpenRouter client initialization."""

    def test_client_lazy_initialization(self):
        """Test that client is lazily initialized."""
        provider = OpenRouterProvider(api_key="test-key")

        assert provider._client is None

    @patch("etzah.providers.openrouter.OpenAI")
    def test_client_created_on_access(self, mock_openai):
        """Test that client is created on first access."""
        provider = OpenRouterProvider(api_key="test-key")
        _ = provider.client

        mock_openai.assert_called_once()
        call_kwargs = mock_openai.call_args[1]
        assert call_kwargs["base_url"] == OPENROUTER_BASE_URL
        assert call_kwargs["api_key"] == "test-key"
        assert call_kwargs["timeout"] == 600.0

    def test_client_raises_auth_error_without_key(self):
        """Test that accessing client without API key raises AuthenticationError."""
        provider = OpenRouterProvider(api_key=None)
        provider.api_key = None

        with pytest.raises(AuthenticationError) as exc_info:
            _ = provider.client

        assert "API key not configured" in str(exc_info.value)
        assert exc_info.value.provider == "openrouter"


class TestOpenRouterProviderGenerate:
    """Tests for OpenRouterProvider.generate()."""

    @pytest.fixture
    def provider(self):
        """Create a provider with mocked client."""
        provider = OpenRouterProvider(api_key="test-key")
        return provider

    @pytest.fixture
    def mock_completion(self):
        """Create a mock completion response."""
        mock = Mock()
        mock.id = "chatcmpl-123"
        mock.created = 1700000000
        mock.model = None  # the served model; tests that need one set it
        mock.choices = [Mock(message=Mock(content="Test response"))]
        mock.usage = Mock(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        )
        return mock

    @patch("etzah.providers.openrouter.OpenAI")
    def test_generate_success(self, mock_openai_class, mock_completion):
        """Test successful generation."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai_class.return_value = mock_client

        provider = OpenRouterProvider(api_key="test-key")
        response = provider.generate("Hello")

        assert isinstance(response, LLMResponse)
        assert response.content == "Test response"
        assert response.model == "~openai/gpt-sol-latest"
        assert response.usage == {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        }
        assert response.metadata["id"] == "chatcmpl-123"

    @patch("etzah.providers.openrouter.OpenAI")
    def test_generate_reports_model_an_alias_resolved_to(self, mock_openai_class, mock_completion):
        """Test the response names the model OpenRouter served, not the alias requested."""
        mock_completion.model = "openai/gpt-6-sol"
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai_class.return_value = mock_client

        provider = OpenRouterProvider(api_key="test-key")
        response = provider.generate("Hello", model="~openai/gpt-sol-latest")

        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]["model"] == "~openai/gpt-sol-latest"
        assert response.model == "openai/gpt-6-sol"

    @patch("etzah.providers.openrouter.OpenAI")
    def test_generate_with_custom_model(self, mock_openai_class, mock_completion):
        """Test generation with custom model override."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai_class.return_value = mock_client

        provider = OpenRouterProvider(api_key="test-key")
        response = provider.generate("Hello", model="anthropic/claude-3-opus")

        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]["model"] == "anthropic/claude-3-opus"
        assert response.model == "anthropic/claude-3-opus"

    @patch("etzah.providers.openrouter.OpenAI")
    def test_generate_with_parameters(self, mock_openai_class, mock_completion):
        """Test generation with custom parameters."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai_class.return_value = mock_client

        provider = OpenRouterProvider(api_key="test-key")
        provider.generate(
            "Hello",
            temperature=0.5,
            max_tokens=100,
        )

        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]["temperature"] == 0.5
        assert call_args[1]["max_tokens"] == 100

    @patch("etzah.providers.openrouter.OpenAI")
    def test_generate_forwards_extra_body_provider_pin(self, mock_openai_class, mock_completion):
        """Test private_only provider pin extra_body reaches chat.completions.create verbatim."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_completion
        mock_openai_class.return_value = mock_client

        provider = OpenRouterProvider(api_key="test-key")
        pin = {
            "provider": {
                "only": ["mistral"],
                "allow_fallbacks": False,
                "data_collection": "deny",
            }
        }
        provider.generate("Hello", model="~z-ai/glm-latest", extra_body=pin)

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["extra_body"] == pin

    @patch("etzah.providers.openrouter.OpenAI")
    def test_generate_rate_limit_error(self, mock_openai_class):
        """Test rate limit error handling."""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = FakeAPIError(
            "Error code: 429 - Rate limit exceeded", 429
        )
        mock_openai_class.return_value = mock_client

        provider = OpenRouterProvider(api_key="test-key")

        with pytest.raises(RateLimitError) as exc_info:
            provider.generate("Hello")

        assert exc_info.value.is_retryable is True
        assert exc_info.value.provider == "openrouter"

    @patch("etzah.providers.openrouter.OpenAI")
    def test_generate_auth_error(self, mock_openai_class):
        """Test authentication error handling."""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = FakeAPIError(
            "Error code: 401 - Invalid API key", 401
        )
        mock_openai_class.return_value = mock_client

        provider = OpenRouterProvider(api_key="test-key")

        with pytest.raises(AuthenticationError) as exc_info:
            provider.generate("Hello")

        assert exc_info.value.is_retryable is False
        assert exc_info.value.provider == "openrouter"

    @patch("etzah.providers.openrouter.OpenAI")
    def test_generate_model_not_found_error(self, mock_openai_class):
        """Test model not found error handling."""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = FakeAPIError(
            "Error code: 404 - Model not found", 404
        )
        mock_openai_class.return_value = mock_client

        provider = OpenRouterProvider(api_key="test-key")

        with pytest.raises(ModelNotFoundError) as exc_info:
            provider.generate("Hello", model="nonexistent/model")

        assert exc_info.value.is_retryable is False
        assert exc_info.value.model == "nonexistent/model"

    @patch("etzah.providers.openrouter.OpenAI")
    def test_generate_timeout_error_is_a_timeout(self, mock_openai_class):
        """Test timeout errors are told apart, and not marked as retryable."""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("Connection timeout")
        mock_openai_class.return_value = mock_client

        provider = OpenRouterProvider(api_key="test-key")

        with pytest.raises(ProviderTimeoutError) as exc_info:
            provider.generate("Hello")

        assert exc_info.value.is_retryable is False

    def test_missing_key_stays_an_auth_error(self, monkeypatch):
        """Test our own AuthenticationError isn't re-wrapped as a generic error."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        with pytest.raises(AuthenticationError):
            OpenRouterProvider(api_key=None).generate("Hello")

    @patch("etzah.providers.openrouter.OpenAI")
    def test_sdk_timeout_message_is_a_timeout(self, mock_openai_class):
        """Test the SDK's "Request timed out." message counts as a timeout."""
        mock_openai_class.return_value.chat.completions.create.side_effect = FakeAPIError(
            "Request timed out."
        )

        with pytest.raises(ProviderTimeoutError) as exc_info:
            OpenRouterProvider(api_key="test-key").generate("Hello")

        assert exc_info.value.is_retryable is False

    @patch("etzah.providers.openrouter.OpenAI")
    def test_words_in_a_400_message_do_not_pick_the_error_class(self, mock_openai_class):
        """Test a 400 whose text mentions "moderate" or "not found" stays a plain error."""
        mock_openai_class.return_value.chat.completions.create.side_effect = FakeAPIError(
            "Error code: 400 - moderate the prompt; tool not found in request", 400
        )

        with pytest.raises(LLMProviderError) as exc_info:
            OpenRouterProvider(api_key="test-key").generate("Hello")

        assert type(exc_info.value) is LLMProviderError
        assert exc_info.value.is_retryable is False

    @patch("etzah.providers.openrouter.OpenAI")
    def test_sdk_does_no_retries_of_its_own(self, mock_openai_class):
        """Test the SDK's default of two retries, timeouts included, is switched off."""
        _ = OpenRouterProvider(api_key="test-key").client

        assert mock_openai_class.call_args[1]["max_retries"] == 0

    @pytest.mark.parametrize(
        "error",
        [
            FakeAPIError("Error code: 502 - bad gateway", 502),
            FakeAPIError("Error code: 429 - rate limited", 429),
            openai.APIConnectionError(request=Mock(headers={})),
        ],
    )
    @patch("etzah.providers.openrouter.OpenAI")
    def test_transient_error_is_retried_once(
        self, mock_openai_class, mock_completion, no_retry_delay, error
    ):
        """Test one retry, after a pause, for an error that is not a timeout."""
        create = mock_openai_class.return_value.chat.completions.create
        create.side_effect = [error, mock_completion]

        response = OpenRouterProvider(api_key="test-key").generate("Hello")

        assert response.content == "Test response"
        assert create.call_count == 2
        no_retry_delay.assert_called_once_with(OPENROUTER_RETRY_DELAY_SECONDS)

    @patch("etzah.providers.openrouter.OpenAI")
    def test_a_second_transient_error_is_raised(self, mock_openai_class):
        """Test the retry happens once, not until it works."""
        create = mock_openai_class.return_value.chat.completions.create
        create.side_effect = FakeAPIError("Error code: 503 - overloaded", 503)

        with pytest.raises(LLMProviderError):
            OpenRouterProvider(api_key="test-key").generate("Hello")

        assert create.call_count == 2

    @pytest.mark.parametrize(
        "error",
        [
            openai.APITimeoutError(request=Mock(headers={})),
            FakeAPIError("Request timed out."),
            FakeAPIError("Error code: 504 - upstream timed out", 504),
        ],
    )
    @patch("etzah.providers.openrouter.OpenAI")
    def test_timeout_is_never_retried(self, mock_openai_class, no_retry_delay, error):
        """Test a timed-out call, which may already be billed, is not sent again."""
        create = mock_openai_class.return_value.chat.completions.create
        create.side_effect = error

        with pytest.raises(ProviderTimeoutError) as exc_info:
            OpenRouterProvider(api_key="test-key").generate("Hello")

        assert create.call_count == 1
        assert exc_info.value.is_retryable is False
        no_retry_delay.assert_not_called()

    @pytest.mark.parametrize("status", [400, 401, 403, 404])
    @patch("etzah.providers.openrouter.OpenAI")
    def test_request_errors_are_not_retried(self, mock_openai_class, status):
        """Test an error a second attempt cannot fix is raised at once."""
        create = mock_openai_class.return_value.chat.completions.create
        create.side_effect = FakeAPIError(f"Error code: {status}", status)

        with pytest.raises(LLMProviderError):
            OpenRouterProvider(api_key="test-key").generate("Hello")

        assert create.call_count == 1

    @pytest.mark.parametrize("content", [None, "", "  \n\t "])
    @patch("etzah.providers.openrouter.OpenAI")
    def test_empty_reply_is_an_error(self, mock_openai_class, content):
        """Test a reply with no text is a failure, never an empty success."""
        mock_completion = Mock()
        mock_completion.id = "chatcmpl-123"
        mock_completion.created = 1700000000
        mock_completion.choices = [Mock(message=Mock(content=content), finish_reason="stop")]
        mock_completion.usage = None
        mock_openai_class.return_value.chat.completions.create.return_value = mock_completion

        with pytest.raises(LLMProviderError, match="empty reply") as exc_info:
            OpenRouterProvider(api_key="test-key").generate("Hello")

        assert exc_info.value.provider == "openrouter"
        assert exc_info.value.is_retryable is False

    @patch("etzah.providers.openrouter.OpenAI")
    def test_empty_reply_cut_off_at_the_limit_says_so(self, mock_openai_class):
        """Test an empty reply that hit the output limit names the limit."""
        mock_completion = Mock(id="chatcmpl-123", created=1700000000, usage=None)
        mock_completion.choices = [Mock(message=Mock(content=None), finish_reason="length")]
        mock_openai_class.return_value.chat.completions.create.return_value = mock_completion

        with pytest.raises(LLMProviderError, match="output limit"):
            OpenRouterProvider(api_key="test-key").generate("Hello")

    @patch("etzah.providers.openrouter.OpenAI")
    def test_reply_without_choices_is_an_error(self, mock_openai_class):
        """Test an error body served with status 200 (no choices) fails clearly."""
        mock_completion = Mock(id="chatcmpl-123", created=1700000000, usage=None, choices=None)
        mock_openai_class.return_value.chat.completions.create.return_value = mock_completion

        with pytest.raises(LLMProviderError, match="no choices"):
            OpenRouterProvider(api_key="test-key").generate("Hello")

    @pytest.mark.parametrize("finish_reason", ["length", "stop"])
    @patch("etzah.providers.openrouter.OpenAI")
    def test_finish_reason_is_carried_out(self, mock_openai_class, mock_completion, finish_reason):
        """Test the caller can tell a reply cut off at the output limit from a whole one."""
        mock_completion.choices = [
            Mock(message=Mock(content="Partial ans"), finish_reason=finish_reason)
        ]
        mock_openai_class.return_value.chat.completions.create.return_value = mock_completion

        response = OpenRouterProvider(api_key="test-key").generate("Hello")

        assert response.content == "Partial ans"
        assert response.finish_reason == finish_reason


class TestOpenRouterProviderListModels:
    """Tests for OpenRouterProvider.list_models()."""

    @pytest.fixture
    def mock_models_response(self):
        """Create a mock models API response."""
        return {
            "data": [
                {
                    "id": "google/gemini-3-pro-preview",
                    "name": "Gemini 2.5 Pro",
                    "context_length": 1000000,
                    "pricing": {"prompt": 0.001, "completion": 0.002},
                },
                {
                    "id": "anthropic/claude-3-opus",
                    "name": "Claude 3 Opus",
                    "context_length": 200000,
                    "pricing": {"prompt": 0.015, "completion": 0.075},
                },
            ]
        }

    @patch("etzah.providers.openrouter.httpx.get")
    def test_list_models_success(self, mock_get, mock_models_response):
        """Test successful model listing."""
        mock_response = Mock()
        mock_response.json.return_value = mock_models_response
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response

        provider = OpenRouterProvider(api_key="test-key")
        models = provider.list_models()

        assert len(models) == 2
        assert models[0].id == "google/gemini-3-pro-preview"
        assert models[1].id == "anthropic/claude-3-opus"

    @patch("etzah.providers.openrouter.httpx.get")
    def test_list_models_caching(self, mock_get, mock_models_response):
        """Test that models are cached after first fetch."""
        mock_response = Mock()
        mock_response.json.return_value = mock_models_response
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response

        provider = OpenRouterProvider(api_key="test-key")

        # First call should fetch
        models1 = provider.list_models()
        # Second call should use cache
        models2 = provider.list_models()

        assert mock_get.call_count == 1
        assert models1 == models2

    @patch("etzah.providers.openrouter.httpx.get")
    def test_list_models_force_refresh(self, mock_get, mock_models_response):
        """Test force_refresh bypasses cache."""
        mock_response = Mock()
        mock_response.json.return_value = mock_models_response
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response

        provider = OpenRouterProvider(api_key="test-key")

        # First call
        provider.list_models()
        # Force refresh
        provider.list_models(force_refresh=True)

        assert mock_get.call_count == 2

    @patch("etzah.providers.openrouter.httpx.get")
    def test_list_models_error_without_cache_raises(self, mock_get):
        """Test a failed first fetch is an error, not an empty catalog."""
        mock_get.side_effect = httpx.HTTPError("Connection failed")

        provider = OpenRouterProvider(api_key="test-key")
        with pytest.raises(LLMProviderError, match="Could not fetch the OpenRouter model list"):
            provider.list_models()

    @patch("etzah.providers.openrouter.time.time")
    @patch("etzah.providers.openrouter.httpx.get")
    def test_list_models_refreshes_after_ttl(self, mock_get, mock_time, mock_models_response):
        """Test the list is refetched once the cache TTL has passed."""
        mock_get.return_value = Mock(json=Mock(return_value=mock_models_response))
        provider = OpenRouterProvider(api_key="test-key", cache_ttl=100)

        mock_time.return_value = 1000.0
        provider.list_models()
        mock_time.return_value = 1099.0
        provider.list_models()
        assert mock_get.call_count == 1

        mock_time.return_value = 1101.0
        provider.list_models()
        assert mock_get.call_count == 2

    @patch("etzah.providers.openrouter.time.time")
    @patch("etzah.providers.openrouter.httpx.get")
    def test_failed_refresh_serves_old_list_and_backs_off(
        self, mock_get, mock_time, mock_models_response
    ):
        """Test a failed refresh keeps the old list and waits before trying again."""
        mock_get.return_value = Mock(json=Mock(return_value=mock_models_response))
        provider = OpenRouterProvider(api_key="test-key", cache_ttl=100)
        mock_time.return_value = 1000.0
        first = provider.list_models()

        mock_get.side_effect = httpx.HTTPError("Connection failed")
        mock_time.return_value = 1200.0
        assert provider.list_models() == first
        mock_time.return_value = 1300.0
        assert provider.list_models() == first
        assert mock_get.call_count == 2

    @patch("etzah.providers.openrouter.httpx.get")
    def test_list_models_error_returns_cached(self, mock_get, mock_models_response):
        """Test that errors return cached data when available."""
        mock_response = Mock()
        mock_response.json.return_value = mock_models_response
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response

        provider = OpenRouterProvider(api_key="test-key")

        # First call populates cache
        models1 = provider.list_models()

        # Make next call fail
        mock_get.side_effect = httpx.HTTPError("Connection failed")

        # Force refresh should fail but return cached data
        models2 = provider.list_models(force_refresh=True)

        assert len(models2) == 2
        assert models1 == models2


class TestOpenRouterProviderGetModelInfo:
    """Tests for OpenRouterProvider.get_model_info()."""

    @patch("etzah.providers.openrouter.httpx.get")
    def test_get_model_info_found(self, mock_get):
        """Test getting info for an existing model."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "data": [
                {"id": "google/gemini-3-pro-preview", "name": "Gemini 2.5 Pro"},
                {"id": "anthropic/claude-3-opus", "name": "Claude 3 Opus"},
            ]
        }
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response

        provider = OpenRouterProvider(api_key="test-key")
        info = provider.get_model_info("google/gemini-3-pro-preview")

        assert info is not None
        assert info.id == "google/gemini-3-pro-preview"
        assert info.name == "Gemini 2.5 Pro"

    @patch("etzah.providers.openrouter.httpx.get")
    def test_get_model_info_with_list_unavailable_is_none(self, mock_get):
        """Test a lookup while the model list can't be fetched returns None, not an error."""
        mock_get.side_effect = httpx.HTTPError("Connection failed")

        provider = OpenRouterProvider(api_key="test-key")
        assert provider.get_model_info("openai/gpt-6-sol") is None

    @patch("etzah.providers.openrouter.httpx.get")
    def test_get_model_info_not_found(self, mock_get):
        """Test getting info for a non-existent model."""
        mock_response = Mock()
        mock_response.json.return_value = {"data": []}
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response

        provider = OpenRouterProvider(api_key="test-key")
        info = provider.get_model_info("nonexistent/model")

        assert info is None


OPENAI_ENV = {
    "OPENAI_ORG_ID": "org-from-env",
    "OPENAI_PROJECT_ID": "proj-from-env",
    "OPENAI_CUSTOM_HEADERS": "X-From-Env: yes",
    "OPENAI_ADMIN_KEY": "admin-from-env",
}


def _headers_set_on(client) -> dict[str, str]:
    """The headers the SDK client adds to every request, read off the client.

    Nothing is sent. The SDK lists a header it will leave out with an Omit value.
    """
    return {
        name.lower(): value
        for name, value in client.default_headers.items()
        if not isinstance(value, openai.Omit)
    }


def test_client_carries_nothing_taken_from_openai_variables(monkeypatch):
    """The real SDK client: no header, organization or second key from OPENAI_* variables.

    Passing organization=None and project=None alone leaves all of them in
    (the SDK reads the environment for an argument that is None).
    """
    import os

    for name, value in OPENAI_ENV.items():
        monkeypatch.setenv(name, value)

    client = OpenRouterProvider(api_key="test-key").client
    sent = _headers_set_on(client)

    assert "openai-organization" not in sent
    assert "openai-project" not in sent
    assert "x-from-env" not in sent
    assert not [value for value in sent.values() if "from-env" in value]
    assert client.organization is None
    assert client.project is None
    assert getattr(client, "admin_api_key", None) is None
    assert client.api_key == "test-key"
    # The variables are the user's: they are back once the client is built
    assert {name: os.environ.get(name) for name in OPENAI_ENV} == OPENAI_ENV


def test_app_attribution_headers_are_kept():
    """OpenRouter attributes traffic to the app by these two headers."""
    sent = _headers_set_on(OpenRouterProvider(api_key="test-key").client)

    assert sent["x-title"] == "etzah-mcp-server"
    assert sent["http-referer"] == "https://github.com/lbds137/etzah-mcp-server"


@pytest.mark.parametrize(
    "architecture, vision",
    [
        ({"modality": "text+image->text"}, True),
        ({"modality": "text+image+file->text"}, True),
        ({"modality": "text+image+file+audio+video->text"}, True),
        ({"input_modalities": ["text", "image", "file"], "modality": "text->text"}, True),
        ({"input_modalities": ["text"], "modality": "text+image->text"}, False),
        ({"modality": "text->text"}, False),
        ({"modality": "text->text+image"}, False),  # it draws images; it does not read them
        ({"modality": None}, False),
        ({}, False),
        (None, False),
    ],
)
def test_vision_tag_follows_what_the_model_accepts(architecture, vision):
    """Most vision models also take files, so the exact-string match missed them."""
    info = ModelInfo.from_openrouter({"id": "somevendor/model-a", "architecture": architecture})

    assert ("vision" in info.capabilities) is vision


@pytest.mark.parametrize("status", [400, 502])
@patch("etzah.providers.openrouter.OpenAI")
def test_the_word_timeout_in_another_error_is_no_timeout(mock_openai_class, status):
    """A 400 about a "timeout" parameter is a bad request, not a call that ran too long."""
    mock_openai_class.return_value.chat.completions.create.side_effect = FakeAPIError(
        f"Error code: {status} - invalid parameter: timeout", status
    )

    with pytest.raises(LLMProviderError) as exc_info:
        OpenRouterProvider(api_key="test-key").generate("Hello")

    assert type(exc_info.value) is LLMProviderError


def test_clients_built_at_the_same_moment_see_no_openai_variables(monkeypatch):
    """One thread putting the variables back must not expose them to another's build."""
    import os
    import threading

    for name, value in OPENAI_ENV.items():
        monkeypatch.setenv(name, value)
    first_inside, second_inside, let_first_go = (threading.Event() for _ in range(3))
    seen: list[set[str]] = []

    def build(**_):
        if not first_inside.is_set():
            first_inside.set()
            let_first_go.wait(5)
        else:
            second_inside.set()
        seen.append(OPENAI_ENV.keys() & os.environ.keys())
        return Mock()

    monkeypatch.setattr("etzah.providers.openrouter.OpenAI", build)
    threads = [
        threading.Thread(target=lambda: OpenRouterProvider(api_key="test-key").client)
        for _ in range(2)
    ]
    threads[0].start()
    assert first_inside.wait(5)
    threads[1].start()
    overlapped = second_inside.wait(1)  # long enough for a slow machine
    let_first_go.set()
    for thread in threads:
        thread.join(5)

    assert not overlapped
    assert seen == [set(), set()]
    assert {name: os.environ.get(name) for name in OPENAI_ENV} == OPENAI_ENV


@pytest.mark.parametrize(
    "status, text",
    [(502, "upstream timed out"), (503, "Timeout"), (504, "no detail"), (524, "no detail")],
)
@patch("etzah.providers.openrouter.OpenAI")
def test_a_5xx_that_stands_for_a_timeout_is_not_sent_again(mock_openai_class, status, text):
    """The call may have run, and been billed, before the gateway gave up on it."""
    create = mock_openai_class.return_value.chat.completions.create
    create.side_effect = FakeAPIError(f"Error code: {status} - {text}", status)

    with pytest.raises(LLMProviderError):
        OpenRouterProvider(api_key="test-key").generate("Hello")

    assert create.call_count == 1
