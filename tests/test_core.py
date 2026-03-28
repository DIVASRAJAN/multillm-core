from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from multillm import LLMResponse, create_client
from multillm.exceptions import ProviderNotFoundError, SDKNotInstalledError


def test_factory_invalid_provider():
    with pytest.raises(ProviderNotFoundError):
        create_client("invalid-provider")


@patch("multillm.providers.openai.OpenAIClient.__init__", return_value=None)
def test_factory_openai_creation(mock_init):
    client = create_client("openai", api_key="test")
    assert client is not None


@pytest.mark.asyncio
async def test_openai_generate_mock():
    with patch("openai.AsyncOpenAI") as mock_openai:
        from multillm.providers.openai import OpenAIClient

        # Mocking the nested response structure
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "Hehe"
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 5
        mock_response.usage.total_tokens = 15

        mock_instance = mock_openai.return_value
        mock_instance.chat.completions.create = AsyncMock(return_value=mock_response)

        client = OpenAIClient(api_key="test")
        response = await client.generate(model="gpt-4", prompt="test")

        assert isinstance(response, LLMResponse)
        assert response.text == "Hehe"
        assert response.provider == "openai"
        assert response.usage.input_tokens == 10


@pytest.mark.asyncio
async def test_anthropic_generate_mock():
    with patch("anthropic.AsyncAnthropic") as mock_anthropic:
        from multillm.providers.anthropic import AnthropicClient

        mock_response = MagicMock()
        mock_content = MagicMock()
        mock_content.text = "Hello from Claude"
        mock_response.content = [mock_content]
        mock_response.usage.input_tokens = 20
        mock_response.usage.output_tokens = 10

        mock_instance = mock_anthropic.return_value
        mock_instance.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        response = await client.generate(model="claude-3", prompt="test")

        assert response.text == "Hello from Claude"
        assert response.provider == "anthropic"


def test_sdk_not_installed():
    from multillm.providers.openai import OpenAIClient

    with patch("openai.AsyncOpenAI", side_effect=ImportError):
        with pytest.raises(SDKNotInstalledError):
            OpenAIClient(api_key="test")


@pytest.mark.asyncio
async def test_gemini_generate_mock():
    with patch("google.genai.Client") as mock_client_cls:
        from multillm.providers.gemini import GeminiClient

        mock_response = MagicMock()
        mock_response.text = "Hello from Gemini"
        mock_response.usage_metadata.prompt_token_count = 10
        mock_response.usage_metadata.candidates_token_count = 5
        mock_response.usage_metadata.total_token_count = 15

        mock_client = mock_client_cls.return_value
        # The new SDK structure is client.aio.models.generate_content
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = GeminiClient(api_key="test")
        response = await client.generate(model="gemini-pro", prompt="test")

        assert response.text == "Hello from Gemini"
        assert response.provider == "gemini"
        assert response.usage.input_tokens == 10
        assert response.usage.output_tokens == 5
        assert response.usage.total_tokens == 15
