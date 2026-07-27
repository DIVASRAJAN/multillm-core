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
        response = await client.async_generate(model="gpt-4", prompt="test")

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
        mock_content.type = "text"
        mock_content.text = "Hello from Claude"
        mock_response.content = [mock_content]
        mock_response.usage.input_tokens = 20
        mock_response.usage.output_tokens = 10

        mock_instance = mock_anthropic.return_value
        mock_instance.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        response = await client.async_generate(model="claude-3", prompt="test")

        assert response.text == "Hello from Claude"
        assert response.provider == "anthropic"


@pytest.mark.asyncio
async def test_anthropic_generate_with_image_mock():
    with patch("anthropic.AsyncAnthropic") as mock_anthropic:
        from multillm.providers.anthropic import AnthropicClient

        mock_response = MagicMock()
        mock_content = MagicMock()
        mock_content.type = "text"
        mock_content.text = "I see an image in Claude"
        mock_response.content = [mock_content]
        mock_response.usage.input_tokens = 60
        mock_response.usage.output_tokens = 30

        mock_instance = mock_anthropic.return_value
        mock_instance.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        # Mock internal helper
        with patch.object(client, "_prepare_image_content", return_value=[]):
            response = await client.async_generate_with_image(
                model="claude-3-opus",
                prompt="describe this image",
                image_input="https://example.com/image.jpg"
            )

        assert response.text == "I see an image in Claude"
        assert response.provider == "anthropic"
        assert response.usage.input_tokens == 60



def test_gemini_normalize_kwargs():
    with patch("google.genai.Client"):
        from multillm.providers.gemini import GeminiClient

        client = GeminiClient(api_key="test")

        # common generation params move into config= with SDK names
        normalized = client._normalize_kwargs({"temperature": 0.7, "max_tokens": 100})
        assert normalized == {
            "config": {"temperature": 0.7, "max_output_tokens": 100}
        }

        # an explicit config= disables the translation
        explicit = {"config": {"temperature": 0.1}, "temperature": 0.9}
        assert client._normalize_kwargs(dict(explicit)) == explicit


def test_sdk_not_installed():
    from multillm.providers.openai import OpenAIClient

    # Setting a sys.modules entry to None makes `import openai` raise ImportError
    with patch.dict("sys.modules", {"openai": None}):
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
        response = await client.async_generate(model="gemini-pro", prompt="test")

        assert response.text == "Hello from Gemini"
        assert response.provider == "gemini"
        assert response.usage.input_tokens == 10
        assert response.usage.output_tokens == 5
        assert response.usage.total_tokens == 15



def test_openai_generate_sync_mock():
    with patch("openai.OpenAI") as mock_openai, patch("openai.AsyncOpenAI"):
        from multillm.providers.openai import OpenAIClient

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "Sync Hehe"
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 5
        mock_response.usage.total_tokens = 15

        mock_instance = mock_openai.return_value
        mock_instance.chat.completions.create = MagicMock(return_value=mock_response)

        client = OpenAIClient(api_key="test")
        response = client.generate(model="gpt-4", prompt="test")

        assert isinstance(response, LLMResponse)
        assert response.text == "Sync Hehe"
        assert response.usage.input_tokens == 10


@pytest.mark.asyncio
async def test_gemini_generate_with_image_mock():
    with patch("google.genai.Client") as mock_client_cls:
        from multillm.providers.gemini import GeminiClient

        mock_response = MagicMock()
        mock_response.text = "I see an image"
        mock_response.usage_metadata.prompt_token_count = 50
        mock_response.usage_metadata.candidates_token_count = 20

        mock_client = mock_client_cls.return_value
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = GeminiClient(api_key="test")
        # Mocking the internal helper to avoid network/file access
        with patch.object(
            client, "_async_prepare_image_part", new=AsyncMock(return_value=MagicMock())
        ):
            response = await client.async_generate_with_image(
                model="gemini-pro-vision",
                prompt="what is in this image?",
                image_input="https://example.com/image.jpg"
            )

        assert response.text == "I see an image"
        assert response.provider == "gemini"
        assert response.usage.input_tokens == 50


@pytest.mark.asyncio
async def test_mistral_generate_mock():
    # Mock the missing mistralai module and its submodules
    mock_mistral_mod = MagicMock()
    mock_models_mod = MagicMock()
    mocked_modules = {
        "mistralai": mock_mistral_mod,
        "mistralai.client": mock_mistral_mod,
        "mistralai.models": mock_models_mod,
    }
    with patch.dict("sys.modules", mocked_modules):
        from multillm.providers.mistral import MistralClient

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "Hello from Mistral"
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 12
        mock_response.usage.completion_tokens = 8
        mock_response.usage.total_tokens = 20

        # The Mistral class is imported from mistralai.client
        mock_mistral_cls = mock_mistral_mod.Mistral
        mock_instance = mock_mistral_cls.return_value
        mock_instance.chat.complete_async = AsyncMock(return_value=mock_response)

        client = MistralClient(api_key="test")
        response = await client.async_generate(model="mistral-large", prompt="test")

        assert response.text == "Hello from Mistral"
        assert response.provider == "mistral"
        assert response.usage.input_tokens == 12


@pytest.mark.asyncio
async def test_mistral_generate_with_image_mock():
    # Mock the missing mistralai module and its submodules
    mock_mistral_mod = MagicMock()
    mock_models_mod = MagicMock()
    mocked_modules = {
        "mistralai": mock_mistral_mod,
        "mistralai.client": mock_mistral_mod,
        "mistralai.models": mock_models_mod,
    }
    with patch.dict("sys.modules", mocked_modules):
        from multillm.providers.mistral import MistralClient

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "I see a Pixtral image"
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_response.usage.total_tokens = 150

        # The Mistral class is imported from mistralai.client
        mock_mistral_cls = mock_mistral_mod.Mistral
        mock_instance = mock_mistral_cls.return_value
        mock_instance.chat.complete_async = AsyncMock(return_value=mock_response)

        client = MistralClient(api_key="test")
        with patch.object(client, "_prepare_image_content", return_value=[]):
            response = await client.async_generate_with_image(
                model="pixtral-12b",
                prompt="what is this?",
                image_input="https://example.com/image.jpg"
            )

        assert response.text == "I see a Pixtral image"
        assert response.provider == "mistral"
        assert response.usage.input_tokens == 100
