from unittest.mock import AsyncMock, MagicMock, patch

import pytest


async def _agen(items):
    for item in items:
        yield item


def _delta_chunk(text):
    chunk = MagicMock()
    choice = MagicMock()
    choice.delta.content = text
    chunk.choices = [choice]
    return chunk


@pytest.mark.asyncio
async def test_openai_stream():
    with patch("openai.AsyncOpenAI") as mock_openai:
        from multillm.providers.openai import OpenAIClient

        chunks = [_delta_chunk("Hel"), _delta_chunk("lo"), _delta_chunk(None)]
        mock_instance = mock_openai.return_value
        mock_instance.chat.completions.create = AsyncMock(return_value=_agen(chunks))

        client = OpenAIClient(api_key="test")
        received = [c async for c in client.async_stream(model="gpt-4", prompt="hi")]

        assert received == ["Hel", "lo"]
        assert mock_instance.chat.completions.create.call_args.kwargs["stream"] is True


@pytest.mark.asyncio
async def test_anthropic_stream():
    with patch("anthropic.AsyncAnthropic") as mock_anthropic:
        from multillm.providers.anthropic import AnthropicClient

        stream_obj = MagicMock()
        stream_obj.text_stream = _agen(["Hel", "lo"])
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=stream_obj)
        context.__aexit__ = AsyncMock(return_value=False)
        mock_instance = mock_anthropic.return_value
        mock_instance.messages.stream = MagicMock(return_value=context)

        client = AnthropicClient(api_key="test")
        received = [
            c async for c in client.async_stream(model="claude-3", prompt="hi")
        ]

        assert received == ["Hel", "lo"]
        # the default max_tokens must be injected
        assert mock_instance.messages.stream.call_args.kwargs["max_tokens"] == 4096


@pytest.mark.asyncio
async def test_gemini_stream():
    with patch("google.genai.Client") as mock_client_cls:
        from multillm.providers.gemini import GeminiClient

        chunk1, chunk2, chunk3 = MagicMock(), MagicMock(), MagicMock()
        chunk1.text, chunk2.text, chunk3.text = "Hel", "lo", None
        mock_client = mock_client_cls.return_value
        mock_client.aio.models.generate_content_stream = AsyncMock(
            return_value=_agen([chunk1, chunk2, chunk3])
        )

        client = GeminiClient(api_key="test")
        received = [
            c async for c in client.async_stream(model="gemini-pro", prompt="hi")
        ]

        assert received == ["Hel", "lo"]


@pytest.mark.asyncio
async def test_mistral_stream():
    mock_mistral_mod = MagicMock()
    mocked_modules = {
        "mistralai": mock_mistral_mod,
        "mistralai.client": mock_mistral_mod,
        "mistralai.models": MagicMock(),
    }
    with patch.dict("sys.modules", mocked_modules):
        from multillm.providers.mistral import MistralClient

        def _event(text):
            event = MagicMock()
            choice = MagicMock()
            choice.delta.content = text
            event.data.choices = [choice]
            return event

        events = [_event("Hel"), _event("lo"), _event(None)]
        mock_instance = mock_mistral_mod.Mistral.return_value
        mock_instance.chat.stream_async = AsyncMock(return_value=_agen(events))

        client = MistralClient(api_key="test")
        received = [
            c
            async for c in client.async_stream(model="mistral-large", prompt="hi")
        ]

        assert received == ["Hel", "lo"]


@pytest.mark.asyncio
async def test_gemini_stream_maps_errors():
    with patch("google.genai.Client") as mock_client_cls:
        from multillm.exceptions import RateLimitError
        from multillm.providers.gemini import GeminiClient

        pytest.importorskip("google.genai")
        from google.genai import errors

        mock_client = mock_client_cls.return_value
        mock_client.aio.models.generate_content_stream = AsyncMock(
            side_effect=errors.APIError(429, {"error": {"message": "slow down"}})
        )

        client = GeminiClient(api_key="test")
        with pytest.raises(RateLimitError):
            async for _ in client.async_stream(model="gemini-pro", prompt="hi"):
                pass
