from collections.abc import AsyncGenerator
from typing import Any, NoReturn, Optional, cast

from ..exceptions import (
    APIError,
    AuthenticationError,
    InvalidRequestError,
    MultiLLMError,
    RateLimitError,
    SDKNotInstalledError,
)
from ..schemas import LLMResponse, TokenUsage
from ._image_utils import encode_image_base64, invalid_image_type_error
from .base import BaseLLMClient


class OpenAIClient(BaseLLMClient):
    """OpenAI provider client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        **kwargs: Any,
    ):
        try:
            import openai
        except ImportError:
            raise SDKNotInstalledError("openai", "openai")

        self._openai = openai
        if timeout is not None:
            kwargs.setdefault("timeout", timeout)
        if max_retries is not None:
            kwargs.setdefault("max_retries", max_retries)
        self._client_kwargs = {"api_key": api_key, **kwargs}
        self._async_client: Optional[Any] = None
        self._sync_client_instance: Optional[Any] = None

    @property
    def _client(self) -> Any:
        if self._async_client is None:
            self._async_client = self._openai.AsyncOpenAI(**self._client_kwargs)
        return self._async_client

    @property
    def _sync_client(self) -> Any:
        if self._sync_client_instance is None:
            self._sync_client_instance = self._openai.OpenAI(**self._client_kwargs)
        return self._sync_client_instance

    def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            response = self._sync_client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], **kwargs
            )
            return self._parse_chat_response(response, model)
        except Exception as e:
            self._handle_error(e)

    async def async_generate(
        self, model: str, prompt: str, **kwargs: Any
    ) -> LLMResponse:
        try:
            response = await self._client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], **kwargs
            )
            return self._parse_chat_response(response, model)
        except Exception as e:
            self._handle_error(e)

    def generate_with_image(
        self,
        model: str,
        prompt: str,
        image_input: str,
        image_type: str = "url",
        **kwargs: Any,
    ) -> LLMResponse:
        """
        Generate a response from the LLM with image input support synchronously.
        """
        try:
            content = self._prepare_image_content(prompt, image_input, image_type)
            response = self._sync_client.chat.completions.create(
                model=model,
                messages=cast(Any, [{"role": "user", "content": content}]),
                **kwargs,
            )
            return self._parse_chat_response(response, model)
        except Exception as e:
            self._handle_error(e)

    async def async_generate_with_image(
        self,
        model: str,
        prompt: str,
        image_input: str,
        image_type: str = "url",
        **kwargs: Any,
    ) -> LLMResponse:
        """
        Generate a response from the LLM with image input support asynchronously.
        """
        try:
            content = self._prepare_image_content(prompt, image_input, image_type)
            response = await self._client.chat.completions.create(
                model=model,
                messages=cast(Any, [{"role": "user", "content": content}]),
                **kwargs,
            )
            return self._parse_chat_response(response, model)
        except Exception as e:
            self._handle_error(e)

    async def async_stream(
        self, model: str, prompt: str, **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        """Stream response text chunks asynchronously."""
        try:
            stream = await self._client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
                **kwargs,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            self._handle_error(e)

    def _prepare_image_content(
        self, prompt: str, image_input: str, image_type: str
    ) -> list[dict[str, Any]]:
        if image_type == "url":
            url = image_input
        elif image_type == "path":
            image_b64, mime_type = encode_image_base64(image_input)
            url = f"data:{mime_type};base64,{image_b64}"
        else:
            raise invalid_image_type_error(image_type)

        return [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": url}},
        ]

    def _parse_chat_response(self, response: Any, model: str) -> LLMResponse:
        choice = response.choices[0]
        text = choice.message.content or ""

        usage = TokenUsage(
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
        )

        return LLMResponse(
            text=text, provider="openai", model=model, usage=usage, raw=response
        )

    def _handle_error(self, e: Exception) -> NoReturn:
        import openai

        if isinstance(e, MultiLLMError):
            raise e
        if isinstance(e, openai.AuthenticationError):
            raise AuthenticationError(str(e))
        if isinstance(e, openai.RateLimitError):
            raise RateLimitError(str(e))
        if isinstance(e, openai.BadRequestError):
            raise InvalidRequestError(str(e))
        if isinstance(e, openai.APIError):
            raise APIError(str(e))
        raise APIError(f"Unexpected OpenAI error: {str(e)}")
