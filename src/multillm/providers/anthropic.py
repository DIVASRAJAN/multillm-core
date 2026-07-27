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

DEFAULT_MAX_TOKENS = 4096


class AnthropicClient(BaseLLMClient):
    """Anthropic provider client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        **kwargs: Any,
    ):
        try:
            import anthropic
        except ImportError:
            raise SDKNotInstalledError("anthropic", "anthropic")

        self._anthropic = anthropic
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
            self._async_client = self._anthropic.AsyncAnthropic(**self._client_kwargs)
        return self._async_client

    @property
    def _sync_client(self) -> Any:
        if self._sync_client_instance is None:
            self._sync_client_instance = self._anthropic.Anthropic(
                **self._client_kwargs
            )
        return self._sync_client_instance

    def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        max_tokens = kwargs.pop("max_tokens", DEFAULT_MAX_TOKENS)
        try:
            response = self._sync_client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            return self._parse_response(response, model)
        except Exception as e:
            self._handle_error(e)

    async def async_generate(
        self, model: str, prompt: str, **kwargs: Any
    ) -> LLMResponse:
        max_tokens = kwargs.pop("max_tokens", DEFAULT_MAX_TOKENS)
        try:
            response = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            return self._parse_response(response, model)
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
        max_tokens = kwargs.pop("max_tokens", DEFAULT_MAX_TOKENS)
        try:
            content = self._prepare_image_content(prompt, image_input, image_type)
            response = self._sync_client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": cast(Any, content)}],
                **kwargs,
            )
            return self._parse_response(response, model)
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
        max_tokens = kwargs.pop("max_tokens", DEFAULT_MAX_TOKENS)
        try:
            content = self._prepare_image_content(prompt, image_input, image_type)
            response = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": cast(Any, content)}],
                **kwargs,
            )
            return self._parse_response(response, model)
        except Exception as e:
            self._handle_error(e)

    async def async_stream(
        self, model: str, prompt: str, **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        """Stream response text chunks asynchronously."""
        max_tokens = kwargs.pop("max_tokens", DEFAULT_MAX_TOKENS)
        try:
            async with self._client.messages.stream(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except Exception as e:
            self._handle_error(e)

    def _prepare_image_content(
        self, prompt: str, image_input: str, image_type: str
    ) -> list[dict[str, Any]]:
        if image_type == "url":
            # The Messages API fetches URL sources server-side; no local download.
            source: dict[str, Any] = {"type": "url", "url": image_input}
        elif image_type == "path":
            image_b64, mime_type = encode_image_base64(image_input)
            source = {
                "type": "base64",
                "media_type": mime_type,
                "data": image_b64,
            }
        else:
            raise invalid_image_type_error(image_type)

        return [
            {"type": "image", "source": source},
            {"type": "text", "text": prompt},
        ]

    def _parse_response(self, response: Any, model: str) -> LLMResponse:
        # content may contain non-text blocks (e.g. thinking, tool_use) or be empty
        text = "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        )

        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
        )

        return LLMResponse(
            text=text, provider="anthropic", model=model, usage=usage, raw=response
        )

    def _handle_error(self, e: Exception) -> NoReturn:
        import anthropic

        if isinstance(e, MultiLLMError):
            raise e
        if isinstance(e, anthropic.AuthenticationError):
            raise AuthenticationError(str(e))
        if isinstance(e, anthropic.RateLimitError):
            raise RateLimitError(str(e))
        if isinstance(e, anthropic.BadRequestError):
            raise InvalidRequestError(str(e))
        if isinstance(e, anthropic.APIError):
            raise APIError(str(e))
        raise APIError(f"Unexpected Anthropic error: {str(e)}")
