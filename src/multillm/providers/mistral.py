import importlib
from collections.abc import AsyncGenerator
from typing import Any, NoReturn, Optional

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


def _import_compat(*module_names: str) -> Any:
    """Import the first available module; the SDK layout changed across versions."""
    for name in module_names:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError(f"None of {module_names} could be imported")


def _import_mistral_class() -> Any:
    for name in ("mistralai", "mistralai.client"):  # 1.x, then 2.x
        try:
            module = importlib.import_module(name)
            return module.Mistral
        except (ImportError, AttributeError):
            continue
    raise ImportError("mistralai SDK not found")


def _import_sdk_errors() -> Any:
    """Return the module holding SDKError/HTTPValidationError across SDK versions."""
    return _import_compat("mistralai.models", "mistralai.client.errors")


def _build_retry_config(max_retries: int) -> Any:
    utils = _import_compat("mistralai.utils", "mistralai.client.utils")
    BackoffStrategy, RetryConfig = utils.BackoffStrategy, utils.RetryConfig

    if max_retries <= 0:
        return RetryConfig("none", BackoffStrategy(500, 10_000, 2.0, 0), False)

    # The SDK bounds retries by elapsed time, not count; size the budget to
    # roughly cover max_retries exponential-backoff attempts.
    initial, exponent, cap = 500, 2.0, 10_000
    max_elapsed = sum(min(int(initial * exponent**i), cap) for i in range(max_retries))
    return RetryConfig(
        "backoff", BackoffStrategy(initial, cap, exponent, max_elapsed), True
    )


class MistralClient(BaseLLMClient):
    """Mistral provider client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        **kwargs: Any,
    ):
        try:
            Mistral = _import_mistral_class()
        except ImportError:
            raise SDKNotInstalledError("mistralai", "mistral")

        if timeout is not None:
            kwargs.setdefault("timeout_ms", int(timeout * 1000))
        if max_retries is not None:
            kwargs.setdefault("retry_config", _build_retry_config(max_retries))
        self._client = Mistral(api_key=api_key, **kwargs)

    def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            response = self._client.chat.complete(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            return self._parse_response(response, model)
        except Exception as e:
            self._handle_error(e)

    async def async_generate(
        self, model: str, prompt: str, **kwargs: Any
    ) -> LLMResponse:
        try:
            response = await self._client.chat.complete_async(
                model=model,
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
        try:
            content = self._prepare_image_content(prompt, image_input, image_type)
            response = self._client.chat.complete(
                model=model,
                messages=[{"role": "user", "content": content}],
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
        try:
            content = self._prepare_image_content(prompt, image_input, image_type)
            response = await self._client.chat.complete_async(
                model=model,
                messages=[{"role": "user", "content": content}],
                **kwargs,
            )
            return self._parse_response(response, model)
        except Exception as e:
            self._handle_error(e)

    async def async_stream(
        self, model: str, prompt: str, **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        """Stream response text chunks asynchronously."""
        try:
            stream = await self._client.chat.stream_async(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            async for event in stream:
                if event.data.choices:
                    delta = event.data.choices[0].delta.content
                    if isinstance(delta, str) and delta:
                        yield delta
        except Exception as e:
            self._handle_error(e)

    def _prepare_image_content(
        self, prompt: str, image_input: str, image_type: str
    ) -> list[dict[str, Any]]:
        if image_type == "url":
            image_url = image_input
        elif image_type == "path":
            image_b64, mime_type = encode_image_base64(image_input)
            image_url = f"data:{mime_type};base64,{image_b64}"
        else:
            raise invalid_image_type_error(image_type)

        return [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]

    def _parse_response(self, response: Any, model: str) -> LLMResponse:
        choice = response.choices[0]
        text = choice.message.content or ""

        usage = TokenUsage(
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
        )

        return LLMResponse(
            text=text, provider="mistral", model=model, usage=usage, raw=response
        )

    def _handle_error(self, e: Exception) -> NoReturn:
        if isinstance(e, MultiLLMError):
            raise e

        models = _import_sdk_errors()

        if isinstance(e, models.SDKError):
            if e.status_code == 401:
                raise AuthenticationError(e.message)
            if e.status_code == 429:
                raise RateLimitError(e.message)
            if e.status_code in (400, 422):
                raise InvalidRequestError(e.message)
            raise APIError(f"Mistral API error ({e.status_code}): {e.message}")

        if isinstance(e, models.HTTPValidationError):
            raise InvalidRequestError(str(e))

        raise APIError(f"Unexpected Mistral error: {str(e)}")
