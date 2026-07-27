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
from ._image_utils import invalid_image_type_error, load_image_file
from .base import BaseLLMClient

# Timeout (seconds) for downloading user-supplied image URLs.
IMAGE_DOWNLOAD_TIMEOUT = 30.0

# Generation params accepted top-level (like other providers) and moved into
# the SDK's config= argument, mapped to their google-genai names.
_CONFIG_PARAM_MAP = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "max_tokens": "max_output_tokens",
    "max_output_tokens": "max_output_tokens",
    "stop_sequences": "stop_sequences",
    "seed": "seed",
}


class GeminiClient(BaseLLMClient):
    """Google Gemini provider client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        **kwargs: Any,
    ):
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise SDKNotInstalledError("google-genai", "gemini")

        # An explicit http_options kwarg wins over the unified timeout/retry args.
        if (timeout is not None or max_retries is not None) and (
            "http_options" not in kwargs
        ):
            http_options: dict[str, Any] = {}
            if timeout is not None:
                http_options["timeout"] = int(timeout * 1000)  # SDK expects ms
            if max_retries is not None:
                # attempts counts the initial request plus retries
                http_options["retry_options"] = types.HttpRetryOptions(
                    attempts=max_retries + 1
                )
            kwargs["http_options"] = http_options

        self._client = genai.Client(api_key=api_key, **kwargs)
        self._types = types

    def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        kwargs = self._normalize_kwargs(kwargs)
        try:
            response = self._client.models.generate_content(
                model=model, contents=prompt, **kwargs
            )
            return self._parse_response(response, model)
        except Exception as e:
            self._handle_error(e)

    async def async_generate(
        self, model: str, prompt: str, **kwargs: Any
    ) -> LLMResponse:
        kwargs = self._normalize_kwargs(kwargs)
        try:
            response = await self._client.aio.models.generate_content(
                model=model, contents=prompt, **kwargs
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
        kwargs = self._normalize_kwargs(kwargs)
        try:
            image_part = self._prepare_image_part(image_input, image_type)
            response = self._client.models.generate_content(
                model=model, contents=[prompt, image_part], **kwargs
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
        kwargs = self._normalize_kwargs(kwargs)
        try:
            image_part = await self._async_prepare_image_part(image_input, image_type)
            response = await self._client.aio.models.generate_content(
                model=model, contents=[prompt, image_part], **kwargs
            )
            return self._parse_response(response, model)
        except Exception as e:
            self._handle_error(e)

    async def async_stream(
        self, model: str, prompt: str, **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        """Stream response text chunks asynchronously."""
        kwargs = self._normalize_kwargs(kwargs)
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=model, contents=prompt, **kwargs
            )
            async for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            self._handle_error(e)

    def _normalize_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """
        Allow common generation params (temperature, max_tokens, ...) to be
        passed top-level, as with other providers. An explicit config= wins
        and disables the translation.
        """
        if "config" in kwargs:
            return kwargs
        config = {
            new_key: kwargs.pop(key)
            for key, new_key in _CONFIG_PARAM_MAP.items()
            if key in kwargs
        }
        if config:
            kwargs["config"] = config
        return kwargs

    def _prepare_image_part(self, image_input: str, image_type: str) -> Any:
        if image_type == "url":
            import httpx  # shipped with google-genai

            try:
                response = httpx.get(
                    image_input,
                    timeout=IMAGE_DOWNLOAD_TIMEOUT,
                    follow_redirects=True,
                )
                response.raise_for_status()
            except Exception as e:
                raise APIError(f"Failed to download image from URL: {str(e)}")
            image_data, mime_type = response.content, self._response_mime(response)
        elif image_type == "path":
            image_data, mime_type = load_image_file(image_input)
        else:
            raise invalid_image_type_error(image_type)

        return self._types.Part.from_bytes(data=image_data, mime_type=mime_type)

    async def _async_prepare_image_part(
        self, image_input: str, image_type: str
    ) -> Any:
        if image_type == "url":
            import httpx  # shipped with google-genai

            try:
                async with httpx.AsyncClient(
                    timeout=IMAGE_DOWNLOAD_TIMEOUT, follow_redirects=True
                ) as client:
                    response = await client.get(image_input)
                    response.raise_for_status()
            except Exception as e:
                raise APIError(f"Failed to download image from URL: {str(e)}")
            image_data, mime_type = response.content, self._response_mime(response)
        elif image_type == "path":
            image_data, mime_type = load_image_file(image_input)
        else:
            raise invalid_image_type_error(image_type)

        return self._types.Part.from_bytes(data=image_data, mime_type=mime_type)

    @staticmethod
    def _response_mime(response: Any) -> str:
        content_type = response.headers.get("content-type", "")
        return content_type.split(";")[0].strip() or "image/jpeg"

    def _parse_response(self, response: Any, model: str) -> LLMResponse:
        text = response.text or ""
        usage = TokenUsage()

        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage = TokenUsage(
                input_tokens=getattr(response.usage_metadata, "prompt_token_count", 0),
                output_tokens=getattr(
                    response.usage_metadata, "candidates_token_count", 0
                ),
                total_tokens=getattr(response.usage_metadata, "total_token_count", 0),
            )

        return LLMResponse(
            text=text, provider="gemini", model=model, usage=usage, raw=response
        )

    def _handle_error(self, e: Exception) -> NoReturn:
        from google.genai import errors

        if isinstance(e, MultiLLMError):
            raise e
        if isinstance(e, errors.APIError):
            message = e.message or str(e)
            if e.code in (401, 403):
                raise AuthenticationError(message)
            if e.code == 429:
                raise RateLimitError(message)
            if e.code in (400, 422):
                raise InvalidRequestError(message)
            raise APIError(f"Gemini API error ({e.code}): {message}")
        raise APIError(f"Unexpected Gemini error: {str(e)}")
