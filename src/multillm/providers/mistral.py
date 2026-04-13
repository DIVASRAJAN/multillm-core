import base64
from pathlib import Path
from typing import Any, NoReturn, Optional

from ..exceptions import (
    APIError,
    AuthenticationError,
    InvalidRequestError,
    RateLimitError,
    SDKNotInstalledError,
)
from ..schemas import LLMResponse, TokenUsage
from .base import BaseLLMClient


class MistralClient(BaseLLMClient):
    """Mistral provider client."""

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        try:
            from mistralai.client import Mistral

            self._client = Mistral(api_key=api_key, **kwargs)
        except ImportError:
            raise SDKNotInstalledError("mistralai", "mistralai")

    def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            response = self._client.chat.complete(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            return self._parse_response(response, model)
        except Exception as e:
            return self._handle_error(e)

    async def async_generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            response = await self._client.chat.complete_async(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
            return self._parse_response(response, model)
        except Exception as e:
            return self._handle_error(e)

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
            return self._handle_error(e)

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
            return self._handle_error(e)

    def _prepare_image_content(
        self, prompt: str, image_input: str, image_type: str
    ) -> list[dict[str, Any]]:
        # Build image content based on input type
        if image_type == "url":
            image_url = image_input
        elif image_type == "path":
            image_url = self._encode_image_from_path(image_input)
        else:
            raise InvalidRequestError(
                f"Invalid image_type '{image_type}'. Must be 'url' or 'path'."
            )

        # Build message with text and image
        return [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": image_url},
            },
        ]

    def _encode_image_from_path(self, image_path: str) -> str:
        """
        Encode a local image file to base64 format for Mistral API.
        """
        path = Path(image_path)
        if not path.exists():
            raise InvalidRequestError(f"Image file not found: {image_path}")

        # Supported image formats
        supported_formats = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
        if path.suffix.lower() not in supported_formats:
            raise InvalidRequestError(
                f"Unsupported image format '{path.suffix}'. "
                f"Supported: {', '.join(supported_formats)}"
            )

        with open(path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode("utf-8")

        # Determine media type
        media_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        media_type = media_types.get(path.suffix.lower(), "image/jpeg")

        return f"data:{media_type};base64,{image_data}"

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
        from mistralai import models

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
