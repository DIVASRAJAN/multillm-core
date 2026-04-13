import base64
import urllib.request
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


class AnthropicClient(BaseLLMClient):
    """Anthropic provider client."""

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        try:
            import anthropic

            self._client = anthropic.AsyncAnthropic(api_key=api_key, **kwargs)
            self._sync_client = anthropic.Anthropic(api_key=api_key, **kwargs)
        except ImportError:
            raise SDKNotInstalledError("anthropic", "anthropic")

    def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            response = self._sync_client.messages.create(
                model=model,
                max_tokens=kwargs.get("max_tokens", 4096),
                messages=[{"role": "user", "content": prompt}],
                **{k: v for k, v in kwargs.items() if k != "max_tokens"},
            )
            return self._parse_response(response, model)
        except Exception as e:
            return self._handle_error(e)

    async def async_generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            response = await self._client.messages.create(
                model=model,
                max_tokens=kwargs.get("max_tokens", 4096),
                messages=[{"role": "user", "content": prompt}],
                **{k: v for k, v in kwargs.items() if k != "max_tokens"},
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
            response = self._sync_client.messages.create(
                model=model,
                max_tokens=kwargs.get("max_tokens", 4096),
                messages=[{"role": "user", "content": content}],
                **{k: v for k, v in kwargs.items() if k != "max_tokens"},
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
            response = await self._client.messages.create(
                model=model,
                max_tokens=kwargs.get("max_tokens", 4096),
                messages=[{"role": "user", "content": content}],
                **{k: v for k, v in kwargs.items() if k != "max_tokens"},
            )
            return self._parse_response(response, model)
        except Exception as e:
            return self._handle_error(e)

    def _prepare_image_content(
        self, prompt: str, image_input: str, image_type: str
    ) -> list[dict[str, Any]]:
        if image_type == "url":
            try:
                with urllib.request.urlopen(image_input) as response:
                    image_data = response.read()
                    mime_type = response.info().get_content_type()
            except Exception as e:
                raise APIError(f"Failed to download image from URL: {str(e)}")
            image_b64 = base64.b64encode(image_data).decode("utf-8")
        elif image_type == "path":
            path = Path(image_input)
            if not path.exists():
                raise InvalidRequestError(f"Image file not found: {image_input}")

            supported_formats = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
            if path.suffix.lower() not in supported_formats:
                raise InvalidRequestError(
                    f"Unsupported image format '{path.suffix}'. "
                    f"Supported: {', '.join(supported_formats)}"
                )

            with open(path, "rb") as image_file:
                image_b64 = base64.b64encode(image_file.read()).decode("utf-8")

            media_types = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".gif": "image/gif",
                ".webp": "image/webp",
            }
            mime_type = media_types.get(path.suffix.lower(), "image/jpeg")
        else:
            raise InvalidRequestError(
                f"Invalid image_type '{image_type}'. Must be 'url' or 'path'."
            )

        allowed_mime_types = {"image/jpeg", "image/png", "image/gif", "image/webp"}
        if mime_type not in allowed_mime_types:
            mime_type = "image/jpeg"

        return [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime_type,
                    "data": image_b64,
                },
            },
            {
                "type": "text",
                "text": prompt,
            },
        ]

    def _parse_response(self, response: Any, model: str) -> LLMResponse:
        text = response.content[0].text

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

        if isinstance(e, anthropic.AuthenticationError):
            raise AuthenticationError(str(e))
        if isinstance(e, anthropic.RateLimitError):
            raise RateLimitError(str(e))
        if isinstance(e, anthropic.BadRequestError):
            raise InvalidRequestError(str(e))
        if isinstance(e, anthropic.APIError):
            raise APIError(str(e))
        raise APIError(f"Unexpected Anthropic error: {str(e)}")
