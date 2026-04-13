import mimetypes
from typing import Any, Optional
import urllib.request


from ..exceptions import APIError, SDKNotInstalledError
from ..schemas import LLMResponse, TokenUsage
from .base import BaseLLMClient


class GeminiClient(BaseLLMClient):
    """Google Gemini provider client."""

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        try:
            from google import genai
            from google.genai import types

            self._client = genai.Client(api_key=api_key, **kwargs)
            self._types = types
        except ImportError:
            raise SDKNotInstalledError("google-genai", "gemini")


    def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            # Synchronous call
            response = self._client.models.generate_content(
                model=model, contents=prompt, **kwargs
            )
            return self._parse_response(response, model)
        except Exception as e:
            raise APIError(f"Gemini error: {str(e)}")

    async def async_generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            # The new SDK uses client.aio.models.generate_content for async
            response = await self._client.aio.models.generate_content(
                model=model, contents=prompt, **kwargs
            )
            return self._parse_response(response, model)
        except Exception as e:
            raise APIError(f"Gemini error: {str(e)}")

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
            image_part = self._prepare_image_part(image_input, image_type)
            response = self._client.models.generate_content(
                model=model, contents=[prompt, image_part], **kwargs
            )
            return self._parse_response(response, model)
        except Exception as e:
            raise APIError(f"Gemini error: {str(e)}")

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
            image_part = self._prepare_image_part(image_input, image_type)
            response = await self._client.aio.models.generate_content(
                model=model, contents=[prompt, image_part], **kwargs
            )
            return self._parse_response(response, model)
        except Exception as e:
            raise APIError(f"Gemini error: {str(e)}")

    def _prepare_image_part(self, image_input: str, image_type: str) -> Any:
        if image_type == "url":
            try:
                with urllib.request.urlopen(image_input) as response:
                    image_data = response.read()
                    mime_type = response.info().get_content_type()
            except Exception as e:
                raise APIError(f"Failed to download image from URL: {str(e)}")
        elif image_type == "path":
            from pathlib import Path

            path = Path(image_input)
            if not path.exists():
                raise APIError(f"Image file not found: {image_input}")

            with open(path, "rb") as f:
                image_data = f.read()
                mime_type, _ = mimetypes.guess_type(image_input)
                if not mime_type:
                    mime_type = "image/jpeg"
        else:
            raise APIError(f"Invalid image_type '{image_type}'. Must be 'url' or 'path'.")

        return self._types.Part.from_bytes(data=image_data, mime_type=mime_type)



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

