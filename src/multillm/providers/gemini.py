from typing import Any, Optional

from ..exceptions import APIError, SDKNotInstalledError
from ..schemas import LLMResponse, TokenUsage
from .base import BaseLLMClient


class GeminiClient(BaseLLMClient):
    """Google Gemini provider client."""

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        try:
            from google import genai

            self._client = genai.Client(api_key=api_key, **kwargs)
        except ImportError:
            raise SDKNotInstalledError("google-genai", "gemini")

    async def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            # The new SDK uses client.aio.models.generate_content for async
            response = await self._client.aio.models.generate_content(
                model=model, contents=prompt, **kwargs
            )

            text = response.text or ""
            usage = TokenUsage()

            if hasattr(response, "usage_metadata") and response.usage_metadata:
                usage = TokenUsage(
                    input_tokens=getattr(
                        response.usage_metadata, "prompt_token_count", 0
                    ),
                    output_tokens=getattr(
                        response.usage_metadata, "candidates_token_count", 0
                    ),
                    total_tokens=getattr(
                        response.usage_metadata, "total_token_count", 0
                    ),
                )

            return LLMResponse(
                text=text, provider="gemini", model=model, usage=usage, raw=response
            )
        except Exception as e:
            raise APIError(f"Gemini error: {str(e)}")
