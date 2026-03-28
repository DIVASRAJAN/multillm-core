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


class OpenAIClient(BaseLLMClient):
    """OpenAI provider client."""

    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        try:
            import openai

            self._client = openai.AsyncOpenAI(api_key=api_key, **kwargs)
        except ImportError:
            raise SDKNotInstalledError("openai", "openai")

    async def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            response = await self._client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], **kwargs
            )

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
        except Exception as e:
            return self._handle_error(e)

    def _handle_error(self, e: Exception) -> NoReturn:
        import openai

        if isinstance(e, openai.AuthenticationError):
            raise AuthenticationError(str(e))
        if isinstance(e, openai.RateLimitError):
            raise RateLimitError(str(e))
        if isinstance(e, openai.BadRequestError):
            raise InvalidRequestError(str(e))
        if isinstance(e, openai.APIError):
            raise APIError(str(e))
        raise APIError(f"Unexpected OpenAI error: {str(e)}")
