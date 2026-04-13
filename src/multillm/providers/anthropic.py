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
