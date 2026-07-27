from typing import Any

from .exceptions import ProviderNotFoundError
from .providers.anthropic import AnthropicClient
from .providers.base import BaseLLMClient
from .providers.gemini import GeminiClient
from .providers.mistral import MistralClient
from .providers.openai import OpenAIClient

PROVIDER_MAP: dict[str, type[BaseLLMClient]] = {
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
    "gemini": GeminiClient,
    "google": GeminiClient,
    "mistral": MistralClient,
}


def create_client(provider: str, **kwargs: Any) -> BaseLLMClient:
    """
    Factory function to create an LLM client.

    Args:
        provider: Name of the provider ('openai', 'anthropic', 'gemini', 'mistral').
        **kwargs: Arguments passed to the provider client constructor. All
            providers accept api_key, timeout (seconds), and max_retries;
            remaining kwargs are forwarded to the underlying SDK client.

    Returns:
        An instance of BaseLLMClient.

    Raises:
        ProviderNotFoundError: If the provider is not supported.
    """
    provider_key = provider.lower()
    if provider_key not in PROVIDER_MAP:
        raise ProviderNotFoundError(
            f"Provider '{provider}' is not supported. "
            f"Available providers: {', '.join(PROVIDER_MAP.keys())}"
        )

    client_cls = PROVIDER_MAP[provider_key]
    return client_cls(**kwargs)
