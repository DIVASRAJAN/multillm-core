from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import Any

from ..schemas import LLMResponse


class BaseLLMClient(ABC):
    """Base class for all LLM provider clients."""

    @abstractmethod
    async def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        """
        Generate a response from the LLM.

        Args:
            model: The model name to use.
            prompt: The input text prompt.
            **kwargs: Provider-specific arguments.

        Returns:
            LLMResponse object.
        """
        pass

    async def stream(
        self, model: str, prompt: str, **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        """
        Stream back the response from the LLM.

        Args:
            model: The model name to use.
            prompt: The input text prompt.
            **kwargs: Provider-specific arguments.

        Yields:
            Response chunks text.
        """
        raise NotImplementedError(
            f"Streaming is not implemented for {self.__class__.__name__}"
        )
