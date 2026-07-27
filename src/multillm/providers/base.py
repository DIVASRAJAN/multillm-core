from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import Any

from ..schemas import LLMResponse


class BaseLLMClient(ABC):
    """Base class for all LLM provider clients."""

    @abstractmethod
    def generate(self, model: str, prompt: str, **kwargs: Any) -> LLMResponse:
        """
        Generate a response from the LLM synchronously.

        Args:
            model: The model name to use.
            prompt: The input text prompt.
            **kwargs: Provider-specific arguments.

        Returns:
            LLMResponse object.
        """
        pass

    @abstractmethod
    async def async_generate(
        self, model: str, prompt: str, **kwargs: Any
    ) -> LLMResponse:
        """
        Generate a response from the LLM asynchronously.

        Args:
            model: The model name to use.
            prompt: The input text prompt.
            **kwargs: Provider-specific arguments.

        Returns:
            LLMResponse object.
        """
        pass

    @abstractmethod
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

        Args:
            model: The model name to use.
            prompt: The input text prompt.
            image_input: URL or local path to the image.
            image_type: Type of image input ("url" or "path").
            **kwargs: Provider-specific arguments.

        Returns:
            LLMResponse object.
        """
        pass

    @abstractmethod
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

        Args:
            model: The model name to use.
            prompt: The input text prompt.
            image_input: URL or local path to the image.
            image_type: Type of image input ("url" or "path").
            **kwargs: Provider-specific arguments.

        Returns:
            LLMResponse object.
        """
        pass

    async def async_stream(
        self, model: str, prompt: str, **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        """
        Stream back the response from the LLM asynchronously.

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
        # Unreachable: marks this as an async generator so overrides type-check.
        yield ""

