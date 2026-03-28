from typing import Any, Optional

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    """Token usage statistics."""

    input_tokens: int = Field(default=0, description="Number of tokens in the input.")
    output_tokens: int = Field(default=0, description="Number of tokens in the output.")
    total_tokens: Optional[int] = Field(default=None, description="Total tokens used.")


class LLMResponse(BaseModel):
    """Unified response model for all LLM providers."""

    text: str = Field(..., description="The generated text response.")
    provider: str = Field(..., description="The name of the provider.")
    model: str = Field(..., description="The model name used.")
    usage: TokenUsage = Field(
        default_factory=TokenUsage, description="Token usage details."
    )
    raw: Any = Field(None, description="The raw response from the provider's SDK.")
