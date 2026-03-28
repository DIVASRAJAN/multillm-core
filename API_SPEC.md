# Internal API Specification — multillm

## 1. Public API Contract

### Package Name
- **Internal/Import Name**: `multillm`
- **PyPI Name**: `multillm-core` (Suggested, as `multillm` is taken)

### Entrypoint
```python
from multillm import create_client

client = create_client("openai", api_key="sk-...")
response = await client.generate(model="gpt-4o", prompt="Hello!")
```

### Core Abstractions

#### BaseLLMClient
Abstract base class for all providers.
- `async generate(model: str, prompt: str, **kwargs) -> LLMResponse`
- `async stream(model: str, prompt: str, **kwargs) -> AsyncGenerator[str, None]` (Future proofing)

#### LLMResponse (Pydantic)
Unified response object.
- `text`: str
- `provider`: str
- `model`: str
- `usage`: `TokenUsage` (input_tokens, output_tokens)
- `raw`: Full response from provider SDK

#### Error Hierarchy
- `MultiLLMError` (Base)
  - `ProviderNotFoundError`: Factory can't find provider
  - `SDKNotInstalledError`: Provider dependencies missing
  - `APIError`: Base for provider-side errors
    - `AuthenticationError`: 401
    - `RateLimitError`: 429
    - `InvalidRequestError`: 400

## 2. Supported Providers (v0.1 Scope)
- **OpenAI**: Using `openai` SDK
- **Anthropic**: Using `anthropic` SDK
- **Google Gemini**: Using `google-generativeai` SDK

## 3. Project Structure
```text
src/multillm/
├── providers/
│   ├── base.py
│   ├── openai.py
│   ├── anthropic.py
│   └── gemini.py
├── factory.py
├── schemas.py
├── exceptions.py
├── version.py
└── __init__.py
```