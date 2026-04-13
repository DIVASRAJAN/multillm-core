# multillm-core

A unified interface for multiple LLM providers (OpenAI, Anthropic, Gemini, Mistral).

## Installation

```bash
pip install multillm-core
```

### Install with specific providers:

```bash
pip install "multillm-core[openai]"
pip install "multillm-core[anthropic]"
pip install "multillm-core[gemini]"
pip install "multillm-core[mistral]"
pip install "multillm-core[all]"
```

## Example Usage

### Synchronous:
```python
from multillm import create_client

client = create_client("openai", api_key="your-key")
response = client.generate(
    model="gpt-4o",
    prompt="Explain quantum entanglement in one sentence."
)
print(f"[{response.provider}] {response.text}")
```

### Asynchronous:
```python
import asyncio
from multillm import create_client

async def main():
    client = create_client("openai", api_key="your-key")
    response = await client.async_generate(
        model="gpt-4o",
        prompt="Explain quantum entanglement in one sentence."
    )
    print(f"[{response.provider}] {response.text}")

if __name__ == "__main__":
    asyncio.run(main())
```


## Supported Providers
- OpenAI
- Anthropic
- Google Gemini
- Mistral (Pixtral for images)

## License
MIT
