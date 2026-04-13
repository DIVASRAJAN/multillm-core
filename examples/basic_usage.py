import asyncio
import os
from multillm import create_client

async def run_demo():
    # To run this, export your API keys:
    # export OPENAI_API_KEY=sk-...
    # export ANTHROPIC_API_KEY=sk-ant-...
    # export GEMINI_API_KEY=...
    # export MISTRAL_API_KEY=...

    providers = [
        ("openai", "gpt-4o"),
        ("anthropic", "claude-3-5-sonnet-20240620"),
        ("gemini", "gemini-1.5-flash"),
        ("mistral", "mistral-large-latest")
    ]

    print("--- Text Generation Demo ---")
    for provider_name, model_name in providers:
        api_key = os.getenv(f"{provider_name.upper()}_API_KEY")
        if not api_key:
            print(f"Skipping {provider_name} (API key not found)")
            continue

        try:
            client = create_client(provider_name, api_key=api_key)
            
            # Sync call
            print(f"\n[{provider_name}] Synchronous request...")
            response = client.generate(
                model=model_name,
                prompt="Say 'Hello from " + provider_name + "!'"
            )
            print(f"Response: {response.text}")
            print(f"Usage: {response.usage}")

            # Async call
            print(f"[{provider_name}] Asynchronous request...")
            response = await client.async_generate(
                model=model_name,
                prompt="What is the capital of France?"
            )
            print(f"Response: {response.text}")

        except Exception as e:
            print(f"Error with {provider_name}: {e}")

    print("\n--- Image Support Demo ---")
    # Using Pixtral or other multimodal models
    multimodal_providers = [
        ("openai", "gpt-4o", "https://raw.githubusercontent.com/python/peps/master/pep-0000.png"),
        ("anthropic", "claude-3-5-sonnet-20240620", "https://raw.githubusercontent.com/python/peps/master/pep-0000.png"),
        ("gemini", "gemini-1.5-flash", "https://raw.githubusercontent.com/python/peps/master/pep-0000.png"),
        ("mistral", "pixtral-12b-2409", "https://raw.githubusercontent.com/python/peps/master/pep-0000.png")
    ]

    for provider_name, model_name, image_url in multimodal_providers:
        api_key = os.getenv(f"{provider_name.upper()}_API_KEY")
        if not api_key:
            continue

        try:
            client = create_client(provider_name, api_key=api_key)
            print(f"\n[{provider_name}] Image analysis request...")
            
            response = await client.async_generate_with_image(
                model=model_name,
                prompt="What logo is in this image?",
                image_input=image_url,
                image_type="url"
            )
            print(f"Response: {response.text}")
            
        except Exception as e:
            print(f"Error with {provider_name} image support: {e}")

if __name__ == "__main__":
    asyncio.run(run_demo())
