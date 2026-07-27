"""Error-mapping tests using the real SDK exception classes."""

import httpx
import pytest

from multillm.exceptions import (
    APIError,
    AuthenticationError,
    InvalidRequestError,
    RateLimitError,
)

REQUEST = httpx.Request("POST", "http://test")


def _response(status: int) -> httpx.Response:
    return httpx.Response(status, request=REQUEST, text="details")


@pytest.fixture
def openai_client():
    openai = pytest.importorskip("openai")
    from multillm.providers.openai import OpenAIClient

    return OpenAIClient(api_key="test"), openai


@pytest.fixture
def anthropic_client():
    anthropic = pytest.importorskip("anthropic")
    from multillm.providers.anthropic import AnthropicClient

    return AnthropicClient(api_key="test"), anthropic


def test_openai_error_mapping(openai_client):
    client, openai = openai_client
    cases = [
        (openai.AuthenticationError("x", response=_response(401), body=None),
         AuthenticationError),
        (openai.RateLimitError("x", response=_response(429), body=None),
         RateLimitError),
        (openai.BadRequestError("x", response=_response(400), body=None),
         InvalidRequestError),
        (RuntimeError("boom"), APIError),
    ]
    for sdk_error, expected in cases:
        with pytest.raises(expected):
            client._handle_error(sdk_error)


def test_openai_passes_through_own_exceptions(openai_client):
    client, _ = openai_client
    original = InvalidRequestError("bad image type")
    with pytest.raises(InvalidRequestError) as exc_info:
        client._handle_error(original)
    assert exc_info.value is original


def test_anthropic_error_mapping(anthropic_client):
    client, anthropic = anthropic_client
    cases = [
        (anthropic.AuthenticationError("x", response=_response(401), body=None),
         AuthenticationError),
        (anthropic.RateLimitError("x", response=_response(429), body=None),
         RateLimitError),
        (anthropic.BadRequestError("x", response=_response(400), body=None),
         InvalidRequestError),
        (RuntimeError("boom"), APIError),
    ]
    for sdk_error, expected in cases:
        with pytest.raises(expected):
            client._handle_error(sdk_error)


def test_gemini_error_mapping():
    pytest.importorskip("google.genai")
    from google.genai import errors

    from multillm.providers.gemini import GeminiClient

    client = GeminiClient(api_key="test")
    cases = [
        (errors.APIError(401, {"error": {"message": "x"}}), AuthenticationError),
        (errors.APIError(429, {"error": {"message": "x"}}), RateLimitError),
        (errors.APIError(400, {"error": {"message": "x"}}), InvalidRequestError),
        (errors.APIError(500, {"error": {"message": "x"}}), APIError),
        (RuntimeError("boom"), APIError),
    ]
    for sdk_error, expected in cases:
        with pytest.raises(expected):
            client._handle_error(sdk_error)


def test_mistral_error_mapping():
    pytest.importorskip("mistralai.client")
    from multillm.providers.mistral import MistralClient, _import_sdk_errors

    errors = _import_sdk_errors()
    client = MistralClient(api_key="test")
    cases = [
        (errors.SDKError("x", raw_response=_response(401)), AuthenticationError),
        (errors.SDKError("x", raw_response=_response(429)), RateLimitError),
        (errors.SDKError("x", raw_response=_response(400)), InvalidRequestError),
        (errors.SDKError("x", raw_response=_response(500)), APIError),
        (RuntimeError("boom"), APIError),
    ]
    for sdk_error, expected in cases:
        with pytest.raises(expected):
            client._handle_error(sdk_error)


def test_mistral_real_import():
    """Guard against SDK layout changes silently breaking the import
    (the mocked tests in test_core.py can't catch that)."""
    pytest.importorskip("mistralai.client")
    from multillm.providers.mistral import MistralClient

    client = MistralClient(api_key="test")
    assert client._client is not None
