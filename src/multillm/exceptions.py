class MultiLLMError(Exception):
    """Base exception for all multillm errors."""

    pass


class ProviderNotFoundError(MultiLLMError):
    """Raised when a requested provider is not found."""

    pass


class SDKNotInstalledError(MultiLLMError):
    """Raised when a provider's SDK is not installed."""

    def __init__(self, provider: str, package_name: str):
        self.provider = provider
        self.package_name = package_name
        super().__init__(
            f"SDK for '{provider}' is not installed. Please install it using: "
            f"pip install 'multillm-core[{package_name}]'"
        )


class APIError(MultiLLMError):
    """Base for provider-side API errors."""

    pass


class AuthenticationError(APIError):
    """Raised when authentication fails."""

    pass


class RateLimitError(APIError):
    """Raised when rate limits are exceeded."""

    pass


class InvalidRequestError(APIError):
    """Raised when the request is invalid."""

    pass
