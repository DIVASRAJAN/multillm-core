from typing import Any

from ..exceptions import ProviderNotFoundError
from .base import BaseDBClient
from .providers.postgres import PostgresClient
from .providers.sqlite import SQLiteClient

DB_PROVIDER_MAP: dict[str, type[BaseDBClient]] = {
    "sqlite": SQLiteClient,
    "postgres": PostgresClient,
    "postgresql": PostgresClient,
}


def create_db_client(provider: str, **kwargs: Any) -> BaseDBClient:
    """
    Factory function to create a database client.

    Args:
        provider: Name of the provider ('sqlite', 'postgres').
        **kwargs: Arguments passed to the provider client constructor.

    Returns:
        An instance of BaseDBClient.

    Raises:
        ProviderNotFoundError: If the provider is not supported.
    """
    provider_key = provider.lower()
    if provider_key not in DB_PROVIDER_MAP:
        raise ProviderNotFoundError(
            f"Database provider '{provider}' is not supported. "
            f"Available providers: {', '.join(DB_PROVIDER_MAP.keys())}"
        )

    client_cls = DB_PROVIDER_MAP[provider_key]
    return client_cls(**kwargs)
