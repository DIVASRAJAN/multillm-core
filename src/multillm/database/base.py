from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseDBClient(ABC):
    """Base class for all database providers."""

    @abstractmethod
    def connect(self) -> None:
        """Establish connection to the database."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the database connection."""
        pass

    @abstractmethod
    def store_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Store a message in the database."""
        pass

    @abstractmethod
    def get_history(self, session_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Retrieve conversation history for a session."""
        pass
