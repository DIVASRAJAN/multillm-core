import json
from typing import Any, Optional

from ...exceptions import SDKNotInstalledError
from ..base import BaseDBClient


class PostgresClient(BaseDBClient):
    """PostgreSQL implementation for conversation storage.

    Uses a psycopg 3 connection pool, so dropped connections are detected
    and replaced automatically between operations.
    """

    def __init__(self, connection_url: str, min_size: int = 1, max_size: int = 4):
        """
        Initialize Postgres client.

        Args:
            connection_url: PostgreSQL connection string
                (e.g., 'postgresql://user:pass@host:5432/dbname')
            min_size: Minimum number of pooled connections.
            max_size: Maximum number of pooled connections.
        """
        self.connection_url = connection_url
        self.min_size = min_size
        self.max_size = max_size
        self._pool: Optional[Any] = None
        self.connect()

    def connect(self) -> None:
        try:
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool
        except ImportError:
            raise SDKNotInstalledError("psycopg", "postgres")
        self._pool = ConnectionPool(
            self.connection_url,
            min_size=self.min_size,
            max_size=self.max_size,
            kwargs={"row_factory": dict_row},
            open=True,
        )
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        if self._pool:
            with self._pool.connection() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS messages (
                        id SERIAL PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata JSONB,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_messages_session_id "
                    "ON messages (session_id, id)"
                )

    def close(self) -> None:
        if self._pool:
            self._pool.close()

    def store_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        if self._pool:
            with self._pool.connection() as conn:
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, metadata) "
                    "VALUES (%s, %s, %s, %s)",
                    (
                        session_id,
                        role,
                        content,
                        json.dumps(metadata) if metadata else None,
                    ),
                )

    def get_history(self, session_id: str, limit: int = 10) -> list[dict[str, Any]]:
        if not self._pool:
            return []

        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT role, content, metadata, created_at FROM messages "
                "WHERE session_id = %s ORDER BY id DESC LIMIT %s",
                (session_id, limit),
            ).fetchall()

        history = []
        for row in reversed(rows):
            history.append(
                {
                    "role": row["role"],
                    "content": row["content"],
                    "metadata": row["metadata"],
                    "created_at": (
                        row["created_at"].isoformat() if row["created_at"] else None
                    ),
                }
            )
        return history
