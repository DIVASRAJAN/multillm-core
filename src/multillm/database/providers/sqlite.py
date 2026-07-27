import sqlite3
from typing import Any, Optional

from ..base import BaseDBClient


class SQLiteClient(BaseDBClient):
    """SQLite implementation for conversation storage."""

    def __init__(self, database_path: str = "multillm.db"):
        self.database_path = database_path
        self.conn: Optional[sqlite3.Connection] = None
        self.connect()

    def connect(self) -> None:
        self.conn = sqlite3.connect(self.database_path)
        self.conn.row_factory = sqlite3.Row
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        if self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session_id "
                "ON messages (session_id, id)"
            )
            self.conn.commit()

    def close(self) -> None:
        if self.conn:
            self.conn.close()

    def store_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        import json

        if self.conn:
            self.conn.execute(
                "INSERT INTO messages (session_id, role, content, metadata) "
                "VALUES (?, ?, ?, ?)",
                (session_id, role, content, json.dumps(metadata) if metadata else None),
            )
            self.conn.commit()

    def get_history(self, session_id: str, limit: int = 10) -> list[dict[str, Any]]:
        import json

        if self.conn:
            cursor = self.conn.execute(
                "SELECT role, content, metadata, created_at FROM messages "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            )
            rows = cursor.fetchall()
            history = []
            for row in reversed(rows):
                metadata = row["metadata"]
                history.append({
                    "role": row["role"],
                    "content": row["content"],
                    "metadata": json.loads(metadata) if metadata else None,
                    "created_at": row["created_at"],
                })
            return history
        return []
