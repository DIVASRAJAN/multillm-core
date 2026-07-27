import pytest

from multillm.database.factory import create_db_client
from multillm.database.providers.sqlite import SQLiteClient
from multillm.exceptions import ProviderNotFoundError


@pytest.fixture
def db():
    client = create_db_client("sqlite", database_path=":memory:")
    yield client
    client.close()


def test_db_factory_invalid_provider():
    with pytest.raises(ProviderNotFoundError):
        create_db_client("mongodb")


def test_db_factory_sqlite_creation(db):
    assert isinstance(db, SQLiteClient)


def test_sqlite_store_and_get_history(db):
    db.store_message("s1", "user", "hello", {"lang": "en"})
    db.store_message("s1", "assistant", "hi there")
    db.store_message("other", "user", "unrelated")

    history = db.get_history("s1")
    assert len(history) == 2
    # oldest first
    assert history[0] == {
        "role": "user",
        "content": "hello",
        "metadata": {"lang": "en"},
        "created_at": history[0]["created_at"],
    }
    assert history[1]["role"] == "assistant"
    assert history[1]["metadata"] is None


def test_sqlite_history_limit_returns_most_recent(db):
    for i in range(5):
        db.store_message("s1", "user", f"msg{i}")

    history = db.get_history("s1", limit=2)
    assert [m["content"] for m in history] == ["msg3", "msg4"]


def test_sqlite_history_empty_session(db):
    assert db.get_history("nope") == []


def test_sqlite_session_index_exists(db):
    row = db.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index' "
        "AND name='idx_messages_session_id'"
    ).fetchone()
    assert row is not None
