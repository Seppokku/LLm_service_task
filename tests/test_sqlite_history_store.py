from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.infrastructure.history.sqlite_history_store import SQLiteHistoryStore


@pytest.mark.asyncio
async def test_history_persists_between_store_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"

    first_store = SQLiteHistoryStore(db_path=str(db_path), max_messages=20)
    await first_store.append_turn(
        session_id="session-1",
        user_query="what is phishing",
        assistant_answer="phishing is social engineering",
    )

    second_store = SQLiteHistoryStore(db_path=str(db_path), max_messages=20)
    messages = await second_store.load_messages(session_id="session-1")

    assert len(messages) == 2
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert messages[0].content == "what is phishing"
    assert messages[1].content == "phishing is social engineering"
    await first_store.close()
    await second_store.close()


@pytest.mark.asyncio
async def test_history_is_trimmed_to_max_messages(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    store = SQLiteHistoryStore(db_path=str(db_path), max_messages=3)

    await store.append_turn("session-2", "q1", "a1")
    await store.append_turn("session-2", "q2", "a2")

    messages = await store.load_messages("session-2")

    assert len(messages) == 3
    assert isinstance(messages[0], AIMessage)
    assert messages[0].content == "a1"
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "q2"
    assert isinstance(messages[2], AIMessage)
    assert messages[2].content == "a2"
    await store.close()

