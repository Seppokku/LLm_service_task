"""SQLite-хранилище истории диалогов для устойчивости между рестартами."""

from __future__ import annotations

import asyncio
import sqlite3
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src.settings.app_settings import settings


class SQLiteHistoryStore:
    """Персистентная история чата в SQLite."""

    def __init__(self, db_path: str, max_messages: int) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._max_messages = max_messages
        self._initialize_db()

    def _initialize_db(self) -> None:
        with sqlite3.connect(self._db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('human', 'ai')),
                    content TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                ON chat_messages(session_id, id)
                """
            )
            connection.commit()

    async def load_messages(self, session_id: str) -> list[BaseMessage]:
        return await asyncio.to_thread(self._load_messages_sync, session_id)

    def _load_messages_sync(self, session_id: str) -> list[BaseMessage]:
        with sqlite3.connect(self._db_path) as connection:
            rows = connection.execute(
                """
                SELECT role, content
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

        messages: list[BaseMessage] = []
        for role, content in rows:
            if role == "human":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))
        return messages[-self._max_messages :]

    async def append_turn(self, session_id: str, user_query: str, assistant_answer: str) -> None:
        await asyncio.to_thread(
            self._append_turn_sync,
            session_id,
            user_query,
            assistant_answer,
        )

    def _append_turn_sync(self, session_id: str, user_query: str, assistant_answer: str) -> None:
        with sqlite3.connect(self._db_path) as connection:
            connection.execute(
                """
                INSERT INTO chat_messages(session_id, role, content)
                VALUES (?, 'human', ?)
                """,
                (session_id, user_query),
            )
            connection.execute(
                """
                INSERT INTO chat_messages(session_id, role, content)
                VALUES (?, 'ai', ?)
                """,
                (session_id, assistant_answer),
            )
            connection.commit()


@lru_cache(maxsize=1)
def get_history_store() -> SQLiteHistoryStore:
    backend = settings.HISTORY_BACKEND.lower()
    if backend != "sqlite":
        raise ValueError(f"Неподдерживаемый backend истории: {settings.HISTORY_BACKEND}")
    return SQLiteHistoryStore(
        db_path=settings.HISTORY_SQLITE_PATH,
        max_messages=settings.HISTORY_MAX_MESSAGES,
    )

