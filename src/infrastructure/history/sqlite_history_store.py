"""SQLite-хранилище истории диалогов для устойчивости между рестартами."""

from __future__ import annotations

import asyncio
from pathlib import Path

import aiosqlite
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from src.settings.app_settings import settings


class SQLiteHistoryStore:
    """Персистентная история чата в SQLite."""

    def __init__(self, db_path: str, max_messages: int) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._max_messages = max_messages
        self._connection: aiosqlite.Connection | None = None
        self._init_lock = asyncio.Lock()

    async def _get_connection(self) -> aiosqlite.Connection:
        if self._connection is not None:
            return self._connection

        async with self._init_lock:
            if self._connection is None:
                connection = await aiosqlite.connect(str(self._db_path))
                await connection.execute("PRAGMA journal_mode=WAL;")
                await connection.execute("PRAGMA synchronous=NORMAL;")
                await connection.execute(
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
                await connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                    ON chat_messages(session_id, id)
                    """
                )
                await connection.commit()
                self._connection = connection
        return self._connection

    async def load_messages(self, session_id: str) -> list[BaseMessage]:
        connection = await self._get_connection()
        async with connection.execute(
            """
            SELECT role, content
            FROM chat_messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ) as cursor:
            rows = await cursor.fetchall()

        messages: list[BaseMessage] = []
        for role, content in rows:
            if role == "human":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))
        return messages[-self._max_messages :]

    async def append_turn(self, session_id: str, user_query: str, assistant_answer: str) -> None:
        connection = await self._get_connection()
        await connection.execute(
            """
            INSERT INTO chat_messages(session_id, role, content)
            VALUES (?, 'human', ?)
            """,
            (session_id, user_query),
        )
        await connection.execute(
            """
            INSERT INTO chat_messages(session_id, role, content)
            VALUES (?, 'ai', ?)
            """,
            (session_id, assistant_answer),
        )
        await connection.commit()

    async def close(self) -> None:
        if self._connection is None:
            return
        await self._connection.close()
        self._connection = None


_history_store: SQLiteHistoryStore | None = None


def get_history_store() -> SQLiteHistoryStore:
    global _history_store
    backend = settings.HISTORY_BACKEND.lower()
    if backend != "sqlite":
        raise ValueError(f"Неподдерживаемый backend истории: {settings.HISTORY_BACKEND}")
    if _history_store is None:
        _history_store = SQLiteHistoryStore(
            db_path=settings.HISTORY_SQLITE_PATH,
            max_messages=settings.HISTORY_MAX_MESSAGES,
        )
    return _history_store


async def close_history_store() -> None:
    global _history_store
    if _history_store is None:
        return
    await _history_store.close()
    _history_store = None

