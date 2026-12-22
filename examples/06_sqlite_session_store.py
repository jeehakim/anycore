"""A durable session store in ~30 lines.

``SessionStore`` is a three-method protocol, so persisting conversations to
Redis, DynamoDB, Firestore or Postgres means writing ``get``, ``append`` and
``clear``. This example uses SQLite because it ships with Python; the pattern is
identical for any backend. It runs offline with ``FakeProvider``.

Run it twice and watch the conversation survive the process restart:
    python examples/06_sqlite_session_store.py
    python examples/06_sqlite_session_store.py
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from anycore import AnyCore, Context, Message
from anycore.testing import FakeProvider

DB_PATH = Path(__file__).with_name("sessions.sqlite3")


class SQLiteSessionStore:
    """Stores each message as one JSON row. Implements ``anycore.SessionStore``."""

    def __init__(self, path: str | Path) -> None:
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS messages ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, body TEXT NOT NULL)"
        )
        self._db.execute("CREATE INDEX IF NOT EXISTS by_session ON messages (session_id, id)")

    async def get(self, session_id: str) -> list[Message]:
        rows = await asyncio.to_thread(
            lambda: self._db.execute(
                "SELECT body FROM messages WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
        )
        return [Message.from_dict(json.loads(body)) for (body,) in rows]

    async def append(self, session_id: str, messages: Sequence[Message]) -> None:
        rows = [(session_id, json.dumps(message.to_dict())) for message in messages]

        def write() -> None:
            with self._db:
                self._db.executemany("INSERT INTO messages (session_id, body) VALUES (?, ?)", rows)

        await asyncio.to_thread(write)

    async def clear(self, session_id: str) -> None:
        def delete() -> None:
            with self._db:
                self._db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

        await asyncio.to_thread(delete)


def reply(conversation: list[Message]) -> str:
    """A fake model that proves it can see the stored history."""
    turns = sum(1 for message in conversation if message.role == "user")
    return f"This is turn {turns} of our conversation."


app = AnyCore(
    model=FakeProvider(reply),
    session_store=SQLiteSessionStore(DB_PATH),
    name="durable-sessions",
)


@app.entrypoint
async def agent(payload: dict[str, str], context: Context) -> str:
    history = await context.session.history()
    user = Message.user(payload["prompt"])
    response = await context.model.chat([*history, user])
    await context.session.add(user, response.message)
    return response.text


async def main() -> None:
    print(await app.invoke({"prompt": "Hello again!"}, session_id="returning-user"))
    print(f"(history is stored in {DB_PATH.name}; delete it to start over)")


if __name__ == "__main__":
    asyncio.run(main())
