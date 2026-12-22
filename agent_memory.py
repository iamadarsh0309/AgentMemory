"""Local Ollama chat agent with an explicit, inspectable long-term memory tool."""

from __future__ import annotations

import json
import re
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from skill_memory import select_skill


SYSTEM = (
    "You are a careful assistant in a memory experiment. If the user shares a fact, "
    "acknowledge it briefly. If the user asks a question, answer using only information "
    "visible in this request. If the answer is unavailable, say 'I don't know'. "
    "Be brief. Do not invent details."
)
STOP_WORDS = set(
    "a an and are at be did do for from have how i in is it me my of on or "
    "say said the to was what when where which who will with you your".split()
)


def keywords(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP_WORDS]


class MemoryStore:
    """SQLite-backed episodic memory. Each record represents one exchange."""

    def __init__(self, path: str | Path = "memory.db") -> None:
        self.connection = sqlite3.connect(str(path), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                content TEXT NOT NULL,
                assistant_content TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                content, content='memories', content_rowid='id'
            );
            CREATE TRIGGER IF NOT EXISTS memory_insert AFTER INSERT ON memories BEGIN
                INSERT INTO memory_fts(rowid, content) VALUES (new.id, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS memory_delete AFTER DELETE ON memories BEGIN
                INSERT INTO memory_fts(memory_fts, rowid, content)
                VALUES ('delete', old.id, old.content);
            END;
            """
        )
        # Existing databases from the first sample used user-only memories.
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(memories)")}
        if "assistant_content" not in columns:
            self.connection.execute("ALTER TABLE memories ADD COLUMN assistant_content TEXT NOT NULL DEFAULT ''")
        self.connection.commit()

    def new_session(self, session_id: str) -> None:
        self.connection.execute("INSERT INTO sessions(id) VALUES (?)", (session_id,))
        self.connection.commit()

    def has_session(self, session_id: str) -> bool:
        return self.connection.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone() is not None

    def save(self, session_id: str, content: str, assistant_content: str = "") -> int:
        row = self.connection.execute(
            "INSERT INTO memories(session_id, content, assistant_content) VALUES (?, ?, ?)",
            (session_id, content, assistant_content),
        )
        self.connection.commit()
        return int(row.lastrowid)

    def search(self, session_id: str, question: str, limit: int = 3) -> list[dict]:
        terms = list(dict.fromkeys(keywords(question)))
        if not terms:
            return []
        # Quote each token so user input never becomes FTS query syntax.
        query = " OR ".join('"' + term + '"' for term in terms)
        rows = self.connection.execute(
            """
            SELECT m.id, m.content, bm25(memory_fts) AS score
            FROM memory_fts JOIN memories m ON m.id = memory_fts.rowid
            WHERE memory_fts MATCH ? AND m.session_id = ?
            ORDER BY score LIMIT ?
            """,
            (query, session_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def list(self, session_id: str) -> list[dict]:
        return [dict(row) for row in self.connection.execute(
            "SELECT id, content, assistant_content, created_at FROM memories WHERE session_id=? ORDER BY id",
            (session_id,),
        )]

    def history(self, session_id: str) -> list[dict]:
        messages = []
        for episode in self.list(session_id):
            messages.append({"role": "user", "content": episode["content"]})
            if episode["assistant_content"]:
                messages.append({"role": "assistant", "content": episode["assistant_content"]})
        return messages

    def clear(self, session_id: str) -> None:
        self.connection.execute("DELETE FROM memories WHERE session_id=?", (session_id,))
        self.connection.commit()


def ollama_chat(model: str, messages: list[dict], base_url: str = "http://127.0.0.1:11434") -> dict:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/api/chat",
        data=json.dumps({"model": model, "messages": messages, "stream": False}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.load(response)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach Ollama at {base_url}: {exc}") from exc
    return {
        "answer": data.get("message", {}).get("content", ""),
        "prompt_tokens": data.get("prompt_eval_count"),
        "completion_tokens": data.get("eval_count"),
        "duration_ns": data.get("total_duration"),
    }


@dataclass
class MemoryAgent:
    store: MemoryStore
    model: str
    mode: str = "stm"
    history_turns: int = 3
    base_url: str = "http://127.0.0.1:11434"
    skills_enabled: bool = False

    def respond(self, session_id: str, history: list[dict], question: str) -> dict:
        if self.mode not in ("stm", "ltm"):
            raise ValueError("mode must be stm or ltm")
        # Agent action 1: search durable memory before answering. STM never sees it.
        retrieved = self.store.search(session_id, question) if self.mode == "ltm" else []
        messages = [{"role": "system", "content": SYSTEM}]
        skill = select_skill(question) if self.skills_enabled else None
        if skill:
            messages.append({"role": "system", "content": "Active procedural skill: " + skill["instructions"]})
        if retrieved:
            evidence = "\n".join(f"[{m['id']}] {m['content']}" for m in retrieved)
            messages.append({"role": "system", "content": "Relevant earlier user messages:\n" + evidence})
        # One turn is a user/assistant pair. Both modes receive the same recent window.
        if self.history_turns:
            messages.extend(history[-2 * self.history_turns :])
        messages.append({"role": "user", "content": question})
        result = ollama_chat(self.model, messages, self.base_url)
        # Agent action 2: persist the full episode after answering. Retrieval
        # indexes only the user's words; the model's answer is not a fact source.
        self.store.save(session_id, question, result["answer"])
        return {**result, "retrieved": retrieved, "skill": skill, "message_count": len(messages)}


def available_models(base_url: str = "http://127.0.0.1:11434") -> list[str]:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/tags", timeout=5) as response:
            return [model["name"] for model in json.load(response).get("models", [])]
    except (urllib.error.URLError, KeyError, ValueError):
        return []
