"""Dependency-free browser UI for the memory comparison agent."""

from __future__ import annotations

import json
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from agent_memory import MemoryAgent, MemoryStore, available_models
from skill_memory import list_skills


ROOT = Path(__file__).resolve().parent
STORE = MemoryStore(ROOT / "memory.db")


class Handler(BaseHTTPRequestHandler):
    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            body = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/api/models":
            self.send_json({"models": available_models()})
        elif url.path == "/api/skills":
            self.send_json({"skills": list_skills()})
        elif url.path == "/api/memories":
            session = parse_qs(url.query).get("session", [""])[0]
            self.send_json({"memories": STORE.list(session)})
        elif url.path == "/api/session":
            session = parse_qs(url.query).get("session", [""])[0]
            if not STORE.has_session(session):
                self.send_json({"error": "Unknown session"}, 404)
            else:
                self.send_json({"history": STORE.history(session), "memories": STORE.list(session)})
        else:
            self.send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 65536:
                raise ValueError("Request too large")
            data = json.loads(self.rfile.read(length))
            if self.path == "/api/new":
                session = str(uuid.uuid4())
                STORE.new_session(session)
                self.send_json({"session": session})
            elif self.path == "/api/chat":
                session = str(data["session"])
                if not STORE.has_session(session):
                    raise ValueError("Unknown session; start a new chat")
                question = str(data["message"]).strip()
                if not question:
                    raise ValueError("Message is empty")
                model = str(data["model"])
                if model not in available_models():
                    raise ValueError("Model is not installed in Ollama")
                turns = int(data.get("history_turns", 3))
                if not 0 <= turns <= 30:
                    raise ValueError("History turns must be between 0 and 30")
                agent = MemoryAgent(STORE, model, str(data["mode"]), turns,
                                    skills_enabled=bool(data.get("skills_enabled", False)))
                result = agent.respond(session, STORE.history(session), question)
                self.send_json({**result, "memories": STORE.list(session)})
            else:
                self.send_json({"error": "Not found"}, 404)
        except (ValueError, KeyError, TypeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 502)


if __name__ == "__main__":
    print("Open http://127.0.0.1:8765", flush=True)
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
