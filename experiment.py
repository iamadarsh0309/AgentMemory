"""Repeatable delayed-recall benchmark for local Ollama models."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

from agent_memory import MemoryAgent, MemoryStore, available_models


CASES = [
    ("My project codename is Maple.", "What is my project codename?", "Maple"),
    ("I am visiting Kyoto for the conference.", "Which city am I visiting for the conference?", "Kyoto"),
    ("My favorite tea is jasmine tea.", "What is my favorite tea?", "jasmine"),
    ("The report deadline is Thursday.", "When is the report deadline?", "Thursday"),
]
FILLERS = [
    "The garden has three oak trees.",
    "A blue notebook is on the shelf.",
    "The weather was cloudy this morning.",
    "I saw a documentary about coral reefs.",
    "The kitchen table is round.",
    "A neighbor adopted a small dog.",
]


def run_case(model: str, mode: str, case_index: int, turns: int, base_url: str) -> dict:
    fact, question, expected = CASES[case_index]
    with tempfile.TemporaryDirectory() as directory:
        store = MemoryStore(Path(directory) / "memory.db")
        agent = MemoryAgent(store, model, mode, turns, base_url)
        session_id = f"case-{case_index}"
        # The same transcript goes to each condition. The fact is outside the
        # recent window at test time; LTM can recover it from the memory tool.
        transcript = [(fact, "Understood.")]
        transcript += [(filler, "Understood.") for filler in FILLERS]
        if mode == "ltm":
            for user, _ in transcript:
                store.save(session_id, user)
        history = [item for user, assistant in transcript for item in (
            {"role": "user", "content": user}, {"role": "assistant", "content": assistant}
        )]
        result = agent.respond(session_id, history, question)
        answer = result["answer"]
        correct = bool(re.search(r"\b" + re.escape(expected) + r"\b", answer, re.I))
        return {
            "model": model, "mode": mode, "case": case_index + 1,
            "expected": expected, "answer": answer, "correct": correct,
            "retrieved": [entry["content"] for entry in result["retrieved"]],
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "duration_seconds": round((result["duration_ns"] or 0) / 1e9, 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Ollama model names (default: all installed)")
    parser.add_argument("--history-turns", type=int, default=3)
    parser.add_argument("--cases", nargs="+", type=int, choices=range(1, len(CASES) + 1))
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    models = args.models or available_models(args.base_url)
    if not models:
        parser.error("No Ollama models found. Start Ollama or pass --models.")
    if args.history_turns < 0 or args.history_turns >= len(FILLERS) + 1:
        parser.error("--history-turns must be between 0 and 6 for this benchmark")
    results = []
    for model in models:
        for case in args.cases or range(1, len(CASES) + 1):
            for mode in ("stm", "ltm"):
                row = run_case(model, mode, case - 1, args.history_turns, args.base_url)
                results.append(row)
                print(f"{model:18} {mode:3} case {case}: {'PASS' if row['correct'] else 'FAIL'} | {row['answer']!r}", flush=True)
    summary = {
        model: {mode: {
            "correct": sum(row["correct"] for row in results if row["model"] == model and row["mode"] == mode),
            "total": sum(1 for row in results if row["model"] == model and row["mode"] == mode),
        } for mode in ("stm", "ltm")} for model in models
    }
    payload = {"history_turns": args.history_turns, "summary": summary, "results": results}
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
