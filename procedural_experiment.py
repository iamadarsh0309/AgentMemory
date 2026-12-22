"""Compare skill application with procedural memory disabled and enabled."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from agent_memory import MemoryAgent, MemoryStore, available_models


CASES = [
    {
        "request": "Create a handoff from these notes: goal is to ship the dashboard; owner is Priya; next action is to review the chart labels.",
        "headings": ["HANDOFF CARD", "Goal:", "Owner:", "Next action:"],
        "facts": ["dashboard", "Priya", "chart labels"],
    },
    {
        "request": "Prepare incident triage from this report: the checkout page is failing for mobile users. We have not checked the logs yet.",
        "headings": ["INCIDENT TRIAGE", "Impact:", "First check:", "Next update:"],
        "facts": ["mobile", "checkout"],
    },
]


def run_case(model: str, index: int, enabled: bool, base_url: str) -> dict:
    case = CASES[index]
    with tempfile.TemporaryDirectory() as directory:
        store = MemoryStore(Path(directory) / "memory.db")
        agent = MemoryAgent(store, model, "stm", 0, base_url, enabled)
        result = agent.respond("test", [], case["request"])
    answer = result["answer"].strip()
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    headings_match = len(lines) == 4 and all(
        line.startswith(heading) for line, heading in zip(lines, case["headings"])
    )
    facts_match = all(fact.lower() in answer.lower() for fact in case["facts"])
    return {
        "model": model, "case": index + 1, "skills_enabled": enabled,
        "selected_skill": result["skill"]["name"] if result["skill"] else None,
        "answer": answer, "procedure_followed": headings_match,
        "facts_present": facts_match,
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Default: all installed Ollama models")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, default=Path("procedural_results.json"))
    args = parser.parse_args()
    models = args.models or available_models(args.base_url)
    if not models:
        parser.error("No Ollama models found")
    results = []
    for model in models:
        for index in range(len(CASES)):
            for enabled in (False, True):
                row = run_case(model, index, enabled, args.base_url)
                results.append(row)
                print(f"{model:18} case {index + 1} skills {'on ' if enabled else 'off'}: "
                      f"{'PASS' if row['procedure_followed'] and row['facts_present'] else 'FAIL'} | {row['answer']!r}",
                      flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
