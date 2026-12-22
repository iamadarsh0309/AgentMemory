"""Disk-backed procedural memory: select reusable skills for a user request."""

from __future__ import annotations

import json
import re
from pathlib import Path


SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def list_skills(directory: Path = SKILLS_DIR) -> list[dict]:
    skills = []
    for path in sorted(directory.glob("*.json")):
        skill = json.loads(path.read_text())
        if not all(key in skill for key in ("name", "triggers", "instructions")):
            raise ValueError(f"Incomplete skill: {path.name}")
        skills.append(skill)
    return skills


def select_skill(request: str, directory: Path = SKILLS_DIR) -> dict | None:
    """Choose the best matching procedure; ties use filename order."""
    words = set(re.findall(r"[a-z0-9]+", request.lower()))
    matches = []
    for skill in list_skills(directory):
        score = sum(1 for trigger in skill["triggers"] if trigger.lower() in words)
        if score:
            matches.append((score, skill))
    return max(matches, key=lambda pair: pair[0])[1] if matches else None
