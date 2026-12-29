"""Makes each video different from the ones before it.

YouTube judges a whole channel for mass-produced content, so a new color is not enough. The angle, the shape of the
story, the hook, the title and the wording change too, and all of it is checked against the latest videos.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field, ValidationError

from studio import cache
from studio.config import settings
from studio.schemas import ScriptPackage

KEEP = 60  # Videos to remember.
RECENT = 12  # Videos that a new script is compared with.
RUN = 5  # Words in a row that count as a repeated phrase.

# The order in which a story is told. Every line is an instruction for the script writer.
SHAPES = {
    "Result first": "Open with the finished result or the biggest moment, then go back and show how it got there.",
    "Problem and fix": "Open with the problem the people in the footage have. Every part moves one step closer to the fix, "
                       "and the ending shows the problem solved.",
    "Held secret": "Raise one clear question at the start. Give small honest clues, and answer it only near the end.",
    "Costly mistake": "Build the story around the one place where this can go wrong, why it matters, and how it is avoided here.",
    "Countdown": "Say how many steps or moments matter, then count through them so the viewer knows what is still to come.",
    "Honest verdict": "Judge it like a reviewer: what is clever, what is weak, and a clear personal verdict at the end.",
    "Why it works": "Treat every action as evidence and explain the reason behind it, until one idea explains all of it.",
    "Belief and reality": "Start from what most people would assume when they see this, then show where the footage proves otherwise.",
    "One person's choice": "Follow the main person: what they want, the choices they make, and what each choice leads to.",
    "Small to big": "Start with one tiny detail, and keep widening the view until its full meaning is clear.",
}


class Plan(BaseModel):
    """What one job may use, fixed at its first run so that a retry gives the same video."""

    shapes: list[str] = Field(default_factory=list)
    templates: list[str] = Field(default_factory=list)  # Used by the latest videos.
    hooks: list[str] = Field(default_factory=list)
    titles: list[str] = Field(default_factory=list)
    scripts: list[str] = Field(default_factory=list)
    template: str = ""
    turn: int = 0


def _file() -> Path:
    return settings.data_dir / "variety.json"


def history() -> list[dict[str, Any]]:
    """Oldest first."""
    try:
        items = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def remember(job_id: str, **fields: Any) -> None:
    items = history()
    entry = next((item for item in items if item.get("job") == job_id), None)
    if entry is None:
        entry = {"job": job_id, "at": round(time.time())}
        items.append(entry)
    entry.update(fields)
    cache.write_atomic(_file(), json.dumps(items[-KEEP:], ensure_ascii=False, indent=1))


def least_recent(names: Iterable[str], used: list[str]) -> list[str]:
    """Never used first, then the ones used longest ago."""
    last = {name: index for index, name in enumerate(used)}
    return sorted(names, key=lambda name: last.get(name, -1))


def plan_for(job_id: str, work: Path) -> Plan:
    path = work / "variety.json"
    try:
        return Plan.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        pass
    # A new script for the same video must differ from its old one, so the job's own entry counts as well.
    items = history()
    recent = items[-RECENT:]
    plan = Plan(
        shapes=least_recent(SHAPES, [str(item.get("shape")) for item in items])[:3],
        templates=[str(item["template"]) for item in items[-4:] if item.get("template")],
        hooks=[str(item["hook"]) for item in recent if item.get("hook")],
        titles=[str(item["title"]) for item in recent if item.get("title")],
        scripts=[str(item["script"]) for item in recent if item.get("script")],
    )
    save_plan(work, plan)
    return plan


def save_plan(work: Path, plan: Plan) -> None:
    cache.write_atomic(work / "variety.json", plan.model_dump_json(indent=1))


def turn_for(template: str, job_id: str) -> int:
    """How many earlier videos used this template."""
    return sum(item.get("template") == template and item.get("job") != job_id for item in history())


# --- Comparing words ---------------------------------------------------------


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def phrases(text: str, run: int = RUN) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i : i + run]) for i in range(len(words) - run + 1)}


def repeated_phrase(line: str, seen: set[tuple[str, ...]]) -> str:
    words = _words(line)
    for index in range(len(words) - RUN + 1):
        if tuple(words[index : index + RUN]) in seen:
            return " ".join(words[index : index + RUN])
    return ""


def likeness(text: str, others: Iterable[str]) -> float:
    """0 is new, 1 is the same sentence. Used for hooks and titles."""
    words = _words(text)
    if not words:
        return 0.0
    best = 0.0
    for other in others:
        theirs = _words(other)
        if not theirs:
            continue
        shared = len(set(words) & set(theirs)) / len(set(words) | set(theirs))
        # The same first words read as the same hook, whatever follows.
        opening = 0.45 if words[:2] == theirs[:2] else 0.0
        best = max(best, min(shared + opening, 1.0))
    return best


def share_new(script: str, others: Iterable[str]) -> float:
    """Share of the script's three-word runs that no recent script used."""
    mine = phrases(script, 3)
    theirs: set[tuple[str, ...]] = set()
    for other in others:
        theirs |= phrases(other, 3)
    return 1 - len(mine & theirs) / len(mine) if mine else 1.0


# --- The check shown with a finished video -------------------------------------


def upload_check(package: ScriptPackage, report: dict[str, Any], plan: Plan | None, *, rights: str) -> list[dict[str, Any]]:
    """Points to look at before uploading. These follow the platforms' published rules, but nobody can promise approval."""
    narrated = float(report.get("narrated_share") or 0)
    unbroken = float(report.get("longest_unbroken_source_seconds") or 0)
    points = [
        (narrated >= 0.7, f"Your commentary covers {narrated:.0%} of the video"),
        (unbroken <= 10, f"The longest piece of untouched footage is {unbroken:.0f} seconds"),
    ]
    if plan:
        new = share_new(package.script, plan.scripts)
        points.append((new >= 0.85, f"{new:.0%} of the wording is new compared with your last videos"))
        if plan.hooks:
            points.append((likeness(package.hook, plan.hooks) < 0.5, "The opening line differs from your last videos"))
    points.append((bool(rights.strip()), "You noted your right to use the footage" if rights.strip()
                   else "Note your right to use the footage: own video, license or permission"))
    return [{"ok": ok, "text": text} for ok, text in points]
