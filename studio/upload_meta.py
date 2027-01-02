"""Upload-ready titles, captions, descriptions and tags, written from the finished script."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from studio import llm
from studio.cache import write_atomic
from studio.schemas import ScriptPackage

SHORTS_FILE = "Shorts - caption.txt"
LONG_FILE = "Long - title & description.txt"


def chapters(package: ScriptPackage) -> list[str]:
    lines = []
    for cue in package.cues:
        if not cue.chapter:
            continue
        stamp = _stamp(cue.start)
        label = " ".join(cue.chapter.split())
        if not lines or not lines[-1].endswith(label):
            lines.append(f"{stamp} {label}")
    return lines


def fallback_metadata(package: ScriptPackage, output_format: str) -> dict[str, Any]:
    """A usable upload text when the local model is offline."""
    language = package.language
    hook = package.hook or package.title
    summary = package.description or package.script[:400]
    words = _keywords(package)
    shorts_tags = _hashtags(words, shorts=True)
    long_tags = _hashtags(words, shorts=False)[:5]
    title = _clip(package.title or hook, 99)
    chapter_lines = chapters(package)
    long_description = "\n\n".join(
        part
        for part in (
            hook,
            summary,
            "Chapters\n" + "\n".join(chapter_lines) if chapter_lines else "",
            "If this helped, subscribe for the next one.",
            " ".join(long_tags),
        )
        if part
    )
    shorts_caption = "\n\n".join(part for part in (hook, summary[:220], " ".join(shorts_tags)) if part)
    data: dict[str, Any] = {"language": language, "source": "script"}
    if output_format in {"shorts", "both"}:
        data["shorts"] = {"caption": shorts_caption, "hashtags": shorts_tags}
    if output_format in {"long", "both"}:
        data["long"] = {
            "title": title,
            "description": long_description,
            "hashtags": long_tags,
            "tags": ", ".join(tag.lstrip("#") for tag in long_tags + [f"#{word}" for word in words[:8]]),
        }
    return data


def generate_metadata(package: ScriptPackage, output_format: str) -> dict[str, Any]:
    fallback = fallback_metadata(package, output_format)
    if not llm.ollama_ready() and not llm.story_ready():
        return fallback
    prompt = (
        f"Write upload metadata in the language of this script ({package.language}). "
        "Use only facts from the script. Do not invent names or numbers.\n"
        f"Title: {package.title}\nHook: {package.hook}\nDescription: {package.description}\n"
        f"Script:\n{package.script[:3500]}\n"
        f"Chapters:\n" + ("\n".join(chapters(package)) or "none") + "\n"
        "Return JSON with keys shorts and long. "
        "shorts.caption is an engaging caption for YouTube Shorts, TikTok or Reels. "
        "shorts.hashtags is 5 to 15 hashtags, broad and niche, and must include #shorts. "
        "long.title is under 100 characters, click-worthy and not misleading. "
        "long.description has a hook, a summary, chapters with timestamps when given, and a short call to action. "
        "long.hashtags has 3 to 5 hashtags. long.tags is a comma-separated tag list."
    )
    schema = {
        "type": "object",
        "properties": {
            "shorts": {"type": "object"},
            "long": {"type": "object"},
        },
    }
    try:
        data = llm.generate_json(llm.writer_model("Best"), prompt, schema, temperature=0.4)
    except Exception:
        return fallback
    return _clean(data, fallback, output_format)


def write_metadata(folder: Path, package: ScriptPackage, output_format: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    payload = data or generate_metadata(package, output_format)
    payload["language"] = package.language
    if payload.get("shorts"):
        write_atomic(folder / SHORTS_FILE, _shorts_text(payload["shorts"]))
    if payload.get("long"):
        write_atomic(folder / LONG_FILE, _long_text(payload["long"]))
    existing = {}
    meta_path = folder / "metadata.json"
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
    existing["upload"] = payload
    write_atomic(meta_path, json.dumps(existing, indent=2, ensure_ascii=False))
    write_atomic(folder / "upload.json", json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def load_metadata(folder: Path) -> dict[str, Any] | None:
    try:
        return json.loads((folder / "upload.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _clean(data: dict[str, Any], fallback: dict[str, Any], output_format: str) -> dict[str, Any]:
    out = {"language": fallback.get("language"), "source": "model"}
    if output_format in {"shorts", "both"}:
        shorts = data.get("shorts") if isinstance(data.get("shorts"), dict) else {}
        tags = _normalize_tags(shorts.get("hashtags"), shorts=True) or fallback["shorts"]["hashtags"]
        caption = str(shorts.get("caption") or fallback["shorts"]["caption"]).strip()
        if "#shorts" not in caption.lower():
            caption = caption.rstrip() + "\n\n#shorts"
        out["shorts"] = {"caption": caption, "hashtags": tags}
    if output_format in {"long", "both"}:
        long = data.get("long") if isinstance(data.get("long"), dict) else {}
        tags = _normalize_tags(long.get("hashtags"), shorts=False)[:5] or fallback["long"]["hashtags"]
        title = _clip(str(long.get("title") or fallback["long"]["title"]), 99)
        description = str(long.get("description") or fallback["long"]["description"]).strip()
        tag_line = str(long.get("tags") or fallback["long"]["tags"]).strip()
        out["long"] = {"title": title, "description": description, "hashtags": tags, "tags": tag_line}
    return out


def _shorts_text(item: dict[str, Any]) -> str:
    tags = " ".join(item.get("hashtags") or [])
    caption = str(item.get("caption") or "").strip()
    if tags and tags not in caption:
        caption = caption + "\n\n" + tags
    return caption + "\n"


def _long_text(item: dict[str, Any]) -> str:
    return (
        f"Title: {item.get('title') or ''}\n\n"
        f"{item.get('description') or ''}\n\n"
        f"Hashtags: {' '.join(item.get('hashtags') or [])}\n"
        f"Tags: {item.get('tags') or ''}\n"
    )


def _keywords(package: ScriptPackage) -> list[str]:
    blob = " ".join([package.title, package.hook, " ".join(package.tags), package.script[:500]])
    words = re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", blob)
    seen: list[str] = []
    for word in words:
        low = word.lower()
        if low not in seen and low not in {"the", "and", "for", "with", "this", "that", "from"}:
            seen.append(low)
    return seen[:12] or ["commentary", "explained"]


def _hashtags(words: list[str], *, shorts: bool) -> list[str]:
    tags = ["#shorts"] if shorts else []
    for word in words:
        tag = "#" + re.sub(r"[^A-Za-z0-9]", "", word)
        if len(tag) > 2 and tag.lower() not in {item.lower() for item in tags}:
            tags.append(tag)
        if len(tags) >= (12 if shorts else 5):
            break
    while shorts and len(tags) < 5:
        tags.append(f"#clip{len(tags)}")
    return tags[:15]


def _normalize_tags(value: Any, *, shorts: bool) -> list[str]:
    if isinstance(value, str):
        parts = re.split(r"[\s,]+", value)
    elif isinstance(value, list):
        parts = [str(item) for item in value]
    else:
        return []
    tags = []
    for part in parts:
        text = part.strip()
        if not text:
            continue
        if not text.startswith("#"):
            text = "#" + text
        if text.lower() not in {item.lower() for item in tags}:
            tags.append(text)
    if shorts and "#shorts" not in {item.lower() for item in tags}:
        tags.insert(0, "#shorts")
    return tags[:15]


def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _stamp(seconds: float) -> str:
    total = max(int(seconds), 0)
    return f"{total // 60}:{total % 60:02d}"
