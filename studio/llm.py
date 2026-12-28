"""Ollama client shared by the vision and script stages.

Models stay loaded between calls (`keep_alive`), and the VRAM manager unloads
them when the stage ends. Streaming lets a cancelled job stop mid-answer.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Sequence

import httpx

from studio.config import settings
from studio.ffmpeg_tools import raise_if_cancelled

KEEP_ALIVE = "10m"
# One size everywhere: Ollama reloads the model whenever it changes.
NUM_CTX = 8192


def ollama_ready() -> bool:
    try:
        return httpx.get(f"{settings.ollama_url}/api/tags", timeout=1.5).status_code == 200
    except Exception:
        return False


def generate(
    model: str,
    prompt: str,
    *,
    images: Sequence[Path | bytes] = (),
    schema: dict[str, Any] | None = None,
    temperature: float = 0.7,
    num_ctx: int = NUM_CTX,
    num_predict: int = 1600,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "think": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict},
    }
    if images:
        payload["images"] = [
            base64.b64encode(item if isinstance(item, bytes) else Path(item).read_bytes()).decode("ascii")
            for item in images
        ]
    if schema:
        payload["format"] = schema
    parts: list[str] = []
    # The read timeout covers model load plus prompt evaluation, not the whole answer.
    timeout = httpx.Timeout(20.0, read=240.0)
    with httpx.stream("POST", f"{settings.ollama_url}/api/generate", json=payload, timeout=timeout) as response:
        if response.status_code >= 400:
            response.read()
            raise RuntimeError(f"Ollama {response.status_code}: {response.text[:300]}")
        for line in response.iter_lines():
            raise_if_cancelled()
            if not line:
                continue
            chunk = json.loads(line)
            if chunk.get("error"):
                raise RuntimeError(f"Ollama: {chunk['error']}")
            parts.append(chunk.get("response") or "")
            if chunk.get("done"):
                break
    return "".join(parts).strip()


def generate_json(model: str, prompt: str, schema: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    raw = generate(model, prompt, schema=schema, **kwargs)
    data = extract_json(raw)
    if data is None:
        raise ValueError(f"{model} returned text that is not valid JSON")
    return data


def extract_json(raw: str) -> dict[str, Any] | None:
    raw = (raw or "").strip()
    candidates = [raw]
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        candidates.append(match.group(0))
    for item in candidates:
        try:
            data = json.loads(item)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None
