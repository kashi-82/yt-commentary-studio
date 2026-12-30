"""The local language models: Ollama, and the large models in studio.llama.

Models stay loaded between calls (`keep_alive`), and the VRAM manager unloads
them when the stage ends. Streaming lets a cancelled job stop mid-answer.
"""

from __future__ import annotations

import base64
import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import httpx

from studio import llama
from studio.config import settings
from studio.ffmpeg_tools import raise_if_cancelled
from studio.vram import unload_ollama, vram_manager

KEEP_ALIVE = "10m"
# One size everywhere: Ollama reloads the model whenever it changes.
NUM_CTX = 8192
# The language model does not fit on a 6 GB card, so a smaller context leaves more of it on the GPU.
LANGUAGE_CTX = 4096


def ollama_ready() -> bool:
    try:
        return httpx.get(f"{settings.ollama_url}/api/tags", timeout=1.5).status_code == 200
    except Exception:
        return False


def installed_models() -> set[str]:
    try:
        data = httpx.get(f"{settings.ollama_url}/api/tags", timeout=3.0).json()
        return {str(item.get("name")) for item in data.get("models") or []}
    except Exception:
        return set()


def story_ready() -> bool:
    """Whether the large models that watch and write are on this PC."""
    return llama.ready(settings.watch_model, settings.story_model)


@contextmanager
def loaded(model: str, *, spare_mb: int = 0) -> Iterator[Any]:
    """Keep one model on the card. Inside, `generate` with the same model does not load it again."""
    if llama.is_local(model):
        with vram_manager.occupy(f"llama:{model}", lambda: llama.Server(model, spare_mb)) as server:
            yield server
    else:
        with vram_manager.occupy(f"ollama:{model}", lambda: model, unloader=lambda _m: unload_ollama(model)):
            yield model


def language_model() -> str:
    """The strongest language model on this PC, otherwise the normal script model."""
    return settings.story_model if llama.ready(settings.story_model) else ollama_language_model()


def ollama_language_model() -> str:
    wanted = settings.ollama_language_model
    return wanted if wanted in installed_models() else settings.ollama_script_model


def writer_model(quality: str) -> str:
    if quality == "Story" and llama.ready(settings.story_model):
        return settings.story_model
    return settings.ollama_script_model if quality == "Fast" else ollama_language_model()


def generate(
    model: str,
    prompt: str,
    *,
    images: Sequence[Path | bytes] = (),
    labels: Sequence[str] = (),
    schema: dict[str, Any] | None = None,
    temperature: float = 0.7,
    num_ctx: int | None = None,
    num_predict: int = 1600,
    repeat_penalty: float = 1.0,
    think: int = 0,
) -> str:
    """think: words the model may use to reason first. Only the large models do that."""
    if llama.is_local(model):
        with loaded(model) as server:
            return server.generate(
                prompt, images=[item if isinstance(item, bytes) else Path(item).read_bytes() for item in images],
                labels=labels, schema=schema, temperature=temperature, num_predict=num_predict, repeat_penalty=repeat_penalty,
                think=think,
            )
    if num_ctx is None:
        num_ctx = LANGUAGE_CTX if model == settings.ollama_language_model else NUM_CTX
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "think": False,
        "keep_alive": KEEP_ALIVE,
        "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict,
                    "repeat_penalty": repeat_penalty},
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
    """A model sometimes gets stuck repeating itself or stops half-way, so a bad answer is asked for once more."""
    problem = ""
    for attempt in range(2):
        if attempt:
            kwargs = {**kwargs, "temperature": max(kwargs.get("temperature", 0.7), 0.5) + 0.2, "repeat_penalty": 1.1}
        try:
            data = extract_json(generate(model, prompt, schema=schema, **kwargs))
        except RuntimeError as exc:
            if "aborted" not in str(exc):
                raise
            problem = str(exc)
            continue
        if data is not None:
            return data
        problem = f"{model} returned text that is not valid JSON"
    raise ValueError(problem)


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
