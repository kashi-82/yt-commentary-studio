"""Sequential VRAM manager: only one GPU model is resident at a time."""

from __future__ import annotations

import gc
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from studio.config import settings


UnloadFn = Callable[[Any], None]


def _cuda_empty() -> None:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def unload_ollama(model: str | None = None) -> None:
    """Ask Ollama to drop a model immediately (`keep_alive: 0`)."""
    try:
        import httpx

        names = [model] if model else [settings.ollama_vision_model, settings.ollama_script_model]
        for name in names:
            if not name:
                continue
            httpx.post(
                f"{settings.ollama_url}/api/generate",
                json={"model": name, "prompt": "", "keep_alive": 0, "stream": False},
                timeout=8.0,
            )
    except Exception:
        pass


def default_unload(model: Any) -> None:
    closer = getattr(model, "close", None) or getattr(model, "unload", None)
    if callable(closer):
        try:
            closer()
        except Exception:
            pass
    del model


@dataclass
class SequentialVramManager:
    """Guarantee a single GPU occupant so a 6 GB card never loads two models."""

    budget_mb: int = 6144
    _lock: threading.RLock = field(default_factory=threading.RLock)
    _holder_name: str | None = None
    _holder_model: Any = None
    _unloader: UnloadFn | None = None
    history: list[str] = field(default_factory=list)

    @property
    def current(self) -> str | None:
        return self._holder_name

    def release(self) -> None:
        with self._lock:
            self._release_unlocked()

    def _release_unlocked(self) -> None:
        name = self._holder_name
        model = self._holder_model
        unloader = self._unloader or default_unload
        self._holder_name = None
        self._holder_model = None
        self._unloader = None
        if model is not None:
            try:
                unloader(model)
            except Exception:
                pass
        if name and name.startswith("ollama:"):
            unload_ollama(name.split(":", 1)[1])
        else:
            unload_ollama()
        gc.collect()
        _cuda_empty()
        if name:
            self.history.append(f"released:{name}")

    @contextmanager
    def occupy(
        self,
        name: str,
        loader: Callable[[], Any],
        unloader: UnloadFn | None = None,
    ) -> Iterator[Any]:
        with self._lock:
            if self._holder_name and self._holder_name != name:
                self._release_unlocked()
            elif self._holder_name == name and self._holder_model is not None:
                yield self._holder_model
                return
            model = loader()
            self._holder_name = name
            self._holder_model = model
            self._unloader = unloader
            self.history.append(f"loaded:{name}")
        try:
            yield model
        finally:
            self.release()

    def snapshot(self) -> dict[str, Any]:
        return {
            "current": self._holder_name,
            "budget_mb": self.budget_mb,
            "history": list(self.history[-20:]),
        }


vram_manager = SequentialVramManager(budget_mb=settings.vram_budget_mb)
