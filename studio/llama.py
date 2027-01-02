"""The large local model that watches the video and writes the script.

It does not fit on a 6 GB card, so llama.cpp keeps the busiest parts there and the rest in normal memory.
One server runs at a time, and it ends together with the studio.
"""

from __future__ import annotations

import base64
import json
import socket
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Sequence

import httpx

from studio.config import settings
from studio.ffmpeg_tools import raise_if_cancelled

CONTEXT = 8192
# Card memory left for Windows and open programs. With too little, reading a picture takes four times as long.
FREE_MB = 1000
RESTARTS = 2  # For each server, when another program has taken the card memory.
START_LIMIT = 240  # Seconds. The first start after a reboot reads the whole model from the disk.


@dataclass(frozen=True)
class Model:
    files: tuple[str, ...]
    flags: tuple[str, ...]
    top_k: int
    picture_file: str = ""


# Files, sizes and checksums are in scripts/download_models.py.
MODELS = {
    "gemma4-26b": Model(
        ("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",), ("--fit", "on", "-t", "8", "-ub", "1024"), 64,
        "gemma-4-26B-A4B-it-qat-mmproj-Q8.gguf",
    ),
}


def is_local(model: str) -> bool:
    return model in MODELS


def ready(*models: str) -> bool:
    """Whether the program and the model files are on this PC."""
    folder = settings.big_models_dir
    names = [name for model in models for name in (*MODELS[model].files, MODELS[model].picture_file) if name]
    return (folder / "llama-server" / "llama-server.exe").exists() and all((folder / name).exists() for name in names)


class Server:
    """One running model."""

    def __init__(self, name: str) -> None:
        self.name, self.top_k = name, MODELS[name].top_k
        self._restarts = 0
        self._start()

    def _start(self) -> None:
        model, folder = MODELS[self.name], settings.big_models_dir
        self._best, self._crowded = 0.0, False
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        command = [
            str(folder / "llama-server" / "llama-server.exe"), "-m", str(folder / model.files[0]),
            "--host", "127.0.0.1", "--port", str(port), "-np", "1", "--jinja", "-c", str(CONTEXT),
            # By default 8 GB of normal memory is set aside for old prompts, which the model itself needs more.
            "--cache-ram", "0", *model.flags,
            "--fit-target", str(FREE_MB),
        ]
        if model.picture_file:
            command += ["--mmproj", str(folder / model.picture_file)]
        self.url = f"http://127.0.0.1:{port}"
        self._log_path = settings.data_dir / "llama.log"
        with self._log_path.open("wb") as log:
            self._process = subprocess.Popen(
                command, stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        self._leash = _end_with_us(self._process)
        try:
            self._wait()
        except BaseException:
            self.close()
            raise

    def _wait(self) -> None:
        limit = time.monotonic() + START_LIMIT
        while time.monotonic() < limit:
            raise_if_cancelled()
            if self._process.poll() is not None:
                raise RuntimeError(f"{self.name} did not start: {self._last_words()}")
            try:
                if httpx.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"{self.name} did not start in {START_LIMIT} seconds")

    def _last_words(self) -> str:
        try:
            return " ".join(self._log_path.read_text(encoding="utf-8", errors="replace").split())[-300:]
        except OSError:
            return "no log"

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()

    def generate(
        self, prompt: str, *, images: Sequence[bytes], labels: Sequence[str], schema: dict[str, Any] | None,
        temperature: float, num_predict: int, repeat_penalty: float, think: int = 0,
    ) -> str:
        if self._crowded and self._restarts < RESTARTS:
            # A browser that opens now can make this six times slower. A new start fits the model to the memory that is left.
            self._restarts += 1
            self.close()
            self._start()
        content: list[dict[str, Any]] = []
        for index, image in enumerate(images):
            if index < len(labels):
                content.append({"type": "text", "text": labels[index]})
            data = base64.b64encode(image).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
        content.append({"type": "text", "text": prompt})
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": content}], "stream": True, "cache_prompt": True,
            "temperature": temperature, "top_p": 0.95, "top_k": self.top_k, "max_tokens": num_predict + think,
            "repeat_penalty": repeat_penalty, "chat_template_kwargs": {"enable_thinking": think > 0},
        }
        if think:
            payload["thinking_budget_tokens"] = think
        if schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
        parts: list[str] = []
        # Reading ten pictures takes the most time before the first word.
        with httpx.stream(
            "POST", f"{self.url}/v1/chat/completions", json=payload, timeout=httpx.Timeout(20.0, read=900.0)
        ) as response:
            if response.status_code >= 400:
                response.read()
                raise RuntimeError(f"{self.name} {response.status_code}: {response.text[:300]}")
            for line in response.iter_lines():
                raise_if_cancelled()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("error"):
                    raise RuntimeError(f"{self.name}: {str(chunk['error'])[:300]}")
                self._watch_speed(chunk.get("timings") or {})
                for choice in chunk.get("choices") or []:
                    parts.append((choice.get("delta") or {}).get("content") or "")
        return "".join(parts).strip()

    def _watch_speed(self, timings: dict[str, Any]) -> None:
        """The server sends its speed with the last part of an answer."""
        speed = float(timings.get("predicted_per_second") or 0)
        if int(timings.get("predicted_n") or 0) < 30 or speed <= 0:
            return
        self._best = max(self._best, speed)
        self._crowded = speed < self._best * 0.45


def _end_with_us(process: subprocess.Popen) -> Any:
    """Windows ends the server when the studio ends, even after a crash. Otherwise it would keep the card full."""
    try:
        import ctypes
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [("times", ctypes.c_int64 * 2), ("flags", wintypes.DWORD), ("sizes", ctypes.c_size_t * 2),
                        ("processes", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("classes", wintypes.DWORD * 2)]

        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        job = kernel.CreateJobObjectW(None, None)
        limits = Extended()
        limits.basic.flags = 0x2000  # Kill the processes when the last handle to the job closes.
        kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
        kernel.AssignProcessToJobObject(job, int(process._handle))
        return job
    except (ImportError, AttributeError, OSError):
        return None
