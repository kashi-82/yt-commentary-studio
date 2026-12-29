"""Libra TTS: realistic voices on this PC in 16 languages, Urdu and Hindi included. Apache-2.0 code and weights."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
from pathlib import Path
from queue import Empty, Queue

import soundfile as sf

from studio.config import settings
from studio.ffmpeg_tools import raise_if_cancelled, run_ffmpeg
from studio.tts.base import SynthesisResult
from studio.tts.timing import estimate_word_timings
from studio.voices import LIBRA_LANGUAGES, iso_of
from studio.vram import vram_manager

REPO = "Ekam/Libra-TTS"
REVISION = "a29b9e64155bffd08966f180502ca412cb358c92"
RATE = 24000
# The first start downloads about 1.3 GB.
START_SECONDS = 1800
LINE_SECONDS = 240


def _model_folder() -> str:
    import torch
    from huggingface_hub import snapshot_download

    weights = ["model.safetensors", "codec.safetensors"] if torch.cuda.is_available() else ["onnx/*"]
    wanted = ["config.json", "tokenizer.json", "frontend/*", *weights]
    try:
        return snapshot_download(REPO, revision=REVISION, allow_patterns=wanted, local_files_only=True)
    except Exception:
        return snapshot_download(REPO, revision=REVISION, allow_patterns=wanted)


class _Worker:
    def __init__(self) -> None:
        folder = _model_folder()
        if not all((Path(folder) / name).exists() for name in ("config.json", "tokenizer.json")):
            raise RuntimeError("The Libra voice model did not download completely. Check the internet connection.")
        self.log = settings.data_dir / "libra.log"
        with self.log.open("w", encoding="utf-8") as errors:
            self.process = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-m", "studio.tts.libra_worker", folder],
                cwd=settings.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        self.lines: Queue[str | None] = Queue()
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self._answer(START_SECONDS)
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _answer(self, seconds: float) -> dict:
        waited = 0.0
        while waited < seconds:
            raise_if_cancelled()
            try:
                line = self.lines.get(timeout=0.5)
            except Empty:
                waited += 0.5
                continue
            if line is None:
                break
            data = json.loads(line)
            if data.get("error"):
                raise RuntimeError(f"Libra voice: {data['error']}")
            return data
        tail = self.log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
        raise RuntimeError(f"The Libra voice stopped answering. {' '.join(tail)[:200]}")

    def speak(self, **ask: str) -> dict:
        self.process.stdin.write(json.dumps(ask, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        return self._answer(LINE_SECONDS)

    def close(self) -> None:
        self.process.kill()
        self.process.wait(timeout=10)


class LibraEngine:
    name = "libra"

    def available(self) -> bool:
        return importlib.util.find_spec("libra_tts") is not None

    def supports(self, language: str, voice: str) -> bool:
        return iso_of(language) in LIBRA_LANGUAGES

    def session(self):
        """Hold the model across many lines; nested calls reuse it."""
        return vram_manager.occupy("libra", _Worker)

    def synthesize(self, text: str, dest: Path, *, language: str, voice: str, speed: float = 1.0) -> SynthesisResult:
        """voice is a name with an optional delivery: "omar" or "omar+documentary"."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        name, _, mood = voice.partition("+")
        spoken = dest if speed == 1.0 else dest.with_name(f"{dest.stem}_normal.wav")
        with self.session() as worker:
            worker.speak(text=text, voice=name, lang=iso_of(language), style=mood, dest=str(spoken))
        if spoken != dest:
            run_ffmpeg(["-i", str(spoken), "-af", f"atempo={speed:.3f}", "-ar", str(RATE), "-ac", "1", str(dest)])
            spoken.unlink(missing_ok=True)
        duration = sf.info(str(dest)).duration
        return SynthesisResult(
            wav_path=dest, duration=duration, words=estimate_word_timings(text, duration), engine=self.name,
            voice=voice, sample_rate=RATE,
        )
