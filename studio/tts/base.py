"""TTS engine protocol so cloning models can plug in later."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from studio.schemas import WordTiming


@dataclass
class SynthesisResult:
    wav_path: Path
    duration: float
    words: list[WordTiming] = field(default_factory=list)
    engine: str = ""
    voice: str = ""
    sample_rate: int = 24000


class TTSEngine(Protocol):
    name: str

    def available(self) -> bool: ...

    def supports(self, language: str, voice: str) -> bool: ...

    def synthesize(
        self,
        text: str,
        dest: Path,
        *,
        language: str,
        voice: str,
        speed: float = 1.0,
    ) -> SynthesisResult: ...
