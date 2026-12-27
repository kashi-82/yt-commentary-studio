"""Optional local voice-cloning slot (XTTS-v2 / Chatterbox) for a later phase."""

from __future__ import annotations

from pathlib import Path

from studio.tts.base import SynthesisResult


class CloneEngine:
    """Disabled in Phase 1. The router already knows how to call this interface."""

    name = "clone"

    def available(self) -> bool:
        return False

    def supports(self, language: str, voice: str) -> bool:
        return False

    def synthesize(
        self,
        text: str,
        dest: Path,
        *,
        language: str,
        voice: str,
        speed: float = 1.0,
    ) -> SynthesisResult:
        raise RuntimeError(
            "Local voice cloning is reserved for a later phase. "
            "Use a Kokoro or Edge neural preset."
        )
