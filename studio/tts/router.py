"""Dual free TTS router: Kokoro for speed, Edge for Urdu/Arabic/German and fallbacks."""

from __future__ import annotations

from pathlib import Path

from studio.tts.base import SynthesisResult, TTSEngine
from studio.tts.clone_engine import CloneEngine
from studio.tts.edge_engine import EdgeEngine
from studio.tts.fallback_engine import FallbackEngine
from studio.tts.kokoro_engine import KokoroEngine
from studio.voices import LANGUAGES, default_voice_id, parse_voice_id


class TTSRouter:
    def __init__(self) -> None:
        self.kokoro = KokoroEngine()
        self.edge = EdgeEngine()
        self.clone = CloneEngine()
        self.fallback = FallbackEngine()

    def engines(self) -> dict[str, TTSEngine]:
        return {
            "kokoro": self.kokoro,
            "edge": self.edge,
            "clone": self.clone,
            "fallback": self.fallback,
        }

    def resolve(self, language: str, voice_id: str | None, *, allow_fallback: bool = True) -> tuple[TTSEngine, str]:
        chosen = voice_id or default_voice_id(language)
        engine_name, voice = parse_voice_id(chosen)
        engine = self.engines().get(engine_name)

        if engine_name == "clone":
            if self.clone.available():
                return self.clone, voice
            engine_name = (LANGUAGES.get(language) or {}).get("default_engine", "edge")
            engine = self.engines()[engine_name]
            voice = parse_voice_id(default_voice_id(language))[1]

        if engine and engine.available() and engine.supports(language, voice):
            return engine, voice

        # Prefer the language default, then the other neural engine, then offline fallback.
        default_engine = (LANGUAGES.get(language) or {}).get("default_engine", "edge")
        order = [default_engine, "kokoro" if default_engine != "kokoro" else "edge", "edge"]
        seen: set[str] = set()
        for name in order:
            if name in seen:
                continue
            seen.add(name)
            candidate = self.engines()[name]
            if candidate.available() and candidate.supports(language, voice):
                fallback_voice = voice
                if name != engine_name:
                    fallback_voice = parse_voice_id(default_voice_id(language))[1]
                    if name == "edge" and not fallback_voice.endswith("Neural"):
                        # Keep an Edge neural voice for this language.
                        from studio.voices import VOICE_PRESETS

                        for preset in VOICE_PRESETS.get(language, []):
                            if preset["engine"] == "edge":
                                fallback_voice = preset["voice"]
                                break
                return candidate, fallback_voice

        if allow_fallback:
            return self.fallback, voice or "fallback"
        raise RuntimeError(f"No TTS engine available for language '{language}'.")

    def synthesize(
        self,
        text: str,
        dest: Path,
        *,
        language: str,
        voice_id: str | None = None,
        speed: float = 1.0,
        allow_fallback: bool = True,
    ) -> SynthesisResult:
        engine, voice = self.resolve(language, voice_id, allow_fallback=allow_fallback)
        try:
            return engine.synthesize(text, dest, language=language, voice=voice, speed=speed)
        except Exception:
            if engine.name != "edge" and self.edge.available():
                edge_voice = voice
                from studio.voices import VOICE_PRESETS

                for preset in VOICE_PRESETS.get(language, []):
                    if preset["engine"] == "edge":
                        edge_voice = preset["voice"]
                        break
                try:
                    return self.edge.synthesize(
                        text, dest, language=language, voice=edge_voice, speed=speed
                    )
                except Exception:
                    pass
            if allow_fallback:
                return self.fallback.synthesize(
                    text, dest, language=language, voice="fallback", speed=speed
                )
            raise


def synthesize_script(
    text: str,
    dest: Path,
    *,
    language: str,
    voice_id: str | None = None,
    allow_fallback: bool = True,
) -> SynthesisResult:
    return TTSRouter().synthesize(
        text,
        dest,
        language=language,
        voice_id=voice_id,
        allow_fallback=allow_fallback,
    )
