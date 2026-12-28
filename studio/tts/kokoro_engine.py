"""Kokoro-82M via kokoro-onnx — fast local voices, ~300 MB VRAM or CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from studio.config import settings
from studio.tts.base import SynthesisResult
from studio.tts.timing import estimate_word_timings
from studio.voices import kokoro_lang_for_voice, language_info
from studio.vram import vram_manager


class KokoroEngine:
    name = "kokoro"

    def available(self) -> bool:
        try:
            import kokoro_onnx  # noqa: F401
        except Exception:
            return False
        return settings.kokoro_model.exists() and settings.kokoro_voices.exists()

    def supports(self, language: str, voice: str) -> bool:
        if voice and voice[:1].lower() in {"a", "b", "e", "f", "h", "i", "j", "p", "z"} and "_" in voice:
            return True
        return bool(language_info(language).get("kokoro_lang"))

    def session(self):
        """Hold the model across many lines; nested calls reuse it."""

        def _load():
            from kokoro_onnx import Kokoro

            return Kokoro(str(settings.kokoro_model), str(settings.kokoro_voices))

        return vram_manager.occupy("kokoro", _load)

    def synthesize(
        self,
        text: str,
        dest: Path,
        *,
        language: str,
        voice: str,
        speed: float = 1.0,
    ) -> SynthesisResult:
        dest.parent.mkdir(parents=True, exist_ok=True)
        lang = kokoro_lang_for_voice(voice, language)
        with self.session() as model:
            samples, sample_rate = model.create(
                text,
                voice=voice,
                speed=speed,
                lang=lang,
            )

        audio = np.asarray(samples, dtype=np.float32)
        sf.write(str(dest), audio, int(sample_rate))
        duration = float(len(audio) / float(sample_rate))
        return SynthesisResult(
            wav_path=dest,
            duration=duration,
            words=estimate_word_timings(text, duration),
            engine=self.name,
            voice=voice,
            sample_rate=int(sample_rate),
        )
