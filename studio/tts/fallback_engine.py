"""Deterministic offline voice used when neural engines are unavailable.

This keeps the full mastering + caption + render path testable on machines
without Kokoro weights or network access. It is a last-resort fallback, not
the studio voice Kashan should ship with.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from studio.schemas import WordTiming
from studio.tts.base import SynthesisResult
from studio.tts.timing import split_words


class FallbackEngine:
    name = "fallback"

    def available(self) -> bool:
        return True

    def supports(self, language: str, voice: str) -> bool:
        return True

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
        words = split_words(text) or ["..."]
        sample_rate = 24000
        speed = max(speed, 0.5)
        chunks: list[np.ndarray] = []
        timings: list[WordTiming] = []
        cursor = 0.0
        rng = np.random.default_rng(abs(hash(text)) % (2**32))

        for index, word in enumerate(words):
            letters = max(len(word), 1)
            duration = min(0.18 + letters * 0.045, 0.55) / speed
            n = int(sample_rate * duration)
            t = np.arange(n) / sample_rate
            base = 140 + (index % 7) * 12 + (sum(ord(c) for c in word) % 40)
            tone = 0.22 * np.sin(2 * math.pi * base * t)
            tone += 0.08 * np.sin(2 * math.pi * base * 2 * t)
            envelope = np.hanning(n)
            noise = 0.015 * rng.standard_normal(n)
            chunk = ((tone + noise) * envelope).astype(np.float32)
            gap = np.zeros(int(sample_rate * 0.045 / speed), dtype=np.float32)
            chunks.append(chunk)
            chunks.append(gap)
            timings.append(WordTiming(word=word, start=cursor, end=cursor + duration))
            cursor += duration + (len(gap) / sample_rate)

        audio = np.concatenate(chunks) if chunks else np.zeros(sample_rate // 5, dtype=np.float32)
        pcm = np.clip(audio * 32767, -32767, 32767).astype(np.int16)
        with wave.open(str(dest), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(pcm.tobytes())
        duration = len(pcm) / sample_rate
        return SynthesisResult(
            wav_path=dest,
            duration=duration,
            words=timings,
            engine=self.name,
            voice=voice or "fallback",
            sample_rate=sample_rate,
        )
