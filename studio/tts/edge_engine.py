"""Microsoft Edge neural TTS — free, 0 VRAM, strong Urdu / Arabic / German coverage."""

from __future__ import annotations

import asyncio
from pathlib import Path

from studio.ffmpeg_tools import media_duration, run_ffmpeg
from studio.schemas import WordTiming
from studio.tts.base import SynthesisResult
from studio.tts.timing import estimate_word_timings


class EdgeEngine:
    name = "edge"

    def available(self) -> bool:
        try:
            import edge_tts  # noqa: F401

            return True
        except Exception:
            return False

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
        mp3_path = dest.with_suffix(".mp3")
        rate = _speed_to_rate(speed)
        words = asyncio.run(_synthesize_mp3(text, voice, mp3_path, rate))
        run_ffmpeg(["-i", str(mp3_path), "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", str(dest)])
        mp3_path.unlink(missing_ok=True)
        duration = media_duration(dest)
        if not words:
            words = estimate_word_timings(text, duration)
        return SynthesisResult(
            wav_path=dest,
            duration=duration,
            words=words,
            engine=self.name,
            voice=voice,
            sample_rate=24000,
        )


def _speed_to_rate(speed: float) -> str:
    pct = int(round((speed - 1.0) * 100))
    pct = max(min(pct, 50), -40)
    return f"{pct:+d}%"


async def _synthesize_mp3(text: str, voice: str, dest: Path, rate: str) -> list[WordTiming]:
    import edge_tts

    try:
        # edge-tts 7 sends sentence timings unless word timings are requested.
        communicate = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    except TypeError:
        communicate = edge_tts.Communicate(text, voice, rate=rate)
    words: list[WordTiming] = []
    with dest.open("wb") as handle:
        async for chunk in communicate.stream():
            kind = chunk.get("type")
            if kind == "audio":
                handle.write(chunk["data"])
            elif kind == "WordBoundary":
                start = float(chunk.get("offset", 0)) / 10_000_000
                duration = float(chunk.get("duration", 0)) / 10_000_000
                words.append(
                    WordTiming(
                        word=str(chunk.get("text") or "").strip(),
                        start=start,
                        end=start + max(duration, 0.04),
                    )
                )
    return [w for w in words if w.word]
