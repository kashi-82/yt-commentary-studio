"""Record the narration one line at a time.

Per-line recording gives exact line boundaries, lets an edited line be
re-recorded alone, and keeps the pauses under our control.
"""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from studio.align import merge_timings
from studio.cache import write_atomic
from studio.config import settings
from studio.ffmpeg_tools import raise_if_cancelled
from studio.schemas import EditCue, WordTiming
from studio.tts.base import SynthesisResult
from studio.tts.router import TTSRouter
from studio.tts.timing import estimate_word_timings

LogFn = Callable[[str], None]

RATE = 24000
# Mastering trims silences beyond 0.38 s, so pauses stay under that.
PAUSE_AFTER = {"hook": 0.34, "beat": 0.2, "payoff": 0.3}


def record_lines(
    router: TTSRouter,
    cues: list[EditCue],
    dest: Path,
    *,
    language: str,
    voice_id: str,
    allow_fallback: bool,
    speed: float = 1.0,
    log: LogFn | None = None,
) -> SynthesisResult:
    """Write the full voice track and set every cue's start and end to its real position."""
    log = log or (lambda _msg: None)
    engine, voice = router.resolve(language, voice_id, allow_fallback=allow_fallback)
    session = engine.session() if hasattr(engine, "session") else nullcontext()
    chunks: list[np.ndarray] = []
    words: list[WordTiming] = []
    cursor = 0.0
    reused = 0
    engines: set[tuple[str, str]] = set()
    with session:
        for index, cue in enumerate(cues):
            raise_if_cancelled()
            audio, line_words, used, hit = _line(router, cue.narration, language, voice_id, allow_fallback, speed)
            reused += hit
            _note_line(dest, index, len(cues), hit)
            if index and (used[0] == "fallback") != any(name == "fallback" for name, _ in engines):
                raise RuntimeError(
                    f"The {engine.name} voice stopped answering at line {index + 1}. "
                    "Check the internet connection and continue the job; the finished lines are kept."
                )
            engines.add(used)
            duration = len(audio) / RATE
            cue.start = cursor
            cue.word_count = len(line_words)
            for word in line_words:
                words.append(
                    WordTiming(word=word.word, start=cursor + word.start, end=cursor + min(word.end, duration))
                )
            pause = 0.0 if index == len(cues) - 1 else min(PAUSE_AFTER.get(cue.role, 0.2) / speed, 0.36)
            chunks.append(audio)
            chunks.append(np.zeros(int(pause * RATE), dtype=np.float32))
            cursor += duration + int(pause * RATE) / RATE
            cue.end = cursor
    if reused:
        log(f"Reused {reused} of {len(cues)} recorded lines")
    if len(engines) > 1 or any(name != engine.name for name, _ in engines):
        log("WARNING: some lines were spoken by a backup voice: " + ", ".join(sorted(f"{n}:{v}" for n, v in engines)))
    elif engine.name == "fallback":
        log("WARNING: no real voice engine was available, so the narration is a placeholder tone")
    dest.parent.mkdir(parents=True, exist_ok=True)
    audio = np.concatenate(chunks) if chunks else np.zeros(RATE // 5, dtype=np.float32)
    temp = dest.with_name(dest.stem + ".part.wav")
    sf.write(str(temp), audio, RATE)
    temp.replace(dest)
    name, spoken_voice = next(iter(engines)) if len(engines) == 1 else (engine.name, voice)
    return SynthesisResult(
        wav_path=dest,
        duration=len(audio) / RATE,
        words=words,
        engine=name,
        voice=spoken_voice,
        sample_rate=RATE,
    )


def _note_line(dest: Path, index: int, total: int, reused: bool) -> None:
    """Remember how far a long voiceover got, so a restart can say what was kept."""
    note = dest.with_name("voice_progress.json")
    write_atomic(
        note,
        json.dumps({"done": index + 1, "total": total, "reused": reused, "updated": time.time()}),
    )


def _line(
    router: TTSRouter, text: str, language: str, voice_id: str, allow_fallback: bool, speed: float
) -> tuple[np.ndarray, list[WordTiming], tuple[str, str], bool]:
    folder = settings.cache_dir / "voice"
    version = "v1" if speed == 1.0 else f"v1@{speed:.2f}"
    key = hashlib.sha256(f"{version}|{voice_id}|{language}|{text}".encode("utf-8")).hexdigest()[:24]
    wav, meta = folder / f"{key}.wav", folder / f"{key}.json"
    if wav.exists() and meta.exists():
        try:
            info = json.loads(meta.read_text(encoding="utf-8"))
            audio, _ = sf.read(str(wav), dtype="float32")
            return audio, [WordTiming(**w) for w in info["words"]], (info["engine"], info["voice"]), True
        except Exception:
            pass
    folder.mkdir(parents=True, exist_ok=True)
    result = _synthesize(router, text, wav, language, voice_id, allow_fallback, speed)
    audio, rate = sf.read(str(wav), dtype="float32", always_2d=True)
    audio, words = _trim(audio.mean(axis=1), rate, _script_words(text, result))
    if rate != RATE:
        raise RuntimeError(f"Unexpected voice sample rate {rate}")
    temp_wav = wav.with_name(wav.stem + ".part.wav")
    sf.write(str(temp_wav), audio, RATE)
    temp_wav.replace(wav)
    requested = voice_id.split(":", 1)[0]
    if result.engine == requested:
        # Never cache a backup voice under the requested voice's key.
        write_atomic(
            meta,
            json.dumps(
                {"engine": result.engine, "voice": result.voice, "words": [w.model_dump() for w in words]},
                ensure_ascii=False,
            ),
        )
    return audio, words, (result.engine, result.voice), False


def _synthesize(
    router: TTSRouter, text: str, wav: Path, language: str, voice_id: str, allow_fallback: bool, speed: float
) -> SynthesisResult:
    """Edge drops requests, sometimes several in a row, so keep trying before accepting a backup voice."""
    if voice_id.startswith("edge:"):
        for wait in (1.0, 2.0, 5.0, 10.0, 20.0):
            raise_if_cancelled()
            try:
                return router.synthesize(
                    text, wav, language=language, voice_id=voice_id, speed=speed, allow_fallback=False
                )
            except Exception:
                time.sleep(wait)
    return router.synthesize(
        text, wav, language=language, voice_id=voice_id, speed=speed, allow_fallback=allow_fallback
    )


def _script_words(text: str, result: SynthesisResult) -> list[WordTiming]:
    """Keep the script's spelling and punctuation, with the engine's times where it sent them."""
    script = estimate_word_timings(text, result.duration)
    if len(script) <= 1 and len(result.words) > 1:
        # Languages written without spaces: the engine's own segments are the only word list.
        return result.words
    return merge_timings(script, result.words, result.duration) or script


def _trim(audio: np.ndarray, rate: int, words: list[WordTiming]) -> tuple[np.ndarray, list[WordTiming]]:
    """Drop the engine's own leading and trailing silence and shift word times to match."""
    loud = np.flatnonzero(np.abs(audio) > 0.008)
    if not len(loud):
        return audio, words
    pad = int(0.04 * rate)
    first = max(int(loud[0]) - pad, 0)
    last = min(int(loud[-1]) + 2 * pad, len(audio))
    shift, length = first / rate, (last - first) / rate
    moved = [
        WordTiming(
            word=w.word,
            start=min(max(w.start - shift, 0.0), length),
            end=min(max(w.end - shift, 0.0), length),
        )
        for w in words
    ]
    return audio[first:last], moved
