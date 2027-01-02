"""Stage 1 — transcription, scene cuts, keyframes, optional Demucs."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from studio.config import settings
from studio.ffmpeg_tools import (
    extract_frame,
    extract_wav,
    JobCancelled,
    has_audio,
    media_duration,
    raise_if_cancelled,
    run_process,
    video_stream,
    which_ffmpeg,
    write_silence,
)
from studio.hardware import cuda_available, free_vram_mb
from studio.schemas import AnalysisResult, SceneCut, TranscriptSegment, WordTiming
from studio.vram import vram_manager

LogFn = Callable[[str], None]


def analyze_source(
    source: Path,
    work_dir: Path,
    *,
    remove_vocals: bool = True,
    log: LogFn | None = None,
) -> AnalysisResult:
    log = log or (lambda _msg: None)
    work_dir.mkdir(parents=True, exist_ok=True)
    wav = work_dir / "source_16k.wav"
    duration = media_duration(source)
    if has_audio(source):
        extract_wav(source, wav, sample_rate=16000, mono=True)
    else:
        log("The source has no audio track")
        write_silence(wav, duration, sample_rate=16000)
    stream = video_stream(source)
    width = int(stream.get("width") or 1920)
    height = int(stream.get("height") or 1080)
    fps = _parse_fps(stream.get("r_frame_rate") or stream.get("avg_frame_rate") or "30/1")

    log("Transcribing source audio")
    transcript, language, full_text = transcribe(wav, log=log)
    log(f"Transcript language={language or 'unknown'} segments={len(transcript)}")

    log("Detecting scene cuts")
    scenes = detect_scenes(source, duration, work_dir / "keyframes", log=log)
    log(f"Found {len(scenes)} scenes")

    ambient = None
    vocals_removed = False
    if remove_vocals and has_audio(source) and not any(item.words for item in transcript):
        log("No speech in the source; keeping its original sound without vocal removal")
        ambient = work_dir / "ambient.wav"
        extract_wav(source, ambient, sample_rate=48000, mono=False)
    elif remove_vocals and has_audio(source):
        log("Separating vocals from ambient audio")
        ambient, vocals_removed = separate_ambient(source, work_dir, log=log)

    return AnalysisResult(
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        language=language,
        transcript=transcript,
        full_text=full_text,
        scenes=scenes,
        source_wav=str(wav),
        ambient_wav=str(ambient) if ambient else None,
        vocals_removed=vocals_removed,
    )


CARD_MB = 2300  # Free memory on the card that the speech and sound models need.


def _card_is_full(log: LogFn) -> bool:
    """A game or a browser can fill the card. The same work then takes many times longer than on the processor."""
    room = free_vram_mb()
    if room is None or room >= CARD_MB:
        return False
    log(f"Another program is using the graphics card ({room} MB free), so this step runs on the processor")
    return True


def _whisper(log: LogFn):
    from faster_whisper import WhisperModel

    device = "cuda" if cuda_available() else "cpu"
    compute = settings.whisper_compute_cuda if device == "cuda" else settings.whisper_compute_cpu
    model_name = settings.whisper_model if device == "cuda" else settings.whisper_fallback_model

    def _load():
        if device == "cuda" and _card_is_full(log):
            return WhisperModel(model_name, device="cpu", compute_type="int8")
        try:
            return WhisperModel(model_name, device=device, compute_type=compute)
        except Exception:
            log(f"WARNING: Whisper {model_name} did not load on the GPU; used the smaller CPU model")
            return WhisperModel(settings.whisper_fallback_model, device="cpu", compute_type="int8")

    return vram_manager.occupy(f"whisper:{model_name}", _load)


def listen(wav: Path, *, language: str | None = None, log: LogFn | None = None) -> list[WordTiming]:
    """Word times for a clean voice track."""
    words: list[WordTiming] = []
    with _whisper(log or (lambda _msg: None)) as model:
        segments, _info = model.transcribe(
            str(wav), language=language, word_timestamps=True, beam_size=1, condition_on_previous_text=False
        )
        for segment in segments:
            raise_if_cancelled()
            for word in segment.words or []:
                if (word.word or "").strip():
                    words.append(WordTiming(word=word.word.strip(), start=float(word.start), end=float(word.end)))
    return words


def transcribe(wav: Path, *, log: LogFn | None = None) -> tuple[list[TranscriptSegment], str | None, str]:
    log = log or (lambda _msg: None)
    try:
        import faster_whisper  # noqa: F401
    except Exception:
        log("WARNING: faster-whisper is not installed, so the original speech was not transcribed")
        stub = _stub_transcript(wav)
        return stub, None, stub[0].text if stub else ""

    segments_out: list[TranscriptSegment] = []
    language = None
    with _whisper(log) as model:
        segments, info = model.transcribe(str(wav), word_timestamps=True, vad_filter=True)
        language = _spoken_language(info)
        if language != getattr(info, "language", None):
            log(f"This sounds like Hindi or Urdu, not {info.language}")
            segments, info = model.transcribe(str(wav), language=language, word_timestamps=True, vad_filter=True)
        for segment in segments:
            raise_if_cancelled()
            words = []
            for word in segment.words or []:
                token = (word.word or "").strip()
                if not token:
                    continue
                words.append(WordTiming(word=token, start=float(word.start), end=float(word.end)))
            segments_out.append(
                TranscriptSegment(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=(segment.text or "").strip(),
                    words=words,
                )
            )
    full_text = " ".join(s.text for s in segments_out).strip()
    if not segments_out:
        return _stub_transcript(wav), language, full_text
    return segments_out, language, full_text


def _spoken_language(info) -> str | None:
    """Hindi and Urdu speech full of English words is often taken for English, and is then written down as nonsense."""
    language = getattr(info, "language", None)
    chances = dict(getattr(info, "all_language_probs", None) or [])
    if language not in {"hi", "ur"} and chances:
        if getattr(info, "language_probability", 1.0) < 0.8 and chances.get("hi", 0) + chances.get("ur", 0) > 0.15:
            return "ur"
    return language


def detect_scenes(source: Path, duration: float, keyframe_dir: Path, *, log: LogFn | None = None) -> list[SceneCut]:
    log = log or (lambda _msg: None)
    cuts = _pyscenedetect(source) or _ffmpeg_scenes(source, duration)
    if not cuts:
        cuts = [(0.0, duration)]
    scenes: list[SceneCut] = []
    keyframe_dir.mkdir(parents=True, exist_ok=True)
    for index, (start, end) in enumerate(cuts):
        # Mid-scene avoids transitions and shows the action rather than its first instant.
        stamp = start + (end - start) * 0.45
        frame = keyframe_dir / f"scene_{index:03d}.jpg"
        try:
            extract_frame(source, frame, stamp)
            key = str(frame)
        except Exception as exc:
            log(f"Keyframe extract failed at {stamp:.2f}s: {exc}")
            key = None
        scenes.append(SceneCut(index=index, start=start, end=end, keyframe=key))
    return scenes


def separate_ambient(source: Path, work_dir: Path, *, log: LogFn | None = None) -> tuple[Path | None, bool]:
    log = log or (lambda _msg: None)
    ambient = work_dir / "ambient.wav"
    try:
        import demucs  # noqa: F401
    except Exception:
        log("WARNING: Demucs is not installed, so the original voice is still in the background")
        extract_wav(source, ambient, sample_rate=48000, mono=False)
        return ambient, False

    out_dir = work_dir / "demucs"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _load():
        return {"ready": True}

    # Demucs reads a plain WAV reliably; its own loader is picky about video containers.
    mix = work_dir / "mix_44k.wav"
    try:
        extract_wav(source, mix, sample_rate=44100, mono=False)
        with vram_manager.occupy("demucs:htdemucs", _load):
            cmd = [
                sys.executable,
                "-m",
                "demucs",
                "-n",
                "htdemucs",
                "--two-stems",
                "vocals",
                *(["-d", "cpu"] if cuda_available() and _card_is_full(log) else []),
                "-o",
                str(out_dir),
                str(mix),
            ]
            result = run_process(cmd)
            if result.returncode != 0:
                raise RuntimeError(result.stderr[-1500:] if result.stderr else "demucs failed")
        matches = list(out_dir.rglob("no_vocals.wav"))
        if not matches:
            raise RuntimeError("Demucs did not write a no_vocals stem")
        extract_wav(matches[0], ambient, sample_rate=48000, mono=False)
        return ambient, True
    except JobCancelled:
        raise
    except Exception as exc:
        log(f"WARNING: vocal removal failed, so the original voice is still in the background ({str(exc)[-300:]})")
        extract_wav(source, ambient, sample_rate=48000, mono=False)
        return ambient, False
    finally:
        mix.unlink(missing_ok=True)
        shutil.rmtree(out_dir, ignore_errors=True)


def _pyscenedetect(source: Path) -> list[tuple[float, float]]:
    try:
        from scenedetect import AdaptiveDetector, SceneManager, open_video
    except Exception:
        return []
    try:
        video = open_video(str(source))
        manager = SceneManager()
        manager.add_detector(AdaptiveDetector())
        manager.detect_scenes(video)
        scenes = manager.get_scene_list()
        return [(s.get_seconds(), e.get_seconds()) for s, e in scenes]
    except Exception:
        return []


def _ffmpeg_scenes(source: Path, duration: float) -> list[tuple[float, float]]:
    cmd = [
        which_ffmpeg(),
        "-hide_banner",
        "-i",
        str(source),
        "-vf",
        "select='gt(scene,0.32)',showinfo",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    times = [0.0]
    for match in re.finditer(r"pts_time:([0-9.]+)", result.stderr or ""):
        stamp = float(match.group(1))
        if stamp - times[-1] >= 0.4:
            times.append(stamp)
    times.append(duration)
    pairs = []
    for start, end in zip(times, times[1:]):
        if end - start >= 0.25:
            pairs.append((start, end))
    return pairs or [(0.0, duration)]


def _stub_transcript(wav: Path) -> list[TranscriptSegment]:
    duration = media_duration(wav)
    text = "Source footage with ambient sound and visual scenes ready for commentary."
    return [TranscriptSegment(start=0.0, end=duration, text=text, words=[])]


def _parse_fps(value: str) -> float:
    if "/" in value:
        num, den = value.split("/", 1)
        try:
            return float(num) / max(float(den), 1e-6)
        except ValueError:
            return 30.0
    try:
        return float(value)
    except ValueError:
        return 30.0
