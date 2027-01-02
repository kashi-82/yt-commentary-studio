"""FFmpeg / ffprobe helpers used across the pipeline."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Sequence


class FFmpegError(RuntimeError):
    pass


class JobCancelled(RuntimeError):
    """The user cancelled the running job."""


# The studio runs one job at a time, so one flag covers its worker threads too.
_cancel_flag = threading.Event()
_pause_flag = threading.Event()


def request_cancel() -> None:
    _cancel_flag.set()


def request_pause() -> None:
    _pause_flag.set()
    _cancel_flag.set()


def clear_cancel() -> None:
    _cancel_flag.clear()
    _pause_flag.clear()


def pause_requested() -> bool:
    return _pause_flag.is_set()


def raise_if_cancelled() -> None:
    if _cancel_flag.is_set():
        raise JobCancelled("Paused" if _pause_flag.is_set() else "Cancelled")


def run_process(cmd: Sequence[str], *, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    """Run a job's child process, killing it when the job is cancelled or times out."""
    raise_if_cancelled()
    started = time.monotonic()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(list(cmd), stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        try:
            while True:
                try:
                    proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    raise_if_cancelled()
                    if timeout and time.monotonic() - started > timeout:
                        raise
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(
            list(cmd),
            proc.returncode,
            out.read().decode("utf-8", "replace"),
            err.read().decode("utf-8", "replace"),
        )


def which_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise FFmpegError("FFmpeg was not found on PATH. Install FFmpeg and restart the studio.")
    return path


def which_ffprobe() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise FFmpegError("ffprobe was not found on PATH. Install a full FFmpeg build.")
    return path


def run_ffmpeg(args: Sequence[str], *, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    result = run_process([which_ffmpeg(), "-hide_banner", "-y", *args], timeout=timeout)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "")[-4000:]
        raise FFmpegError(f"FFmpeg failed ({result.returncode}): {tail}")
    return result


def run_ffprobe(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    cmd = [which_ffprobe(), "-hide_banner", *args]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "")[-2000:]
        raise FFmpegError(f"ffprobe failed ({result.returncode}): {tail}")
    return result


def probe(path: Path | str) -> dict[str, Any]:
    result = run_ffprobe(
        [
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    return json.loads(result.stdout or "{}")


def media_duration(path: Path | str) -> float:
    info = probe(path)
    fmt = info.get("format") or {}
    if fmt.get("duration"):
        return float(fmt["duration"])
    for stream in info.get("streams") or []:
        if stream.get("duration"):
            return float(stream["duration"])
    return 0.0


def video_stream(path: Path | str) -> dict[str, Any]:
    for stream in probe(path).get("streams") or []:
        if stream.get("codec_type") == "video":
            return stream
    return {}


def audio_stream(path: Path | str) -> dict[str, Any]:
    for stream in probe(path).get("streams") or []:
        if stream.get("codec_type") == "audio":
            return stream
    return {}


def has_audio(path: Path | str) -> bool:
    return bool(audio_stream(path))


def escape_filter_path(path: Path | str) -> str:
    """Escape a filesystem path for FFmpeg filtergraph arguments (Windows-safe)."""
    text = str(Path(path).resolve())
    text = text.replace("\\", "/")
    text = text.replace(":", r"\:")
    text = text.replace("'", r"\'")
    text = text.replace("[", r"\[")
    text = text.replace("]", r"\]")
    return text


def extract_wav(src: Path, dest: Path, *, sample_rate: int = 16000, mono: bool = True) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = ["-i", str(src), "-vn", "-acodec", "pcm_s16le", "-ar", str(sample_rate)]
    if mono:
        args += ["-ac", "1"]
    args.append(str(dest))
    run_ffmpeg(args)
    return dest


def extract_frame(src: Path, dest: Path, timestamp: float) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-ss",
            f"{max(timestamp, 0):.3f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(dest),
        ]
    )
    return dest


def write_silence(dest: Path, duration: float, *, sample_rate: int = 24000) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={sample_rate}:cl=mono",
            "-t",
            f"{max(duration, 0.05):.3f}",
            "-acodec",
            "pcm_s16le",
            str(dest),
        ]
    )
    return dest


def concat_wavs(paths: Sequence[Path], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not paths:
        raise FFmpegError("No audio clips to concatenate.")
    if len(paths) == 1:
        shutil.copy2(paths[0], dest)
        return dest
    list_file = dest.with_suffix(".concat.txt")
    lines = []
    for path in paths:
        escaped = str(path.resolve()).replace("\\", "/").replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(dest)])
    list_file.unlink(missing_ok=True)
    return dest


def make_multiscene_video(
    dest: Path,
    *,
    scenes: int = 6,
    scene_duration: float = 3.0,
    width: int = 640,
    height: int = 360,
    fps: int = 24,
) -> Path:
    """Create a moving multi-scene clip so freeze detection cannot hide in flat color."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    work = dest.parent / f"{dest.stem}_scenes"
    work.mkdir(parents=True, exist_ok=True)
    hues = [0, 40, 90, 140, 200, 260, 310]
    for index in range(max(scenes, 2)):
        part = work / f"scene_{index:02d}.mp4"
        hue = hues[index % len(hues)]
        run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={width}x{height}:rate={fps}:duration={scene_duration}",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={220 + index * 30}:sample_rate=24000:duration={scene_duration}",
                "-vf",
                f"hue=h={hue},drawtext=text='SCENE {index + 1}':x=24:y=24:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.45",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(part),
            ]
        )
        parts.append(part)
    list_file = work / "concat.txt"
    lines = []
    for path in parts:
        escaped = str(path.resolve()).replace("\\", "/").replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(dest)])
    return dest


def make_synthetic_video(
    dest: Path,
    *,
    duration: float = 4.0,
    width: int = 640,
    height: int = 360,
    fps: int = 30,
    with_audio: bool = True,
) -> Path:
    """Create a deterministic color-bar video used by tests and dry runs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}:duration={duration}",
    ]
    if with_audio:
        args += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=220:sample_rate=24000:duration={duration}",
            "-shortest",
        ]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(dest)]
    run_ffmpeg(args)
    return dest
