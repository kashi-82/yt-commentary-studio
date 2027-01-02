"""Hardware and encoder detection with real NVENC probing."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

from studio.config import settings
from studio.ffmpeg_tools import FFmpegError, which_ffmpeg


@dataclass
class EncoderChoice:
    name: str
    video_codec: str
    preset: str
    extra_args: list[str]
    hardware: bool
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run(cmd: list[str], timeout: int = 12) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def nvidia_smi() -> dict[str, Any] | None:
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    result = _run(
        [
            binary,
            "--query-gpu=name,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    parts = [p.strip() for p in result.stdout.strip().split(",")]
    if len(parts) < 4:
        return None
    try:
        total = float(parts[1])
        used = float(parts[2])
    except ValueError:
        total, used = 0.0, 0.0
    return {
        "name": parts[0],
        "memory_total_mb": total,
        "memory_used_mb": used,
        "driver_version": parts[3],
    }


def cuda_available() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return nvidia_smi() is not None


def free_vram_mb() -> int | None:
    """Free graphics memory right now, or None when it cannot be read."""
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    try:
        found = _run([binary, "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        return int(found.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _encoder_listed(codec: str) -> bool:
    try:
        result = _run([which_ffmpeg(), "-hide_banner", "-encoders"])
    except FFmpegError:
        return False
    return codec in (result.stdout or "")


def probe_nvenc() -> tuple[bool, str]:
    """Return whether h264_nvenc can actually open on this machine."""
    if not ffmpeg_available():
        return False, "FFmpeg is not installed"
    if not _encoder_listed("h264_nvenc"):
        return False, "This FFmpeg build does not include h264_nvenc"
    result = _run(
        [
            which_ffmpeg(),
            "-hide_banner",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=30:duration=0.2",
            "-c:v",
            "h264_nvenc",
            "-preset",
            settings.nvenc_preset,
            "-cq",
            str(settings.nvenc_cq),
            "-f",
            "null",
            "-",
        ],
        timeout=20,
    )
    if result.returncode == 0:
        return True, "h264_nvenc opened successfully"
    err = (result.stderr or result.stdout or "").strip().splitlines()
    reason = err[-1] if err else "NVENC probe failed"
    return False, reason


@lru_cache(maxsize=1)
def detect_encoder() -> EncoderChoice:
    ok, reason = probe_nvenc()
    if ok:
        return EncoderChoice(
            name="NVIDIA NVENC H.264",
            video_codec="h264_nvenc",
            preset=settings.nvenc_preset,
            extra_args=[
                "-preset",
                settings.nvenc_preset,
                "-rc",
                "vbr",
                "-cq",
                str(settings.nvenc_cq),
                "-b:v",
                "0",
                "-profile:v",
                "high",
                "-pix_fmt",
                "yuv420p",
            ],
            hardware=True,
            reason=reason,
        )
    return EncoderChoice(
        name="libx264 software",
        video_codec="libx264",
        preset=settings.x264_preset,
        extra_args=[
            "-preset",
            settings.x264_preset,
            "-crf",
            str(settings.x264_crf),
            "-pix_fmt",
            "yuv420p",
        ],
        hardware=False,
        reason=f"NVENC unavailable ({reason}); using libx264 fallback",
    )


def ollama_available() -> bool:
    try:
        import httpx

        response = httpx.get(f"{settings.ollama_url}/api/tags", timeout=1.5)
        return response.status_code == 200
    except Exception:
        return False


def module_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def system_report() -> dict[str, Any]:
    encoder = detect_encoder()
    gpu = nvidia_smi()
    return {
        "os": os.name,
        "ffmpeg": ffmpeg_available(),
        "encoder": encoder.as_dict(),
        "gpu": gpu,
        "cuda": cuda_available(),
        "ollama": ollama_available(),
        "faster_whisper": module_available("faster_whisper"),
        "scenedetect": module_available("scenedetect"),
        "demucs": module_available("demucs"),
        "kokoro_onnx": module_available("kokoro_onnx"),
        "edge_tts": module_available("edge_tts"),
        "kokoro_model": settings.kokoro_model.exists() and settings.kokoro_voices.exists(),
        "vram_budget_mb": settings.vram_budget_mb,
        "target_gpu": "NVIDIA GeForce GTX 1660 SUPER 6 GB",
    }
