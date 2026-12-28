"""Pick where a vertical crop should look, shot by shot.

Movement and detail in the source decide the crop. Each shot holds one
position, because a drifting crop looks like a mistake.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from studio.ffmpeg_tools import raise_if_cancelled
from studio.schemas import EditCue

SAMPLE_WIDTH = 160


def crop_fraction(width: int, height: int, target_ratio: float) -> float:
    """Share of the frame width that a full-height crop keeps."""
    return min(target_ratio * height / max(width, 1), 1.0)


def best_center(frames: list[np.ndarray], keep: float) -> float:
    """Return the crop centre (0-1) that holds the most movement and detail."""
    if not frames or keep >= 0.999:
        return 0.5
    stack = np.stack(frames).astype(np.float32)
    detail = np.abs(np.diff(stack, axis=2)).mean(axis=(0, 1))
    detail = np.append(detail, detail[-1])
    energy = detail / (detail.mean() + 1e-6) * 0.6
    if len(frames) > 1:
        motion = np.abs(np.diff(stack, axis=0)).mean(axis=(0, 1))
        # Uniform change is camera movement, so only the excess counts.
        motion = np.clip(motion - np.median(motion), 0, None)
        if motion.max() > 1.0:
            energy = energy + motion / (motion.mean() + 1e-6)
    width = len(energy)
    window = max(int(round(width * keep)), 1)
    totals = np.convolve(energy, np.ones(window), mode="valid")
    centers = (np.arange(len(totals)) + window / 2) / width
    totals = totals / (totals.max() + 1e-6) - 0.25 * np.abs(centers - 0.5)
    return float(centers[int(np.argmax(totals))])


def shot_centers(source: Path, shots: list[EditCue], *, keep: float, samples: int = 5) -> list[float]:
    if keep >= 0.999:
        return [0.5] * len(shots)
    import cv2

    capture = cv2.VideoCapture(str(source))
    centers: list[float] = []
    try:
        for shot in shots:
            raise_if_cancelled()
            length = max(shot.end - shot.start, 0.2)
            frames = []
            for step in range(samples):
                stamp = shot.source_start + length * (step + 0.5) / samples
                capture.set(cv2.CAP_PROP_POS_MSEC, stamp * 1000.0)
                ok, frame = capture.read()
                if not ok:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                height = max(int(gray.shape[0] * SAMPLE_WIDTH / gray.shape[1]), 1)
                frames.append(cv2.resize(gray, (SAMPLE_WIDTH, height), interpolation=cv2.INTER_AREA))
            center = best_center(frames, keep)
            # Small changes between neighbouring shots read as jitter.
            if centers and abs(center - centers[-1]) < 0.06:
                center = centers[-1]
            centers.append(center)
    finally:
        capture.release()
    return centers


def write_crop_commands(dest: Path, shots: list[EditCue], centers: list[float], *, scaled_width: int, width: int) -> Path:
    """sendcmd script that moves the crop exactly on the cuts."""
    room = max(scaled_width - width, 0)
    lines = []
    for shot, center in zip(shots, centers):
        x = int(min(max(center * scaled_width - width / 2, 0), room))
        lines.append(f"{max(shot.start - 0.005, 0):.3f} crop@reframe x {x};")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest
