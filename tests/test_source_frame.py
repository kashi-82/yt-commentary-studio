"""Source-template detection, crop, overlay boxes, and the debug preview."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from studio.ffmpeg_tools import media_duration, video_stream
from studio.source_frame import detect_region, detect_source, find_overlays, prepare_source_safe


def _footage(width: int, height: int, seed: int = 1) -> np.ndarray:
    dice = np.random.default_rng(seed)
    frame = dice.integers(40, 210, (height, width, 3), np.uint8)
    return cv2.GaussianBlur(frame, (0, 0), 1.2)


def _templated_video(path: Path, *, frames: int = 24, bars: str = "letterbox") -> Path:
    """A moving 16:9 clip inside a taller frame with another channel's bars and title."""
    width, height = 360, 640
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (width, height))
    for index in range(frames):
        canvas = np.zeros((height, width, 3), np.uint8)
        if bars == "letterbox":
            canvas[:] = (8, 8, 8)
            clip = _footage(width, 220, seed=index + 3)
            canvas[210:430, :] = clip
        elif bars == "blur":
            back = cv2.GaussianBlur(_footage(width, height, seed=9), (0, 0), 12)
            canvas[:] = back
            clip = _footage(width, 220, seed=index + 3)
            canvas[210:430, :] = clip
        else:
            canvas[:] = _footage(width, height, seed=index + 3)
        cv2.putText(canvas, "OTHER CHANNEL", (28, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        word = ("WATCH", "THIS", "NOW", "CLIP")[index // 6]
        cv2.putText(canvas, word, (90, 560), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(canvas, word, (90, 560), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()
    return path


def test_letterbox_footage_is_found() -> None:
    frames = []
    for index in range(8):
        canvas = np.zeros((320, 180, 3), np.uint8)
        canvas[70:250, :] = _footage(180, 180, seed=index + 1)
        frames.append(canvas)
    region = detect_region(frames)
    assert region is not None
    assert region.top > 0.12
    assert region.bottom < 0.88
    assert region.confidence >= 0.58
    assert region.area >= 0.28


def test_blur_borders_are_found() -> None:
    frames = []
    for index in range(8):
        canvas = cv2.GaussianBlur(_footage(180, 320, seed=4), (0, 0), 11)
        canvas[80:240, :] = _footage(180, 160, seed=index + 2)
        frames.append(canvas)
    region = detect_region(frames)
    assert region is not None
    assert region.height < 0.85
    assert region.top > 0.1


def test_full_frame_video_is_left_alone(tmp_path: Path) -> None:
    source = tmp_path / "full.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12, (320, 180))
    for index in range(16):
        writer.write(_footage(320, 180, seed=index + 1))
    writer.release()
    detection = detect_source(source, tmp_path / "preview.jpg")
    assert detection.fallback
    cleaned, again = prepare_source_safe(source, tmp_path / "work", lambda _m: None)
    assert cleaned == source
    assert again.fallback
    assert (tmp_path / "work" / "source_detect.jpg").exists()


def test_template_is_cropped_and_preview_is_drawn(tmp_path: Path) -> None:
    source = _templated_video(tmp_path / "repost.avi")
    preview = tmp_path / "detect.jpg"
    detection = detect_source(source, preview)
    assert preview.exists()
    assert detection.region is not None
    assert detection.region.height < 0.8
    cleaned, result = prepare_source_safe(source, tmp_path / "job", lambda _m: None)
    assert not result.fallback
    assert cleaned != source
    stream = video_stream(cleaned)
    assert int(stream["height"]) < 360
    assert abs(media_duration(cleaned) - media_duration(source)) < 0.35
    assert (tmp_path / "job" / "source_detect.jpg").exists()


def test_overlay_boxes_prefer_stable_titles() -> None:
    frames = []
    for index in range(8):
        canvas = _footage(180, 320, seed=index + 5)
        cv2.rectangle(canvas, (20, 18), (160, 48), (255, 255, 255), -1)
        frames.append(canvas)
    boxes = find_overlays(frames, None)
    assert boxes
    assert any(box.top < 0.25 for box in boxes)


def test_uncertain_crop_falls_back(tmp_path: Path) -> None:
    source = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 90))
    for _ in range(4):
        writer.write(np.full((90, 160, 3), 30, np.uint8))
    writer.release()
    cleaned, detection = prepare_source_safe(source, tmp_path / "job", lambda _m: None)
    assert cleaned == source
    assert detection.fallback
