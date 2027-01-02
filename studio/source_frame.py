"""Find the original footage inside a reposted Short, Reel or TikTok and lift it out.

Many source videos already wear someone else's template: black or blurred bars, a
coloured frame, a header, a watermark, burned-in titles and captions. This module
finds the moving picture, crops those borders away, covers overlay text that still
sits on the footage, and writes a debug frame so the owner can check the guess.

If the guess is weak the original file is kept, and the rest of the studio behaves
as it did before.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from studio.cache import digest, source_hash, write_atomic
from studio.config import settings
from studio.ffmpeg_tools import (
    JobCancelled,
    has_audio,
    media_duration,
    raise_if_cancelled,
    run_ffmpeg,
    video_stream,
)

LogFn = Callable[[str], None]
VERSION = 1
SAMPLES = 18
READ_WIDTH = 320
MIN_KEEP = 0.28  # A 16:9 clip letterboxed in a 9:16 frame keeps about a third of the height.
FULL_FRAME = 0.97  # Closer than this to the edges is not a template.


@dataclass
class Box:
    """A rectangle as shares of the frame, 0-1."""

    left: float
    top: float
    right: float
    bottom: float
    kind: str = "text"
    text: str = ""

    @property
    def width(self) -> float:
        return max(self.right - self.left, 0.0)

    @property
    def height(self) -> float:
        return max(self.bottom - self.top, 0.0)

    def pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x0 = int(round(self.left * width))
        y0 = int(round(self.top * height))
        x1 = int(round(self.right * width))
        y1 = int(round(self.bottom * height))
        return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


@dataclass
class Region:
    """Where the original footage sits inside the source frame."""

    left: float
    top: float
    right: float
    bottom: float
    confidence: float
    reason: str = ""

    @property
    def width(self) -> float:
        return max(self.right - self.left, 0.0)

    @property
    def height(self) -> float:
        return max(self.bottom - self.top, 0.0)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_box(self) -> Box:
        return Box(self.left, self.top, self.right, self.bottom, kind="footage")


@dataclass
class Detection:
    region: Region | None
    boxes: list[Box] = field(default_factory=list)
    confident: bool = False
    fallback: bool = True
    note: str = ""
    preview: str = ""
    cleaned: str = ""
    covered: bool = False

    def as_dict(self) -> dict:
        return {
            "region": asdict(self.region) if self.region else None,
            "boxes": [asdict(box) for box in self.boxes],
            "confident": self.confident,
            "fallback": self.fallback,
            "note": self.note,
            "preview": self.preview,
            "cleaned": self.cleaned,
            "covered": self.covered,
        }


def detect_source(source: Path, preview: Path | None = None) -> Detection:
    """Look at sampled frames and guess the footage region and overlay text."""
    frames = _sample_frames(source)
    if len(frames) < 3:
        return Detection(None, note="The video is too short to read a template from.", fallback=True)
    region = detect_region(frames)
    boxes = find_overlays(frames, region)
    confident = bool(region and region.confidence >= 0.58 and region.area >= MIN_KEEP)
    fallback = not confident
    note = region.reason if region else "No separate footage region stood out."
    if fallback:
        note = (note + " The studio will keep the video as it is.").strip()
    detection = Detection(region, boxes, confident=confident, fallback=fallback, note=note)
    if preview:
        write_preview(frames[len(frames) // 2], detection, preview)
        detection.preview = str(preview)
    return detection


def detect_region(frames: list[np.ndarray]) -> Region | None:
    """Consensus footage box from letterbox, blur-border and motion cues."""
    votes: list[tuple[float, float, float, float, str]] = []
    for frame in frames:
        guess = _frame_region(frame)
        if guess:
            votes.append(guess)
    motion = _motion_region(frames)
    if motion:
        votes.append((*motion, "motion"))
    if not votes:
        return None
    # Moving footage is the strongest cue. Titles sitting on black bars fool a still-frame edge test.
    chosen = [item for item in votes if item[4] == "motion"] or votes
    left = float(np.median([item[0] for item in chosen]))
    top = float(np.median([item[1] for item in chosen]))
    right = float(np.median([item[2] for item in chosen]))
    bottom = float(np.median([item[3] for item in chosen]))
    spread = float(
        np.median(
            [
                abs(item[0] - left) + abs(item[1] - top) + abs(item[2] - right) + abs(item[3] - bottom)
                for item in chosen
            ]
        )
    )
    area = max(right - left, 0) * max(bottom - top, 0)
    reasons = [item[4] for item in chosen]
    reason = max(set(reasons), key=reasons.count)
    confidence = 0.92 - min(spread * 2.4, 0.45)
    if area >= FULL_FRAME or (left < 0.015 and top < 0.015 and right > 0.985 and bottom > 0.985):
        return Region(0.0, 0.0, 1.0, 1.0, 0.2, "The picture already fills the frame.")
    if area < MIN_KEEP:
        confidence *= 0.5
        reason = "The detected picture is too small to trust."
    if spread > 0.08:
        confidence *= 0.7
        reason = "The frames disagree about where the footage sits."
    return Region(left, top, right, bottom, float(np.clip(confidence, 0, 1)), reason)


def find_overlays(frames: list[np.ndarray], region: Region | None) -> list[Box]:
    """Overlay text: stable marks that sit on a changing picture, plus OCR when it is installed."""
    boxes = _ocr_overlays(frames)
    boxes += _stable_overlays(frames)
    merged = _merge_boxes(boxes)
    if region and region.area < FULL_FRAME:
        # Text that lives only in the border is cropped away, so it does not need covering.
        kept = []
        for box in merged:
            cx, cy = (box.left + box.right) / 2, (box.top + box.bottom) / 2
            if region.left - 0.01 <= cx <= region.right + 0.01 and region.top - 0.01 <= cy <= region.bottom + 0.01:
                kept.append(box)
            else:
                kept.append(Box(box.left, box.top, box.right, box.bottom, kind="border-text", text=box.text))
        return kept
    return merged


def write_cut_preview(source: Path, cut, dest: Path) -> Path:
    """Draw the footage cut that the studio will actually use."""
    capture = cv2.VideoCapture(str(source))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total:
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(total // 2, 0))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise RuntimeError("the source frame could not be read")
    picture = frame.copy()
    height, width = picture.shape[:2]
    x0, y0 = max(cut.x, 0), max(cut.y, 0)
    x1, y1 = min(cut.x + cut.width, width), min(cut.y + cut.height, height)
    color = (80, 200, 90) if cut.layout or cut.words else (40, 180, 230)
    cv2.rectangle(picture, (x0, y0), (max(x1 - 1, x0), max(y1 - 1, y0)), color, 2)
    cv2.putText(picture, "footage", (x0 + 6, max(y0 + 18, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for band in cut.left:
        top = int(float(band.get("top", 0)) * height)
        bottom = int(float(band.get("bottom", 0)) * height)
        left = int(float(band.get("left", 0)) * width)
        right = int(float(band.get("right", 1)) * width)
        cv2.rectangle(picture, (left, top), (right, bottom), (40, 40, 230), 2)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), picture)
    return dest


def preview_footage(source: Path, preview: Path) -> dict:
    """The same cut the job will use, drawn on one sample frame."""
    from studio.footage import choose_cut

    cut = choose_cut(source)
    write_cut_preview(source, cut, preview)
    note = "The picture already fills the frame."
    if cut.layout or cut.words:
        note = f"The footage kept is {cut.width}x{cut.height}."
        if cut.layout:
            note = "Another layout was found around the footage. " + note
        if cut.words:
            note += " Old words on the picture were cut away."
    elif cut.left:
        note = "Old words stay on the picture and will be repaired after the cut."
    return {
        "cut": {"x": cut.x, "y": cut.y, "width": cut.width, "height": cut.height, "layout": cut.layout, "words": cut.words},
        "boxes": cut.left,
        "confident": True,
        "fallback": not (cut.layout or cut.words),
        "note": note,
        "preview": str(preview),
    }


def write_preview(frame: np.ndarray, detection: Detection, dest: Path) -> Path:
    """Draw the footage box and the text boxes on one sample frame."""
    picture = frame.copy()
    height, width = picture.shape[:2]
    if detection.region:
        x0, y0, x1, y1 = detection.region.as_box().pixels(width, height)
        color = (80, 200, 90) if detection.confident else (40, 180, 230)
        cv2.rectangle(picture, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        cv2.putText(picture, "footage", (x0 + 6, max(y0 + 18, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for box in detection.boxes:
        x0, y0, x1, y1 = box.pixels(width, height)
        color = (40, 40, 230) if box.kind != "border-text" else (0, 165, 255)
        cv2.rectangle(picture, (x0, y0), (x1, y1), color, 2)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), picture)
    return dest


def clean_folder(source: Path) -> Path:
    key = digest(VERSION, source_hash(source))
    return settings.cache_dir / "source_frame" / key


def prepare_source(source: Path, work: Path, log: LogFn) -> tuple[Path, Detection]:
    """Return footage ready for our template, or the original file when the guess is weak."""
    folder = clean_folder(source)
    folder.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    saved = _saved(folder)
    preview = work / "source_detect.jpg"
    if saved:
        detection = saved
        cache_preview = folder / "source_detect.jpg"
        if cache_preview.exists():
            preview.write_bytes(cache_preview.read_bytes())
        else:
            detect_source(source, preview)
        detection.preview = str(preview)
        cleaned = Path(detection.cleaned) if detection.cleaned else source
        if detection.fallback or not cleaned.exists():
            log(detection.note or "Reused the source-frame check")
            return source, detection
        log(detection.note or "Reused the cleaned source footage")
        return cleaned, detection

    detection = detect_source(source, preview)
    detection.preview = str(preview)
    cache_preview = folder / "source_detect.jpg"
    if preview.exists():
        cache_preview.write_bytes(preview.read_bytes())
        detection.preview = str(preview)

    if detection.fallback or not detection.region:
        log(detection.note)
        write_atomic(folder / "detect.json", json.dumps({**detection.as_dict(), "version": VERSION, "cleaned": ""}, indent=2))
        return source, detection

    log("Cutting the source down to the original footage")
    cropped = folder / "footage.mp4"
    _crop_video(source, cropped, detection.region)
    overlays = [box for box in detection.boxes if box.kind != "border-text"]
    cleaned = cropped
    detection.covered = not overlays
    if overlays:
        log(f"Covering {len(overlays)} overlay text marks on the footage")
        painted = folder / "clean.mp4"
        try:
            _cover_overlays(cropped, painted, overlays, detection.region, log)
            cleaned = painted
            detection.covered = True
        except JobCancelled:
            raise
        except Exception as exc:
            log(f"WARNING: overlay text could not be rebuilt ({exc}); the cropped footage is kept")
            cleaned = cropped
    detection.cleaned = str(cleaned)
    detection.fallback = False
    detection.note = detection.region.reason or "The original footage was lifted out of the source template."
    write_atomic(
        folder / "detect.json",
        json.dumps({**detection.as_dict(), "version": VERSION, "preview": str(cache_preview)}, indent=2),
    )
    return cleaned, detection


def _saved(folder: Path) -> Detection | None:
    try:
        saved = json.loads((folder / "detect.json").read_text(encoding="utf-8"))
        if saved.get("version") != VERSION:
            return None
        region = Region(**saved["region"]) if saved.get("region") else None
        boxes = [Box(**item) for item in saved.get("boxes") or []]
        detection = Detection(
            region,
            boxes,
            confident=bool(saved.get("confident")),
            fallback=bool(saved.get("fallback")),
            note=str(saved.get("note") or ""),
            preview=str(saved.get("preview") or ""),
            cleaned=str(saved.get("cleaned") or ""),
            covered=bool(saved.get("covered")),
        )
        if detection.fallback:
            return detection
        cleaned = Path(detection.cleaned) if detection.cleaned else None
        if cleaned and cleaned.exists() and cleaned.stat().st_size > 0:
            return detection
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def prepare_source_safe(source: Path, work: Path, log: LogFn) -> tuple[Path, Detection]:
    cleaned, detection = prepare_source(source, work, log)
    if detection.fallback or not cleaned or not Path(cleaned).exists():
        return source, detection
    return Path(cleaned), detection


def _sample_frames(source: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(source))
    frames: list[np.ndarray] = []
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        rate = capture.get(cv2.CAP_PROP_FPS) or 30.0
        duration = total / rate if total and rate else media_duration(source)
        count = int(np.clip(duration * 2.2, 6, SAMPLES))
        stamps = np.linspace(0, max(total - 2, 0), count).astype(int) if total else range(count)
        for stamp in stamps:
            raise_if_cancelled()
            if total:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(stamp))
            ok, frame = capture.read()
            if ok:
                frames.append(_narrow(frame, READ_WIDTH if frame.shape[0] >= frame.shape[1] else 480))
    finally:
        capture.release()
    return frames


def _narrow(frame: np.ndarray, width: int) -> np.ndarray:
    height = max(int(round(frame.shape[0] * width / frame.shape[1])), 1)
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def _frame_region(frame: np.ndarray) -> tuple[float, float, float, float, str] | None:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    # An 80th-percentile spread ignores a title that covers only a thin strip of a bar.
    row_std = np.percentile(np.abs(gray.astype(np.float32) - np.median(gray, axis=1, keepdims=True)), 80, axis=1)
    col_std = np.percentile(np.abs(gray.astype(np.float32) - np.median(gray, axis=0, keepdims=True)), 80, axis=0)
    row_mean = gray.mean(axis=1)
    col_mean = gray.mean(axis=0)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    row_sharp = lap.mean(axis=1)
    col_sharp = lap.mean(axis=0)

    top, bottom, row_reason = _span(row_std, row_sharp, row_mean)
    left, right, col_reason = _span(col_std, col_sharp, col_mean)
    if bottom - top < height * 0.26 or right - left < width * 0.42:
        return None
    reason = row_reason if (top > 1 or bottom < height - 2) else col_reason
    if top <= 1 and bottom >= height - 2 and left <= 1 and right >= width - 2:
        return None
    # Nudge inward by a pixel so a leftover border line does not survive the crop.
    top = min(top + 1, height - 2)
    left = min(left + 1, width - 2)
    bottom = max(bottom - 1, top + 2)
    right = max(right - 1, left + 2)
    return left / width, top / height, right / width, bottom / height, reason


def _span(std: np.ndarray, sharp: np.ndarray, mean: np.ndarray) -> tuple[int, int, str]:
    n = len(std)
    mid = slice(n // 4, max(3 * n // 4, n // 4 + 1))
    center_std = float(np.median(std[mid])) + 1e-3
    center_sharp = float(np.median(sharp[mid])) + 1e-3
    border = (
        (std < max(7.0, 0.30 * center_std))
        | ((sharp < 0.38 * center_sharp) & (std < 0.62 * center_std))
        | ((mean < 18) & (std < 14))
    )
    # A template bar is a run that starts at the edge.
    start = 0
    while start < n // 3 and border[start]:
        start += 1
    stop = n
    while stop > 2 * n // 3 and border[stop - 1]:
        stop -= 1
    reason = "letterbox" if start or stop < n else "full"
    if start or stop < n:
        edge_sharp = float(np.mean(np.concatenate([sharp[: max(start, 1)], sharp[min(stop, n - 1) :]])))
        if edge_sharp < 0.45 * center_sharp and float(np.mean(mean[: max(start, 1)])) > 22:
            reason = "blur-border"
        elif float(np.mean(std[: max(start, 1)] if start else std[-1:])) < 0.35 * center_std:
            reason = "flat-border"
    return start, stop, reason


def _motion_region(frames: list[np.ndarray]) -> tuple[float, float, float, float] | None:
    if len(frames) < 4:
        return None
    stack = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) for frame in frames])
    motion = stack.std(axis=0)
    if float(motion.mean()) < 2.2:
        return None
    height, width = motion.shape
    row = motion.mean(axis=1)
    col = motion.mean(axis=0)
    row_cut = max(float(np.median(row)) * 0.38, 1.6)
    col_cut = max(float(np.median(col)) * 0.38, 1.6)
    rows = _main_run(row, row_cut)
    cols = _main_run(col, col_cut)
    if rows is None or cols is None:
        return None
    top, bottom = rows
    left, right = cols
    if bottom - top < height * 0.26 or right - left < width * 0.42:
        return None
    if (bottom - top) * (right - left) >= FULL_FRAME * height * width:
        return None
    return left / width, top / height, right / width, bottom / height


def _main_run(values: np.ndarray, cut: float) -> tuple[int, int] | None:
    """The longest stretch of moving picture. A changing caption on a bar is a separate island."""
    active = values > cut
    best = None
    start = None
    for index, flag in enumerate(list(active) + [False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            run = (start, index)
            if best is None or (run[1] - run[0]) > (best[1] - best[0]):
                best = run
            start = None
    return best


def _ocr_overlays(frames: list[np.ndarray]) -> list[Box]:
    try:
        from studio.old_captions import _Finder
    except Exception:
        return []
    try:
        finder = _Finder()
    except Exception:
        return []
    seen: list[Box] = []
    picks = frames[:: max(len(frames) // 6, 1)][:6]
    for frame in picks:
        raise_if_cancelled()
        try:
            lines = finder.read(frame)
        except Exception:
            return seen
        for line in lines:
            if line.tall < 0.012 or line.tall > 0.18:
                continue
            seen.append(Box(line.left, line.top, line.right, line.bottom, kind="text", text=line.text))
    return _cluster_stable(seen, needed=2)


def _stable_overlays(frames: list[np.ndarray]) -> list[Box]:
    """Marks that stay put while the picture around them changes."""
    if len(frames) < 4:
        return []
    stack = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) for frame in frames])
    motion = stack.std(axis=0)
    if float(motion.mean()) < 2.0:
        return []
    median = np.median(stack, axis=0).astype(np.uint8)
    edges = cv2.Canny(median, 70, 160)
    still = motion < max(float(np.median(motion)) * 0.45, 2.4)
    mask = np.where(still & (edges > 0), 255, 0).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 9), np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 11), np.uint8))
    height, width = mask.shape
    boxes = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < width * 0.12 or h < height * 0.018 or h > height * 0.16:
            continue
        if w / max(h, 1) < 1.6:
            continue
        cy = (y + h / 2) / height
        # Titles, captions and watermarks sit near the top or bottom more often than in the middle.
        if 0.28 < cy < 0.68 and w < width * 0.45:
            continue
        boxes.append(Box(x / width, y / height, (x + w) / width, (y + h) / height, kind="text"))
    return boxes


def _cluster_stable(boxes: list[Box], needed: int) -> list[Box]:
    kept: list[Box] = []
    used = [False] * len(boxes)
    for index, box in enumerate(boxes):
        if used[index]:
            continue
        group = [box]
        used[index] = True
        for other_i, other in enumerate(boxes):
            if used[other_i]:
                continue
            if abs((box.top + box.bottom) / 2 - (other.top + other.bottom) / 2) < 0.04 and abs(
                (box.left + box.right) / 2 - (other.left + other.right) / 2
            ) < 0.08:
                group.append(other)
                used[other_i] = True
        if len(group) >= needed:
            kept.append(
                Box(
                    float(np.median([item.left for item in group])),
                    float(np.median([item.top for item in group])),
                    float(np.median([item.right for item in group])),
                    float(np.median([item.bottom for item in group])),
                    kind="text",
                    text=next((item.text for item in group if item.text), ""),
                )
            )
    return kept


def _merge_boxes(boxes: list[Box]) -> list[Box]:
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda box: (box.top, box.left))
    merged: list[Box] = []
    for box in boxes:
        if merged and _overlap(merged[-1], box) > 0.25:
            last = merged[-1]
            merged[-1] = Box(
                min(last.left, box.left),
                min(last.top, box.top),
                max(last.right, box.right),
                max(last.bottom, box.bottom),
                kind=last.kind,
                text=last.text or box.text,
            )
        else:
            merged.append(box)
    return merged


def _overlap(one: Box, two: Box) -> float:
    left, top = max(one.left, two.left), max(one.top, two.top)
    right, bottom = min(one.right, two.right), min(one.bottom, two.bottom)
    inter = max(right - left, 0) * max(bottom - top, 0)
    union = one.width * (one.bottom - one.top) + two.width * (two.bottom - two.top) - inter
    return inter / union if union else 0.0


def _even(value: int) -> int:
    return max(value - (value % 2), 2)


def _crop_video(source: Path, dest: Path, region: Region) -> None:
    stream = video_stream(source)
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width < 16 or height < 16:
        raise RuntimeError("the source picture is too small to crop")
    x = _even(int(round(region.left * width)))
    y = _even(int(round(region.top * height)))
    w = _even(int(round(region.width * width)))
    h = _even(int(round(region.height * height)))
    w = min(w, _even(width - x))
    h = min(h, _even(height - y))
    temp = dest.with_name(dest.stem + ".part.mp4")
    audio = ["-c:a", "copy"] if has_audio(source) else ["-an"]
    try:
        run_ffmpeg(
            [
                "-i",
                str(source),
                "-vf",
                f"crop={w}:{h}:{x}:{y}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                *audio,
                "-movflags",
                "+faststart",
                str(temp),
            ]
        )
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def _cover_overlays(source: Path, dest: Path, boxes: list[Box], region: Region, log: LogFn) -> None:
    """Paint overlay boxes. LaMa is used when it is already installed; otherwise OpenCV fills the hole."""
    stream = video_stream(source)
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    # Boxes were measured on the original frame. After the crop they must be moved into the new picture.
    mapped = [_map_box(box, region) for box in boxes]
    mapped = [box for box in mapped if box.width > 0.01 and (box.bottom - box.top) > 0.008]
    if not mapped:
        dest.write_bytes(source.read_bytes())
        return
    painter = _painter()
    capture = cv2.VideoCapture(str(source))
    rate = capture.get(cv2.CAP_PROP_FPS) or 30.0
    temp = dest.with_name(dest.stem + ".part.mp4")
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), rate, (width, height))
    done = 0
    try:
        while True:
            raise_if_cancelled()
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(_paint_frame(frame, mapped, painter))
            done += 1
            if done % 48 == 0:
                log(f"Covered overlay text on {done} frames")
    finally:
        capture.release()
        writer.release()
        if painter:
            painter.close()
    if not done:
        raise RuntimeError("the overlay repair wrote no frames")
    # Re-encode to H.264 and put the original sound back. mp4v is only a working copy.
    audio = ["-i", str(source), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy"] if has_audio(source) else ["-an"]
    ready = dest.with_name(dest.stem + ".h264.mp4")
    try:
        run_ffmpeg(
            [
                "-i",
                str(temp),
                *audio,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(ready),
            ]
        )
        ready.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
        ready.unlink(missing_ok=True)


def _map_box(box: Box, region: Region) -> Box:
    if region.area >= FULL_FRAME:
        return box
    left = (box.left - region.left) / max(region.width, 1e-6)
    right = (box.right - region.left) / max(region.width, 1e-6)
    top = (box.top - region.top) / max(region.height, 1e-6)
    bottom = (box.bottom - region.top) / max(region.height, 1e-6)
    return Box(
        float(np.clip(left, 0, 1)),
        float(np.clip(top, 0, 1)),
        float(np.clip(right, 0, 1)),
        float(np.clip(bottom, 0, 1)),
        kind=box.kind,
        text=box.text,
    )


def _paint_frame(frame: np.ndarray, boxes: list[Box], painter) -> np.ndarray:
    height, width = frame.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    for box in boxes:
        x0, y0, x1, y1 = box.pixels(width, height)
        pad_x, pad_y = max(int(0.012 * width), 2), max(int(0.008 * height), 2)
        mask[max(y0 - pad_y, 0) : min(y1 + pad_y, height), max(x0 - pad_x, 0) : min(x1 + pad_x, width)] = 255
    if not mask.any():
        return frame
    if painter is not None:
        try:
            hole = (cv2.resize(mask, (max(width // 8 * 8, 64), max(height // 8 * 8, 64))) > 0).astype(np.uint8)
            small = cv2.resize(frame, (hole.shape[1], hole.shape[0]), interpolation=cv2.INTER_AREA)
            filled = cv2.resize(painter.fill(small[None], hole[None])[0], (width, height), interpolation=cv2.INTER_CUBIC)
            out = frame.copy()
            out[mask > 0] = filled[mask > 0]
            return out
        except Exception:
            pass
    return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)


def _painter():
    try:
        import torch  # noqa: F401
        from studio.inpaint import Painter

        return Painter()
    except Exception:
        return None
