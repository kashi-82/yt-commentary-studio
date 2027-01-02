"""Find the real footage inside a video that somebody already edited, and keep only that.

Downloaded clips often sit in another editor's layout: bars, a headline, a blurred copy of the
picture, burned-in words. The layout is cut away here, before anything else looks at the video.
Words on the picture itself are cut away too when enough picture is left without them. The rest is
the job of old_captions.py.

The picture inside the cut keeps its own pixels: it is never scaled here.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from studio.ffmpeg_tools import raise_if_cancelled, run_ffmpeg, video_stream

LogFn = Callable[[str], None]
VERSION = 1  # Raise it when the search or the cut changes.
SAMPLES = 40
LOOK_WIDTH = 540
LOSSLESS_SECONDS = 240  # Longer videos would fill the disk.


@dataclass
class Cut:
    """What was kept. x, y, width and height are pixels of the original."""

    x: int
    y: int
    width: int
    height: int
    layout: bool = False  # Another editor's layout was cut away.
    words: bool = False  # Words on the picture were cut away.
    left: list[dict] = field(default_factory=list)  # Bands with words that are still in the picture.


def sample_frames(source: Path, count: int = SAMPLES) -> tuple[list[np.ndarray], int, int]:
    """Frames spread over the video, made smaller, and the real width and height."""
    capture = cv2.VideoCapture(str(source))
    frames, size = [], (0, 0)
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        for stamp in np.linspace(total * 0.01, max(total * 0.98 - 1, 0), count).astype(int):
            raise_if_cancelled()
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(stamp))
            ok, frame = capture.read()
            if ok:
                size = frame.shape[1], frame.shape[0]
                shrink = min(LOOK_WIDTH / min(size), 1.0)
                frames.append(cv2.resize(frame, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA))
    finally:
        capture.release()
    return frames, *size


# --- The window in the layout --------------------------------------------------


def find_window(stack: np.ndarray) -> tuple[int, int, int, int]:
    """left, top, right and bottom of the footage in a stack of frames (time, height, width, color).

    The whole frame when there is no layout around it.
    """
    _, height, width, _ = stack.shape
    left, top, right, bottom = 0, 0, width, height
    for _ in range(2):  # The second round sees lines that are as wide as the footage only.
        top, bottom = (top + edge for edge in _between_lines(stack[:, top:bottom, left:right]))
        turned = stack[:, top:bottom, left:right].transpose(0, 2, 1, 3)
        left, right = (left + edge for edge in _between_lines(turned))
    if (right - left) * (bottom - top) < width * height * 0.12:
        return 0, 0, width, height
    return left, top, right, bottom


def _between_lines(stack: np.ndarray) -> tuple[int, int]:
    """First and last row of the footage."""
    height = stack.shape[1]
    if height < 60:
        return 0, height
    gray = stack.mean(axis=3, dtype=np.float32)
    # The edge of the footage is in the same row in every shot and runs through nearly every column.
    step = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    line = np.percentile(step, 28, axis=1)
    lines = []
    for row in range(3, height - 4):
        around = np.concatenate([line[max(row - 14, 0) : row - 2], line[row + 3 : row + 15]])
        if line[row] > 3.5 and line[row] > 3.2 * np.median(around) and line[row] == line[max(row - 3, 0) : row + 4].max():
            lines.append(row + 1)
    top, bottom = 0, height
    for row in lines:
        if row < height * 0.48 and _is_layout(stack, slice(0, row), slice(row, row + max(height // 4, 20))):
            top = row
    for row in reversed(lines):
        if row > height * 0.52 and _is_layout(stack, slice(row, height), slice(row - max(height // 4, 20), row)):
            bottom = row
    top += _plain_rows(stack[:, top:bottom], stack[:, max(top - 4, 0) : top]) if top else 0
    bottom -= _plain_rows(stack[:, top:bottom][:, ::-1], stack[:, bottom : bottom + 4]) if bottom < height else 0
    return top, bottom


def _is_layout(stack: np.ndarray, outside: slice, inside: slice) -> bool:
    """Bars, a still background or a blurred picture, with or without words on it. Not real footage."""
    out = stack[:, outside]
    if out.shape[1] < 4:
        return True
    if np.median(out.std(axis=0)) < 2.0 and np.median(stack[:, inside].std(axis=0)) > 6.0:
        return True  # It stands still while the footage moves.
    middle = np.median(out.reshape(-1, 3)[::7], axis=0)
    if (np.abs(out - middle).max(axis=3) < 14).mean() > 0.55:
        return True  # One color.
    return _sharpness(out) < 0.3 * _sharpness(stack[:, inside])


def _sharpness(part: np.ndarray) -> float:
    gray = part[::3].mean(axis=3, dtype=np.float32)
    fine = np.abs(4 * gray[:, 1:-1, 1:-1] - gray[:, :-2, 1:-1] - gray[:, 2:, 1:-1] - gray[:, 1:-1, :-2] - gray[:, 1:-1, 2:])
    return float(np.percentile(fine, 70)) + 0.05 if fine.size else 0.0


def _plain_rows(part: np.ndarray, border: np.ndarray) -> int:
    """Rows of the border's color at the start of the footage. Some shots are a little smaller than the others."""
    if not border.size:
        return 0
    most = max(int(part.shape[1] * 0.04), 2)
    deepest = 0
    for frame, edge in zip(part, border):
        tone = np.median(edge.reshape(-1, 3), axis=0)
        same = (np.abs(frame[: most + 1] - tone).max(axis=2) < 12).mean(axis=1) > 0.97
        rows = int(np.argmin(same)) if not same.all() else most + 1
        # A dark shot on black bars has no visible edge, so it says nothing.
        if rows <= most:
            deepest = max(deepest, rows)
    return deepest


def round_corners(stack: np.ndarray, window: tuple[int, int, int, int]) -> int:
    """How far to go in on every side so that no rounded corner of the old frame is left."""
    left, top, right, bottom = window
    if not (left and top and right < stack.shape[2] and bottom < stack.shape[1]):
        return 0
    reach = min(right - left, bottom - top) // 5
    steps = np.arange(reach)
    spread = stack.std(axis=0).mean(axis=2)
    tone = np.median(stack[:, top - 1, left:right].reshape(-1, 3), axis=0)
    gone = (np.abs(stack - tone).max(axis=3) < 14).mean(axis=0)
    deep = []
    for ys, xs in ((top + steps, left + steps), (top + steps, right - 1 - steps), (bottom - 1 - steps, left + steps),
                   (bottom - 1 - steps, right - 1 - steps)):
        old = (spread[ys, xs] < 3) & (gone[ys, xs] > 0.9)
        deep.append(int(np.argmin(old)) if not old.all() else 0)
    return max(deep) if min(deep) > 0 else 0


# --- Words on the picture --------------------------------------------------------


def clear_part(bands: list, energy: np.ndarray, *, tall: bool) -> tuple[float, float] | None:
    """The largest part of the height without words, when it still shows what matters.

    energy: movement and detail of every row.
    """
    edges = [0.0]
    for band in sorted(bands, key=lambda item: item.top):
        edges += [band.top - band.line * 0.45, band.bottom + band.line * 0.45]
    edges.append(1.0)
    parts = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    start, end = max(parts, key=lambda part: part[1] - part[0])
    if end - start < (0.56 if tall else 0.74):
        return None
    rows = len(energy)
    kept = energy[int(start * rows) : int(end * rows)].sum() / (energy.sum() + 1e-6)
    return (start, end) if kept > (end - start) * 0.7 else None


def _row_energy(stack: np.ndarray) -> np.ndarray:
    gray = stack.mean(axis=3, dtype=np.float32)
    detail = np.abs(np.diff(gray, axis=2)).mean(axis=(0, 2))
    moves = np.abs(np.diff(gray, axis=0)).mean(axis=(0, 2))
    return detail / (detail.mean() + 1e-6) + moves / (moves.mean() + 1e-6)


def choose_cut(source: Path, *, words: bool = True) -> Cut:
    frames, width, height = sample_frames(source)
    if len(frames) < 6:
        return Cut(0, 0, width, height)
    stack = np.stack(frames)
    scale = width / stack.shape[2]
    window = find_window(stack)
    layout = window != (0, 0, stack.shape[2], stack.shape[1])
    inset = round_corners(stack, window) if layout else 0
    left, top, right, bottom = window
    # One step more on each side that was cut, because the edge itself is half layout.
    x0 = (left + inset + 1) * scale if left else 0.0
    y0 = (top + inset + 1) * scale if top else 0.0
    x1 = (right - inset - 1) * scale if right < stack.shape[2] else float(width)
    y1 = (bottom - inset - 1) * scale if bottom < stack.shape[1] else float(height)

    cut_words, bands = False, []
    if words:
        try:
            from studio.old_captions import Finder, find_bands

            bands = find_bands(source, Finder(), (x0 / width, y0 / height, x1 / width, y1 / height))
        except Exception:
            # Layout can still be cut when the text reader is not installed.
            bands = []
        if bands:
            energy = _row_energy(stack[:, int(y0 / scale) : int(y1 / scale), int(x0 / scale) : int(x1 / scale)])
            part = clear_part(bands, energy, tall=(y1 - y0) > (x1 - x0) * 1.2)
            if part:
                y0, y1 = y0 + part[0] * (y1 - y0), y0 + part[1] * (y1 - y0)
                cut_words, bands = True, []

    # Color is stored for two pixels together, so only even positions keep every pixel as it is.
    x, y = int(np.ceil(x0 / 2)) * 2, int(np.ceil(y0 / 2)) * 2
    return Cut(x, y, int(x1 - x) // 2 * 2, int(y1 - y) // 2 * 2, layout, cut_words, [asdict(band) for band in bands])


def write_cut(source: Path, dest: Path, cut: Cut) -> None:
    stream = video_stream(source)
    length = float(stream.get("duration") or LOSSLESS_SECONDS + 1)
    quality = ["-preset", "ultrafast", "-qp", "0"] if length <= LOSSLESS_SECONDS else ["-preset", "veryfast", "-crf", "8"]
    temp = dest.with_name(dest.stem + ".part.mp4")
    run_ffmpeg([
        "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?", "-vf", f"crop={cut.width}:{cut.height}:{cut.x}:{cut.y}",
        "-fps_mode", "passthrough", "-c:v", "libx264", *quality, "-g", "30", "-c:a", "aac", "-b:a", "256k", str(temp),
    ])
    temp.replace(dest)


def saved_cut(source: Path, folder: Path) -> tuple[Path, Cut] | None:
    try:
        note = json.loads((folder / "cut.json").read_text(encoding="utf-8"))
        cut = Cut(**note["cut"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if note.get("version") != VERSION:
        return None
    if not (cut.layout or cut.words):
        return source, cut
    made = folder / "footage.mp4"
    return (made, cut) if made.exists() else None


def only_footage(source: Path, folder: Path, log: LogFn) -> tuple[Path, Cut]:
    """The footage without the layout around it. The result is saved for the next run."""
    saved = saved_cut(source, folder)
    if saved:
        return saved
    folder.mkdir(parents=True, exist_ok=True)
    cut = choose_cut(source)
    if cut.layout or cut.words:
        write_cut(source, folder / "footage.mp4", cut)
    (folder / "cut.json").write_text(json.dumps({"version": VERSION, "cut": asdict(cut)}), encoding="utf-8")
    return saved_cut(source, folder)  # type: ignore[return-value]


if __name__ == "__main__":
    only_footage(Path(sys.argv[1]), Path(sys.argv[2]), print)
