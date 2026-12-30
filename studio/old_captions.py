"""Find the captions that are already burned into a video and rebuild the picture behind them.

Only captions are touched: text that keeps changing in one place. A channel name, a logo or
a sign in the scene stays, because it does not change.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from studio.ffmpeg_tools import raise_if_cancelled, run_process, video_stream, which_ffmpeg

LogFn = Callable[[str], None]
VERSION = 1  # Raise it when the finder or the repair changes.
SAMPLES = 90
READ_WIDTH = 540
CHUNK = 240  # Frames repaired at once. Bigger uses more memory.
PAINT_EVERY = 3  # The frames in between follow the movement from the painted ones.
AROUND = 60  # Pixels around a caption that are worked on with it.
SAY = "STUDIO: "
GAP = 0.4  # Seconds without a found word that still count as captioned.


@dataclass
class Line:
    """One found piece of text. Positions are shares of the frame."""

    left: float
    top: float
    right: float
    bottom: float
    text: str = ""

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def tall(self) -> float:
        return self.bottom - self.top


@dataclass
class Band:
    """Where the old captions sit. Positions are shares of the frame."""

    top: float
    bottom: float
    left: float
    right: float
    line: float  # Height of one text line.

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2


class _Finder:
    def __init__(self) -> None:
        from rapidocr import RapidOCR

        # By default small pictures are blown up first, which takes twenty times as long and finds no more.
        self.engine = RapidOCR(
            params={"Global.log_level": "critical", "Det.limit_type": "max", "Det.limit_side_len": 960}
        )

    def read(self, picture: np.ndarray) -> list[Line]:
        """Text with its position, for a whole frame."""
        height, width = picture.shape[:2]
        found = self.engine(picture, use_cls=False)
        if found.boxes is None:
            return []
        return [
            _line(box, width, height, text)
            for box, text, score in zip(found.boxes, found.txts, found.scores)
            if score > 0.6 and text.strip()
        ]

    def spots(self, picture: np.ndarray) -> list[Line]:
        """Positions only, which is much faster."""
        height, width = picture.shape[:2]
        found = self.engine(picture, use_det=True, use_cls=False, use_rec=False)
        return [_line(box, width, height) for box in (found.boxes if found.boxes is not None else [])]


def _line(box: np.ndarray, width: int, height: int, text: str = "") -> Line:
    xs, ys = box[:, 0] / width, box[:, 1] / height
    return Line(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), text)


def _plain(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def _different(texts: list[str]) -> int:
    """How many really different texts there are. Small reading mistakes do not count as new text."""
    kept: list[str] = []
    for text in texts:
        if text and all(SequenceMatcher(None, text, other).ratio() < 0.7 for other in kept):
            kept.append(text)
    return len(kept)


def caption_band(samples: list[list[Line]]) -> Band | None:
    """Decide from sampled frames where the captions are, if there are any."""
    count = len(samples)
    flat = [(index, line) for index, lines in enumerate(samples) for line in lines if 0.012 < line.tall < 0.14]
    rows: list[list[tuple[int, Line]]] = []
    for item in sorted(flat, key=lambda pair: pair[1].middle):
        if rows and item[1].middle - np.median([line.middle for _, line in rows[-1]]) < 0.018:
            rows[-1].append(item)
        else:
            rows.append([item])

    def placed(row: list[tuple[int, Line]]) -> bool:
        """Captions keep one centre or one left edge."""
        centres = np.array([(line.left + line.right) / 2 for _, line in row])
        lefts = np.array([line.left for _, line in row])
        return min(_spread(centres), _spread(lefts)) < 0.05 and abs(np.median(centres) - 0.5) < 0.25

    good = []
    for row in rows:
        frames = {index for index, _ in row}
        texts = [_plain(line.text) for _, line in row]
        different = _different(texts)
        if len(frames) >= max(count * 0.15, 3) and different >= 3 and different >= len(frames) * 0.2 and placed(row):
            good.append(row)
    if not good:
        return None
    main = max(good, key=len)
    chosen = [line for _, line in main]
    tall = float(np.median([line.tall for line in chosen]))
    # Captions with two lines, or that move up and down a little, fill the rows next to the main one.
    grown = True
    used = [main]
    while grown:
        grown = False
        top, bottom = min(line.top for line in chosen), max(line.bottom for line in chosen)
        for row in rows:
            if any(row is other for other in used):
                continue
            lines = [line for _, line in row if 0.5 < line.tall / tall < 1.8]
            near = min(abs(np.median([line.middle for line in lines]) - edge) for edge in (top, bottom)) if lines else 1
            if len(lines) >= 2 and near < tall * 1.3 and _different([_plain(line.text) for line in lines]) >= 2 and placed(row):
                chosen += lines
                used.append(row)
                grown = True
    return Band(
        top=float(np.percentile([line.top for line in chosen], 2)),
        bottom=float(np.percentile([line.bottom for line in chosen], 98)),
        left=min(line.left for line in chosen),
        right=max(line.right for line in chosen),
        line=tall,
    )


def _spread(values: np.ndarray) -> float:
    return float(np.percentile(values, 80) - np.percentile(values, 20)) / 2


def find_band(source: Path, finder: _Finder) -> Band | None:
    capture = cv2.VideoCapture(str(source))
    pictures = []
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        rate = capture.get(cv2.CAP_PROP_FPS) or 30.0
        count = int(np.clip(total / rate * 2.5, 8, SAMPLES))
        for stamp in np.linspace(0, max(total - 2, 0), count).astype(int):
            raise_if_cancelled()
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(stamp))
            ok, frame = capture.read()
            if ok:
                pictures.append(_narrow(frame, READ_WIDTH if frame.shape[0] > frame.shape[1] else 960))
    finally:
        capture.release()
    with ThreadPoolExecutor(max_workers=3) as pool:
        return caption_band(list(pool.map(finder.read, pictures)))


def _narrow(frame: np.ndarray, width: int) -> np.ndarray:
    height = max(int(round(frame.shape[0] * width / frame.shape[1])), 1)
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def _saved(source: Path, folder: Path) -> tuple[Path, Band | None] | None:
    clean = folder / "no_captions.mp4"
    try:
        saved = json.loads((folder / "old_captions.json").read_text(encoding="utf-8"))
        if saved["version"] == VERSION and (not saved["band"] or clean.exists()):
            band = Band(**saved["band"]) if saved["band"] else None
            return (clean if band else source), band
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def clean_in_own_process(source: Path, folder: Path, log: LogFn) -> tuple[Path, Band | None]:
    """clean_video in a separate program.

    The speech model brings its own copy of an NVIDIA library. Running the picture network in the
    same program afterwards closes the whole studio without an error.
    """
    saved = _saved(source, folder)
    if saved:
        return saved
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    child = subprocess.Popen(
        [sys.executable, "-m", "studio.old_captions", str(source), str(folder)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines: queue.Queue[str] = queue.Queue()
    threading.Thread(target=lambda: [lines.put(line) for line in child.stdout], daemon=True).start()
    last = ""
    try:
        while child.poll() is None or not lines.empty():
            raise_if_cancelled()
            try:
                line = lines.get(timeout=0.5).strip()
            except queue.Empty:
                continue
            if line.startswith(SAY):
                log(line[len(SAY):])
            elif line:
                last = line
    finally:
        if child.poll() is None:
            # Its FFmpeg helpers end by themselves when their pipes close.
            child.kill()
            child.wait()
        try:
            (folder / "no_captions.part.mp4").unlink(missing_ok=True)
        except OSError:
            pass  # FFmpeg may still be closing it. The next run writes over it.
    saved = _saved(source, folder)
    if child.returncode or not saved:
        raise RuntimeError(last[-300:] or f"the repair stopped with code {child.returncode}")
    return saved


def clean_video(source: Path, folder: Path, log: LogFn) -> tuple[Path, Band | None]:
    """Return a copy without its old captions, and where they were. The result is saved for the next run."""
    note, clean = folder / "old_captions.json", folder / "no_captions.mp4"
    saved = _saved(source, folder)
    if saved:
        return saved
    folder.mkdir(parents=True, exist_ok=True)
    finder = _Finder()
    band = find_band(source, finder)
    if band:
        log("Found captions in the video. Rebuilding the picture behind them")
        temp = clean.with_name("no_captions.part.mp4")
        try:
            _repair(source, temp, band, finder, log)
            temp.replace(clean)
        finally:
            temp.unlink(missing_ok=True)
    else:
        log("No old captions found in the video")
    note.write_text(json.dumps({"version": VERSION, "band": asdict(band) if band else None}), encoding="utf-8")
    return (clean if band else source), band


# --- Repair -----------------------------------------------------------------


def _repair(source: Path, dest: Path, band: Band, finder: _Finder, log: LogFn) -> None:
    from studio.inpaint import Painter

    first = run_process([which_ffmpeg(), "-v", "error", "-i", str(source), "-frames:v", "1", "-f", "image2pipe",
                         "-c:v", "bmp", str(dest.with_suffix(".bmp"))])
    picture = cv2.imread(str(dest.with_suffix(".bmp")))
    dest.with_suffix(".bmp").unlink(missing_ok=True)
    if picture is None:
        raise RuntimeError(f"the video could not be read: {first.stderr[-200:]}")
    height, width = picture.shape[:2]
    stream = video_stream(source)
    rate = stream.get("avg_frame_rate") or "30/1"
    above, _, below = rate.partition("/")
    fps = float(above) / max(float(below or 1), 1.0) or 30.0
    size = width * height * 3
    # The same matrix in both directions gives back the same colours outside the repaired area.
    reader = subprocess.Popen(
        [which_ffmpeg(), "-v", "error", "-i", str(source), "-an", "-vf",
         f"fps={rate},scale=in_color_matrix=bt709:out_range=full:flags=accurate_rnd+full_chroma_int,format=bgr24",
         "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    tags = []
    for flag, key in (("-colorspace", "color_space"), ("-color_primaries", "color_primaries"), ("-color_trc", "color_transfer")):
        if stream.get(key) and stream[key] != "unknown":
            tags += [flag, stream[key]]
    writer = subprocess.Popen(
        [which_ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", rate, "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", *tags, str(dest)],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    painter = Painter()
    room = _Room(band, width, height)
    total = float(stream.get("duration") or 0) * fps
    done = 0
    try:
        carry: list[np.ndarray] = []
        ended = False
        while not ended or carry:
            raise_if_cancelled()
            frames = carry
            carry = []
            while len(frames) < CHUNK:
                raw = reader.stdout.read(size)
                if len(raw) < size:
                    ended = True
                    break
                frames.append(np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy())
            if not frames:
                break
            cuts = _cuts(frames)
            if not ended and cuts and cuts[-1] > CHUNK // 2:
                # Finish on a cut, so a shot is repaired in one piece.
                frames, carry = frames[: cuts[-1]], frames[cuts[-1] :]
            _repair_frames(frames, [cut for cut in cuts if cut < len(frames)], room, finder, painter, fps)
            for frame in frames:
                writer.stdin.write(frame.tobytes())
            done += len(frames)
            if total:
                log(f"Cleaned {min(done / total, 1):.0%} of the video")
    finally:
        painter.close()
        reader.kill()
        reader.wait()
        writer.stdin.close()
        failed = writer.wait()
    if failed or not done:
        raise RuntimeError("the cleaned video could not be written")


class _Room:
    """The part of the frame that is worked on, in pixels, and its size for the network."""

    def __init__(self, band: Band, width: int, height: int) -> None:
        self.band = band
        self.line = band.line * height
        side, over = max(self.line * 2.5, width * 0.08), max(self.line * 2.2, height * 0.05)
        self.x0 = int(max(band.left * width - side, 0))
        self.x1 = int(min(band.right * width + side, width))
        self.y0 = int(max(band.top * height - over, 0))
        self.y1 = int(min(band.bottom * height + over, height))
        self.width, self.height = self.x1 - self.x0, self.y1 - self.y0
        shrink = min(1.0, 704 / self.width, (704 * 384 / (self.width * self.height)) ** 0.5)
        self.net = (max(int(self.width * shrink) // 8 * 8, 64), max(int(self.height * shrink) // 8 * 8, 64))
        self.frame = (width, height)

    def cut(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y0 : self.y1, self.x0 : self.x1]


def _cuts(frames: list[np.ndarray]) -> list[int]:
    small = [cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16) for frame in frames]
    change = [float(np.abs(b - a).mean()) for a, b in zip(small, small[1:])]
    cuts = []
    for index, value in enumerate(change):
        around = change[max(index - 4, 0) : index] + change[index + 1 : index + 5]
        if value > 14 and value > 3 * (np.median(around) if around else 0):
            cuts.append(index + 1)
    return cuts


def _holes(crops: list[np.ndarray], room: _Room, finder: _Finder, fps: float) -> np.ndarray:
    """A mask per frame that covers the old caption with its outline and shadow."""
    width, height = room.frame
    # A small picture is enough to find text, and finding is the slowest step on the processor.
    scale = min(1.0, 26 / max(room.line, 1))
    size = (max(int(room.width * scale), 32), max(int(room.height * scale), 32))
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = list(pool.map(lambda crop: finder.spots(cv2.resize(crop, size, interpolation=cv2.INTER_AREA)), crops))
    masks = np.zeros((len(crops), room.height, room.width), np.uint8)
    side, over = room.line * 0.2, room.line * 0.12
    band = room.band
    for mask, lines in zip(masks, found):
        for line in lines:
            tall = line.tall * room.height
            middle = (room.y0 + line.middle * room.height) / height
            if not 0.45 < tall / room.line < 2.4 or not band.top - band.line * 0.3 < middle < band.bottom + band.line * 0.3:
                continue
            x0, x1 = int(line.left * room.width - side), int(line.right * room.width + side)
            y0, y1 = int(line.top * room.height - over), int(line.bottom * room.height + over)
            mask[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)] = 255
    # Words grow, fade and change between frames, and the finder can miss one, so neighbours share their masks.
    seen = np.flatnonzero(masks.any(axis=(1, 2)))
    full = masks.copy()
    for before, after in zip(seen, seen[1:]):
        if 1 < after - before <= GAP * fps + 1:
            full[before + 1 : after] = masks[before] | masks[after]
    out = full.copy()
    for step in (1, 2, 3):
        out[step:] |= full[:-step]
        out[:-step] |= full[step:]
    return out


def _patch(hole: np.ndarray) -> tuple[slice, slice] | None:
    """The part of a crop that has to be worked on: the caption and a little of its surroundings."""
    rows = np.flatnonzero(hole.any(axis=1))
    if not len(rows):
        return None
    columns = np.flatnonzero(hole.any(axis=0))
    height, width = hole.shape
    return (
        slice(max(rows[0] - AROUND, 0), min(rows[-1] + AROUND + 1, height)),
        slice(max(columns[0] - AROUND, 0), min(columns[-1] + AROUND + 1, width)),
    )


def _repair_frames(
    frames: list[np.ndarray], cuts: list[int], room: _Room, finder: _Finder, painter, fps: float
) -> None:
    crops = [room.cut(frame).copy() for frame in frames]
    holes = _holes(crops, room, finder, fps)
    edges = [0, *cuts, len(frames)]
    jobs = []
    # The graphics card paints one shot while the processor finishes the shots before it.
    with ThreadPoolExecutor(max_workers=8) as pool, ThreadPoolExecutor(max_workers=6) as lanes:
        for start, stop in zip(edges, edges[1:]):
            if stop <= start or not holes[start:stop].any():
                continue
            shot, masks = crops[start:stop], holes[start:stop]
            patches = [_patch(mask) for mask in masks]
            painted, keys = _paint_shot(shot, masks, patches, room, painter)
            jobs.append((start, patches, lanes.submit(_finish_shot, shot, masks, patches, keys, painted, room, pool)))
        for start, patches, job in jobs:
            for offset, picture in enumerate(job.result()):
                if picture is not None:
                    room.cut(frames[start + offset])[patches[offset]] = picture


def _paint_shot(
    crops: list[np.ndarray], holes: np.ndarray, patches: list, room: _Room, painter
) -> tuple[list[np.ndarray], list[bool]]:
    """Paint the first and last frame of every captioned stretch, and some in between."""
    count = len(crops)
    busy = [patch is not None for patch in patches]
    keys = [
        busy[i] and (i % PAINT_EVERY == 0 or i in (0, count - 1) or not busy[i - 1] or not busy[i + 1])
        for i in range(count)
    ]
    painted = []
    for index, crop in enumerate(crops):
        raise_if_cancelled()
        if not keys[index]:
            painted.append(crop)
            continue
        small = cv2.resize(crop, room.net, interpolation=cv2.INTER_AREA)
        hole = (cv2.resize(holes[index], room.net, interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
        fill = cv2.resize(painter.fill(small[None], hole[None])[0], (room.width, room.height), interpolation=cv2.INTER_CUBIC)
        picture = crop.copy()
        picture[holes[index] > 0] = fill[holes[index] > 0]
        painted.append(picture)
    return painted, keys


def _finish_shot(
    crops: list[np.ndarray], holes: np.ndarray, patches: list, keys: list[bool], painted: list[np.ndarray],
    room: _Room, pool: ThreadPoolExecutor,
) -> list[np.ndarray | None]:
    """Carry the painted picture along with the movement so that nothing flickers. Returns one patch per frame."""
    count = len(crops)
    shrink = min(1.0, 320 / room.width)
    size = (max(int(room.width * shrink), 32), max(int(room.height * shrink), 32))
    small = list(
        pool.map(lambda crop: cv2.cvtColor(cv2.resize(crop, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), crops)
    )

    def move(now: int, then: int) -> np.ndarray:
        return _movement(small[now], small[then], holes[now] | holes[then], shrink)[patches[now]]

    ahead_moves = {i: pool.submit(move, i, i - 1) for i in range(1, count) if patches[i]}
    behind_moves = {i: pool.submit(move, i, i + 1) for i in range(count - 1) if patches[i]}
    with ThreadPoolExecutor(max_workers=1) as side:
        one_way = side.submit(_carry, painted, holes, patches, keys, ahead_moves, range(count))
        behind = _carry(painted, holes, patches, keys, behind_moves, range(count - 1, -1, -1))
        ahead = one_way.result()
    soft = max(int(room.line * 0.07), 1)

    def blend(index: int) -> np.ndarray | None:
        patch = patches[index]
        if patch is None:
            return None
        (one, trust_one), (two, trust_two) = ahead[index], behind[index]
        weight = (trust_one**3 + 1e-4)[..., None]
        rest = (trust_two**3 + 1e-4)[..., None]
        mix = (one * weight + two * rest) / (weight + rest)
        hole = holes[index][patch]
        # A soft edge inside the mask's margin hides the seam.
        alpha = cv2.GaussianBlur(cv2.erode(hole, np.ones((soft, soft), np.uint8)), (0, 0), soft * 0.6)
        alpha = (alpha.astype(np.float32) / 255)[..., None] * (hole > 0)[..., None]
        return np.clip(crops[index][patch] * (1 - alpha) + mix * alpha + 0.5, 0, 255).astype(np.uint8)

    return list(pool.map(blend, range(count)))


def _movement(one: np.ndarray, two: np.ndarray, hole: np.ndarray, shrink: float) -> np.ndarray:
    """Where each pixel of `one` was in `two`, for small grey pictures. Inside the hole the movement comes from around it."""
    height, width = hole.shape
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(one, two, None)
    known = (cv2.resize(hole, one.shape[::-1], interpolation=cv2.INTER_NEAREST) == 0).astype(np.float32)
    total, weight = np.zeros_like(flow), np.zeros(known.shape, np.float32)
    for sigma, share in ((4, 1.0), (12, 0.05), (40, 0.002)):
        total += share * cv2.GaussianBlur(flow * known[..., None], (0, 0), sigma)
        weight += share * cv2.GaussianBlur(known, (0, 0), sigma)
    flow = np.where(known[..., None] > 0, flow, total / (weight[..., None] + 1e-6))
    return cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR) / shrink


def _carry(
    painted: list[np.ndarray], holes: np.ndarray, patches: list, keys: list[bool], moves: dict, order: range
) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Follow real background into the hole. `trust` is 1 for real pixels and falls with every guess."""
    height, width = holes.shape[1:]
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    out: list = [None] * len(painted)
    last = None
    for index in order:
        patch = patches[index]
        if patch is None:
            last = index
            continue
        fresh = painted[index][patch].astype(np.float32)
        hole = holes[index][patch] > 0
        trust = np.where(hole, 0.0, 1.0).astype(np.float32)
        picture = fresh
        if last is not None:
            # Everything outside the last frame's patch is the real picture.
            whole, sure = painted[last].astype(np.float32), np.ones((height, width), np.float32)
            if out[last]:
                whole[patches[last]], sure[patches[last]] = out[last]
            flow = moves[index].result()
            map_x, map_y = grid_x[patch] + flow[..., 0], grid_y[patch] + flow[..., 1]
            old = cv2.remap(whole, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            old_trust = cv2.remap(sure, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            # Where the picture around the hole did not follow the movement, believe the old picture less.
            miss = cv2.GaussianBlur(np.abs(old - fresh).mean(axis=2) * ~hole, (0, 0), 14) / (
                cv2.GaussianBlur((~hole).astype(np.float32), (0, 0), 14) + 1e-3
            )
            fit = np.exp(-np.clip(miss - 2, 0, None) / 10)
            real = np.clip(old_trust * fit, 0, 1)
            # New paint enters slowly, which stops the flicker but follows changes of light.
            keep = np.clip(np.maximum(real, 0.7 * fit), 0, 0.985)[..., None] if keys[index] else 1.0
            picture = np.where(hole[..., None], old * keep + fresh * (1 - keep), fresh)
            trust = np.where(hole, real * 0.96, 1.0).astype(np.float32)
        last = index
        out[index] = (picture, trust)
    return out


if __name__ == "__main__":
    clean_video(Path(sys.argv[1]), Path(sys.argv[2]), lambda message: print(SAY + message, flush=True))
