"""Find the one thing a viewer should look at, for the circle and arrow in the opening."""

from __future__ import annotations

import io
from pathlib import Path

from studio import llm
from studio.config import settings
from studio.ffmpeg_tools import run_ffmpeg

Box = tuple[float, float, float, float]

BOX_SCHEMA = {
    "type": "object",
    "properties": {
        "what": {"type": "string"},
        "bbox_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
    },
    "required": ["what", "bbox_2d"],
}
SAME_SCHEMA = {"type": "object", "properties": {"shows": {"type": "boolean"}}, "required": ["shows"]}


def usable_box(values: list[int]) -> Box | None:
    """Shares of the picture. None when the box is too small, or so big that a marker would point at nothing."""
    x0, y0, x1, y1 = (min(max(float(v) / 1000, 0.0), 1.0) for v in values)
    wide, tall = x1 - x0, y1 - y0
    if wide < 0.05 or tall < 0.05 or not 0.01 <= wide * tall <= 0.45 or wide > 0.85:
        return None
    return x0, y0, x1, y1


def find_subject(video: Path, at: float, hint: str = "") -> tuple[Box, str] | None:
    """Ask the local vision model, then let it check its own answer. A wrong marker is worse than none."""
    from PIL import Image

    still = video.with_name("subject.jpg")
    run_ffmpeg(["-ss", f"{at:.2f}", "-i", str(video), "-frames:v", "1", "-q:v", "3", str(still)])
    try:
        with Image.open(still) as opened:
            picture = opened.convert("RGB")
    finally:
        still.unlink(missing_ok=True)
    picture.thumbnail((settings.vision_max_side, settings.vision_max_side))
    model = settings.ollama_vision_model
    topic = f'The narrator says: "{hint}". ' if hint else ""
    answer = llm.generate_json(
        model,
        f"{topic}Find the single person or object in this picture that the narrator means. Ignore all text and logos. "
        "what: a short name for it. bbox_2d: its box as [x1, y1, x2, y2] from 0 to 1000.",
        BOX_SCHEMA, images=[_jpeg(picture)], temperature=0.0, num_predict=80,
    )
    box, what = usable_box(answer["bbox_2d"]), str(answer.get("what") or "").strip()
    if not box or not what:
        return None
    w, h = picture.size
    piece = picture.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    piece = piece.resize((max(piece.width, 224), max(int(piece.height * max(224 / piece.width, 1)), 112)))
    check = llm.generate_json(
        model, f"Is most of this picture filled by this: {what}? Answer false if it is only background, blur or text.",
        SAME_SCHEMA, images=[_jpeg(piece)], temperature=0.0, num_predict=20,
    )
    if check.get("shows") is True and hint:
        check = llm.generate_json(
            model, f"{topic}Could the narrator mean what is in this picture? Answer false if the line clearly describes "
            "someone or something else, or another place.",
            SAME_SCHEMA, images=[_jpeg(piece)], temperature=0.0, num_predict=20,
        )
    return (box, what) if check.get("shows") is True else None


def _jpeg(picture) -> bytes:
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=88)
    return buffer.getvalue()


def _cover(box: Box, source: tuple[float, float], frame: tuple[float, float], center: float) -> Box:
    """Where a box lands when the picture is scaled to fill a frame and cropped around the center."""
    scale = max(frame[0] / source[0], frame[1] / source[1])
    wide, tall = source[0] * scale, source[1] * scale
    left = min(max(center * wide - frame[0] / 2, 0), wide - frame[0])
    top = (tall - frame[1]) / 2
    return (
        (box[0] * wide - left) / frame[0], (box[1] * tall - top) / frame[1],
        (box[2] * wide - left) / frame[0], (box[3] * tall - top) / frame[1],
    )


def place_subject(
    box: Box, source: tuple[int, int], frame: tuple[int, int], *, fit: bool = False, center: float = 0.5,
    pane: tuple[int, int, int, int] | None = None, band: bool = False,
) -> Box | None:
    """Move a box from the source picture to the finished frame. None when most of it is cropped away.

    pane: x, y, width and height of the card or band that holds the picture.
    """
    if band and pane:
        placed = _cover(box, source, pane[2:], center)
    elif fit:
        scale = min(frame[0] / source[0], frame[1] / source[1])
        wide, tall = source[0] * scale / frame[0], source[1] * scale / frame[1]
        placed = (0.5 + (box[0] - 0.5) * wide, 0.5 + (box[1] - 0.5) * tall,
                  0.5 + (box[2] - 0.5) * wide, 0.5 + (box[3] - 0.5) * tall)
    else:
        placed = _cover(box, source, frame, center)
    if pane and not band:
        placed = _cover(placed, frame, pane[2:], 0.5)
    seen = [min(max(value, 0.0), 1.0) for value in placed]
    area = (placed[2] - placed[0]) * (placed[3] - placed[1])
    if area <= 0 or (seen[2] - seen[0]) * (seen[3] - seen[1]) < area * 0.6:
        return None
    if pane:
        x, y, w, h = pane
        seen = [(x + seen[0] * w) / frame[0], (y + seen[1] * h) / frame[1],
                (x + seen[2] * w) / frame[0], (y + seen[3] * h) / frame[1]]
    return tuple(seen)  # type: ignore[return-value]
