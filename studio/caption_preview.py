"""Short looping samples of each caption style, drawn by the same renderer as the exports."""

from __future__ import annotations

from pathlib import Path
from threading import Semaphore
from uuid import uuid4

from studio.cache import digest
from studio.captions import LOOKS, write_ass
from studio.config import settings
from studio.ffmpeg_tools import escape_filter_path, run_ffmpeg
from studio.schemas import EditCue, WordTiming
from studio.voices import iso_of

PREVIEW_VERSION = 3  # Raise it when the drawing in captions.py changes.
# The gallery asks for every style at once, and a render may be running too.
_slots = Semaphore(3)
SAMPLES = {
    "en": "This one small detail changes everything you see next",
    "ur": "یہ چھوٹی سی بات آگے سب کچھ بدل دیتی ہے",
    "hi": "यह छोटी सी बात आगे सब कुछ बदल देती है",
    "ar": "هذا التفصيل الصغير يغير كل ما ستراه بعد ذلك",
    "es": "Este pequeño detalle cambia todo lo que verás después",
}
# Full frame sizes of the export and the matching preview sizes.
SHAPES = {"shorts": ((1080, 1920), (360, 640)), "long": ((1920, 1080), (640, 360))}


def sample_words(text: str) -> list[WordTiming]:
    words, cursor = [], 0.0
    for token in text.split():
        length = 0.2 + 0.035 * len(token)
        words.append(WordTiming(word=token, start=cursor, end=cursor + length))
        cursor += length + 0.03
    return words


def caption_preview(style: str, *, color: str, language: str, shape: str) -> Path:
    """shape: shorts or long for the whole frame, card for a close-up of the captions."""
    text = SAMPLES.get(iso_of(language), SAMPLES["en"])
    language = language if iso_of(language) in SAMPLES else "en-US"
    folder = settings.cache_dir / "captions"
    name = digest(PREVIEW_VERSION, repr(LOOKS[style]), color.upper(), iso_of(language), shape)
    dest = folder / f"{name}.mp4"
    if dest.exists():
        return dest
    folder.mkdir(parents=True, exist_ok=True)
    (width, height), (out_w, out_h) = SHAPES["long" if shape == "long" else "shorts"]
    crop = ""
    if shape == "card":
        out_w, out_h, crop = 540, 960, ",crop=540:270:0:570"
    words = sample_words(text)
    cue = EditCue(start=0, end=words[-1].end, source_start=0, source_end=1, narration=text,
                  emphasis=[words[3].word], word_count=len(words))
    part = uuid4().hex[:8]  # The page can ask for the same sample twice at once.
    ass = folder / f"{name}.{part}.ass"
    write_ass(ass, words=words, cues=[cue], language=language, style=style, width=width, height=height,
              highlight_color=color)
    # A slow warm-to-cool drift stands in for footage: it has both light and dark areas behind the text.
    source = f"gradients=s={out_w}x{out_h}:c0=0x24505c:c1=0xc98a5a:c2=0x5d7f73:n=3:x0=0:y0=0:x1={out_w}:y1={out_h}:speed=0.02:d={words[-1].end + 0.25:.2f}:r=30"
    temp = folder / f"{name}.{part}.mp4"
    try:
        with _slots:
            run_ffmpeg([
                "-f", "lavfi", "-i", source,
                "-vf", f"ass='{escape_filter_path(ass)}':fontsdir='{escape_filter_path(settings.fonts_dir)}'{crop}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(temp),
            ])
        try:
            temp.replace(dest)
        except PermissionError:
            # Another request finished the same sample first and Windows is serving it now.
            if not dest.exists():
                raise
    finally:
        ass.unlink(missing_ok=True)
        temp.unlink(missing_ok=True)
    return dest
