"""Short samples of each editing template, made by the same renderer as the exports."""

from __future__ import annotations

import math
import random
import shutil
from pathlib import Path
from threading import Semaphore
from uuid import uuid4

from studio.cache import digest
from studio.caption_preview import SAMPLES, sample_words
from studio.captions import LOOKS, write_ass
from studio.config import settings
from studio.editor import build_visual_timeline, render_format
from studio.ffmpeg_tools import run_ffmpeg
from studio.frames import DESIGNS, plan_layout, save_parts
from studio.hardware import EncoderChoice
from studio.schemas import EditCue
from studio.subject import place_subject
from studio.templates import ABOVE_BARS, get_template, overlay

PREVIEW_VERSION = 6  # Raise it when the drawing here or in the editor changes.
SCENE_SECONDS = 1.4
SHAPES = {"shorts": ((1080, 1920), (360, 640)), "long": ((1920, 1080), (640, 360))}
# Rendering eight samples at once would fight with a running job.
_slots = Semaphore(2)
SOFTWARE = EncoderChoice(
    name="preview", video_codec="libx264", preset="veryfast",
    extra_args=["-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p"], hardware=False, reason="preview",
)


def template_preview(name: str, *, shape: str) -> Path:
    template = get_template(name)
    look = template.captions_long if shape == "long" else template.captions_shorts
    folder = settings.cache_dir / "templates"
    dest = folder / f"{digest(PREVIEW_VERSION, repr(template), repr(DESIGNS[template.design]), repr(LOOKS[look]), shape)}.mp4"
    if dest.exists():
        return dest
    (width, height), (out_w, out_h) = SHAPES[shape]
    work = folder / f"work_{uuid4().hex[:8]}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        with _slots:
            if dest.exists():
                return dest
            # Tall samples show the studio's frame, with a picture as most downloads have it after the cut.
            frame = plan_layout(DESIGNS[template.design], width, height, 1.0) if height > width else None
            footage = _footage(work, out_w, out_w if frame else out_h)
            words = sample_words(SAMPLES["en"])
            duration = words[-1].end + 0.2
            step = min(SCENE_SECONDS, duration / 3)
            count = max(int(duration / (step * min(template.pace, 1.0))), 3)
            shots = [
                EditCue(
                    start=duration * i / count, end=duration * (i + 1) / count, narration="",
                    source_start=(i % 3) * SCENE_SECONDS * 2 + 0.1, source_end=(i % 3) * SCENE_SECONDS * 2 + 2.4,
                    zoom=1.15 if i == 0 else 1.08, punch_in=i == 0, pan=("center", "right", "left")[i % 3],
                )
                for i in range(count)
            ]
            visual, silence = work / "visual.mp4", work / "silence.wav"
            build_visual_timeline(
                footage, shots, visual, duration=duration, fps=30, source_duration=SCENE_SECONDS * 6, template=template
            )
            run_ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{duration:.2f}", str(silence)])
            styles, events = overlay(
                template, title="The hidden detail nobody notices", language="en-US", width=width, height=height,
                duration=duration, color=template.color, frame=frame,
                # The bright sun in the first drawn scene.
                subject=place_subject((0.53, 0.27, 0.79, 0.53), (1, 1), (width, height), pane=frame.pane, band=True) if frame
                else (0.60, 0.25, 0.76, 0.51),
            )
            cue = EditCue(start=0, end=duration, source_start=0, source_end=1, narration=SAMPLES["en"],
                          emphasis=[words[3].word], word_count=len(words))
            ass = write_ass(
                work / "captions.ass", words=words, cues=[cue], language="en-US", style=look, width=width, height=height,
                highlight_color=template.color, extra_styles=styles, extra_events=events,
                under=frame.under if frame else None,
                center=frame.captions if frame else ABOVE_BARS if template.bars and width > height else None,
            )
            made = work / "sample.mp4"
            small = None
            if frame:
                # The same plan at the small size. The captions scale by themselves.
                small = plan_layout(DESIGNS[template.design], out_w, out_h, 1.0)
                back, second = template.tones
                small = (small, *save_parts(work, template.design, small, back=back, second=second, accent=template.color, turn=0))
            render_format(visual, silence, ass, made, width=out_w, height=out_h, fps=30, mode="long", encoder=SOFTWARE,
                          grade=template.grade, card=template.card, frame=small)
            made.replace(dest)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return dest


def _footage(work: Path, width: int, height: int) -> Path:
    """Three drawn scenes stand in for footage, because the studio ships no videos of its own."""
    inputs: list[str] = []
    for index, draw in enumerate((_valley, _city, _bench)):
        path = work / f"scene_{index}.png"
        draw(width * 2, height * 2).save(path)
        inputs += ["-loop", "1", "-framerate", "30", "-t", f"{SCENE_SECONDS * 2:.2f}", "-i", str(path)]
    dest = work / "footage.mp4"
    run_ffmpeg([
        *inputs, "-filter_complex",
        f"[0:v][1:v][2:v]concat=n=3:v=1:a=0,scale={width}:{height}:flags=lanczos,format=yuv420p[v]",
        "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", str(dest),
    ])
    return dest


def _sky(width: int, height: int, top: tuple[int, int, int], bottom: tuple[int, int, int]):
    from PIL import Image

    strip = Image.new("RGB", (1, 64))
    strip.putdata([tuple(round(a + (b - a) * i / 63) for a, b in zip(top, bottom)) for i in range(64)])
    return strip.resize((width, height), Image.BICUBIC)


def _valley(width: int, height: int):
    from PIL import ImageDraw

    picture = _sky(width, height, (66, 122, 168), (246, 196, 138))
    draw = ImageDraw.Draw(picture)
    sun, x, y = min(width, height) * 0.13, width * 0.66, height * 0.4
    draw.ellipse((x - sun, y - sun, x + sun, y + sun), fill=(255, 236, 190))
    for depth, color in enumerate(((128, 142, 160), (88, 118, 122), (52, 90, 82), (28, 58, 52))):
        base, tall = height * (0.52 + depth * 0.12), height * (0.1 - depth * 0.012)
        points = [(0, height)]
        for step in range(61):
            at = step / 60 * 9 + depth * 2.1
            points.append((width * step / 60, base - tall * (math.sin(at) + 0.45 * math.sin(at * 2.7 + depth))))
        draw.polygon([*points, (width, height)], fill=color)
    return picture


def _city(width: int, height: int):
    from PIL import ImageDraw

    picture = _sky(width, height, (18, 22, 48), (142, 76, 112))
    draw, dice = ImageDraw.Draw(picture), random.Random(4)
    for depth, color in enumerate(((58, 48, 88), (34, 32, 62), (18, 18, 38))):
        x, unit = 0.0, min(width, height) * 0.13
        while x < width:
            wide = unit * dice.uniform(0.8, 1.5)
            top = height * (0.42 + depth * 0.14 + dice.uniform(-0.1, 0.1))
            draw.rectangle((x, top, x + wide, height), fill=color)
            cell = unit * 0.2
            for row in range(int((height - top) / cell)):
                for column in range(int(wide / cell) - 1):
                    if dice.random() < 0.34:
                        a, b = x + cell * (column + 0.6), top + cell * (row + 0.6)
                        draw.rectangle((a, b, a + cell * 0.42, b + cell * 0.5), fill=(255, 208, 128))
            x += wide + unit * 0.06
    return picture


def _bench(width: int, height: int):
    from PIL import ImageDraw

    picture = _sky(width, height, (46, 84, 92), (28, 52, 60))
    draw, dice = ImageDraw.Draw(picture), random.Random(9)
    unit = min(width, height)
    board = height * 0.13
    for row in range(5):
        top = height * 0.46 + row * board
        tone = dice.randint(-10, 12)
        draw.rectangle((0, top, width, top + board - unit * 0.008), fill=(186 + tone, 128 + tone, 78 + tone))
        for line in range(5):
            y = top + board * (line + 0.5) / 5
            points = [(width * i / 40, y + unit * 0.008 * math.sin(i * 0.5 + row * 2 + line)) for i in range(41)]
            draw.line(points, fill=(160 + tone, 104 + tone, 60 + tone), width=max(int(unit * 0.005), 1))
    x, y, size = width * 0.5, height * 0.44, unit * 0.27
    draw.rectangle((x - size, y - size * 0.75, x + size, y + size * 0.75), fill=(238, 204, 146))
    draw.rectangle((x - size * 0.8, y - size * 0.55, x + size * 0.8, y + size * 0.55), fill=(104, 66, 40))
    draw.ellipse((x - size * 0.34, y - size * 0.34, x + size * 0.34, y + size * 0.34), fill=(236, 120, 70))
    return picture
