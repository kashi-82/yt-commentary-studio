"""Three thumbnail starting points per language: a strong frame plus short text."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from studio.captions import _ass_color, _escape, _font_for
from studio.config import settings
from studio.ffmpeg_tools import escape_filter_path, run_ffmpeg
from studio.schemas import AnalysisResult, ScriptPackage

WIDTH, HEIGHT = 1280, 720


def _frame_score(path: Path) -> float:
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB").resize((160, 160)), dtype=np.float32)
    gray = rgb.mean(axis=2)
    sharp = np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean()
    color = (rgb.max(axis=2) - rgb.min(axis=2)).mean()
    exposure = 1.0 - abs(float(gray.mean()) - 120.0) / 120.0
    return float(sharp * 2.0 + color * 0.5 + exposure * 20.0)


def pick_moments(analysis: AnalysisResult, count: int = 3) -> list[float]:
    """Best frame from each third of the video, so the three options look different."""
    scenes = [s for s in analysis.scenes if s.keyframe and Path(s.keyframe).exists()]
    if not scenes:
        return [analysis.duration * (i + 0.5) / count for i in range(count)]
    picks: list[float] = []
    for part in range(count):
        low, high = analysis.duration * part / count, analysis.duration * (part + 1) / count
        pool = [s for s in scenes if low <= s.start < high] or scenes
        best = max(pool, key=lambda s: _frame_score(Path(s.keyframe)))
        picks.append(best.start + (best.end - best.start) * 0.45)
    # The result usually makes the strongest thumbnail, so it goes first.
    return picks[::-1]


def make_thumbnails(
    source: Path,
    analysis: AnalysisResult,
    package: ScriptPackage,
    dest_dir: Path,
    *,
    color: str,
) -> list[str]:
    texts = package.thumbnail_texts or [" ".join(package.title.split()[:4])]
    font = _font_for(package.language)
    vertical = analysis.height > analysis.width
    made: list[str] = []
    for index, stamp in enumerate(pick_moments(analysis)):
        text = _escape(texts[index % len(texts)])
        ass = dest_dir / f"thumbnail_{index + 1}.ass"
        side = 3 if vertical and index % 2 else 1
        margin = "560,40" if side == 3 else ("40,560" if vertical else "60,420")
        ass.write_text(
            f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: T,{font},112,{"&H00FFFFFF" if index % 2 else _ass_color(color)},&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,9,3,{side},{margin},50,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:01:00.00,T,,0,0,0,,{text}
""",
            encoding="utf-8",
        )
        subtitles = f"ass='{escape_filter_path(ass)}':fontsdir='{escape_filter_path(settings.fonts_dir)}'"
        look = "eq=contrast=1.12:saturation=1.25"
        if vertical:
            x = "W-w-70" if side == 1 else "70"
            graph = (
                f"[0:v]split[a][b];[a]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
                f"crop={WIDTH}:{HEIGHT},gblur=sigma=28,eq=brightness=-0.12[bg];"
                f"[b]scale=-2:{HEIGHT}[fg];[bg][fg]overlay={x}:0,{look},{subtitles}"
            )
        else:
            graph = (
                f"[0:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},"
                f"{look},vignette=PI/5,{subtitles}"
            )
        out = dest_dir / f"thumbnail_{index + 1}.jpg"
        run_ffmpeg(
            ["-ss", f"{stamp:.3f}", "-i", str(source), "-filter_complex", graph, "-frames:v", "1", "-q:v", "2", str(out)]
        )
        ass.unlink(missing_ok=True)
        made.append(str(out))
    return made
