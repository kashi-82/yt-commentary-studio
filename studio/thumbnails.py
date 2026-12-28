"""Three designed thumbnails per format: 16:9 for long-form, 9:16 for Shorts."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from studio.captions import _font_for, escape_text
from studio.config import settings
from studio.ffmpeg_tools import escape_filter_path, run_ffmpeg
from studio.schemas import AnalysisResult, ScriptPackage

SIZES = {"long": (1280, 720), "shorts": (1080, 1920)}
DARK = (16, 17, 19)
Box = tuple[int, int, int, int]


def _detail(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    return np.abs(np.diff(gray, axis=1, prepend=gray[:, :1])) + np.abs(np.diff(gray, axis=0, prepend=gray[:1]))


def _score(image: Image.Image) -> float:
    small = image.convert("RGB").resize((160, 160))
    rgb = np.asarray(small, dtype=np.float32)
    color = (rgb.max(axis=2) - rgb.min(axis=2)).mean()
    exposure = 1.0 - abs(float(rgb.mean()) - 120.0) / 120.0
    return float(_detail(small).mean() * 2.0 + color * 0.5 + exposure * 20.0)


def _spans(analysis: AnalysisResult, count: int = 3) -> list[tuple[float, float]]:
    """The best scene of each part of the video, last part first: the result sells the video."""
    scenes = [s for s in analysis.scenes if s.keyframe and Path(s.keyframe).exists()]
    part = analysis.duration / count
    if not scenes:
        return [(part * i + part * 0.3, part * i + part * 0.7) for i in reversed(range(count))]
    picks = []
    for index in reversed(range(count)):
        pool = [s for s in scenes if part * index <= s.start < part * (index + 1)] or scenes
        scores = {}
        for scene in pool:
            with Image.open(scene.keyframe) as frame:
                scores[scene.index] = _score(frame)
        best = max(pool, key=lambda s: scores[s.index])
        length = best.end - best.start
        picks.append((best.start + length * 0.2, best.start + length * 0.85))
    return picks


def _sharp_frame(source: Path, span: tuple[float, float], work: Path) -> Image.Image:
    """The least blurred of several frames, because hands and tools are often mid-move."""
    begin, end = span
    seconds = max(end - begin, 0.2)
    run_ffmpeg([
        "-ss", f"{begin:.3f}", "-t", f"{seconds:.3f}", "-i", str(source),
        "-vf", f"fps={8 / seconds:.4f}", "-frames:v", "8", "-q:v", "2", str(work / "try_%d.jpg"),
    ])
    tries = sorted(work.glob("try_*.jpg"))
    if not tries:
        raise ValueError(f"no frame at {begin:.1f}s")
    frames = [Image.open(path).convert("RGB").copy() for path in tries]
    for path in tries:
        path.unlink(missing_ok=True)
    return max(frames, key=lambda frame: _detail(frame.resize((frame.width // 2, frame.height // 2))).mean())


def _fill(frame: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Crop to the shape around the part with the most detail, then make it punchy."""
    width, height = size
    scale = max(width / frame.width, height / frame.height)
    big = frame.resize((max(round(frame.width * scale), width), max(round(frame.height * scale), height)), Image.LANCZOS)
    detail = _detail(big.resize((big.width // 8, big.height // 8)))
    across = big.width - width > big.height - height
    line = detail.sum(axis=0 if across else 1)
    window, room = (width, big.width - width) if across else (height, big.height - height)
    window, slots = max(window // 8, 1), room // 8
    offset = 0
    if slots:
        total = np.concatenate([[0.0], np.cumsum(line)])
        sums = np.array([total[min(i + window, len(line))] - total[i] for i in range(slots + 1)])
        # Prefer the middle when the difference is small.
        centred = 1.0 - 0.15 * np.abs(np.linspace(-1, 1, slots + 1))
        offset = min(int(np.argmax(sums * centred)) * 8, room)
    left, top = (offset, (big.height - height) // 2) if across else ((big.width - width) // 2, offset)
    picture = big.crop((left, top, left + width, top + height))
    picture = ImageEnhance.Contrast(picture).enhance(1.14)
    picture = ImageEnhance.Color(picture).enhance(1.3)
    return picture.filter(ImageFilter.UnsharpMask(radius=2.2, percent=90, threshold=3))


def _word_art(text: str, *, language: str, color: str, outline: str | None, work: Path) -> Image.Image:
    """One line of text as a cut-out picture. libass shapes Urdu, Arabic and Hindi correctly."""
    font = _font_for(language)
    latin = font == "Noto Sans"
    if latin:
        font, text = "Impact", text.upper()
    width, height, size = 2600, 520, 220
    ass = work / "art.ass"
    shot = work / "art.png"

    def tone(value: str) -> str:
        return f"&H00{value[5:7]}{value[3:5]}{value[1:3]}".upper()

    ass.write_text(
        f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: T,{font},{size},{tone(color)},&H00FFFFFF,{tone(outline or "#000000")},&H00000000,{0 if latin else -1},0,0,0,100,100,{2 if latin else 0},0,1,{14 if outline else 0},0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:01:00.00,T,,0,0,0,,{escape_text(text)}
""",
        encoding="utf-8",
    )
    run_ffmpeg([
        "-f", "lavfi", "-i", f"color=black@0.0:s={width}x{height}:d=1,format=rgba",
        "-vf", f"ass='{escape_filter_path(ass)}':fontsdir='{escape_filter_path(settings.fonts_dir)}':alpha=1",
        "-frames:v", "1", str(shot),
    ])
    with Image.open(shot) as image:
        art = image.convert("RGBA").copy()
    bounds = art.getchannel("A").getbbox()
    if not bounds:
        raise ValueError("the thumbnail text came out empty")
    return art.crop(bounds)


def _split(text: str, width: int, height: int, language: str) -> list[str]:
    """Break into the one to three lines that allow the largest letters."""
    # Letter width and line height against the font size. Nastaliq is narrow and tall.
    wide, tall = (0.27, 1.5) if "Nastaliq" in _font_for(language) else (0.5, 1.1)
    words = text.split()
    best, best_size = [text], 0.0
    for count in range(1, min(len(words), 3) + 1):
        for cuts in combinations(range(1, len(words)), count - 1):
            edges = [0, *cuts, len(words)]
            lines = [" ".join(words[a:b]) for a, b in zip(edges, edges[1:])]
            size = min(width / (max(len(line) for line in lines) * wide), height / (count * tall))
            if size > best_size:
                best, best_size = lines, size
    return best


def _accent_line(lines: list[str]) -> int:
    """Colour the line with a number, otherwise the last one, which carries the point."""
    return next((i for i, line in enumerate(lines) if any(c.isdigit() for c in line)), len(lines) - 1)


def _fit(art: list[Image.Image], width: int, height: int, gap: int) -> list[Image.Image]:
    """Scale the lines together; short lines may grow so the block has an even edge."""
    base = min(width / max(a.width for a in art), 1.6)
    scales = [min(width / a.width, base * 1.45) for a in art]
    total = sum(a.height * s for a, s in zip(art, scales)) + gap * (len(art) - 1)
    shrink = min(1.0, height / total)
    return [a.resize((max(int(a.width * s * shrink), 1), max(int(a.height * s * shrink), 1)), Image.LANCZOS) for a, s in zip(art, scales)]


def _place(canvas: Image.Image, art: list[Image.Image], box: Box, *, align: str, gap: int, valign: str = "bottom") -> None:
    left, top, right, bottom = box
    height = sum(a.height for a in art) + gap * (len(art) - 1)
    y = bottom - height if valign == "bottom" else top + (bottom - top - height) // 2
    # A soft shadow lifts the letters off a busy picture.
    layer = Image.new("RGBA", canvas.size)
    for line in art:
        x = {"left": left, "right": right - line.width, "center": (left + right - line.width) // 2}[align]
        layer.alpha_composite(line, (x, y))
        y += line.height + gap
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow.putalpha(layer.getchannel("A").filter(ImageFilter.GaussianBlur(16)).point(lambda a: int(a * 0.75)))
    canvas.alpha_composite(shadow, (0, 8))
    canvas.alpha_composite(layer)


def _shade(canvas: Image.Image, side: str, reach: float, strength: float = 0.88) -> None:
    """Darken one side towards its edge so the text has a calm ground."""
    width, height = canvas.size
    length = width if side in {"left", "right"} else height
    ramp = np.clip(1.0 - np.arange(length) / (length * reach), 0, 1) ** 0.8 * 255 * strength
    if side in {"right", "bottom"}:
        ramp = ramp[::-1]
    alpha = np.tile(ramp, (height, 1)) if side in {"left", "right"} else np.tile(ramp[:, None], (1, width))
    veil = Image.new("RGBA", canvas.size, (*DARK, 0))
    veil.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    canvas.alpha_composite(veil)


def _slant_mask(size: tuple[int, int], points: list[tuple[int, int]]) -> Image.Image:
    # Drawn large and reduced, for smooth edges.
    mask = Image.new("L", (size[0] * 2, size[1] * 2))
    ImageDraw.Draw(mask).polygon([(x * 2, y * 2) for x, y in points], fill=255)
    return mask.resize(size, Image.LANCZOS)


def _alike(one: Image.Image, two: Image.Image) -> bool:
    small = [np.asarray(im.convert("L").resize((24, 24)), dtype=np.float32) for im in (one, two)]
    return float(np.abs(small[0] - small[1]).mean()) < 22


def _closer(frame: Image.Image, part: float = 0.62) -> Image.Image:
    """A tight crop around the busiest spot, for clips where every frame looks the same."""
    size = (round(frame.width * part), round(frame.height * part))
    detail = _detail(frame.resize((frame.width // 8, frame.height // 8)))
    columns, rows = detail.sum(axis=0), detail.sum(axis=1)
    x = int((columns * np.arange(len(columns))).sum() / max(columns.sum(), 1)) * 8 - size[0] // 2
    y = int((rows * np.arange(len(rows))).sum() / max(rows.sum(), 1)) * 8 - size[1] // 2
    x, y = min(max(x, 0), frame.width - size[0]), min(max(y, 0), frame.height - size[1])
    return frame.crop((x, y, x + size[0], y + size[1]))


class _Designer:
    def __init__(self, shape: str, language: str, color: str, rtl: bool, work: Path) -> None:
        self.size = SIZES[shape]
        self.wide = shape == "long"
        self.language, self.color, self.work = language, color, work
        self.start = "right" if rtl else "left"

    def _text(self, text: str, width: int, height: int, *, gap: int) -> list[Image.Image]:
        lines = _split(text, width, height, self.language)
        accent = _accent_line(lines)
        art = [
            _word_art(line, language=self.language, color=self.color if i == accent else "#ffffff", outline="#0a0a0a", work=self.work)
            for i, line in enumerate(lines)
        ]
        return _fit(art, width, height, gap)

    def headline(self, frame: Image.Image, text: str) -> Image.Image:
        """The picture with a stack of huge words."""
        width, height = self.size
        if not self.wide:
            canvas = _fill(frame, self.size).convert("RGBA")
            _shade(canvas, "bottom", 0.75)
            _place(canvas, self._text(text, width - 120, 820, gap=6), (60, 0, width - 60, height - 300), align="center", gap=6)
            return canvas
        canvas = Image.new("RGBA", self.size, (*DARK, 255))
        text_right = self.start == "right"
        if frame.height > frame.width:
            # A vertical clip fills most of the frame as a slanted panel instead of a blurred strip.
            panel = 760
            points = [(width - panel + 90, 0), (width, 0), (width, height), (width - panel, height)]
            edge = [(x - 14, y) if x < width else (x, y) for x, y in points]
            if text_right:
                points, edge = ([(width - x, y) for x, y in shape] for shape in (points, edge))
            picture = Image.new("RGBA", self.size)
            picture.paste(_fill(frame, (panel, height)), (0 if text_right else width - panel, 0))
            canvas.paste(Image.new("RGBA", self.size, self.color), (0, 0), _slant_mask(self.size, edge))
            canvas.paste(picture, (0, 0), _slant_mask(self.size, points))
            room = 560
        else:
            canvas = _fill(frame, self.size).convert("RGBA")
            _shade(canvas, self.start, 0.8, 0.94)
            room = 680
        box = (width - 44 - room, 40, width - 44, height - 40) if text_right else (44, 40, 44 + room, height - 40)
        _place(canvas, self._text(text, room, height - 110, gap=8), box, align=self.start, gap=8, valign="middle")
        return canvas

    def labels(self, frame: Image.Image, text: str) -> Image.Image:
        """The full picture with tilted, solid label strips."""
        width, height = self.size
        canvas = _fill(frame, self.size).convert("RGBA")
        room, tall = (820, 330) if self.wide else (width - 170, 620)
        lines = _split(text, room, tall, self.language)
        accent = _accent_line(lines)
        red, green, blue = (int(self.color[i : i + 2], 16) for i in (1, 3, 5))
        on_accent = "#101010" if red * 0.299 + green * 0.587 + blue * 0.114 > 140 else "#ffffff"
        art = _fit(
            [
                _word_art(line, language=self.language, color=on_accent if i == accent else "#101010", outline=None, work=self.work)
                for i, line in enumerate(lines)
            ],
            room, tall - 44 * len(lines), 0,
        )
        block = Image.new("RGBA", (room + 80, sum(a.height + 48 for a in art) + 40))
        y = 0
        for i, line in enumerate(art):
            strip = Image.new("RGBA", (line.width + 64, line.height + 48), (red, green, blue, 255) if i == accent else (255, 255, 255, 255))
            strip.alpha_composite(line, (32, 24))
            x = {"left": 0, "right": block.width - strip.width}[self.start] if self.wide else (block.width - strip.width) // 2
            block.alpha_composite(strip, (x, y))
            y += strip.height - 2
        block = block.rotate(-3 if self.start == "right" else 3, Image.BICUBIC, expand=True)
        if self.wide:
            at = (width - block.width - 24 if self.start == "right" else 24, height - block.height + 4)
        else:
            at = ((width - block.width) // 2, 330)
        shadow = Image.new("RGBA", canvas.size)
        soft = Image.new("RGBA", block.size, (0, 0, 0, 0))
        soft.putalpha(block.getchannel("A").point(lambda a: int(a * 0.6)))
        shadow.paste(soft, (at[0], at[1] + 12))
        canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(18)))
        canvas.paste(block, at, block)
        return canvas

    def poster(self, frame: Image.Image, text: str) -> Image.Image:
        """A close-up with a coloured frame and the words along the bottom."""
        width, height = self.size
        canvas = _fill(frame, self.size).convert("RGBA")
        _shade(canvas, "bottom", 0.6)
        tall, lift = (260, 48) if self.wide else (560, 300)
        art = self._text(text, width - 160, tall, gap=6)
        _place(canvas, art, (80, 0, width - 80, height - lift), align="center", gap=6)
        ImageDraw.Draw(canvas).rectangle((0, 0, width - 1, height - 1), outline=self.color, width=14)
        return canvas

    def versus(self, first: Image.Image, result: Image.Image, text: str) -> Image.Image:
        """The beginning against the result, with the words across the seam."""
        width, height = self.size
        canvas = Image.new("RGBA", self.size, self.color)
        if self.wide:
            half, lean = width // 2, 60
            one, two = _fill(first, (half + lean, height)), _fill(result, (half + lean, height))
            seams = [(0, 0), (half + lean - 7, 0), (half - lean - 7, height), (0, height)], [(half + lean + 7, 0), (width, 0), (width, height), (half - lean + 7, height)]
            spots = (0, 0), (half - lean, 0)
        else:
            half, lean = height // 2, 70
            one, two = _fill(first, (width, half + lean)), _fill(result, (width, half + lean))
            seams = [(0, 0), (width, 0), (width, half - lean - 8), (0, half + lean - 8)], [(0, half + lean + 8), (width, half - lean + 8), (width, height), (0, height)]
            spots = (0, 0), (0, half - lean)
        for picture, seam, spot in zip((one, two), seams, spots):
            layer = Image.new("RGBA", self.size)
            layer.paste(picture, spot)
            canvas.paste(layer, (0, 0), _slant_mask(self.size, seam))
        if self.wide:
            _shade(canvas, "bottom", 0.55)
            _place(canvas, self._text(text, width - 300, 230, gap=4), (150, 0, width - 150, height - 40), align="center", gap=4)
        else:
            art = self._text(text, width - 140, 460, gap=6)
            _place(canvas, art, (70, half - 260, width - 70, half + 260), align="center", gap=6, valign="middle")
        return canvas


def make_thumbnails(
    source: Path,
    analysis: AnalysisResult,
    package: ScriptPackage,
    dest_dir: Path,
    *,
    color: str,
    output_format: str = "both",
) -> list[str]:
    from studio.voices import language_info

    texts = [t for t in package.thumbnail_texts if t.strip()] or [" ".join(package.title.split()[:4])]
    rtl = bool(language_info(package.language).get("rtl"))
    work = dest_dir / "_thumb"
    work.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    try:
        result, middle, first = (_sharp_frame(source, span, work) for span in _spans(analysis))
        second = texts[1 % len(texts)]
        for shape in ("long", "shorts"):
            if output_format not in {shape, "both"}:
                continue
            design = _Designer(shape, package.language, color, rtl, work)
            pages = (
                design.headline(result, texts[0]),
                design.poster(_closer(result), second) if _alike(first, result) else design.versus(first, result, second),
                design.labels(middle, texts[2 % len(texts)]),
            )
            for index, page in enumerate(pages, start=1):
                out = dest_dir / f"thumbnail_{shape}_{index}.jpg"
                page.convert("RGB").save(out, quality=92, optimize=True, subsampling=0)
                made.append(str(out))
    finally:
        for path in work.glob("*"):
            path.unlink(missing_ok=True)
        work.rmdir()
    return made
