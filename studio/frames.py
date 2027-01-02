"""The studio's own frames: background, ornaments and the places for picture, headline and captions.

Everything is drawn here, so no video wears a layout that somebody else made. Each design takes the
colors of its template, and `turn` changes tone and pattern, so two videos never look the same.
"""

from __future__ import annotations

import colorsys
import math
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

Color = tuple[int, int, int]
DRIFT = 1.06  # The background is a little larger than the frame and moves slowly behind everything.


@dataclass(frozen=True)
class Design:
    back: str  # Main color of the background.
    second: str
    ink: str  # Headline.
    font: str
    file: str  # Font file, to measure the headline.
    wide: bool = False  # The picture touches both sides of a tall frame.
    radius: float = 0.0  # Rounded corners, as a share of the frame width.
    upper: bool = False
    pitch: float = 1.12  # From one headline line to the next, as a share of the size.
    size: int = 92  # Largest headline size in a tall video.


DESIGNS = {
    "glow": Design("#0d1026", "#3a1d6e", "#ffffff", "Poppins Black", "Poppins-Black.ttf", radius=0.045, size=84),
    "pop": Design("#ffd21f", "#ffbf00", "#111111", "Anton", "Anton-Regular.ttf", radius=0.0, upper=True, size=122, pitch=0.98),
    "paper": Design("#efe4cf", "#dfcfb0", "#2b2118", "Special Elite", "SpecialElite-Regular.ttf", size=94),
    "news": Design("#0c1a33", "#13294f", "#ffffff", "Anton", "Anton-Regular.ttf", wide=True, upper=True, size=110, pitch=0.98),
    "cinema": Design("#0b0a0c", "#1d1518", "#f3e6c8", "Bebas Neue", "BebasNeue-Regular.ttf", wide=True, upper=True, size=128, pitch=0.98),
    "case": Design("#101820", "#1c2a33", "#f2efe6", "Special Elite", "SpecialElite-Regular.ttf", size=96),
    "notes": Design("#fbf7ea", "#a9c7e8", "#1d2a44", "Permanent Marker", "PermanentMarker-Regular.ttf", radius=0.03, size=84),
    "clean": Design("#f4f5f7", "#dfe4ec", "#14181f", "Poppins Black", "Poppins-Black.ttf", radius=0.035, size=80),
    "blueprint": Design("#12406b", "#0c2f52", "#ffffff", "Bebas Neue", "BebasNeue-Regular.ttf", upper=True, size=128, pitch=0.98),
    "retro": Design("#f3dfb8", "#c8553d", "#3b2417", "Bebas Neue", "BebasNeue-Regular.ttf", radius=0.03, upper=True, size=128, pitch=0.98),
    "contour": Design("#12352b", "#1d5243", "#f4f1e0", "Poppins Black", "Poppins-Black.ttf", radius=0.04, size=80),
    "comic": Design("#2f6bff", "#2354d8", "#ffffff", "Bangers", "Bangers-Regular.ttf", upper=True, size=136, pitch=0.8),
}


@dataclass(frozen=True)
class Layout:
    """Where everything goes, in pixels of the finished frame."""

    width: int
    height: int
    pane: tuple[int, int, int, int]  # x, y, width, height of the picture.
    headline: tuple[int, int]  # Top and bottom of the room for the headline.
    captions: float  # Middle of one line of captions, as a share of the height.
    inside: bool  # The captions stand on the picture.

    @property
    def under(self) -> int | None:
        """Where captions below the picture start."""
        if self.inside:
            return None
        return self.pane[1] + self.pane[3] + round((38 if self.height > self.width else 22) * min(self.width, self.height) / 1080)


def plan_layout(design: Design, width: int, height: int, footage: float) -> Layout:
    """footage: width divided by height of the picture that goes in."""
    even = lambda value: int(round(value / 2)) * 2
    if height > width:
        unit = width / 1080
        top = 322 * unit
        if footage < 0.72:
            # A tall clip stays tall. Its captions stand on its lower part.
            h = min(1296 * unit, height * 0.69)
            w = h * max(footage, 0.72)
            box = (even((width - w) / 2), even(top), even(w), even(h))
            return Layout(width, height, box, (int(84 * unit), box[1]), (box[1] + h - 190 * unit) / height, True)
        shape = min(max(footage, 0.86), 1.2)
        w = width if design.wide else 984 * unit
        h = w / shape
        if h > 1116 * unit:
            h = 1116 * unit
            w = width if design.wide and h * shape > width * 0.97 else min(h * shape, w)
        top += (1116 * unit - h) * 0.35
        box = (even((width - w) / 2), even(top), even(w), even(h))
        return Layout(width, height, box, (int(84 * unit), box[1]), (box[1] + h + 112 * unit) / height, False)
    unit = height / 1080
    h = 730 * unit
    w = h * min(max(footage, 0.7), 1.6)
    box = (even((width - w) / 2), even(158 * unit), even(w), even(h))
    return Layout(width, height, box, (int(26 * unit), box[1]), (box[1] + h + 82 * unit) / height, False)


# --- Colors ------------------------------------------------------------------


def rgb(value: str) -> Color:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _turned(color: Color, turn: int) -> Color:
    """The same brightness in a neighbouring hue."""
    h, l, s = colorsys.rgb_to_hls(*(part / 255 for part in color))
    # Loud yellows and oranges turn towards red only, because the other way is a sickly green.
    loud = s > 0.7 and 0.08 < h < 0.2
    h += (0.0, -0.035, -0.07, -0.02, -0.05)[turn % 5] if loud else (0.0, 0.05, -0.05, 0.09, -0.09)[turn % 5]
    return tuple(round(part * 255) for part in colorsys.hls_to_rgb(h % 1, l, s))  # type: ignore[return-value]


def _mix(one: Color, two: Color, share: float) -> Color:
    return tuple(round(a + (b - a) * share) for a, b in zip(one, two))  # type: ignore[return-value]


def bright(color: Color) -> bool:
    return color[0] * 0.3 + color[1] * 0.59 + color[2] * 0.11 > 140


# --- Drawing ------------------------------------------------------------------


def draw_back(name: str, width: int, height: int, *, back: str, second: str, accent: str, turn: int) -> Image.Image:
    """The moving background, already larger than the frame."""
    w, h = (math.ceil(size * DRIFT / 2) * 2 for size in (width, height))
    one, two, tint = _turned(rgb(back), turn), _turned(rgb(second), turn), rgb(accent)
    dice = random.Random(f"{name}{turn}")
    unit = min(w, h) / 1080
    picture = _slope(w, h, one, two if name not in ("notes", "retro") else one)
    draw = ImageDraw.Draw(picture)
    if name == "glow":
        picture = _blobs(picture, [tint, two, _mix(tint, two, 0.5)], dice, 0.5)
        _dots(ImageDraw.Draw(picture), w, h, 54 * unit, 2.2 * unit, _mix(two, (255, 255, 255), 0.25))
    elif name == "pop":
        line = 74 * unit
        tone = _mix(one, two, 1.0) if one != two else _mix(one, (0, 0, 0), 0.08)
        lean = 1 if turn % 2 else -1
        for i in range(-int(h / line) - 2, int((w + h) / line) + 2, 2):
            x = i * line
            draw.polygon([(x, 0), (x + line, 0), (x + line + lean * h * 0.5, h), (x + lean * h * 0.5, h)], fill=tone)
        _halftone(draw, w, h, 40 * unit, _mix(one, (0, 0, 0), 0.82), corner=turn % 2)
    elif name == "paper":
        picture = _grain(picture, dice, 16)
        draw = ImageDraw.Draw(picture)
        for _ in range(4):
            x, y, r = dice.uniform(0, w), dice.uniform(0, h), dice.uniform(60, 130) * unit
            draw.ellipse((x - r, y - r, x + r, y + r), outline=_mix(one, (120, 80, 40), 0.18), width=int(7 * unit))
    elif name == "news":
        for i in range(9):
            x = w * (i / 8) - h * 0.2
            draw.polygon([(x, h), (x + w * 0.05, h), (x + w * 0.05 + h * 0.4, 0), (x + h * 0.4, 0)], fill=_mix(one, two, 0.55 + 0.06 * (i % 3)))
        _dots(draw, w, h, 40 * unit, 2 * unit, _mix(two, tint, 0.3))
    elif name == "cinema":
        picture = _blobs(picture, [_mix(two, tint, 0.45), two], dice, 0.38)
        picture = _grain(picture, dice, 9)
    elif name == "case":
        line = _mix(two, (255, 255, 255), 0.1)
        for x in range(0, w, int(108 * unit)):
            draw.line((x, 0, x, h), fill=line, width=max(int(2 * unit), 1))
        for y in range(0, h, int(108 * unit)):
            draw.line((0, y, w, y), fill=line, width=max(int(2 * unit), 1))
        # Below the captions only, so that no thread runs behind words.
        points = [(w * (i + dice.uniform(0.1, 0.9)) / 6, dice.uniform(h * 0.86, h * 0.99)) for i in range(6)]
        draw.line(points, fill=_mix(tint, one, 0.35), width=max(int(4 * unit), 1))
        for x, y in points:
            r = 11 * unit
            draw.ellipse((x - r, y - r, x + r, y + r), fill=tint)
        picture = _dark_edges(picture, 0.55)
    elif name == "notes":
        gap = int(62 * unit)
        for y in range(gap, h, gap):
            draw.line((0, y, w, y), fill=_mix(one, two, 0.75), width=max(int(3 * unit), 1))
        if turn % 2:
            for x in range(gap, w, gap):
                draw.line((x, 0, x, h), fill=_mix(one, two, 0.75), width=max(int(3 * unit), 1))
        for shift in (0, 12):
            draw.line(((64 + shift) * unit, 0, (64 + shift) * unit, h), fill=(232, 120, 120), width=max(int(3 * unit), 1))
    elif name == "clean":
        for x, y, r, share in ((0.95, 0.06, 0.42, 0.32), (0.02, 0.94, 0.5, 0.22), (0.9, 0.9, 0.16, 0.6)):
            if turn % 2:
                x = 1 - x
            r *= min(w, h)
            draw.ellipse((x * w - r, y * h - r, x * w + r, y * h + r), fill=_mix(one, tint, share))
    elif name == "blueprint":
        for step, share, thick in ((36, 0.07, 1), (180, 0.2, 2)):
            tone = _mix(one, (255, 255, 255), share)
            for x in range(0, w, int(step * unit)):
                draw.line((x, 0, x, h), fill=tone, width=max(round(thick * unit), 1))
            for y in range(0, h, int(step * unit)):
                draw.line((0, y, w, y), fill=tone, width=max(round(thick * unit), 1))
        r = 300 * unit
        x, y = (w, h) if turn % 2 else (0, h)
        for grow in (1, 0.72, 0.4):
            draw.ellipse((x - r * grow, y - r * grow, x + r * grow, y + r * grow), outline=_mix(one, (255, 255, 255), 0.45), width=max(round(3 * unit), 1))
    elif name == "retro":
        x, y = (w * 0.5, h * 1.0) if turn % 2 == 0 else (w * 0.5, 0)
        bands = [two, _mix(two, tint, 0.5), tint, _mix(tint, one, 0.45), _mix(two, (30, 60, 70), 0.6)]
        for index, tone in enumerate(bands):
            r = (900 - index * 120) * unit
            draw.ellipse((x - r, y - r, x + r, y + r), fill=tone)
        draw.ellipse((x - 300 * unit, y - 300 * unit, x + 300 * unit, y + 300 * unit), fill=one)
        picture = _grain(picture, dice, 12)
    elif name == "contour":
        _contours(draw, w, h, unit, _mix(one, (255, 255, 255), 0.16), dice)
    elif name == "comic":
        x, y = w * 0.5, h * 0.44
        for i in range(0, 48, 2):
            a, b = (2 * math.pi * (i + k + turn * 0.5) / 48 for k in (0, 1))
            far = w + h
            draw.polygon([(x, y), (x + far * math.cos(a), y + far * math.sin(a)), (x + far * math.cos(b), y + far * math.sin(b))], fill=two)
        _halftone(draw, w, h, 36 * unit, _mix(two, (0, 0, 0), 0.35), corner=1 - turn % 2)
    return picture


def draw_front(name: str, layout: Layout, *, back: str, accent: str, turn: int) -> Image.Image:
    """What stands still in front of the background: borders, shadows, tape, bars. The picture itself stays free."""
    w, h = layout.width, layout.height
    x, y, pw, ph = layout.pane
    design, tint = DESIGNS[name], rgb(accent)
    base = _turned(rgb(back), turn)
    unit = min(w, h) / 1080
    radius = int(design.radius * min(w, h))
    front = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    def put(box: tuple[float, float, float, float], color: Color, r: float = 0, alpha: int = 255) -> None:
        ImageDraw.Draw(front).rounded_rectangle(box, radius=r, fill=(*color, alpha))

    def shadow(spread: float, strength: int, shift: float = 0) -> None:
        nonlocal front
        dark = Image.new("L", (w // 4, h // 4), 0)
        ImageDraw.Draw(dark).rounded_rectangle(
            tuple(value / 4 for value in (x, y + shift, x + pw, y + ph + shift)), radius=radius / 4, fill=strength)
        dark = dark.filter(ImageFilter.GaussianBlur(spread / 4)).resize((w, h), Image.BICUBIC)
        front = Image.alpha_composite(front, Image.merge("RGBA", (*(Image.new("L", (w, h), 0),) * 3, dark)))

    edge = 9 * unit
    if name == "glow":
        glow = Image.new("RGBA", (w, h), (*tint, 0))
        ring = Image.new("L", (w // 4, h // 4), 0)
        ImageDraw.Draw(ring).rounded_rectangle(tuple(v / 4 for v in (x, y, x + pw, y + ph)), radius=radius / 4, fill=150)
        glow.putalpha(ring.filter(ImageFilter.GaussianBlur(11 * unit)).resize((w, h), Image.BICUBIC))
        front = Image.alpha_composite(front, glow)
        put((x - 5 * unit, y - 5 * unit, x + pw + 5 * unit, y + ph + 5 * unit), _mix(tint, (255, 255, 255), 0.35), radius + 5 * unit)
    elif name in ("pop", "comic"):
        lean = 22 * unit * (1 if turn % 2 else -1)
        put((x + lean, y + 24 * unit, x + pw + lean, y + ph + 24 * unit), (16, 16, 16))
        put((x - edge, y - edge, x + pw + edge, y + ph + edge), (255, 255, 255) if name == "pop" else (16, 16, 16))
    elif name == "paper":
        shadow(34 * unit, 150, 14 * unit)
        put((x - 20 * unit, y - 20 * unit, x + pw + 20 * unit, y + ph + 20 * unit), (253, 250, 242))
        for cx, cy, angle in ((x + 40 * unit, y - 12 * unit, 24), (x + pw - 40 * unit, y - 12 * unit, -22)):
            tape = Image.new("RGBA", (int(190 * unit), int(54 * unit)), (*_mix(tint, (255, 250, 230), 0.45), 205))
            tape = tape.rotate(angle * (1 if turn % 2 == 0 else 0.5), expand=True, resample=Image.BICUBIC)
            front.alpha_composite(tape, (max(int(cx - tape.width / 2), 0), max(int(cy - tape.height / 2), 0)))
    elif name == "news":
        put((0, y - 12 * unit, w, y), tint)
        put((0, y + ph, w, y + ph + 12 * unit), tint)
        if h > w:
            put((54 * unit, 78 * unit, 66 * unit, y - 40 * unit), tint)
    elif name == "cinema":
        put((0, y - 5 * unit, w, y), _mix(tint, (20, 16, 12), 0.15))
        put((0, y + ph, w, y + ph + 5 * unit), _mix(tint, (20, 16, 12), 0.15))
        # Film holes above and below the picture.
        hole, gap = 30 * unit, 60 * unit
        for row in (y - 48 * unit, y + ph + 18 * unit) if h > w else ():  # A wide frame needs that room for words.
            for i in range(int(w / gap) + 1):
                put((i * gap + 15 * unit, row, i * gap + 15 * unit + hole, row + 24 * unit), _mix(tint, base, 0.72), 5 * unit)
    elif name == "case":
        shadow(40 * unit, 190, 10 * unit)
        long, thick, out = 92 * unit, 9 * unit, 22 * unit
        for cx, sx in ((x - out, 1), (x + pw + out, -1)):
            for cy, sy in ((y - out, 1), (y + ph + out, -1)):
                for bx, by in ((long, thick), (thick, long)):
                    a, b = sorted((cx, cx + sx * bx)), sorted((cy, cy + sy * by))
                    put((a[0], b[0], a[1], b[1]), tint)
    elif name == "notes":
        shadow(26 * unit, 110, 10 * unit)
        put((x - 14 * unit, y - 14 * unit, x + pw + 14 * unit, y + ph + 14 * unit), (255, 255, 255), radius + 14 * unit)
        r, cx = 20 * unit, x + pw / 2
        ImageDraw.Draw(front).ellipse((cx - r, y - 34 * unit, cx + r, y - 34 * unit + 2 * r), fill=(*tint, 255), outline=(0, 0, 0, 90), width=max(int(3 * unit), 1))
    elif name == "clean":
        shadow(44 * unit, 95, 20 * unit)
        put((x, y + ph - 30 * unit, x + pw, y + ph + 12 * unit), tint, radius)
    elif name == "blueprint":
        line = max(round(4 * unit), 1)
        draw = ImageDraw.Draw(front)
        out = 20 * unit
        draw.rectangle((x - out, y - out, x + pw + out, y + ph + out), outline=(255, 255, 255, 210), width=line)
        for cx in (x - out, x + pw + out):
            for cy in (y - out, y + ph + out):
                draw.line((cx - 24 * unit, cy, cx + 24 * unit, cy), fill=(*tint, 255), width=line * 2)
                draw.line((cx, cy - 24 * unit, cx, cy + 24 * unit), fill=(*tint, 255), width=line * 2)
    elif name == "retro":
        for grow, tone in ((30, rgb("#3b2417")), (20, tint), (10, rgb("#f7ecd2"))):
            put((x - grow * unit, y - grow * unit, x + pw + grow * unit, y + ph + grow * unit), tone, radius + grow * unit)
    elif name == "contour":
        shadow(40 * unit, 150, 12 * unit)
        put((x - 6 * unit, y - 6 * unit, x + pw + 6 * unit, y + ph + 6 * unit), _mix(tint, (255, 255, 255), 0.2), radius + 6 * unit)
    return front


def draw_mask(layout: Layout, design: Design) -> Image.Image:
    _, _, w, h = layout.pane
    radius = int(design.radius * min(layout.width, layout.height))
    if not radius:
        return Image.new("L", (w, h), 255)
    big = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(big).rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), radius=radius * 2, fill=255)
    return big.resize((w, h), Image.LANCZOS)


def _slope(w: int, h: int, one: Color, two: Color) -> Image.Image:
    strip = Image.new("RGB", (1, 256))
    strip.putdata([_mix(one, two, i / 255) for i in range(256)])
    return strip.resize((w, h), Image.BICUBIC)


def _blobs(picture: Image.Image, tones: list[Color], dice: random.Random, strength: float) -> Image.Image:
    w, h = picture.size
    light = Image.new("RGB", (w // 8, h // 8))
    draw = ImageDraw.Draw(light)
    for tone in tones:
        x, y = dice.uniform(0, w // 8), dice.choice((dice.uniform(0, h * 0.25), dice.uniform(h * 0.75, h))) / 8
        r = min(w, h) / 8 * dice.uniform(0.3, 0.48)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=_mix((0, 0, 0), tone, strength))
    light = light.filter(ImageFilter.GaussianBlur(min(w, h) / 8 * 0.17)).resize((w, h), Image.BICUBIC)
    # A little noise, because smooth dark slopes show steps after the upload.
    return _grain(ImageChops.add(picture, light), dice, 4)


def _grain(picture: Image.Image, dice: random.Random, amount: int) -> Image.Image:
    import numpy as np

    noise = np.random.default_rng(dice.randint(0, 9999)).normal(0, amount / 2, (*picture.size[::-1], 1))
    return Image.fromarray(np.clip(np.asarray(picture, np.float32) + noise, 0, 255).astype(np.uint8))


def _dark_edges(picture: Image.Image, strength: float) -> Image.Image:
    small = Image.radial_gradient("L").resize(picture.size, Image.BICUBIC).point(lambda v: int(v * strength))
    return Image.composite(Image.new("RGB", picture.size), picture, small)


def _dots(draw: ImageDraw.ImageDraw, w: int, h: int, gap: float, r: float, color: Color) -> None:
    for row in range(int(h / gap) + 1):
        for column in range(int(w / gap) + 1):
            x, y = (column + 0.5) * gap, (row + 0.5) * gap
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def _halftone(draw: ImageDraw.ImageDraw, w: int, h: int, gap: float, color: Color, *, corner: int) -> None:
    """Dots that grow towards a corner."""
    reach = min(w, h) * 0.8
    for cx, cy in ((0 if corner else w, h),):  # Only at the bottom, because words on dots are hard to read.
        for row in range(int(reach / gap) + 1):
            for column in range(int(reach / gap) + 1):
                x = cx + (column + 0.5 * (row % 2)) * gap * (-1 if cx else 1)
                y = cy + row * gap * (-1 if cy else 1)
                r = gap * 0.5 * (1 - math.hypot(x - cx, y - cy) / reach)
                if r > 1:
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def _contours(draw: ImageDraw.ImageDraw, w: int, h: int, unit: float, color: Color, dice: random.Random) -> None:
    for cx, cy in ((w * dice.uniform(0.0, 0.3), h * 0.05), (w * dice.uniform(0.7, 1.0), h * 0.93)):
        waves = [(dice.randint(2, 5), dice.uniform(0, 6.3), dice.uniform(0.05, 0.13)) for _ in range(3)]
        for ring in range(1, 15):
            points = []
            for step in range(121):
                a = 2 * math.pi * step / 120
                r = ring * 58 * unit * (1 + sum(size * math.sin(n * a + at) for n, at, size in waves))
                points.append((cx + r * math.cos(a), cy + r * math.sin(a) * 0.8))
            draw.line(points, fill=color, width=max(round(3 * unit), 1))


def save_parts(folder: Path, name: str, layout: Layout, *, back: str, second: str, accent: str, turn: int) -> tuple[Path, Path, Path]:
    """Background, ornaments and mask as files for FFmpeg."""
    folder.mkdir(parents=True, exist_ok=True)
    tag = f"{layout.width}x{layout.height}"
    paths = tuple(folder / f"frame_{part}_{tag}.png" for part in ("back", "front", "mask"))
    draw_back(name, layout.width, layout.height, back=back, second=second, accent=accent, turn=turn).save(paths[0])
    draw_front(name, layout, back=back, accent=accent, turn=turn).save(paths[1])
    draw_mask(layout, DESIGNS[name]).save(paths[2])
    return paths  # type: ignore[return-value]


def headline_lines(text: str, design: Design, room: tuple[int, int], *, fonts: Path, scale: float) -> tuple[list[str], int]:
    """The headline in at most two even lines, and the largest size that fits."""
    from PIL import ImageFont

    text = text.upper() if design.upper else text
    words = text.split()
    probe = ImageFont.truetype(str(fonts / design.file), 100)
    options = [[text]] + [[" ".join(words[:i]), " ".join(words[i:])] for i in range(1, len(words))]
    best: tuple[float, list[str]] = (0, [text])
    for lines in options:
        widest = max(probe.getlength(line) for line in lines)
        size = min(design.size * scale, 100 * room[0] / max(widest, 1), room[1] / (1 + (len(lines) - 1) * design.pitch))
        # Two even lines read better than one long one of the same size.
        if size > best[0] + 0.5 or (abs(size - best[0]) <= 0.5 and len(lines) == 2 and
                                    widest < max(probe.getlength(line) for line in best[1]) * 0.98):
            best = (size, lines)
    return best[1], int(best[0])
