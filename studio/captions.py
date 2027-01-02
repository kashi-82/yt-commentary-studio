"""ASS caption generation for documentary and karaoke styles."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from studio.schemas import EditCue, WordTiming
from studio.voices import language_info


@dataclass(frozen=True)
class CaptionLook:
    """How one caption style is drawn. The exports and the previews both use it."""

    name: str
    blurb: str
    # line: whole phrases. words: the spoken word is marked. reveal: words appear as spoken. single: one at a time.
    # fade: words fade in one by one.
    mode: str
    # Windows fonts and the ones in assets/fonts, for Latin text. Other scripts keep the language's own font.
    font: str | None = None
    scale: float = 1.0
    limit: int = 4
    span: float = 1.8
    upper: bool = False
    bold: bool = True
    italic: bool = False
    spacing: float = 0.0
    outline: float = 1.0
    shadow: float = 2.0
    # box: a dark bar behind the text. paper: a white one. pill: a coloured box behind the spoken word.
    # glow: coloured light. soft: white light. underline: a line under the spoken word.
    extra: str = ""
    entry: str = ""
    stack: bool = False  # Each word on its own line.
    cycle: tuple[str, ...] = ()  # Single words take turns in these colors, after the highlight color.


LOOKS = {
    look.name: look
    for look in (
        CaptionLook("Documentary Clean", "Calm full phrases with key words in color", "line", limit=8, span=2.8,
                    entry=r"\fad(90,90)"),
        CaptionLook("Bold Word-Highlight Karaoke", "Short phrases, the spoken word lights up", "words"),
        CaptionLook("Impact Pop", "Heavy capitals that punch in, made for Shorts", "words", font="Impact", scale=1.3,
                    limit=3, span=1.4, upper=True, bold=False, spacing=1.5, outline=1.5, shadow=4,
                    entry=r"\fscx82\fscy82\t(0,90,\fscx100\fscy100)"),
        CaptionLook("Highlight Box", "A colored box jumps from word to word", "words", font="Segoe UI Black", scale=0.95,
                    limit=3, span=1.6, bold=False, extra="pill"),
        CaptionLook("One Word Punch", "One big word at a time for fast hooks", "single", font="Arial Black", scale=1.45,
                    limit=1, upper=True, bold=False, outline=1.4, shadow=4,
                    entry=r"\fscx70\fscy70\t(0,80,\fscx100\fscy100)"),
        CaptionLook("Word Reveal", "Each word appears as it is spoken", "reveal", font="Segoe UI Black", limit=5, span=2.4,
                    bold=False),
        CaptionLook("Neon Glow", "White text with colored light around it", "words", font="Bahnschrift", scale=1.08,
                    outline=0.4, shadow=0, extra="glow"),
        CaptionLook("Subtitle Bar", "Clear text on a dark bar, safe on busy footage", "line", limit=7, span=2.8, scale=0.86,
                    bold=False, extra="box", entry=r"\fad(80,80)"),
        CaptionLook("Cinematic Serif", "Quiet film-style italics for documentaries", "line", font="Georgia", limit=7,
                    span=3.0, scale=0.92, bold=False, italic=True, spacing=0.5, outline=0.35, shadow=3,
                    entry=r"\fad(220,180)"),
        CaptionLook("Color Switch", "One heavy word at a time, each in a new color", "single", font="Poppins Black",
                    scale=1.95, limit=1, bold=False, outline=2, shadow=3, cycle=("#ffffff", "#35e0ff", "#4dff6a"),
                    entry=r"\fscx78\fscy78\t(0,70,\fscx104\fscy104)\t(70,130,\fscx100\fscy100)"),
        CaptionLook("Soft Glow Capitals", "Slim white capitals with soft light, words fade in", "fade", font="Poppins SemiBold",
                    limit=4, span=2.6, scale=1.25, upper=True, bold=False, spacing=2, outline=0.15, shadow=0, extra="soft"),
        CaptionLook("Comic Burst", "Playful comic letters that bounce in", "words", font="Bangers", scale=1.7, limit=3,
                    span=1.5, upper=True, bold=False, spacing=2, outline=1.4, shadow=5,
                    entry=r"\frz-4\fscx70\fscy70\t(0,110,\frz2\fscx106\fscy106)\t(110,170,\frz0\fscx100\fscy100)"),
        CaptionLook("Marker Note", "Hand-written marker, friendly and personal", "line", font="Permanent Marker", limit=5,
                    span=2.4, scale=0.95, bold=False, outline=0.9, shadow=3, entry=r"\fad(70,60)"),
        CaptionLook("Typewriter", "Old typewriter words that appear one by one", "reveal", font="Special Elite", limit=6,
                    span=2.8, scale=0.92, bold=False, outline=0.8, shadow=2),
        CaptionLook("Headline Condensed", "Tall narrow newspaper capitals with key words in color", "line", font="Bebas Neue",
                    limit=6, span=2.6, scale=1.3, upper=True, bold=False, spacing=1.5, outline=0.6, shadow=3,
                    entry=r"\fad(60,60)"),
        CaptionLook("Stacked Impact", "Big words piled on top of each other", "reveal", font="Anton", scale=1.45, limit=3,
                    span=1.6, upper=True, bold=False, spacing=1, outline=1.3, shadow=4, stack=True),
        CaptionLook("Underline Sweep", "Clean text, a colored line follows the voice", "words", font="Poppins SemiBold", limit=5,
                    span=2.4, scale=1.0, bold=False, outline=0.7, shadow=2, extra="underline"),
        CaptionLook("White Card", "Dark text on a white card, like a printed note", "line", font="Poppins SemiBold", limit=6,
                    span=2.6, scale=0.9, bold=False, extra="paper", entry=r"\fad(70,70)"),
    )
}


SHIPPED_FONTS = {"Poppins Black", "Poppins SemiBold", "Bangers", "Permanent Marker", "Special Elite", "Bebas Neue", "Anton"}


def ass_time(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours}:{minutes:02d}:{secs:05.2f}"


def escape_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def _font_for(language: str) -> str:
    return language_info(language).get("caption_font") or "Noto Sans"


def write_ass(
    dest: Path,
    *,
    words: list[WordTiming],
    cues: list[EditCue],
    language: str,
    style: str,
    width: int,
    height: int,
    karaoke: bool | None = None,
    highlight_color: str = "#FFD700",
    center: float | None = None,
    under: int | None = None,
    chapters: bool = True,
    extra_styles: Sequence[str] = (),
    extra_events: Sequence[str] = (),
) -> Path:
    """center: height of the captions as a share of the frame, used to cover the place of an old caption.

    under: the captions start at this height in pixels and grow downwards, to stand below a picture.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    look = LOOKS.get(style) or LOOKS["Bold Word-Highlight Karaoke" if height > width or karaoke else "Documentary Clean"]
    base_font = _font_for(language)
    rtl = bool(language_info(language).get("rtl"))
    vertical = height > width
    # Only plain Noto Sans languages can switch to a display font without losing letters.
    latin = all(ord(letter) < 0x250 or 0x2000 <= ord(letter) < 0x2070 for word in words for letter in word.word)
    # The fonts in assets/fonts have no Cyrillic or Greek letters.
    shipped = look.font in SHIPPED_FONTS
    font = look.font if look.font and base_font == "Noto Sans" and (latin or not shipped) else base_font
    display = font != base_font
    fontsize = 78 if vertical else 58
    if "Nastaliq" in font:
        # Nastaliq letters fill far less of the line height than Latin ones.
        fontsize = 250 if vertical else 150
    elif base_font != "Noto Sans":
        # Hindi, Arabic and similar scripts lose detail at Latin caption sizes.
        fontsize = 124 if vertical else 82
    label_size = (78 if vertical else 58) + (40 if "Nastaliq" in base_font else 0)
    size = max(int(round(fontsize * look.scale)), 12)
    # Shorts captions sit above the channel name, title and buttons.
    margin_v = 430 if vertical else 86
    if center is not None:
        lowest, highest = (240, 0.8) if vertical else (40, 0.86)
        margin_v = int(min(max(height * (1 - center) - size / 2, lowest), height * highest))
    align = 2
    if under is not None:
        align, margin_v = 8, under
    primary = "&H00FFFFFF"
    highlight = ass_color(highlight_color)
    outline = round((5 if vertical else 4) * look.outline, 1)
    bold = -1 if look.bold or not display else 0
    italic = -1 if look.italic and display else 0
    # Letter spacing would break the joined letters of Urdu, Arabic and Hindi.
    spacing = look.spacing if display else 0
    border, shadow, back = 1, look.shadow, "&H90000000"
    if look.extra == "box":
        # Border style 4 is one bar behind the whole line, and the shadow size is its padding.
        border, outline, shadow, back = 4, 0, 16 if vertical else 12, "&H38101014"
    elif look.extra == "paper":
        border, outline, shadow, back, primary = 4, 0, (20 if vertical else 14) * (2 if "Nastaliq" in font else 1), "&H08FFFFFF", "&H00141414"
    pad = 12 if vertical else 9

    def style_line(name: str, colour: str, edge: str, kind: int, width_: float, shadow: float) -> str:
        return (
            f"Style: {name},{font},{size},{colour},{highlight},{edge},{back},{bold},{italic},0,0,100,100,"
            f"{spacing},0,{kind},{width_},{shadow},{align},70,70,{margin_v},1"
        )

    header = f"""[Script Info]
Title: YT Commentary Studio
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{style_line("Default", primary, "&H00000000", border, outline, shadow)}
{style_line("Pill", _text_on(highlight_color), highlight, 3, pad, 0)}
Style: Chapter,{base_font},{label_size - 12},&H0000E5FF,&H0000E5FF,&H00101010,&H96000000,-1,0,0,0,100,100,0,0,3,0,0,8,48,48,54,1
Style: LowerThird,{base_font},{label_size - 18},&H00FFFFFF,&H00FFFFFF,&H00101010,&HA0000000,-1,0,0,0,100,100,0,0,3,0,0,1,56,56,92,1
{chr(10).join(extra_styles)}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    strong = _emphasis_indexes(words, cues)
    shown = [w.model_copy(update={"word": w.word.upper()}) for w in words] if look.upper else words
    events = _look_events(shown, look, rtl=rtl, vertical=vertical, highlight=highlight, strong=strong, sticker=None if display else _text_on(highlight_color), native=base_font != "Noto Sans",
                          stack=look.stack and display)
    if under is not None:
        events = [event.replace(r"\an2", r"\an8") for event in events]

    for cue in cues:
        if cue.chapter and chapters:
            events.append(
                f"Dialogue: 1,{ass_time(cue.start)},{ass_time(min(cue.start + 2.4, cue.end))},"
                f"Chapter,,0,0,0,,{{\\fad(160,180)}}{escape_text(cue.chapter)}"
            )
        if cue.lower_third:
            events.append(
                f"Dialogue: 1,{ass_time(cue.start)},{ass_time(min(cue.start + 3.0, cue.end))},"
                f"LowerThird,,0,0,0,,{{\\fad(180,200)}}{escape_text(cue.lower_third)}"
            )

    events += extra_events
    dest.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return dest


def ass_color(value: str) -> str:
    """#RRGGBB to ASS &HAABBGGRR."""
    match = re.fullmatch(r"#?([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})", value or "")
    if not match:
        return "&H0000D7FF"
    red, green, blue = (part.upper() for part in match.groups())
    return f"&H00{blue}{green}{red}"


def _bare(token: str) -> str:
    return re.sub(r"[^\w]", "", token).lower()


def _emphasis_indexes(words: list[WordTiming], cues: list[EditCue]) -> set[int]:
    """Word positions the script marked as important, matched inside their own line."""
    found: set[int] = set()
    cursor = 0
    for cue in cues:
        if not cue.word_count:
            return set()
        span = range(cursor, min(cursor + cue.word_count, len(words)))
        wanted = {_bare(part) for item in cue.emphasis for part in item.split() if _bare(part)}
        for index in span:
            if _bare(words[index].word) in wanted:
                found.add(index)
        cursor += cue.word_count
    return found


# Short words that belong to the word before them. A caption that starts with one reads as broken.
CLAUSE_END = ".!?,;:\u060c\u061b\u06d4\u061f\u0964\u3002\uff0c\uff01\uff1f"
_TRAILING = frozenset(
    "کا کی کے کو سے میں پر نے تک ہی بھی تو ہے ہیں ہوں تھا تھی تھے گا گی گے والا والی والے کر "
    "का की के को से में पर ने तक ही भी तो है हैं हूँ था थी थे गा गी गे वाला वाली वाले कर".split()
)


def group_words(
    words: list[WordTiming], *, limit: int, max_span: float, max_chars: int | None = None
) -> list[tuple[int, int]]:
    """Split into fixed caption groups that respect punctuation, pauses, and Urdu and Hindi postpositions."""
    groups: list[tuple[int, int]] = []
    start = 0
    for index, word in enumerate(words):
        last = index == len(words) - 1
        size = index - start + 1
        pause = 0.0 if last else words[index + 1].start - word.end
        ends_clause = word.word[-1:] in CLAUSE_END
        span = word.end - words[start].start
        full = size >= limit or span >= max_span
        if max_chars and not last:
            chars = sum(len(w.word) + 1 for w in words[start : index + 2])
            if chars > max_chars:
                full = True
            elif full and size < limit + 2 and not ends_clause:
                following = words[index + 1 : index + 3]
                closing = next((n for n, w in enumerate(following, 1) if w.word[-1:] in CLAUSE_END), 0)
                # Keep postpositions, a number's unit, and the last word or two of a sentence with the line.
                finishes = closing and size + closing <= limit + 2 and (
                    sum(len(w.word) + 1 for w in words[start : index + 1 + closing]) <= max_chars
                )
                if finishes or word.word.isdigit() or _bare(following[0].word) in _TRAILING:
                    full = False
        if last or full or pause > 0.3 or (ends_clause and size >= 2):
            groups.append((start, index + 1))
            start = index + 1
    # A lone trailing word reads as a flicker, so give it to its neighbour.
    if len(groups) > 1 and groups[-1][1] - groups[-1][0] == 1 and groups[-2][1] - groups[-2][0] < limit + 1:
        tail = groups.pop()
        groups[-1] = (groups[-1][0], tail[1])
    return groups


def _group_end(words: list[WordTiming], stop: int) -> float:
    """Hold a group until the next one starts, unless there is a real pause."""
    end = words[stop - 1].end
    if stop < len(words):
        gap = words[stop].start - end
        return words[stop].start if gap < 0.6 else end + 0.25
    return end + 0.2


def _text_on(value: str) -> str:
    """Black or white, whichever reads better on the highlight colour."""
    match = re.fullmatch(r"#?([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})", value or "")
    red, green, blue = (int(part, 16) for part in match.groups()) if match else (255, 215, 0)
    return "&H00101010" if red * 0.299 + green * 0.587 + blue * 0.114 > 140 else "&H00FFFFFF"


def _event(start: float, end: float, text: str, *, layer: int = 0) -> str:
    return f"Dialogue: {layer},{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{text}"


def _runs(parts: list[str], *, rtl: bool, gap: str = " ") -> str:
    # libass places tagged runs left to right, so RTL text needs its runs in visual order.
    kept = [part for part in parts if part]
    return gap.join(reversed(kept) if rtl else kept)


def _look_events(
    words: list[WordTiming], look: CaptionLook, *, rtl: bool, vertical: bool, highlight: str, strong: set[int],
    sticker: str | None = None, native: bool = False, stack: bool = False,
) -> list[str]:
    """sticker: text colour for a rounded highlight, used where a letter-by-letter box would look jagged.

    native: the language has its own script. Its words are short, so more of them fit and whole phrases stay together.
    """
    limit, span, max_chars = look.limit, look.span, None
    gap = r"\N" if stack else " "
    if native and look.mode in {"words", "reveal", "fade"}:
        # One line only: a right-to-left line made of coloured parts would wrap in the wrong order.
        limit, span, max_chars = 4, max(span, 2.4), (28 if rtl else 31) if vertical else 40
    if look.mode == "line" and vertical:
        limit = min(limit, 6)
    if look.mode == "single":
        groups = [(index, index + 1) for index in range(len(words))]
    else:
        groups = group_words(words, limit=limit, max_span=span, max_chars=max_chars)
    anchor = r"\an2" if rtl else ""
    events: list[str] = []
    for start, stop in groups:
        tokens = [escape_text(word.word) for word in words[start:stop]]
        begin, finish = words[start].start, _group_end(words, stop)

        if look.extra == "glow":
            tags = f"{{{anchor}\\bord9\\blur11\\3c{highlight}&\\1a&HFF&}}"
            events.append(_event(begin, finish, tags + " ".join(tokens)))

        if look.mode == "fade":
            for layer in ("light", "text") if look.extra == "soft" else ("text",):
                light = layer == "light"
                parts = []
                for offset, token in enumerate(tokens):
                    at = int((words[start + offset].start - begin) * 1000)
                    channel, shown = ("\\3a", "&H90&") if light else ("\\alpha", "&H00&")
                    parts.append(f"{{{channel}&HFF&\\t({at},{at + 260},{channel}{shown})}}{token}")
                lead = "\\1a&HFF&\\shad0\\bord4\\blur7\\3c&HFFFFFF&\\fad(0,120)" if light else "\\fad(0,120)"
                events.append(_event(begin, finish, f"{{{anchor}{lead}}}" + _runs(parts, rtl=rtl), layer=0 if light else 1))
            continue

        if look.mode in {"line", "single"}:
            tags = f"{{{anchor}{look.entry}}}" if anchor or look.entry else ""
            if look.mode == "single":
                if look.cycle:
                    turn = start % (len(look.cycle) + 1)
                    shade = ass_color(look.cycle[turn - 1]) if turn else highlight
                    colour = f"{{\\c{shade}&}}"
                else:
                    colour = f"{{\\c{highlight}&}}" if start in strong or start % 3 == 2 else ""
                text = colour + tokens[0]
            elif rtl or look.extra in {"box", "paper"}:
                # Colour tags would split a right-to-left line, or cut the bar into pieces.
                text = " ".join(tokens)
            else:
                text = " ".join(
                    f"{{\\c{highlight}&}}{token}{{\\c&H00FFFFFF&}}" if start + i in strong else token
                    for i, token in enumerate(tokens)
                )
            events.append(_event(begin, finish, tags + text))
            continue

        for offset, token in enumerate(tokens):
            active = start + offset
            end = words[active + 1].start if active + 1 < stop else finish
            if end - words[active].start < 0.02:
                continue
            before, after = gap.join(tokens[:offset]), gap.join(tokens[offset + 1 :])
            if look.extra == "pill" and sticker:
                # The coloured shape goes on its own layer, under the words, so it never covers a neighbour.
                size = 20 if vertical else 14
                parts = [
                    f"{{\\alpha&HFF&}}{before}" if before else "",
                    f"{{\\alpha&H00&\\bord{size}\\shad0\\3c{highlight}&\\c{highlight}&}}{token}",
                    f"{{\\alpha&HFF&}}{after}" if after else "",
                ]
                lead = f"{{{anchor}}}" if anchor else ""
                events.append(_event(words[active].start, end, lead + _runs(parts, rtl=rtl)))
                spoken = f"{{\\bord0\\shad0\\c{sticker}&}}{token}{{\\rDefault}}"
            elif look.extra == "pill":
                spoken = f"{{\\rPill}}{token}{{\\rDefault}}"
            elif look.extra == "underline":
                spoken = f"{{\\u1\\c{highlight}&}}{token}{{\\u0\\c&H00FFFFFF&}}"
            else:
                grow = r"\fscx108\fscy108" if active in strong and not look.entry else ""
                reset = r"\fscx100\fscy100" if grow else ""
                spoken = f"{{\\c{highlight}&{grow}}}{token}{{\\c&H00FFFFFF&{reset}}}"
            if look.mode == "reveal" and after:
                # Hidden words keep their place, so the line does not move.
                after = f"{{\\alpha&HFF&}}{after}{{\\alpha&H00&}}"
            entry = look.entry if offset == 0 else ""
            tags = f"{{{anchor}{entry}}}" if anchor or entry else ""
            events.append(
                _event(words[active].start, end, tags + _runs([before, spoken, after], rtl=rtl, gap=gap), layer=1 if look.extra == "glow" or (look.extra == "pill" and sticker) else 0)
            )
    return events
