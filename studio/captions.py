"""ASS caption generation for documentary and karaoke styles."""

from __future__ import annotations

import re
from pathlib import Path

from studio.schemas import EditCue, WordTiming
from studio.voices import language_info


def _ass_time(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours}:{minutes:02d}:{secs:05.2f}"


def _escape(text: str) -> str:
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
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    font = _font_for(language)
    rtl = bool(language_info(language).get("rtl"))
    use_karaoke = karaoke if karaoke is not None else ("Karaoke" in style or height > width)
    play_res = f"{width}x{height}"
    fontsize = 78 if height > width else 58
    if height > width and "Nastaliq" in font:
        # Nastaliq letters fill far less of the line height than Latin ones.
        fontsize = 124
    # Shorts captions sit above the channel name, title and buttons.
    margin_v = 430 if height > width else 86
    alignment = 2
    primary = "&H00FFFFFF"
    highlight = _ass_color(highlight_color)
    outline = 5 if height > width else 4

    header = f"""[Script Info]
Title: YT Commentary Studio
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{fontsize},{primary},{highlight},&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,{outline},2,{alignment},70,70,{margin_v},1
Style: Chapter,{font},{max(fontsize - 12, 26)},&H0000E5FF,&H0000E5FF,&H00101010,&H96000000,-1,0,0,0,100,100,0,0,3,0,0,8,48,48,54,1
Style: LowerThird,{font},{max(fontsize - 18, 22)},&H00FFFFFF,&H00FFFFFF,&H00101010,&HA0000000,-1,0,0,0,100,100,0,0,3,0,0,1,56,56,92,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    strong = _emphasis_indexes(words, cues)
    if use_karaoke and words:
        events.extend(_karaoke_events(words, rtl=rtl, highlight=highlight, strong=strong))
    else:
        events.extend(_clean_events(words, rtl=rtl, highlight=highlight, strong=strong))

    for cue in cues:
        if cue.chapter:
            events.append(
                f"Dialogue: 1,{_ass_time(cue.start)},{_ass_time(min(cue.start + 2.4, cue.end))},"
                f"Chapter,,0,0,0,,{{\\fad(160,180)}}{_escape(cue.chapter)}"
            )
        if cue.lower_third:
            events.append(
                f"Dialogue: 1,{_ass_time(cue.start)},{_ass_time(min(cue.start + 3.0, cue.end))},"
                f"LowerThird,,0,0,0,,{{\\fad(180,200)}}{_escape(cue.lower_third)}"
            )

    dest.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return dest


def _ass_color(value: str) -> str:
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


def group_words(words: list[WordTiming], *, limit: int, max_span: float) -> list[tuple[int, int]]:
    """Split into fixed caption groups that respect punctuation and pauses."""
    groups: list[tuple[int, int]] = []
    start = 0
    for index, word in enumerate(words):
        last = index == len(words) - 1
        size = index - start + 1
        pause = 0.0 if last else words[index + 1].start - word.end
        ends_clause = word.word[-1:] in ".!?,;:\u060c\u061b\u06d4\u061f\u0964\u3002\uff0c\uff01\uff1f"
        span = word.end - words[start].start
        if last or size >= limit or span >= max_span or pause > 0.3 or (ends_clause and size >= 2):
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


def _clean_events(words: list[WordTiming], *, rtl: bool, highlight: str, strong: set[int]) -> list[str]:
    events: list[str] = []
    for start, stop in group_words(words, limit=8, max_span=2.8):
        # Colour tags split a right-to-left line into separately placed runs, so long RTL lines stay plain.
        marked = set() if rtl else strong
        parts = [
            f"{{\\c{highlight}&}}{_escape(words[i].word)}{{\\c&H00FFFFFF&}}" if i in marked else _escape(words[i].word)
            for i in range(start, stop)
        ]
        prefix = r"{\an2\fad(90,90)}" if rtl else r"{\fad(90,90)}"
        events.append(
            f"Dialogue: 0,{_ass_time(words[start].start)},{_ass_time(_group_end(words, stop))},Default,,0,0,0,,"
            f"{prefix}{' '.join(parts)}"
        )
    return events


def _karaoke_events(words: list[WordTiming], *, rtl: bool, highlight: str, strong: set[int]) -> list[str]:
    """The group stays still; only the highlight moves."""
    events: list[str] = []
    for start, stop in group_words(words, limit=3 if rtl else 4, max_span=1.8):
        for active in range(start, stop):
            before: list[str] = []
            after: list[str] = []
            for i in range(start, stop):
                token = _escape(words[i].word)
                if i == active:
                    grow = r"\fscx108\fscy108" if i in strong else ""
                    spoken = (f"{{\\c{highlight}&{grow}}}{token}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}")
                else:
                    (before if i < active else after).append(token)
            # libass places tagged runs left to right, so RTL text needs its runs in visual order.
            runs = [" ".join(before), spoken, " ".join(after)]
            text = " ".join(run for run in (reversed(runs) if rtl else runs) if run)
            begin = words[active].start
            end = words[active + 1].start if active + 1 < stop else _group_end(words, stop)
            if end - begin < 0.02:
                continue
            prefix = r"{\an2}" if rtl else ""
            events.append(
                f"Dialogue: 0,{_ass_time(begin)},{_ass_time(end)},Default,,0,0,0,,{prefix}{text}"
            )
    return events
