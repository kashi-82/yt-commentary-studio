"""ASS caption generation for documentary and karaoke styles."""

from __future__ import annotations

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
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    font = _font_for(language)
    rtl = bool(language_info(language).get("rtl"))
    use_karaoke = karaoke if karaoke is not None else ("Karaoke" in style or height > width)
    play_res = f"{width}x{height}"
    fontsize = 78 if height > width else 58
    margin_v = 196 if height > width else 86
    alignment = 2
    primary = "&H00FFFFFF"
    highlight = "&H0000D7FF"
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
    if use_karaoke and words:
        events.extend(_karaoke_events(words, rtl=rtl))
    else:
        events.extend(_clean_events(words, rtl=rtl))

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


def _clean_events(words: list[WordTiming], *, rtl: bool) -> list[str]:
    if not words:
        return []
    events: list[str] = []
    bucket: list[WordTiming] = []

    def flush() -> None:
        if not bucket:
            return
        text = " ".join(w.word for w in bucket)
        if rtl:
            text = r"{\an2}" + text
        events.append(
            f"Dialogue: 0,{_ass_time(bucket[0].start)},{_ass_time(bucket[-1].end)},Default,,0,0,0,,{{\\fad(90,90)}}{_escape(text)}"
        )

    for word in words:
        bucket.append(word)
        span = bucket[-1].end - bucket[0].start
        if len(bucket) >= 8 or span >= 2.8:
            flush()
            bucket = []
    flush()
    return events


def _karaoke_events(words: list[WordTiming], *, rtl: bool) -> list[str]:
    events: list[str] = []
    window = 5
    for i, word in enumerate(words):
        start_i = max(0, i - 1)
        group = words[start_i : start_i + window]
        parts: list[str] = []
        for item in group:
            token = _escape(item.word)
            if item is word:
                parts.append(r"{\c&H0000D7FF&\b1}" + token + r"{\c&H00FFFFFF&\b0}")
            else:
                parts.append(token)
        text = " ".join(parts)
        if rtl:
            text = r"{\an2}" + text
        end = word.end if word.end > word.start else word.start + 0.12
        events.append(
            f"Dialogue: 0,{_ass_time(word.start)},{_ass_time(end)},Default,,0,0,0,,{{\\fad(60,40)}}{text}"
        )
    return events
