"""Stage 4 — full-timeline edit, live Ken Burns motion, captions, NVENC/x264 render."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable

from studio.cache import digest, write_atomic
from studio.captions import write_ass
from studio.checkpoint import file_ready
from studio.config import settings
from studio.ffmpeg_tools import (
    JobCancelled,
    run_process,
    which_ffmpeg,
    escape_filter_path,
    media_duration,
    run_ffmpeg,
    video_stream,
)
from studio.frames import DESIGNS, Layout, plan_layout, save_parts
from studio.hardware import EncoderChoice, detect_encoder
from studio.mastering import mix_commentary
from studio.reframe import crop_fraction, shot_centers, write_crop_commands
from studio.schemas import EditCue, ScriptPackage, WordTiming
from studio.subject import Box, place_subject
from studio.templates import (
    ABOVE_BARS, LIGHT_GRADE, TEMPLATES, Template, card_box, card_mask, card_position, note_events, overlay
)

LogFn = Callable[[str], None]

CHAPTER_FADE = 0.2
# FFmpeg filters are the bottleneck and each clip is mostly single-threaded.
CLIP_WORKERS = min(max((os.cpu_count() or 4) // 3, 2), 5)
CLIP_CODEC = [
    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000"
]
BEAT_LENGTHS = (3.1, 2.7, 3.8, 4.2, 2.9, 3.5, 4.0, 2.6)


def render_language_outputs(
    *,
    source: Path,
    work_dir: Path,
    export_dir: Path,
    package: ScriptPackage,
    words: list[WordTiming],
    commentary_wav: Path,
    ambient_wav: Path | None,
    music_path: Path | None,
    output_format: str,
    caption_style: str,
    duck_ambient: bool,
    source_duration: float,
    log: LogFn | None = None,
    width_long: int | None = None,
    height_long: int | None = None,
    width_short: int | None = None,
    height_short: int | None = None,
    fps: int | None = None,
    cinematic_color: bool = True,
    transition_sfx: bool = True,
    reframe: str = "smart",
    caption_color: str = "#FFD700",
    caption_style_shorts: str = "Bold Word-Highlight Karaoke",
    draft: bool = False,
    source_rights: str = "",
    template: Template = TEMPLATES["Classic"],
    old_caption_center: float | None = None,
    find_subject: Callable[[Path], Box | None] | None = None,
    credit: str = "",
    watermark: str = "",
    full_screen: bool = False,
) -> dict[str, str]:
    log = log or (lambda _msg: None)
    export_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    encoder = draft_encoder(detect_encoder()) if draft else detect_encoder()
    fps = fps or settings.output_fps
    vo_duration = media_duration(commentary_wav)
    source_duration = max(source_duration, 0.4)
    from studio.edit_guard import assign_source_windows, trim_voice_to_footage, validate_shots

    cues = sync_cues_to_voice(package.cues, words, vo_duration, source_duration)
    from studio.edit_guard import fit_speed

    raw_voice = vo_duration
    speed = fit_speed(raw_voice, source_duration)
    if abs(speed - 1.0) > 0.02:
        stretched = work_dir / "voice_fit.wav"
        run_ffmpeg(["-i", str(commentary_wav), "-af", f"atempo={speed:.4f}", "-acodec", "pcm_s16le", str(stretched)])
        commentary_wav = stretched
        words = [word.model_copy(update={"start": word.start / speed, "end": word.end / speed}) for word in words]
        cues = [
            cue.model_copy(update={"start": cue.start / speed, "end": cue.end / speed})
            for cue in cues
        ]
        vo_duration = media_duration(commentary_wav)
    if vo_duration > source_duration + 0.08:
        cues, words, fitted = trim_voice_to_footage(cues, words, source_duration)
        trimmed = work_dir / "voice_trim.wav"
        run_ffmpeg(["-i", str(commentary_wav), "-t", f"{fitted:.3f}", "-acodec", "pcm_s16le", str(trimmed)])
        commentary_wav = trimmed
        vo_duration = fitted
        log("The voice was still longer than the footage after the speed limit, so it ends on the last complete sentence")
    log(
        f"Footage {source_duration:.1f}s. Script target follows that length. "
        f"Raw voice {raw_voice:.1f}s. Applied speed {speed:.2f}x."
    )
    cues = assign_source_windows(cues, source_duration)
    shots = plan_visual_shots(
        cues,
        source_duration=source_duration,
        vo_duration=source_duration,
        words=words,
        pace=(2.6 if output_format == "shorts" else 3.4) * template.pace,
    )
    validate_shots(shots, source_duration)

    mixed = work_dir / "mix.wav"
    mix_commentary(
        commentary_wav,
        mixed,
        ambient=ambient_wav,
        music=music_path,
        duck=duck_ambient,
        duration=vo_duration,
    )
    if transition_sfx:
        sfx_mix = work_dir / "mix_sfx.wav"
        mix_transition_sfx(mixed, sfx_mix, shots, duration=vo_duration, every_cut=bool(template.transition))
        mixed = sfx_mix

    visual = work_dir / "visual_timeline.mp4"
    visual_key = digest(
        fps,
        round(vo_duration, 3),
        str(source),
        template.name,
        [(shot.source_start, shot.source_end, shot.start, shot.end) for shot in shots],
    )
    key_file = work_dir / "visual_timeline.key"
    same_visual = key_file.exists() and key_file.read_text(encoding="utf-8") == visual_key
    if same_visual and file_ready(visual) and abs(media_duration(visual) - vo_duration) < 0.25:
        log("Reused the finished visual timeline")
    else:
        log("Building commentary-synced visual timeline")
        build_visual_timeline(
            source,
            shots,
            visual,
            duration=vo_duration,
            fps=fps,
            source_duration=source_duration,
            log=log,
            template=template,
        )
        write_atomic(key_file, visual_key)

    frozen = find_freezes(visual)
    if frozen:
        spots = ", ".join(f"{start:.0f}s" for start, _ in frozen[:5])
        log(f"WARNING: the picture stands still for over 1.5 seconds at {spots}")
    shutil.rmtree(work_dir / "clips", ignore_errors=True)
    subject = find_subject(visual) if template.marker and find_subject else None

    outputs: dict[str, str] = {}
    script_path = export_dir / "script.txt"
    script_path.write_text(package.script, encoding="utf-8")
    meta = {
        "title": package.title,
        "description": package.description,
        "tags": package.tags,
        "language": package.language,
        "style": package.style,
        "hook": package.hook,
        "encoder": encoder.as_dict(),
        "source_duration": source_duration,
        "voice_duration": vo_duration,
        "template": template.name,
        "shots": len(shots),
        "source_rights": source_rights,
        "originality": originality_report(cues, shots, vo_duration, source_duration),
    }
    meta_path = export_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs["script"] = str(script_path)
    outputs["metadata"] = str(meta_path)

    grade = template.grade if cinematic_color else ""
    stream = video_stream(source)
    src_w, src_h = int(stream.get("width") or 1920), int(stream.get("height") or 1080)

    def own_frame(width: int, height: int) -> Layout | None:
        """A wide picture already fills a wide video, so only the other shapes get a frame there."""
        if full_screen or (width > height and src_w / src_h > 1.5):
            return None
        return plan_layout(DESIGNS[template.design], width, height, src_w / src_h)

    def parts(frame: Layout) -> tuple[Path, Path, Path]:
        back, second = template.tones
        return save_parts(work_dir, template.design, frame, back=back, second=second, accent=template.accent or template.color, turn=template.turn)

    def caption_file(dest: Path, style: str, width: int, height: int, spot: Box | None, frame: Layout | None) -> Path:
        center = old_caption_center
        band = template.band and height > width
        if center is not None:
            if height > width and reframe == "blur":
                # The whole picture sits in the middle of the tall frame.
                shown = min(width / src_w, height / src_h) * src_h / height
                center = 0.5 + (center - 0.5) * shown
            if band:
                center = 0.66
            elif template.card:
                center = card_position(center, width, height)
            elif template.bars and width > height:
                center = min(center, ABOVE_BARS)
        elif band:
            center = 0.66
        elif template.card:
            center = 0.755 if height > width else None
        elif template.bars and width > height:
            center = ABOVE_BARS
        if frame:
            center = frame.captions
        styles, events = overlay(
            template, title=package.title if frame else (package.thumbnail_texts or [""])[0] if template.title == "open" else package.title,
            language=package.language, width=width, height=height, duration=vo_duration, color=caption_color,
            subject=spot, credit=credit, watermark=watermark, frame=frame,
        )
        note_styles, note_lines = note_events(
            cues, language=package.language, width=width, height=height, color=caption_color, frame=frame
        )
        return write_ass(
            dest,
            words=words,
            cues=cues,
            language=package.language,
            style=style,
            width=width,
            height=height,
            highlight_color=caption_color,
            center=center,
            under=frame.under if frame else None,
            chapters=not frame and not (template.title == "stay" and height > width),
            extra_styles=styles + note_styles,
            extra_events=events + note_lines,
        )

    want_long = output_format in {"long", "both"}
    want_short = output_format in {"shorts", "both"}

    if want_long:
        lw = width_long or settings.longform_width
        lh = height_long or settings.longform_height
        frame = own_frame(lw, lh)
        spot = None
        if subject and frame:
            spot = place_subject(subject, (src_w, src_h), (lw, lh), pane=frame.pane, band=True)
        elif subject:
            spot = place_subject(
                subject, (src_w, src_h), (lw, lh), fit=True, pane=card_box(lw, lh) if template.card else None
            )
        ass = caption_file(export_dir / "captions.ass", caption_style, lw, lh, spot, frame)
        long_path = export_dir / "long_16x9.mp4"
        log(f"Rendering long-form {lw}x{lh} with {encoder.video_codec}")
        if file_ready(long_path) and abs(media_duration(long_path) - vo_duration) < 0.35:
            log("Reused the finished long-form render")
        else:
            render_format(
                visual,
                mixed,
                ass,
                long_path,
                width=lw,
                height=lh,
                fps=fps,
                mode="long",
                encoder=encoder,
                grade=grade,
                card=template.card,
                # A tall video gets a blurred copy of itself at the sides instead of black bars.
                fill=src_w / src_h < lw / lh * 0.9,
                frame=(frame, *parts(frame)) if frame else None,
            )
        outputs["long"] = str(long_path)
        outputs["captions"] = str(ass)

    if want_short:
        sw = width_short or settings.shorts_width
        sh = height_short or settings.shorts_height
        name = "captions_shorts.ass" if want_long else "captions.ass"
        crop_script, center = None, 0.5
        frame = own_frame(sw, sh)
        pane = frame.pane if frame else card_box(sw, sh, band=template.band) if template.band or template.card else None
        # The band shows a wider part of the picture than the whole tall frame would.
        crop_width, crop_height = (pane[2], pane[3]) if frame else (sw, pane[3] if template.band else sh)
        if reframe == "smart":
            keep = crop_fraction(src_w, src_h, crop_width / crop_height)
            if keep < 0.97:
                log("Choosing the framing for each shot")
                scaled = max(int(round(src_w * crop_height / src_h / 2)) * 2, crop_width)
                centers = shot_centers(source, shots, keep=keep)
                center = centers[0]
                crop_script = write_crop_commands(
                    work_dir / "reframe.cmd", shots, centers, scaled_width=scaled, width=crop_width
                )
        spot = place_subject(
            subject, (src_w, src_h), (sw, sh), fit=reframe == "blur" and not template.band and not frame, center=center,
            pane=pane, band=template.band or bool(frame),
        ) if subject else None
        ass_short = caption_file(export_dir / name, caption_style_shorts, sw, sh, spot, frame)
        short_path = export_dir / "short_9x16.mp4"
        log(f"Rendering Shorts {sw}x{sh} with {encoder.video_codec}")
        if file_ready(short_path) and abs(media_duration(short_path) - vo_duration) < 0.35:
            log("Reused the finished Shorts render")
        else:
            render_format(
                visual,
                mixed,
                ass_short,
                short_path,
                width=sw,
                height=sh,
                fps=fps,
                mode="shorts",
                encoder=encoder,
                grade=grade,
                card=template.card,
                band=template.band,
                reframe=reframe,
                crop_script=crop_script,
                frame=(frame, *parts(frame)) if frame else None,
            )
        outputs["shorts"] = str(short_path)
        outputs["captions_shorts"] = str(ass_short)

    picture = source_duration
    for name in ("long", "shorts"):
        if outputs.get(name) and media_duration(outputs[name]) + 0.25 < min(picture, vo_duration):
            raise RuntimeError("The video ended before the voice finished.")
    if words and words[-1].end > vo_duration + 0.25:
        raise RuntimeError("The last spoken word is cut off.")
    return outputs


def sync_cues_to_voice(
    cues: list[EditCue],
    words: list[WordTiming],
    vo_duration: float,
    source_duration: float,
) -> list[EditCue]:
    if not cues:
        cues = [
            EditCue(
                start=0.0,
                end=vo_duration,
                source_start=0.0,
                source_end=source_duration,
                narration="",
            )
        ]
    by_word = _cues_on_words(cues, words, vo_duration, source_duration)
    if by_word:
        return by_word
    planned = max(cues[-1].end, 0.1)
    scale = vo_duration / planned
    synced: list[EditCue] = []
    for cue in cues:
        start = cue.start * scale
        end = max(cue.end * scale, start + 0.35)
        src_start = min(max(cue.source_start, 0.0), max(source_duration - 0.2, 0.0))
        src_end = min(max(cue.source_end, src_start + 0.25), source_duration)
        synced.append(
            cue.model_copy(
                update={
                    "start": start,
                    "end": min(end, vo_duration),
                    "source_start": src_start,
                    "source_end": src_end,
                }
            )
        )
    if synced:
        synced[-1].end = vo_duration
        synced[0].source_start = 0.0
        synced[-1].source_end = source_duration
    return synced


def _cues_on_words(
    cues: list[EditCue], words: list[WordTiming], vo_duration: float, source_duration: float
) -> list[EditCue] | None:
    """Place each cue on its own spoken words. Returns None when the counts do not line up."""
    if not words or any(cue.word_count <= 0 for cue in cues) or sum(c.word_count for c in cues) != len(words):
        return None
    starts = []
    cursor = 0
    for cue in cues:
        starts.append(words[cursor].start)
        cursor += cue.word_count
    starts[0] = 0.0
    starts.append(vo_duration)
    placed = []
    for index, cue in enumerate(cues):
        src_start = min(max(cue.source_start, 0.0), max(source_duration - 0.2, 0.0))
        placed.append(
            cue.model_copy(
                update={
                    "start": starts[index],
                    "end": max(starts[index + 1], starts[index]),
                    "source_start": src_start,
                    "source_end": min(max(cue.source_end, src_start + 0.25), source_duration),
                }
            )
        )
    return placed


def _emphasis_start(cue: EditCue, words: list[WordTiming]) -> float | None:
    """When the cue's emphasised word is spoken, if there is room for a cut on it."""
    wanted = {"".join(ch for ch in part if ch.isalnum()).lower() for item in cue.emphasis for part in item.split()}
    wanted.discard("")
    for word in words:
        if word.start < cue.start + 1.2:
            continue
        if word.start > cue.end - 1.2:
            break
        if "".join(ch for ch in word.word if ch.isalnum()).lower() in wanted:
            return word.start
    return None


def _plan_story_shots(
    cues: list[EditCue], *, source_duration: float, vo_duration: float, words: list[WordTiming], pace: float
) -> list[EditCue]:
    """Show each line over its own footage, cutting every few seconds and on emphasised words."""
    shots: list[EditCue] = []
    pans = ["right", "center", "left", "up", "center", "down"]
    for cue in cues:
        length = cue.end - cue.start
        if length <= 0.04:
            continue
        accent = _emphasis_start(cue, words) if cue.punch_in else None
        blocks = [(cue.start, cue.end, False)] if accent is None else [
            (cue.start, accent, False),
            (accent, cue.end, True),
        ]
        first = True
        for block_start, block_end, accented in blocks:
            span = block_end - block_start
            count = max(int(round(span / pace)), 1)
            for step in range(count):
                start = block_start + span * step / count
                end = block_start + span * (step + 1) / count
                share = (start - cue.start) / length
                src = cue.source_start + share * (cue.source_end - cue.source_start)
                src = max(min(src, source_duration - (end - start)), 0.0)
                punch = (accented and step == 0) or (cue.role == "hook" and first)
                pan = "center" if punch else pans[len(shots) % len(pans)]
                shots.append(
                    EditCue(
                        role=cue.role,
                        start=start,
                        end=end,
                        source_start=src,
                        source_end=min(src + (end - start), source_duration),
                        narration=cue.narration,
                        zoom=1.15 if punch else 1.08,
                        pan=pan,
                        punch_in=punch,
                        chapter=cue.chapter if first else None,
                    )
                )
                first = False
    if shots:
        shots[0].start = 0.0
        shots[-1].end = vo_duration
    return shots


def find_freezes(video: Path, *, longest: float = 1.5) -> list[tuple[float, float]]:
    """Still stretches in the cut. They come from still source footage or a render fault."""
    result = run_process(
        [which_ffmpeg(), "-hide_banner", "-i", str(video), "-vf",
         f"fps=10,scale=320:-2,freezedetect=n=-60dB:d={longest}", "-an", "-f", "null", "-"]
    )
    starts = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", result.stderr)]
    lengths = [float(x) for x in re.findall(r"freeze_duration: ([\d.]+)", result.stderr)]
    return [(start, lengths[i] if i < len(lengths) else longest) for i, start in enumerate(starts)]


def originality_report(
    cues: list[EditCue], shots: list[EditCue], vo_duration: float, source_duration: float
) -> dict[str, float | int]:
    """Numbers a creator can check against YouTube's reused-content rules. Not a legal verdict."""
    longest = current = 0.0
    previous: EditCue | None = None
    for shot in shots:
        length = shot.end - shot.start
        joined = previous is not None and abs(shot.source_start - (previous.source_start + previous.end - previous.start)) < 0.15
        current = current + length if joined else length
        longest = max(longest, current)
        previous = shot
    spoken = sum(max(c.end - c.start, 0.0) for c in cues if c.narration.strip())
    return {
        "longest_unbroken_source_seconds": round(longest, 2),
        "narrated_share": round(min(spoken / max(vo_duration, 0.1), 1.0), 3),
        "cuts": max(len(shots) - 1, 0),
        "runtime_vs_source": round(vo_duration / max(source_duration, 0.1), 3),
    }


def plan_visual_shots(
    cues: list[EditCue],
    *,
    source_duration: float,
    vo_duration: float,
    words: list[WordTiming] | None = None,
    pace: float = 3.2,
) -> list[EditCue]:
    """Cut where the narration moves on. Footage stays in order, unique, and at its own speed."""
    from studio.edit_guard import assign_source_windows, validate_shots

    vo_duration = max(vo_duration, 0.4)
    source_duration = max(source_duration, 0.4)
    if not cues:
        cues = [EditCue(start=0.0, end=vo_duration, source_start=0.0, source_end=min(vo_duration, source_duration), narration="")]
    cues = assign_source_windows(cues, source_duration)
    shots: list[EditCue] = []
    for cue in cues:
        length = max(cue.end - cue.start, 0.2)
        count = max(int(round(length / max(pace, 1.2))), 1)
        for step in range(count):
            start = cue.start + length * step / count
            end = cue.start + length * (step + 1) / count
            src = cue.source_start + (start - cue.start)
            shots.append(
                cue.model_copy(
                    update={
                        "start": start,
                        "end": end,
                        "source_start": src,
                        "source_end": src + (end - start),
                        "chapter": cue.chapter if step == 0 else None,
                    }
                )
            )
    if shots:
        shots[0].start = 0.0
        # The picture keeps the footage length. A shorter voice leaves the last unused stretch silent.
        if shots[-1].source_end < source_duration - 0.05 and shots[-1].end < source_duration - 0.05:
            start = shots[-1].end
            src = shots[-1].source_end
            shots.append(
                EditCue(
                    start=start,
                    end=start + (source_duration - src),
                    source_start=src,
                    source_end=source_duration,
                    narration="",
                )
            )
        shots[-1].end = shots[-1].start + (shots[-1].source_end - shots[-1].source_start)
    validate_shots(shots, source_duration)
    return shots
    if cues and words and all(cue.word_count for cue in cues):
        story = _plan_story_shots(
            cues, source_duration=source_duration, vo_duration=vo_duration, words=words, pace=pace
        )
        if story:
            return story
    shots: list[EditCue] = []
    cursor = 0.0
    index = 0
    pans = ["left", "right", "up", "center", "down"]
    while cursor < vo_duration - 0.04:
        beat = BEAT_LENGTHS[index % len(BEAT_LENGTHS)]
        remaining = vo_duration - cursor
        duration = remaining if remaining <= 4.5 else min(beat, remaining)
        if remaining > 4.5 and duration < 2.5:
            duration = 2.5
        end = min(vo_duration, cursor + duration)
        duration = max(end - cursor, 0.2)
        src_start = (cursor / vo_duration) * source_duration
        src_span = max(duration * (source_duration / vo_duration), duration)
        src_end = src_start + src_span
        if src_end > source_duration:
            src_end = source_duration
            src_start = max(0.0, src_end - max(duration, 0.45))
        if src_end - src_start < duration:
            src_start = max(0.0, min(src_start, source_duration - duration if source_duration > duration else 0.0))
            src_end = min(source_duration, src_start + max(duration, 0.45))
        cue = _cue_at(cues, cursor + duration / 2)
        shots.append(
            EditCue(
                start=cursor,
                end=end,
                source_start=src_start,
                source_end=max(src_end, src_start + 0.25),
                narration=cue.narration if cue else "",
                zoom=1.14 if (cue and cue.punch_in) or index == 0 else 1.08,
                pan=(cue.pan if cue and cue.pan else pans[index % len(pans)]),
                punch_in=bool(cue.punch_in) if cue else index == 0,
                emphasis=list(cue.emphasis) if cue else [],
                chapter=cue.chapter if cue and abs((cue.start or 0) - cursor) < 0.45 else None,
                lower_third=cue.lower_third if cue else None,
            )
        )
        cursor = end
        index += 1
    if shots:
        shots[0].source_start = 0.0
        shots[-1].source_end = source_duration
        shots[-1].end = vo_duration
    return shots


def _cue_at(cues: list[EditCue], stamp: float) -> EditCue | None:
    for cue in cues:
        if cue.start - 0.05 <= stamp <= cue.end + 0.05:
            return cue
    return cues[-1] if cues else None


def build_visual_timeline(
    source: Path,
    shots: list[EditCue],
    dest: Path,
    *,
    duration: float,
    fps: int,
    source_duration: float,
    log: LogFn | None = None,
    template: Template = TEMPLATES["Classic"],
) -> Path:
    log = log or (lambda _msg: None)
    clip_dir = dest.parent / "clips"
    plan_key = digest(
        fps,
        round(duration, 3),
        str(source),
        [(shot.source_start, shot.source_end, shot.start, shot.end, shot.zoom, shot.pan, shot.punch_in) for shot in shots],
        template.name,
        template.energy,
        template.transition,
    )
    plan_file = clip_dir / "plan.json"
    keep_clips = False
    if clip_dir.exists() and plan_file.exists():
        try:
            keep_clips = json.loads(plan_file.read_text(encoding="utf-8")).get("key") == plan_key
        except (OSError, ValueError):
            keep_clips = False
    if clip_dir.exists() and not keep_clips:
        shutil.rmtree(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(plan_file, json.dumps({"key": plan_key}))
    stream = video_stream(source)
    src_w = int(stream.get("width") or 1280)
    src_h = int(stream.get("height") or 720)

    # Work in whole frames so hundreds of cuts cannot drift away from the voice.
    edges = [round(shot.start * fps) for shot in shots] + [max(round(duration * fps), 1)]

    lengths = [max(edges[index + 1] - edges[index], 2) for index in range(len(shots))]
    joins = [("", 0) for _ in shots]

    def render(index: int) -> Path:
        shot = shots[index]
        # Each shot reads only its own source range, so a transition cannot replay the next shot.
        frames = lengths[index]
        clip = clip_dir / f"clip_{index:03d}.mp4"
        wanted = frames / fps
        if file_ready(clip) and abs(media_duration(clip) - wanted) < 0.2:
            return clip
        part = clip.with_name(clip.stem + ".part.mp4")
        _render_live_clip(
            source,
            part,
            shot=shot,
            target_duration=wanted,
            src_w=src_w,
            src_h=src_h,
            fps=fps,
            source_duration=source_duration,
            energy=template.energy,
        )
        part.replace(clip)
        return clip

    with ThreadPoolExecutor(max_workers=CLIP_WORKERS) as pool:
        clip_paths = list(pool.map(render, range(len(shots))))
        clip_paths = list(
            pool.map(lambda index: _join_shot(clip_paths, lengths, joins, index, fps=fps), range(len(shots)))
        )

    built = dest.with_name(dest.stem + ".part.mp4")
    if len(clip_paths) == 1:
        shutil.copy2(clip_paths[0], built)
    else:
        _concat_clips(clip_paths, built)
    built.replace(dest)
    actual = media_duration(dest)
    if actual + 0.12 < duration:
        raise RuntimeError("The picture ended before the voice. Footage is not repeated to fill the gap.")
    return dest
    if actual + 0.12 < duration:
        extra = dest.with_name("visual_tail.mp4")
        tail_shot = EditCue(
            start=0.0,
            end=duration - actual,
            source_start=max(source_duration - (duration - actual), 0.0),
            source_end=source_duration,
            narration="",
            zoom=1.06,
            pan="right",
        )
        _render_live_clip(
            source,
            extra,
            shot=tail_shot,
            target_duration=max(duration - actual, 0.2),
            src_w=src_w,
            src_h=src_h,
            fps=fps,
            source_duration=source_duration,
        )
        concat_list = clip_dir / "concat_tail.txt"
        concat_list.write_text(
            f"file '{dest.resolve().as_posix()}'\nfile '{extra.resolve().as_posix()}'\n",
            encoding="utf-8",
        )
        filled = dest.with_name("visual_filled.mp4")
        run_ffmpeg(
            [
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-an",
                "-pix_fmt",
                "yuv420p",
                str(filled),
            ]
        )
        shutil.move(filled, dest)
    return dest


def _plan_joins(
    shots: list[EditCue], lengths: list[int], template: Template, fps: int
) -> list[tuple[str, int]]:
    """The transition into each shot and its length in frames. Zero frames is a hard cut."""
    joins = [("", 0)]
    for index in range(1, len(shots)):
        name, seconds = template.transition, template.transition_seconds
        if not name and shots[index].chapter:
            name, seconds = "fade", CHAPTER_FADE
        frames = min(round(seconds * fps), int(lengths[index] * 0.4)) if name else 0
        joins.append((name, frames) if frames >= 3 else ("", 0))
    return joins


def _join_shot(
    clips: list[Path], lengths: list[int], joins: list[tuple[str, int]], index: int, *, fps: int
) -> Path:
    """Blend the start of a shot over the extra frames of the one before, and cut its own extra frames."""
    name, frames = joins[index]
    tail = joins[index + 1][1] if index + 1 < len(joins) else 0
    if not frames and not tail:
        return clips[index]
    out = clips[index].with_name(f"joined_{index:03d}.mp4")
    even = f"setpts=PTS-STARTPTS,fps={fps},settb=AVTB"
    ending = f"trim=end_frame={lengths[index]},setpts=PTS-STARTPTS,fps={fps},format=yuv420p[v]"
    if frames:
        inputs = ["-i", str(clips[index - 1]), "-i", str(clips[index])]
        graph = (
            f"[0:v]trim=start_frame={lengths[index - 1]},{even}[a];[1:v]{even}[b];"
            f"[a][b]xfade=transition={name}:duration={frames / fps:.4f}:offset=0,{ending}"
        )
    else:
        inputs = ["-i", str(clips[index])]
        graph = f"[0:v]{ending}"
    run_ffmpeg([*inputs, "-filter_complex", graph, "-map", "[v]", "-an", *CLIP_CODEC, str(out)])
    return out


def _concat_clips(paths: list[Path], dest: Path) -> None:
    concat_list = dest.with_suffix(".concat.txt")
    lines = []
    for path in paths:
        escaped = str(path.resolve()).replace("\\", "/").replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(dest)])


def draft_encoder(encoder: EncoderChoice) -> EncoderChoice:
    if encoder.hardware:
        args = ["-preset", "p4", "-rc", "vbr", "-cq", "24", "-b:v", "0", "-pix_fmt", "yuv420p"]
    else:
        args = ["-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p"]
    return replace(encoder, name=f"{encoder.name} (draft)", extra_args=args)


def render_format(
    visual: Path,
    audio: Path,
    ass: Path,
    dest: Path,
    *,
    width: int,
    height: int,
    fps: int,
    mode: str,
    encoder: EncoderChoice,
    grade: str = LIGHT_GRADE,
    card: bool = False,
    band: bool = False,
    fill: bool = False,
    reframe: str = "center",
    crop_script: Path | None = None,
    frame: tuple[Layout, Path, Path, Path] | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ass_path = escape_filter_path(ass)
    color = f"{grade}," if grade else ""
    # Color filters can leave RGB behind, and captions drawn on that come out grey instead of black and white.
    look = f"{color}fps={fps},setsar=1,format=yuv420p,{captions_at(ass_path)}"
    if frame:
        # Only the footage gets the color grade. The frame keeps its own colors. Dark corners and a darker
        # picture are made for a full screen: in a small window they only hide the footage.
        color = re.sub(r",?vignette=[^,]*", "", color)
        color = re.sub(r"brightness=-[\d.]+", "brightness=0.01", color).lstrip(",")
        layout, back, front, mask = frame
        x, y, pane_w, pane_h = layout.pane
        crop = (
            f"sendcmd=f='{escape_filter_path(crop_script)}',scale=-2:{pane_h}:flags=lanczos,"
            f"crop@reframe=w={pane_w}:h={pane_h}:x=(iw-ow)/2:y=0"
            if crop_script else
            f"scale={pane_w}:{pane_h}:force_original_aspect_ratio=increase:flags=lanczos,crop={pane_w}:{pane_h}:(iw-ow)/2:(ih-oh)*0.4"
        )
        drift = f"(iw-ow)/2*(1+sin(t*0.5)):(ih-oh)/2*(1+cos(t*0.37))"
        vf = (
            f"{crop},{color}fps={fps},setsar=1,format=yuva420p[pane];[4:v]format=gray[round];[pane][round]alphamerge[card];"
            f"[2:v]fps={fps},crop={width}:{height}:{drift},format=yuv420p[moving];[moving][3:v]overlay=0:0[behind];"
            f"[behind][card]overlay={x}:{y}:shortest=1"
        )
        look = f"setsar=1,format=yuv420p,{captions_at(ass_path)}"
    elif band:
        _, band_y, _, band_h = card_box(width, height, band=True)
        crop = (
            f"sendcmd=f='{escape_filter_path(crop_script)}',scale=-2:{band_h},crop@reframe=w={width}:h={band_h}:x=(iw-ow)/2:y=0"
            if crop_script else f"scale={width}:{band_h}:force_original_aspect_ratio=increase,crop={width}:{band_h}"
        )
        vf = (
            f"split[back][front];[back]scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
            f"scale={width // 8}:-2,gblur=sigma=8,scale={width}:{height},eq=brightness=-0.12[backdrop];"
            f"[front]{crop},format=yuva420p[pane];[2:v]format=gray[round];[pane][round]alphamerge[card];"
            f"[backdrop][card]overlay=0:{band_y}"
        )
    elif fill or (mode == "shorts" and reframe == "blur"):
        vf = (
            f"split[a][b];[a]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},scale={width // 4}:-2,gblur=sigma=12,scale={width}:{height},"
            f"eq=brightness=-0.10[bg];[b]scale={width}:{height}:force_original_aspect_ratio=decrease[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2"
        )
    elif mode == "shorts" and crop_script:
        vf = (
            f"sendcmd=f='{escape_filter_path(crop_script)}',scale=-2:{height},"
            f"crop@reframe=w={width}:h={height}:x=(iw-ow)/2:y=0"
        )
    elif mode == "shorts":
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},"
            f"scale={width}:{height}"
        )
    else:
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
            f"scale={width}:{height}"
        )
    masks: list[str] = []
    if frame:
        masks = ["-loop", "1", "-framerate", str(fps), "-i", str(back), "-i", str(front), "-i", str(mask)]
    elif band:
        masks = ["-i", str(card_mask(dest.with_name("card_mask.png"), width, height, band=True))]
    elif card:
        x, y, card_w, card_h = card_box(width, height)
        masks = ["-i", str(card_mask(dest.with_name("card_mask.png"), width, height))]
        vf += (
            f",split[back][front];[back]scale={width // 6}:-2,gblur=sigma=9,scale={width}:{height},"
            f"eq=brightness=-0.16:saturation=0.9[backdrop];"
            f"[front]scale={card_w}:{card_h}:force_original_aspect_ratio=increase,crop={card_w}:{card_h},format=yuva420p[pane];"
            f"[2:v]format=gray[round];[pane][round]alphamerge[card];[backdrop][card]overlay={x}:{y}"
        )
    args = [
        "-i",
        str(visual),
        "-i",
        str(audio),
        *masks,
        "-filter_complex",
        f"[0:v]{vf},{look}[picture]",
        "-map",
        "[picture]",
        "-map",
        "1:a:0",
        "-c:v",
        encoder.video_codec,
        *encoder.extra_args,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-shortest",
        "-movflags",
        "+faststart",
        str(dest.with_name(dest.stem + ".part.mp4")),
    ]
    part = dest.with_name(dest.stem + ".part.mp4")
    try:
        run_ffmpeg(args)
        part.replace(dest)
        dest.with_name("card_mask.png").unlink(missing_ok=True)
    except JobCancelled:
        part.unlink(missing_ok=True)
        raise
    except Exception:
        part.unlink(missing_ok=True)
        if encoder.hardware:
            from studio.hardware import EncoderChoice as EC

            soft = EC(
                name="libx264 software",
                video_codec="libx264",
                preset=settings.x264_preset,
                extra_args=["-preset", settings.x264_preset, "-crf", str(settings.x264_crf), "-pix_fmt", "yuv420p"],
                hardware=False,
                reason="NVENC encode failed at render time",
            )
            return render_format(
                visual,
                audio,
                ass,
                dest,
                width=width,
                height=height,
                fps=fps,
                mode=mode,
                encoder=soft,
                grade=grade,
                card=card,
                band=band,
                fill=fill,
                reframe=reframe,
                crop_script=crop_script,
                frame=frame,
            )
        raise
    return dest


def captions_at(ass_path: str) -> str:
    return f"ass='{ass_path}':fontsdir='{escape_filter_path(settings.fonts_dir)}'"


def _render_live_clip(
    source: Path,
    dest: Path,
    *,
    shot: EditCue,
    target_duration: float,
    src_w: int,
    src_h: int,
    fps: int,
    source_duration: float,
    energy: float = 1.0,
) -> None:
    read_dur = max(target_duration + 0.12, 0.35)
    src_start = min(max(shot.source_start, 0.0), max(source_duration - 0.05, 0.0))
    if src_start + target_duration > source_duration + 0.08:
        raise RuntimeError("This shot needs footage past the end of the source, and earlier shots are not replayed.")
    zoom = 1.15 if shot.punch_in else max(min(shot.zoom, 1.15), 1.06)
    pan = shot.pan or "center"
    vf = _ken_burns_filter(src_w, src_h, fps, zoom, pan, target_duration, punch_in=shot.punch_in, energy=energy)
    args = [
        "-ss",
        f"{src_start:.3f}",
        "-t",
        f"{read_dur:.3f}",
        "-i",
        str(source),
        "-vf",
        f"{vf},trim=duration={target_duration:.3f},setpts=PTS-STARTPTS",
        "-an",
        *CLIP_CODEC,
        str(dest),
    ]
    run_ffmpeg(args)
    actual = media_duration(dest)
    if actual + 0.08 < target_duration:
        raise RuntimeError("A shot ran out of source frames. Earlier footage is not looped to fill it.")


def _ken_burns_filter(
    src_w: int,
    src_h: int,
    fps: int,
    zoom: float,
    pan: str,
    duration: float,
    *,
    punch_in: bool = False,
    energy: float = 1.0,
) -> str:
    frames = max(int(math.ceil(duration * fps)), 2)
    start_zoom = 1 + 0.10 * energy if punch_in else 1.0
    end_zoom = max(1 + (zoom - 1) * energy, start_zoom + 0.05 * energy)
    # zoompan d=1 consumes each live frame, so motion never stalls on a still.
    z_expr = f"{start_zoom:.4f}+({end_zoom - start_zoom:.4f})*on/{frames}"
    if pan == "left":
        x_expr = f"(iw-iw/zoom)*(1-on/{frames})"
        y_expr = "(ih-ih/zoom)/2"
    elif pan == "right":
        x_expr = f"(iw-iw/zoom)*(on/{frames})"
        y_expr = "(ih-ih/zoom)/2"
    elif pan == "up":
        x_expr = "(iw-iw/zoom)/2"
        y_expr = f"(ih-ih/zoom)*(1-on/{frames})"
    elif pan == "down":
        x_expr = "(iw-iw/zoom)/2"
        y_expr = f"(ih-ih/zoom)*(on/{frames})"
    else:
        x_expr = "(iw-iw/zoom)/2"
        y_expr = "(ih-ih/zoom)/2"
    return (
        # zoompan emits one frame per input frame, so the input must already be at the output rate.
        # Without this a 30 fps source plays at double speed in a 60 fps export.
        f"scale={src_w * 2}:{src_h * 2},fps={fps},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={src_w}x{src_h}:fps={fps}"
    )


def mix_transition_sfx(
    mix: Path, dest: Path, shots: list[EditCue], *, duration: float, every_cut: bool = False
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    whoosh = dest.with_name("whoosh.wav")
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=pink:amplitude=0.15:sample_rate=48000:duration=0.18",
            "-af",
            "highpass=f=600,lowpass=f=4200,afade=t=in:st=0:d=0.04,afade=t=out:st=0.10:d=0.08,volume=0.18",
            str(whoosh),
        ]
    )
    stamps = [shot.start for shot in shots[1:] if every_cut or shot.chapter or shot.punch_in]
    if not stamps:
        shutil.copy2(mix, dest)
        return dest
    inputs = ["-i", str(mix)]
    filters = ["[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[base]"]
    labels = ["[base]"]
    for index, stamp in enumerate(stamps[: 30 if every_cut else 12], start=1):
        inputs += ["-i", str(whoosh)]
        delay_ms = max(int(stamp * 1000), 0)
        filters.append(f"[{index}:a]adelay={delay_ms}|{delay_ms},volume=0.22[s{index}]")
        labels.append(f"[s{index}]")
    filters.append(
        "".join(labels) + f"amix=inputs={len(labels)}:duration=first:dropout_transition=0:normalize=0[out]"
    )
    try:
        run_ffmpeg(
            [
                *inputs,
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[out]",
                "-t",
                f"{duration:.3f}",
                "-acodec",
                "pcm_s16le",
                str(dest),
            ]
        )
    except Exception:
        shutil.copy2(mix, dest)
    return dest
