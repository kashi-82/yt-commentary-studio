"""Stage 4 — commentary-synced edit, Ken Burns motion, captions, NVENC/x264 render."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

from studio.captions import write_ass
from studio.config import settings
from studio.ffmpeg_tools import (
    escape_filter_path,
    media_duration,
    run_ffmpeg,
    video_stream,
)
from studio.hardware import EncoderChoice, detect_encoder
from studio.mastering import mix_commentary
from studio.schemas import EditCue, ScriptPackage, WordTiming

LogFn = Callable[[str], None]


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
) -> dict[str, str]:
    log = log or (lambda _msg: None)
    export_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    encoder = detect_encoder()
    fps = fps or settings.output_fps
    vo_duration = media_duration(commentary_wav)
    cues = sync_cues_to_voice(package.cues, words, vo_duration, source_duration)

    mixed = work_dir / "mix.wav"
    mix_commentary(
        commentary_wav,
        mixed,
        ambient=ambient_wav,
        music=music_path,
        duck=duck_ambient,
        duration=vo_duration,
    )

    visual = work_dir / "visual_timeline.mp4"
    log("Building commentary-synced visual timeline")
    build_visual_timeline(
        source,
        cues,
        visual,
        duration=vo_duration,
        fps=min(fps, 30) if fps > 30 and vo_duration < 8 else fps,
        log=log,
    )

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
    }
    meta_path = export_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs["script"] = str(script_path)
    outputs["metadata"] = str(meta_path)

    want_long = output_format in {"long", "both"}
    want_short = output_format in {"shorts", "both"}

    if want_long:
        lw = width_long or settings.longform_width
        lh = height_long or settings.longform_height
        ass = export_dir / "captions.ass"
        write_ass(
            ass,
            words=words,
            cues=cues,
            language=package.language,
            style=caption_style,
            width=lw,
            height=lh,
            karaoke="Karaoke" in caption_style,
        )
        long_path = export_dir / "long_16x9.mp4"
        log(f"Rendering long-form {lw}x{lh} with {encoder.video_codec}")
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
        )
        outputs["long"] = str(long_path)
        outputs["captions"] = str(ass)

    if want_short:
        sw = width_short or settings.shorts_width
        sh = height_short or settings.shorts_height
        ass_short = export_dir / ("captions_shorts.ass" if want_long else "captions.ass")
        write_ass(
            ass_short,
            words=words,
            cues=cues,
            language=package.language,
            style="Bold Word-Highlight Karaoke",
            width=sw,
            height=sh,
            karaoke=True,
        )
        short_path = export_dir / "short_9x16.mp4"
        log(f"Rendering Shorts {sw}x{sh} with {encoder.video_codec}")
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
        )
        outputs["shorts"] = str(short_path)
        outputs["captions_shorts"] = str(ass_short)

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
    return synced


def build_visual_timeline(
    source: Path,
    cues: list[EditCue],
    dest: Path,
    *,
    duration: float,
    fps: int,
    log: LogFn | None = None,
) -> Path:
    log = log or (lambda _msg: None)
    clip_dir = dest.parent / "clips"
    if clip_dir.exists():
        shutil.rmtree(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: list[Path] = []
    stream = video_stream(source)
    src_w = int(stream.get("width") or 1280)
    src_h = int(stream.get("height") or 720)

    for index, cue in enumerate(cues):
        target = max(cue.end - cue.start, 0.35)
        clip = clip_dir / f"clip_{index:03d}.mp4"
        _render_beat_clip(
            source,
            clip,
            cue=cue,
            target_duration=target,
            src_w=src_w,
            src_h=src_h,
            fps=fps,
        )
        clip_paths.append(clip)

    concat_list = clip_dir / "concat.txt"
    lines = []
    for path in clip_paths:
        escaped = str(path.resolve()).replace("\\", "/").replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
            str(dest),
        ]
    )
    actual = media_duration(dest)
    if actual + 0.12 < duration:
        padded = dest.with_name("visual_padded.mp4")
        pad = duration - actual
        run_ffmpeg(
            [
                "-i",
                str(dest),
                "-vf",
                f"tpad=stop_mode=clone:stop_duration={pad:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-an",
                str(padded),
            ]
        )
        shutil.move(padded, dest)
    return dest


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
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ass_path = escape_filter_path(ass)
    if mode == "shorts":
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},"
            f"scale={width}:{height},"
            f"fps={fps},"
            f"setsar=1,"
            f"ass='{ass_path}'"
        )
    else:
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
            f"scale={width}:{height},"
            f"fps={fps},"
            f"setsar=1,"
            f"ass='{ass_path}'"
        )
    args = [
        "-i",
        str(visual),
        "-i",
        str(audio),
        "-vf",
        vf,
        "-map",
        "0:v:0",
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
        str(dest),
    ]
    try:
        run_ffmpeg(args)
    except Exception:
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
                visual, audio, ass, dest, width=width, height=height, fps=fps, mode=mode, encoder=soft
            )
        raise
    return dest


def _render_beat_clip(
    source: Path,
    dest: Path,
    *,
    cue: EditCue,
    target_duration: float,
    src_w: int,
    src_h: int,
    fps: int,
) -> None:
    src_dur = max(cue.source_end - cue.source_start, 0.25)
    speed = src_dur / target_duration
    speed = min(max(speed, 0.75), 1.35)
    used = min(src_dur, target_duration * speed)
    zoom = 1.16 if cue.punch_in else max(min(cue.zoom, 1.18), 1.04)
    pan = cue.pan or "center"
    vf = _ken_burns_filter(src_w, src_h, fps, zoom, pan, target_duration)
    # Read a little extra so slow-downs still have frames.
    read_dur = min(max(used / 0.75, used), src_dur + 0.4)
    run_ffmpeg(
        [
            "-ss",
            f"{cue.source_start:.3f}",
            "-t",
            f"{read_dur:.3f}",
            "-i",
            str(source),
            "-vf",
            f"setpts=PTS/{speed:.4f},{vf},trim=duration={target_duration:.3f},setpts=PTS-STARTPTS",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ]
    )
    actual = media_duration(dest)
    if actual + 0.08 < target_duration:
        padded = dest.with_name(dest.stem + "_pad.mp4")
        run_ffmpeg(
            [
                "-i",
                str(dest),
                "-vf",
                f"tpad=stop_mode=clone:stop_duration={target_duration - actual:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-an",
                str(padded),
            ]
        )
        shutil.move(padded, dest)


def _ken_burns_filter(src_w: int, src_h: int, fps: int, zoom: float, pan: str, duration: float) -> str:
    # Scale up, then animate a crop window for a smooth documentary push/pan.
    scale_w = int(src_w * zoom) // 2 * 2
    scale_h = int(src_h * zoom) // 2 * 2
    max_x = max(scale_w - src_w, 0)
    max_y = max(scale_h - src_h, 0)
    dur = max(duration, 0.2)
    if pan == "left":
        x_expr = f"{max_x}*(1-t/{dur:.3f})"
        y_expr = f"{max_y}/2"
    elif pan == "right":
        x_expr = f"{max_x}*(t/{dur:.3f})"
        y_expr = f"{max_y}/2"
    elif pan == "up":
        x_expr = f"{max_x}/2"
        y_expr = f"{max_y}*(1-t/{dur:.3f})"
    elif pan == "down":
        x_expr = f"{max_x}/2"
        y_expr = f"{max_y}*(t/{dur:.3f})"
    else:
        x_expr = f"{max_x}/2"
        y_expr = f"{max_y}/2"
    return (
        f"scale={scale_w}:{scale_h},"
        f"crop={src_w}:{src_h}:x='{x_expr}':y='{y_expr}',"
        f"fps={fps}"
    )
