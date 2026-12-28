"""Stage 4 — full-timeline edit, live Ken Burns motion, captions, NVENC/x264 render."""

from __future__ import annotations

import json
import math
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
) -> dict[str, str]:
    log = log or (lambda _msg: None)
    export_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    encoder = detect_encoder()
    fps = fps or settings.output_fps
    vo_duration = media_duration(commentary_wav)
    source_duration = max(source_duration, 0.4)
    cues = sync_cues_to_voice(package.cues, words, vo_duration, source_duration)
    shots = plan_visual_shots(cues, source_duration=source_duration, vo_duration=vo_duration)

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
        mix_transition_sfx(mixed, sfx_mix, shots, duration=vo_duration)
        mixed = sfx_mix

    visual = work_dir / "visual_timeline.mp4"
    log("Building commentary-synced visual timeline")
    build_visual_timeline(
        source,
        shots,
        visual,
        duration=vo_duration,
        fps=fps,
        source_duration=source_duration,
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
        "source_duration": source_duration,
        "voice_duration": vo_duration,
        "shots": len(shots),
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
            cinematic_color=cinematic_color,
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
            cinematic_color=cinematic_color,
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
        synced[0].source_start = 0.0
        synced[-1].source_end = source_duration
    return synced


def plan_visual_shots(
    cues: list[EditCue],
    *,
    source_duration: float,
    vo_duration: float,
) -> list[EditCue]:
    """Walk the full source timeline in 2.5–4.5s live beats. Never freeze a frame."""
    vo_duration = max(vo_duration, 0.4)
    source_duration = max(source_duration, 0.4)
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

    for index, shot in enumerate(shots):
        target = max(shot.end - shot.start, 0.2)
        clip = clip_dir / f"clip_{index:03d}.mp4"
        _render_live_clip(
            source,
            clip,
            shot=shot,
            target_duration=target,
            src_w=src_w,
            src_h=src_h,
            fps=fps,
            source_duration=source_duration,
        )
        clip_paths.append(clip)

    _assemble_shots(clip_paths, shots, dest, fps=fps)
    actual = media_duration(dest)
    if actual + 0.12 < duration:
        # Fill any shortfall with more live source footage, never a cloned still.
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


def _assemble_shots(clip_paths: list[Path], shots: list[EditCue], dest: Path, *, fps: int) -> None:
    if len(clip_paths) == 1:
        shutil.copy2(clip_paths[0], dest)
        return
    chapter_cuts = [
        index
        for index in range(1, len(shots))
        if shots[index].chapter or shots[index - 1].chapter
    ]
    if not chapter_cuts:
        _concat_clips(clip_paths, dest)
        return
    # Crossfade only on chapter shifts; keep crisp cuts on ordinary beats.
    current = clip_paths[0]
    assembled_dir = dest.parent / "xfade"
    assembled_dir.mkdir(parents=True, exist_ok=True)
    for index in range(1, len(clip_paths)):
        nxt = clip_paths[index]
        out = assembled_dir / f"join_{index:03d}.mp4"
        if index in chapter_cuts:
            left = media_duration(current)
            fade = 0.22
            offset = max(left - fade, 0.05)
            run_ffmpeg(
                [
                    "-i",
                    str(current),
                    "-i",
                    str(nxt),
                    "-filter_complex",
                    f"[0:v][1:v]xfade=transition=fade:duration={fade:.2f}:offset={offset:.3f},fps={fps},format=yuv420p[v]",
                    "-map",
                    "[v]",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    str(out),
                ]
            )
        else:
            _concat_clips([current, nxt], out)
        current = out
    shutil.copy2(current, dest)


def _concat_clips(paths: list[Path], dest: Path) -> None:
    concat_list = dest.with_suffix(".concat.txt")
    lines = []
    for path in paths:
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
    cinematic_color: bool = True,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ass_path = escape_filter_path(ass)
    color = "eq=contrast=1.06:saturation=1.08:brightness=0.012," if cinematic_color else ""
    if mode == "shorts":
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},"
            f"scale={width}:{height},"
            f"{color}"
            f"fps={fps},"
            f"setsar=1,"
            f"ass='{ass_path}'"
        )
    else:
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
            f"scale={width}:{height},"
            f"{color}"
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
                visual,
                audio,
                ass,
                dest,
                width=width,
                height=height,
                fps=fps,
                mode=mode,
                encoder=soft,
                cinematic_color=cinematic_color,
            )
        raise
    return dest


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
) -> None:
    read_dur = max(target_duration + 0.12, 0.35)
    src_start = min(max(shot.source_start, 0.0), max(source_duration - 0.2, 0.0))
    if src_start + read_dur > source_duration:
        src_start = max(0.0, source_duration - read_dur)
    zoom = 1.15 if shot.punch_in else max(min(shot.zoom, 1.15), 1.06)
    pan = shot.pan or "center"
    vf = _ken_burns_filter(src_w, src_h, fps, zoom, pan, target_duration, punch_in=shot.punch_in)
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
    run_ffmpeg(args)
    actual = media_duration(dest)
    if actual + 0.08 < target_duration:
        # Source window ran out of frames: loop live footage instead of cloning a still.
        looped = dest.with_name(dest.stem + "_loop.mp4")
        run_ffmpeg(
            [
                "-stream_loop",
                "2",
                "-ss",
                f"{src_start:.3f}",
                "-t",
                f"{max(source_duration - src_start, 0.4):.3f}",
                "-i",
                str(source),
                "-vf",
                f"{vf},trim=duration={target_duration:.3f},setpts=PTS-STARTPTS",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(looped),
            ]
        )
        shutil.move(looped, dest)


def _ken_burns_filter(
    src_w: int,
    src_h: int,
    fps: int,
    zoom: float,
    pan: str,
    duration: float,
    *,
    punch_in: bool = False,
) -> str:
    frames = max(int(math.ceil(duration * fps)), 2)
    start_zoom = 1.10 if punch_in else 1.0
    end_zoom = max(zoom, start_zoom + 0.05)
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
        f"scale={src_w * 2}:{src_h * 2},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={src_w}x{src_h}:fps={fps}"
    )


def mix_transition_sfx(mix: Path, dest: Path, shots: list[EditCue], *, duration: float) -> Path:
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
    stamps = [shot.start for shot in shots[1:] if shot.chapter or shot.punch_in]
    if not stamps:
        shutil.copy2(mix, dest)
        return dest
    inputs = ["-i", str(mix)]
    filters = ["[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono[base]"]
    labels = ["[base]"]
    for index, stamp in enumerate(stamps[:12], start=1):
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
