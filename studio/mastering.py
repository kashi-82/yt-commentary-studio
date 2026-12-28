"""Studio voice mastering chain implemented with FFmpeg."""

from __future__ import annotations

import json
import re
from pathlib import Path

from studio.ffmpeg_tools import FFmpegError, media_duration, run_ffmpeg, which_ffmpeg
from studio.schemas import WordTiming
from studio.tts.timing import remap_timings


VOICE_CHAIN = (
    "highpass=f=80,"
    "equalizer=f=180:t=q:w=1.0:g=1.6,"
    "equalizer=f=3200:t=q:w=1.4:g=2.4,"
    "equalizer=f=6500:t=q:w=1.2:g=1.1,"
    "deesser=i=0.25:m=0.4:f=0.5,"
    "acompressor=threshold=-18dB:ratio=3:attack=12:release=180:makeup=2,"
    "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-42dB:"
    "stop_periods=-1:stop_duration=0.38:stop_threshold=-42dB:detection=rms"
)
LOUDNESS = "loudnorm=I=-14:TP=-1.5:LRA=11"
MASTER_FILTER = f"{VOICE_CHAIN},{LOUDNESS}"


def master_voice(
    src: Path,
    dest: Path,
    *,
    words: list[WordTiming] | None = None,
) -> tuple[Path, list[WordTiming], float]:
    """Apply the broadcast mastering chain and remap word timings to the new duration."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    before = media_duration(src)
    measured = _measure_loudnorm(src)
    filt = MASTER_FILTER
    if measured:
        filt = (
            f"{MASTER_FILTER}:"
            f"measured_I={measured['input_i']}:"
            f"measured_TP={measured['input_tp']}:"
            f"measured_LRA={measured['input_lra']}:"
            f"measured_thresh={measured['input_thresh']}:"
            f"offset={measured['target_offset']}:"
            "linear=true"
        )
    run_ffmpeg(
        [
            "-i",
            str(src),
            "-af",
            filt,
            "-acodec",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "1",
            str(dest),
        ]
    )
    after = media_duration(dest)
    remapped = remap_timings(words or [], before, after) if words else []
    return dest, remapped, after


def _measure_loudnorm(src: Path) -> dict[str, str] | None:
    import subprocess

    cmd = [
        which_ffmpeg(),
        "-hide_banner",
        "-i",
        str(src),
        "-af",
        # Measure after the EQ and compressor, because that is the signal loudnorm receives.
        f"{MASTER_FILTER}:print_format=json",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    blob = result.stderr or ""
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", blob, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    needed = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    if not all(k in data for k in needed):
        return None
    return {k: str(data[k]) for k in needed}


def mix_commentary(
    commentary: Path,
    dest: Path,
    *,
    ambient: Path | None = None,
    music: Path | None = None,
    duck: bool = True,
    duration: float | None = None,
) -> Path:
    """Mix mastered commentary over ducked ambient audio and optional music."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    target = duration or media_duration(commentary)
    stereo = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    beds: list[tuple[Path, float, list[str]]] = []
    if ambient and ambient.exists():
        beds.append((ambient, 0.55, []))
    if music and music.exists():
        # Music sits louder in the gaps because it is ducked under the voice.
        beds.append((music, 0.22 if duck else 0.12, ["-stream_loop", "-1"]))

    inputs = ["-i", str(commentary)]
    filters = [f"[0:a]{stereo},apad=whole_dur={target:.3f}[vo]"]
    if beds and duck:
        keys = "".join(f"[key{i}]" for i in range(len(beds)))
        filters.append(f"[vo]asplit={len(beds) + 1}[vo_mix]{keys}")
        labels = ["[vo_mix]"]
    else:
        labels = ["[vo]"]
    for i, (path, volume, options) in enumerate(beds):
        inputs += [*options, "-i", str(path)]
        filters.append(
            f"[{i + 1}:a]{stereo},atrim=0:{target:.3f},apad=whole_dur={target:.3f},volume={volume}[bed{i}]"
        )
        if duck:
            filters.append(
                f"[bed{i}][key{i}]sidechaincompress=threshold=0.03:ratio=8:attack=25:release=320:makeup=1[low{i}]"
            )
            labels.append(f"[low{i}]")
        else:
            labels.append(f"[bed{i}]")
    filters.append(
        "".join(labels) + f"amix=inputs={len(labels)}:duration=first:dropout_transition=0:normalize=0[mix]"
    )
    filters.append(f"[mix]{LOUDNESS}[out]")
    try:
        run_ffmpeg(
            [
                *inputs,
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[out]",
                "-t",
                f"{target:.3f}",
                "-ar",
                "48000",
                "-acodec",
                "pcm_s16le",
                str(dest),
            ]
        )
    except FFmpegError:
        # Sidechain can fail on very short clips; fall back to a simple ducked volume mix.
        run_ffmpeg(
            [
                "-i",
                str(commentary),
                "-i",
                str(ambient or commentary),
                "-filter_complex",
                f"[0:a]volume=1.0[vo];[1:a]volume=0.18,atrim=0:{target:.3f}[amb];"
                "[vo][amb]amix=inputs=2:duration=first:dropout_transition=0[out]",
                "-map",
                "[out]",
                "-t",
                f"{target:.3f}",
                "-ar",
                "48000",
                "-acodec",
                "pcm_s16le",
                str(dest),
            ]
        )
    return dest
