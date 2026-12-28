from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from studio.commentary import fallback_script
from studio.config import settings
from studio.editor import plan_visual_shots, render_language_outputs
from studio.ffmpeg_tools import extract_frame, make_multiscene_video, media_duration
from studio.mastering import master_voice
from studio.schemas import AnalysisResult, EditCue, SceneCut, TranscriptSegment
from studio.tts.fallback_engine import FallbackEngine


def _frame_array(video: Path, stamp: float, dest: Path) -> np.ndarray:
    extract_frame(video, dest, stamp)
    return np.asarray(Image.open(dest).convert("RGB"), dtype=np.float32)


def _mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def test_plan_visual_shots_walks_the_full_source() -> None:
    cues = [
        EditCue(start=0, end=6, source_start=0, source_end=1.2, narration="Hook", punch_in=True, chapter="Part 1"),
        EditCue(start=6, end=18, source_start=1.2, source_end=2.0, narration="Body"),
    ]
    shots = plan_visual_shots(cues, source_duration=18.0, vo_duration=18.0)
    assert shots[0].source_start == 0.0
    assert shots[-1].source_end == 18.0
    assert shots[-1].end == 18.0
    assert all(2.4 <= (shot.end - shot.start) <= 4.6 or shot is shots[-1] for shot in shots)
    assert shots[1].source_start >= shots[0].source_start


def test_multiscene_render_keeps_moving_without_freeze(tmp_path: Path) -> None:
    source = tmp_path / "multiscene.mp4"
    make_multiscene_video(source, scenes=6, scene_duration=3.0, width=640, height=360, fps=24)
    duration = media_duration(source)
    assert 17.0 <= duration <= 19.5

    analysis = AnalysisResult(
        duration=duration,
        width=640,
        height=360,
        fps=24,
        language="en",
        transcript=[TranscriptSegment(start=0.0, end=2.0, text="Glue, hammer, and a drill.")],
        full_text="Glue, hammer, and a drill.",
        scenes=[
            SceneCut(index=i, start=i * 3.0, end=min(duration, (i + 1) * 3.0), summary=f"Scene {i + 1}")
            for i in range(6)
        ],
        source_wav=str(tmp_path / "unused.wav"),
    )
    package = fallback_script(analysis, language="en", style="High-Retention Hook")
    raw = tmp_path / "voice_raw.wav"
    synth = FallbackEngine().synthesize(package.script, raw, language="en", voice="fallback")
    mastered = tmp_path / "voice_master.wav"
    _, words, vo_duration = master_voice(raw, mastered, words=synth.words)
    assert vo_duration >= duration * 0.75

    outputs = render_language_outputs(
        source=source,
        work_dir=tmp_path / "render",
        export_dir=tmp_path / "export",
        package=package,
        words=words,
        commentary_wav=mastered,
        ambient_wav=None,
        music_path=None,
        output_format="shorts",
        caption_style="Bold Word-Highlight Karaoke",
        duck_ambient=False,
        source_duration=duration,
        width_short=settings.shorts_width,
        height_short=settings.shorts_height,
        fps=settings.output_fps,
        cinematic_color=True,
        transition_sfx=True,
    )
    short_path = Path(outputs["shorts"])
    out_duration = media_duration(short_path)
    assert out_duration >= duration * 0.75

    samples = {
        "start": 0.35,
        "after_cuts": 2.2,
        "middle": out_duration * 0.5,
        "late": max(out_duration - 1.4, 0.4),
        "end": max(out_duration - 0.35, 0.5),
    }
    frames = {
        name: _frame_array(short_path, stamp, tmp_path / f"{name}.jpg")
        for name, stamp in samples.items()
    }
    assert _mean_abs_diff(frames["start"], frames["middle"]) > 2.5
    assert _mean_abs_diff(frames["middle"], frames["end"]) > 2.5
    assert _mean_abs_diff(frames["after_cuts"], frames["late"]) > 2.5

    stamps = [i * 0.4 for i in range(int(out_duration / 0.4))]
    diffs = []
    prev = None
    frozen_run = 0.0
    longest_freeze = 0.0
    for index, stamp in enumerate(stamps):
        frame = _frame_array(short_path, stamp, tmp_path / f"scan_{index:03d}.jpg")
        if prev is not None:
            diff = _mean_abs_diff(prev, frame)
            diffs.append(diff)
            if diff < 0.85:
                frozen_run += 0.4
                longest_freeze = max(longest_freeze, frozen_run)
            else:
                frozen_run = 0.0
        prev = frame
    assert diffs
    assert longest_freeze < 1.2
    assert sum(1 for diff in diffs if diff > 1.0) >= max(len(diffs) // 3, 4)
