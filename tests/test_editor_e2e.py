"""End-to-end synthetic render: FFmpeg mastering, ASS captions, 16:9 and 9:16."""

from __future__ import annotations

from pathlib import Path

from studio.captions import write_ass
from studio.commentary import fallback_script
from studio.config import settings
from studio.editor import render_language_outputs
from studio.ffmpeg_tools import audio_stream, media_duration, probe, video_stream
from studio.mastering import master_voice
from studio.schemas import AnalysisResult, SceneCut, TranscriptSegment
from studio.tts.fallback_engine import FallbackEngine


def test_synthetic_video_masters_captions_and_renders_both_formats(
    tmp_path: Path, synthetic_video: Path
) -> None:
    analysis = AnalysisResult(
        duration=media_duration(synthetic_video),
        width=640,
        height=360,
        fps=24,
        language="en",
        transcript=[
            TranscriptSegment(start=0.0, end=1.5, text="Color bars open the scene."),
            TranscriptSegment(start=1.5, end=3.2, text="A tone sits under the picture."),
        ],
        full_text="Color bars open the scene. A tone sits under the picture.",
        scenes=[
            SceneCut(index=0, start=0.0, end=1.6, summary="Opening color bars"),
            SceneCut(index=1, start=1.6, end=3.2, summary="Continuing test pattern"),
        ],
        source_wav=str(tmp_path / "unused.wav"),
    )
    package = fallback_script(analysis, language="en", style="Documentary")

    raw = tmp_path / "voice_raw.wav"
    synth = FallbackEngine().synthesize(package.script, raw, language="en", voice="fallback")
    mastered = tmp_path / "voice_master.wav"
    _, words, vo_duration = master_voice(raw, mastered, words=synth.words)
    assert vo_duration > 0.5
    assert words

    export_dir = tmp_path / "export" / "en"
    outputs = render_language_outputs(
        source=synthetic_video,
        work_dir=tmp_path / "render",
        export_dir=export_dir,
        package=package,
        words=words,
        commentary_wav=mastered,
        ambient_wav=None,
        music_path=None,
        output_format="both",
        caption_style="Documentary Clean",
        duck_ambient=True,
        source_duration=analysis.duration,
        width_long=settings.longform_width,
        height_long=settings.longform_height,
        width_short=settings.shorts_width,
        height_short=settings.shorts_height,
        fps=settings.output_fps,
    )

    long_path = Path(outputs["long"])
    short_path = Path(outputs["shorts"])
    ass_path = Path(outputs["captions"])
    assert long_path.exists() and long_path.stat().st_size > 1000
    assert short_path.exists() and short_path.stat().st_size > 1000
    assert ass_path.exists()
    assert (export_dir / "metadata.json").exists()
    assert (export_dir / "script.txt").exists()

    long_v = video_stream(long_path)
    short_v = video_stream(short_path)
    assert int(long_v["width"]) == settings.longform_width
    assert int(long_v["height"]) == settings.longform_height
    assert int(short_v["width"]) == settings.shorts_width
    assert int(short_v["height"]) == settings.shorts_height
    assert audio_stream(long_path)
    assert audio_stream(short_path)
    assert media_duration(long_path) > 0.4
    assert media_duration(short_path) > 0.4
    assert "Dialogue:" in ass_path.read_text(encoding="utf-8")

    # Probe containers so a silent or video-only failure cannot slip through.
    assert probe(long_path)["format"]["format_name"]
    karaoke = tmp_path / "short_check.ass"
    write_ass(
        karaoke,
        words=words,
        cues=package.cues,
        language="en",
        style="Bold Word-Highlight Karaoke",
        width=settings.shorts_width,
        height=settings.shorts_height,
        karaoke=True,
    )
    assert r"\c&H0000D7FF&" in karaoke.read_text(encoding="utf-8")
