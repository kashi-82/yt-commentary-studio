from studio.commentary import fallback_script, script_coverage, target_word_count
from studio.schemas import AnalysisResult, EditCue, SceneCut, ScriptPackage, TranscriptSegment


def test_fallback_script_is_hook_first_and_has_metadata() -> None:
    analysis = AnalysisResult(
        duration=12.0,
        width=1280,
        height=720,
        fps=30,
        language="en",
        transcript=[TranscriptSegment(start=0, end=4, text="A quiet street after rain.")],
        full_text="A quiet street after rain.",
        scenes=[SceneCut(index=0, start=0, end=6, summary="Wet pavement and neon reflections")],
        source_wav="source.wav",
    )
    package = fallback_script(analysis, language="ur", style="High-Retention Hook")
    assert package.hook
    assert package.script.startswith(package.hook[:12]) or package.hook in package.script
    assert package.title
    assert package.tags
    assert len(package.tags) == len(set(package.tags))
    assert package.cues
    assert package.cues[0].punch_in is True
    # Cultural rewrite, not a flat English copy of the hook template only.
    assert package.language == "ur"
    assert script_coverage(package, analysis) >= 0.75
    assert package.cues[-1].source_end >= analysis.duration - 0.05


def test_fallback_covers_full_multiscene_timeline() -> None:
    scenes = [
        SceneCut(index=i, start=i * 3.0, end=(i + 1) * 3.0, summary=f"Workshop beat {i + 1}")
        for i in range(6)
    ]
    analysis = AnalysisResult(
        duration=18.0,
        width=1280,
        height=720,
        fps=30,
        language="en",
        transcript=[TranscriptSegment(start=0, end=2, text="Glue, hammer, drill.")],
        full_text="Glue, hammer, drill.",
        scenes=scenes,
        source_wav="source.wav",
    )
    package = fallback_script(analysis, language="en", style="Documentary")
    assert len(package.script.split()) >= target_word_count(18.0, "en") * 0.75
    assert script_coverage(package, analysis) >= 0.75
    assert package.cues[0].source_start == 0.0
    assert package.cues[-1].source_end == 18.0
    covered_until = max(cue.source_end for cue in package.cues)
    assert covered_until >= 18.0 * 0.75


def test_short_two_sentence_script_is_below_coverage_guard() -> None:
    analysis = AnalysisResult(
        duration=40.0,
        width=1280,
        height=720,
        fps=30,
        scenes=[SceneCut(index=0, start=0, end=40, summary="Long source")],
        source_wav="source.wav",
    )
    package = ScriptPackage(
        language="en",
        style="Documentary",
        hook="Stop scrolling.",
        script="Stop scrolling. Watch this.",
        title="Short",
        description="Short",
        cues=[
            EditCue(start=0, end=4, source_start=0, source_end=4, narration="Stop scrolling. Watch this.")
        ],
    )
    assert script_coverage(package, analysis) < 0.75
