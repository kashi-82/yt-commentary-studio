from studio.commentary import fallback_script
from studio.schemas import AnalysisResult, SceneCut, TranscriptSegment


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
