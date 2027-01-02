"""The voice is fitted to the footage. The picture is not stretched with repeated shots."""

from __future__ import annotations

from studio.edit_guard import MAX_FIT_SPEED, fit_script_to_footage, fit_speed, validate_shots, voice_fits
from studio.editor import plan_visual_shots
from studio.schemas import EditCue, ScriptPackage


def test_long_voice_on_short_footage_needs_a_shorter_script() -> None:
    assert fit_speed(45.0, 27.0) == MAX_FIT_SPEED
    assert not voice_fits(45.0, 27.0)
    package = ScriptPackage(
        language="en",
        style="Documentary",
        hook="He cannot feel pain.",
        script="",
        title="Pain",
        description="D",
        cues=[
            EditCue(start=0, end=0, source_start=0, source_end=4, narration="He cannot feel pain."),
            EditCue(start=0, end=0, source_start=4, source_end=12, narration="The blade does not warn him, and the room stays quiet."),
            EditCue(start=0, end=0, source_start=12, source_end=20, narration="Later he drives through the rain and says nothing at all."),
            EditCue(start=0, end=0, source_start=20, source_end=27, narration="At the end the doorway is empty and the story stops."),
        ],
    )
    fitted = fit_script_to_footage(package, 27.0 / MAX_FIT_SPEED)
    assert fitted.cues[-1].end <= 27.0 / MAX_FIT_SPEED + 0.2
    assert fitted.script.endswith(".")


def test_short_voice_slows_only_a_little_and_footage_stays_full() -> None:
    assert fit_speed(40.0, 60.0) == 0.85
    cues = [
        EditCue(start=0, end=18, source_start=0, source_end=18, narration="First half of the story."),
        EditCue(start=18, end=40, source_start=18, source_end=40, narration="Second half of the story."),
    ]
    shots = plan_visual_shots(cues, source_duration=60, vo_duration=60, pace=4)
    validate_shots(shots, 60)
    assert shots[0].source_start == 0
    assert shots[-1].source_end == 60
    assert shots[-1].end == 60
    for before, after in zip(shots, shots[1:]):
        assert after.source_start + 0.02 >= before.source_end
