"""No repeated footage, original order, and cuts that follow the spoken lines."""

from __future__ import annotations

import pytest

from studio.edit_guard import EditRejected, assign_source_windows, fit_script_to_footage, validate_shots
from studio.editor import plan_visual_shots
from studio.schemas import EditCue, ScriptPackage


def _cue(start: float, end: float, source_start: float, source_end: float, text: str = "Line.") -> EditCue:
    return EditCue(start=start, end=end, source_start=source_start, source_end=source_end, narration=text)


def test_validator_rejects_reused_and_reversed_footage() -> None:
    validate_shots([_cue(0, 2, 0, 2), _cue(2, 4, 2, 4)], 10)
    with pytest.raises(EditRejected):
        validate_shots([_cue(0, 2, 4, 6), _cue(2, 4, 4, 6)], 10)
    with pytest.raises(EditRejected):
        validate_shots([_cue(0, 2, 5, 7), _cue(2, 4, 1, 3)], 10)


def test_plan_keeps_order_and_never_reuses_a_range() -> None:
    cues = [
        _cue(0, 3, 20, 24, "Hook over the ending."),
        _cue(3, 7, 0, 8, "Then the opening."),
        _cue(7, 10, 8, 12, "Then the middle."),
    ]
    shots = plan_visual_shots(cues, source_duration=30, vo_duration=10, pace=2.5)
    validate_shots(shots, 30)
    assert shots[0].source_start == 0.0
    assert shots[0].source_start < shots[-1].source_start
    assert shots[0].start == 0.0
    assert shots[-1].end == pytest.approx(30)
    assert shots[-1].source_end == pytest.approx(30)
    for before, after in zip(shots, shots[1:]):
        assert after.source_start + 0.02 >= before.source_end
        assert after.start == pytest.approx(before.end)


def test_script_is_shortened_instead_of_repeating_footage() -> None:
    package = ScriptPackage(
        language="en",
        style="Documentary",
        hook="Opening line.",
        script="",
        title="T",
        description="D",
        cues=[
            _cue(0, 0, 0, 2, "Opening line."),
            _cue(0, 0, 2, 4, "Second line stays."),
            _cue(0, 0, 4, 6, "This last line does not fit."),
        ],
    )
    fitted = fit_script_to_footage(package, 4.0)
    assert fitted.cues[-1].end <= 4.05
    assert fitted.script.endswith((".", "!", "?"))
    assert "does not fit" not in fitted.script


def test_source_windows_follow_the_spoken_lines() -> None:
    cues = [_cue(0, 2, 9, 12, "First."), _cue(2, 5, 1, 3, "Second.")]
    placed = assign_source_windows(cues, 12)
    assert placed[0].source_start >= 0
    assert placed[1].source_start + 0.02 >= placed[0].source_end
    assert placed[1].source_end - placed[1].source_start == pytest.approx(3, abs=0.05)
