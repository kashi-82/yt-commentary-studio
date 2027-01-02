"""The writer that watches the whole video, with stand-ins for its large models."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from studio import analysis as analysis_module
from studio import llama, llm, story
from studio.config import settings
from studio.schemas import AnalysisResult, SceneCut, ScriptBrief, TranscriptSegment, WordTiming


def _analysis(duration: float = 18.0) -> AnalysisResult:
    return AnalysisResult(
        duration=duration, width=720, height=1280, fps=30, language="en", source_wav="source.wav",
        scenes=[SceneCut(index=0, start=0, end=duration / 2), SceneCut(index=1, start=duration / 2, end=duration)],
        transcript=[TranscriptSegment(start=0, end=2, text="He breaks an apple.", words=[WordTiming(word="He", start=0, end=1)])],
    )


def _seen(duration: float = 18.0) -> story.Watched:
    return story.Watched(
        model=settings.watch_model, story="A man breaks an apple with his back.", hidden="His friend failed.",
        moments=[story.Moment(at=float(at), text=f"moment {at}") for at in range(int(duration))],
    )


@pytest.mark.parametrize(
    ("language", "sure", "chances", "expected"),
    [
        ("en", 0.45, [("en", 0.45), ("hi", 0.2), ("ur", 0.1)], "ur"),
        ("en", 0.97, [("en", 0.97), ("hi", 0.02)], "en"),
        ("en", 0.6, [("en", 0.6), ("de", 0.3)], "en"),
        ("hi", 0.5, [("hi", 0.5), ("ur", 0.4)], "hi"),
    ],
)
def test_hindi_and_urdu_are_not_taken_for_english(language, sure, chances, expected):
    info = SimpleNamespace(language=language, language_probability=sure, all_language_probs=chances)
    assert analysis_module._spoken_language(info) == expected


def test_large_models_count_only_when_every_file_is_there():
    assert not llm.story_ready()
    folder = settings.big_models_dir
    (folder / "llama-server").mkdir(parents=True)
    (folder / "llama-server" / "llama-server.exe").touch()
    model = llama.MODELS[settings.story_model]
    for name in (*model.files, model.picture_file):
        assert not llama.ready(settings.story_model)
        (folder / name).touch()
    assert llm.story_ready()
    assert llm.writer_model("Story") == llm.language_model() == settings.story_model
    assert llm.writer_model("Fast") == settings.ollama_script_model


@pytest.mark.parametrize("duration", [5.0, 18.0, 75.0, 149.0])
def test_parts_cover_the_video_without_gaps(duration):
    parts = story.parts_of(_analysis(duration), _seen(duration))
    assert parts[0][0] == 0 and parts[-1][1] == duration
    assert all(one[1] == two[0] for one, two in zip(parts, parts[1:]))
    assert all(end - start >= 2.2 and text for start, end, text in parts)


def test_second_look_goes_where_an_action_ends_without_a_result():
    notes = [
        "The woman in white presses the whole apple against his back.",
        "In a new room, the woman in blue presses the apple into his back.",
        "The woman in blue still presses the apple into his back.",
        "The apple breaks into pieces.",
        "The man in grey touches the back of the man in green.",
        "The man in grey still touches the back of the man in green.",
        "Both men are smiling.",
        "Both men are laughing.",
    ]
    moments = [story.Moment(at=float(at), text=text) for at, text in enumerate(notes)]
    looks = story._what_to_check(moments, "the apple", 8.0, 0.5)
    # The first press ends with a cut and the third stays open. The second is followed by its result.
    assert [look[2] for look in looks] == [notes[0].rstrip("."), notes[5].rstrip(".")]
    start, end = looks[1][:2]
    assert start < 5 < end and end - 5 > 5 - start


def test_story_is_written_with_one_beat_for_each_part(monkeypatch):
    analysis, seen = _analysis(), _seen()
    count = len(story.parts_of(analysis, seen))

    def answer(model, prompt, schema, **_):
        names = schema["properties"]
        if "hook" in names:
            return {
                "idea": "x", "hook": "His back beats any press.", "title": "The apple test", "description": "d", "tags": ["apple"],
                "beats": [f"[{i}] Line number {i} says something new." for i in range(count)],
            }
        if "best" in names:
            return {"best": 1, "problems": []}
        return {"lines": [], "texts": [], "keep": []}

    monkeypatch.setattr(story.llm, "generate_json", answer)
    monkeypatch.setattr(story.commentary, "find_false_lines", lambda *a, **k: {})
    monkeypatch.setattr(story.commentary, "_repair_lines", lambda lines, **k: lines)
    package = story.write(
        analysis, seen, language="en-US", style="Documentary", brief=ScriptBrief(), speed=1.0, plan=None, log=lambda _m: None
    )
    assert package.hook == "His back beats any press."
    assert len(package.cues) == count + 1
    assert not any("[" in cue.narration for cue in package.cues)
    assert package.cues[-1].source_end == analysis.duration


def test_zoom_cuts_out_the_part_that_moves():
    pictures = []
    for index in range(4):
        image = np.full((1280, 720, 3), 90, np.uint8)
        cv2.rectangle(image, (500, 900 + index * 40), (600, 1000 + index * 40), (0, 0, 255), -1)
        pictures.append((float(index), cv2.imencode(".png", image)[1].tobytes()))
    zoomed = story._zoom(pictures)
    assert [at for at, _ in zoomed] == [0.0, 1.0, 2.0, 3.0]
    image = cv2.imdecode(np.frombuffer(zoomed[0][1], np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (story.ZOOM_SIDE, story.ZOOM_SIDE, 3)
    # The square fills more of the picture than before.
    red = (image[:, :, 2] > 200) & (image[:, :, 0] < 60)
    assert red.mean() > 100 * 100 / (1280 * 720) * 2
    assert story._zoom(pictures[:1]) == pictures[:1]


def test_server_starts_again_only_when_it_became_much_slower():
    server = llama.Server.__new__(llama.Server)
    server._best, server._crowded = 0.0, False
    server._watch_speed({"predicted_n": 200, "predicted_per_second": 20.0})
    server._watch_speed({"predicted_n": 200, "predicted_per_second": 12.0})
    assert not server._crowded
    server._watch_speed({"predicted_n": 5, "predicted_per_second": 1.0})
    assert not server._crowded  # Too short to tell.
    server._watch_speed({"predicted_n": 200, "predicted_per_second": 3.0})
    assert server._crowded
