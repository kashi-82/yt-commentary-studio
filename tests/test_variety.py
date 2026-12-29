"""Different videos, short hooks, templates by category, markers, new captions and links that wait."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from studio import commentary, jobs, variety
from studio.captions import LOOKS, write_ass
from studio.link_import import LinkError, SiteBusy, is_busy
from studio.schemas import EditCue, JobOptions, ScriptBrief, ScriptPackage, WordTiming
from studio.script_lint import score_hook
from studio.subject import place_subject, usable_box
from studio.templates import CATEGORIES, TEMPLATES, note_events, overlay, variant
from studio.voices import catalog, default_voice_id, with_mood


@pytest.fixture
def memory(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(variety, "_file", lambda: tmp_path / "variety.json")
    return tmp_path


def test_each_job_gets_other_story_shapes_and_a_retry_keeps_its_own(memory: Path) -> None:
    offered = []
    for number in range(4):
        plan = variety.plan_for(f"job{number}", memory / f"job{number}")
        offered.append(plan.shapes)
        variety.remember(f"job{number}", shape=plan.shapes[0], hook=f"Hook {number}", script="text", template="Hot Take")
    assert len({shapes[0] for shapes in offered}) == 4
    assert variety.plan_for("job0", memory / "job0").shapes == offered[0]
    last = variety.plan_for("job9", memory / "job9")
    assert last.hooks == ["Hook 0", "Hook 1", "Hook 2", "Hook 3"] and "Hot Take" in last.templates
    assert variety.turn_for("Hot Take", "job9") == 4 and variety.turn_for("Hot Take", "job1") == 3


def test_a_broken_history_file_does_not_stop_a_job(memory: Path) -> None:
    (memory / "variety.json").write_text("{oops", encoding="utf-8")
    assert len(variety.plan_for("a", memory / "a").shapes) == 3


def test_wording_is_compared_with_earlier_videos() -> None:
    old = "This pool has no water in it at all. Everyone inside can breathe."
    assert variety.share_new(old, [old]) == 0
    assert variety.share_new("A carpenter glues two boards and waits for an hour.", [old]) == 1
    assert variety.repeated_phrase("Look, this pool has no water in it", variety.phrases(old)) == "this pool has no water"
    assert variety.likeness("This pool is dry", ["This pool is empty"]) > 0.5
    assert variety.likeness("یہ تالاب خالی ہے", ["یہ تالاب خالی ہے"]) == 1


def test_the_hook_step_prefers_short_new_lines(monkeypatch) -> None:
    lines = ["This pool has no water in it", "Nobody in this pool can get wet",
             "Discover how a very special swimming pool was built by an artist for a museum where people walk under the water"]
    answers = iter([{"hooks": lines}, {"best": 0}])
    monkeypatch.setattr(commentary.llm, "generate_json", lambda *a, **k: next(answers))
    plan = variety.Plan(hooks=["This pool has no water in it"])
    ranked = commentary.write_hooks({}, "", language="en-US", brief=ScriptBrief(), plan=plan, rules="")
    assert ranked[0] == lines[1] and ranked[-1] == lines[2]
    assert score_hook("One spoon too much ruins everything", "en-US") > score_hook(lines[2], "en-US") + 5


def test_a_fact_on_screen_may_not_invent_a_number(monkeypatch) -> None:
    cues = [EditCue(role="hook" if i == 0 else "beat", start=0, end=1, source_start=0, source_end=1, narration=text)
            for i, text in enumerate(["Hook", "He uses twelve nails", "Then he waits", "The glue dries", "Now it holds"])]
    package = ScriptPackage(language="en-US", style="Documentary", hook="Hook", script="", title="t", description="d", cues=cues)
    notes = [{"id": 0, "text": "Hook note"}, {"id": 1, "text": "12 nails"}, {"id": 2, "text": "Too close"}, {"id": 4, "text": "Holds 90 kg"}]
    monkeypatch.setattr(commentary.llm, "generate_json", lambda *a, **k: {"notes": notes})
    monkeypatch.setattr(commentary.llm, "language_model", lambda: "x")
    commentary.add_notes(package, lambda _m: None)
    assert [cue.note for cue in package.cues] == [None, "12 nails", None, None, None]
    cues[1].end = 4
    styles, events = note_events(cues, language="ur-PK", width=1080, height=1920, color="#ffffff")
    assert styles and any("12 nails" in event for event in events)


def test_templates_have_a_category_and_change_between_videos() -> None:
    assert {item.category for item in TEMPLATES.values()} == set(CATEGORIES)
    for item in TEMPLATES.values():
        assert {item.captions_shorts, item.captions_long, *item.more_captions} <= set(LOOKS)
        assert variant(item, 0, captions=True) == item
    punch = TEMPLATES["Viral Punch"]
    following = variant(punch, 1, captions=True)
    assert following.captions_shorts != punch.captions_shorts and following.color != punch.color
    # Captions the user picked are not touched.
    assert variant(punch, 1, captions=False).captions_shorts == punch.captions_shorts


def test_marker_follows_the_picture_into_every_frame() -> None:
    assert usable_box([0, 0, 990, 700]) is None and usable_box([400, 400, 420, 430]) is None
    box = usable_box([400, 300, 600, 700])
    assert box == (0.4, 0.3, 0.6, 0.7)
    # A wide picture cropped to a tall frame shows its middle third, so the box gets wider.
    tall = place_subject(box, (1920, 1080), (1080, 1920))
    assert tall and tall[0] < 0.25 and tall[2] > 0.75 and tall[1] == pytest.approx(0.3)
    assert place_subject((0.0, 0.3, 0.1, 0.7), (1920, 1080), (1080, 1920)) is None
    fitted = place_subject(box, (1080, 1920), (1920, 1080), fit=True)
    assert fitted and fitted[0] == pytest.approx(0.5 - 0.1 * 0.31640625)
    for name in ("Color Punch", "Arrow Reaction"):
        _, events = overlay(TEMPLATES[name], title="t", language="en-US", width=1080, height=1920, duration=9,
                            color="#ffffff", subject=box, credit="Footage: {me}", watermark="@me")
        assert sum("\\p1" in event for event in events) == 1
        assert any("Footage" in event for event in events) and any("@me" in event for event in events)
        _, without = overlay(TEMPLATES[name], title="t", language="en-US", width=1080, height=1920, duration=9, color="#ffffff")
        assert not any("\\p1" in event for event in without)


def test_shipped_fonts_are_not_used_for_letters_they_lack(tmp_path: Path) -> None:
    def style(text: str, language: str) -> str:
        words = [WordTiming(word=text, start=0, end=1)]
        path = write_ass(tmp_path / "a.ass", words=words, cues=[], language=language, style="Stacked Impact", width=1080, height=1920)
        return next(line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("Style: Default"))

    assert "Anton" in style("Look", "en-US")
    assert "Anton" not in style("Смотри", "ru-RU") and "Anton" not in style("دیکھو", "ur-PK")


def test_libra_voices_are_offered_with_a_delivery() -> None:
    data = catalog()
    for language in ("ur-PK", "hi-IN", "en-US"):
        assert sum(voice["engine"] == "libra" for voice in data["voices"][language]) == 8
        assert not default_voice_id(language).startswith("libra")
    assert with_mood("libra:omar", "Auto", "Funny Reaction") == "libra:omar+wry"
    assert with_mood("libra:omar", "calm", "Mystery") == "libra:omar+calm"
    assert with_mood("edge:ur-PK-AsadNeural", "calm", "Mystery") == "edge:ur-PK-AsadNeural"


def test_a_busy_site_is_tried_again_and_a_file_can_replace_the_link(studio_dirs: Path, synthetic_video: Path, monkeypatch) -> None:
    assert is_busy("HTTP Error 429: Too Many Requests") and not is_busy("Video unavailable")
    assert issubclass(SiteBusy, LinkError)
    calls = []

    def busy(job, progress):
        calls.append(job.source_path)
        if not job.source_path:
            raise SiteBusy("youtube.com is limiting downloads right now. Try again later.")
        return {"languages": {}}

    def wait(job_id: str, status: str):
        for _ in range(100):
            job = store.get(job_id)
            if job.status == status:
                return job
            time.sleep(0.05)
        raise AssertionError(f"{job.status}: {job.message}")

    monkeypatch.setattr(jobs, "run_job", busy)
    store = jobs.JobStore()
    job = store.create(None, "youtube.com", JobOptions(), source_url="https://youtu.be/x")
    first = wait(job.id, "waiting")
    assert first.tries == 1 and 9 * 60 < first.retry_at - time.time() <= 10 * 60
    # When the time has come it starts by itself, and the next gap is longer.
    store._jobs[job.id].retry_at = time.time() - 1
    for _ in range(100):
        if store.get(job.id).tries == 2:
            break
        time.sleep(0.05)
    second = wait(job.id, "waiting")
    assert second.retry_at - time.time() > 25 * 60
    store.give_source(job.id, synthetic_video, "mine.mp4")
    assert wait(job.id, "completed").source_name == "mine.mp4" and len(calls) == 3
    store._stop.set()


def test_the_upload_check_names_what_to_look_at() -> None:
    package = ScriptPackage(language="en-US", style="x", hook="A new line here", script="A new line here", title="t", description="d")
    good = variety.upload_check(package, {"narrated_share": 0.9, "longest_unbroken_source_seconds": 4},
                                variety.Plan(hooks=["Old words"], scripts=["Old words from before"]), rights="My own video")
    assert all(point["ok"] for point in good) and len(good) == 5
    bad = variety.upload_check(SimpleNamespace(script="", hook=""), {"narrated_share": 0.2, "longest_unbroken_source_seconds": 40}, None, rights="")
    assert not any(point["ok"] for point in bad)


def test_a_line_that_is_not_true_is_rewritten_from_the_material(monkeypatch) -> None:
    asked = []
    answers = iter([
        {"lines": [{"id": 1, "wrong": "nobody fights for air"}, {"id": 9, "wrong": "no such line"}]},
        {"lines": [{"id": 0, "text": "Changed for no reason."}, {"id": 1, "text": "She stands on a dry floor and waves."}]},
    ])

    def answer(_model, prompt, *_args, **_kwargs):
        asked.append(prompt)
        return next(answers)

    monkeypatch.setattr(commentary.llm, "generate_json", answer)
    lines = ["Nobody in this pool can get wet.", "She fights for air under the heavy glass."]
    material = "She stands under a glass floor."
    false = commentary.find_false_lines(lines, material, model="x", log=lambda _m: None)
    assert list(false) == [1]
    fixed = commentary._repair_lines(lines, rules="", language="en-US", brief=ScriptBrief(), log=lambda _m: None, false=false, material=material)
    assert fixed == [lines[0], "She stands on a dry floor and waves."] and material in asked[1]


def test_a_broken_model_answer_is_asked_for_again(monkeypatch) -> None:
    from studio import llm

    asked = []

    def generate(_model, _prompt, **kwargs):
        asked.append(kwargs)
        if len(asked) == 1:
            raise RuntimeError("Ollama: prediction aborted, token repeat limit reached")
        return '{"ok": true}'

    monkeypatch.setattr(llm, "generate", generate)
    assert llm.generate_json("m", "p", {}, temperature=0.0) == {"ok": True}
    assert asked[1]["temperature"] > 0.5 and asked[1]["repeat_penalty"] > 1


def test_spoken_headings_are_dropped() -> None:
    assert commentary._without_heading("Jig Alignment. Stop guessing the angle.") == "Stop guessing the angle."
    assert commentary._without_heading("Prep and Adhesive Application. You see it.") == "You see it."
    for line in ("Nobody moves. Then it falls.", "He waits. The glue dries.", "A wall holds."):
        assert commentary._without_heading(line) == line
