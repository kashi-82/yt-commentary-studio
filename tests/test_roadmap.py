"""Captions, cuts, framing, cache, review and queue behaviour added with the roadmap."""

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio import cache
from studio.align import merge_timings
from studio.captions import group_words, write_ass
from studio.commentary import retime_package
from studio.config import settings
from studio.editor import find_freezes, originality_report, plan_visual_shots, sync_cues_to_voice
from studio.ffmpeg_tools import JobCancelled, clear_cancel, raise_if_cancelled, request_cancel, run_process
from studio.jobs import JobStateError, JobStore
from studio.pipeline import ReviewNeeded, load_script, run_job, save_script
from studio.reframe import best_center, write_crop_commands
from studio.schemas import EditCue, JobOptions, JobRecord, ScriptEdit, ScriptPackage, WordTiming
from studio.script_lint import lint_lines, score_hook


def spoken(text: str, step: float = 0.4) -> list[WordTiming]:
    return [WordTiming(word=w, start=i * step, end=i * step + step * 0.8) for i, w in enumerate(text.split())]


def story() -> tuple[list[EditCue], list[WordTiming]]:
    lines = ["He never saw the wave", "The boat leaves the harbour at first light today", "Nobody came back that night"]
    words = spoken(" ".join(lines))
    spans = [(26.0, 30.0), (0.0, 15.0), (15.0, 30.0)]
    roles = ["hook", "beat", "payoff"]
    cues = [
        EditCue(role=r, start=0, end=0, source_start=a, source_end=b, narration=t, word_count=len(t.split()))
        for t, (a, b), r in zip(lines, spans, roles)
    ]
    return cues, words


def test_hook_is_spoken_first_and_footage_stays_in_order() -> None:
    cues, words = story()
    package = retime_package(
        ScriptPackage(language="en-US", style="Documentary", hook="", script="", title="T", description="D", cues=cues)
    )
    assert package.script.startswith("He never saw the wave The boat")
    total = words[-1].end
    synced = sync_cues_to_voice(package.cues, words, total, 30.0)
    assert synced[1].start == pytest.approx(words[5].start)
    shots = plan_visual_shots(synced, source_duration=30.0, vo_duration=total, words=words)
    assert shots[0].source_start == 0.0
    for before, after in zip(shots, shots[1:]):
        assert after.source_start + 0.02 >= before.source_end
    assert shots[0].start == 0 and shots[-1].end == 30.0
    assert shots[-1].source_end == 30.0
    for before, after in zip(shots, shots[1:]):
        assert after.start == pytest.approx(before.end)
    for shot in shots:
        assert shot.source_end <= 30.0 + 1e-6
    report = originality_report(synced, shots, total, 30.0)
    assert report["narrated_share"] == 1.0
    assert report["longest_unbroken_source_seconds"] <= 30.0


def test_caption_groups_hold_still_while_the_highlight_moves(tmp_path: Path) -> None:
    words = spoken("one two three. four five six seven eight nine")
    groups = group_words(words, limit=4, max_span=5.0)
    assert groups[0] == (0, 3)
    assert groups[0][0] == 0 and groups[-1][1] == len(words)
    assert all(a[1] == b[0] for a, b in zip(groups, groups[1:]))
    dest = tmp_path / "c.ass"
    write_ass(dest, words=words, cues=[], language="en", style="Bold Word-Highlight Karaoke", width=1080, height=1920,
              karaoke=True, highlight_color="#00FF00")
    events = [line for line in dest.read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue")]
    assert len(events) == len(words)
    first = events[:3]
    assert all("one" in e and "two" in e and "three." in e and "four" not in e for e in first)
    assert "&H0000FF00&" in first[0]
    assert "\\fad" not in first[0]
    # No gap between highlights inside a group.
    assert first[0].split(",")[2] == first[1].split(",")[1]


def test_alignment_keeps_script_spelling() -> None:
    script = spoken("Kashan's boat left at 5 a.m. sharp")
    heard = [WordTiming(word=w, start=s, end=s + 0.2) for w, s in
             [("kashans", 1.0), ("boat", 1.5), ("left", 2.0), ("at", 2.3), ("five", 2.6), ("am", 3.0), ("sharp", 3.4)]]
    merged = merge_timings(script, heard, 4.0)
    assert [w.word for w in merged] == [w.word for w in script]
    assert merged[0].start == 1.0 and merged[-1].start == 3.4
    assert 2.5 <= merged[4].start < 3.0
    assert merge_timings(script, spoken("something else entirely"), 4.0) is None


def test_lint_and_hook_score() -> None:
    problems = lint_lines(["Let's dive in and see", "The hull cracks at nine metres"], "en-US")
    assert 0 in problems and 1 not in problems
    assert score_hook("This boat sank in 90 seconds", "en-US") > score_hook("In this video we will take a look at a boat", "en-US")


def test_crop_follows_movement(tmp_path: Path) -> None:
    frames = []
    for step in range(5):
        frame = np.full((90, 160), 60, dtype=np.uint8)
        frame[30:60, 120 + step * 4 : 132 + step * 4] = 240
        frames.append(frame)
    assert best_center(frames, 0.32) > 0.7
    assert abs(best_center([np.full((90, 160), 60, dtype=np.uint8)] * 3, 0.32) - 0.5) < 0.05
    shots = [EditCue(start=0, end=2, source_start=0, source_end=2, narration=""),
             EditCue(start=2, end=4, source_start=2, source_end=4, narration="")]
    script = write_crop_commands(tmp_path / "c.cmd", shots, [0.0, 1.0], scaled_width=3414, width=1080).read_text()
    assert "crop@reframe x 0;" in script and "crop@reframe x 2334;" in script


def test_cancel_kills_the_child_process() -> None:
    import sys

    clear_cancel()
    threading.Timer(0.4, request_cancel).start()
    started = time.monotonic()
    try:
        with pytest.raises(JobCancelled):
            run_process([sys.executable, "-c", "import time; time.sleep(30)"])
    finally:
        clear_cancel()
    assert time.monotonic() - started < 5


def test_review_edit_resume_and_cache(studio_dirs: Path, synthetic_video: Path) -> None:
    options = JobOptions(output_format="shorts", languages=["en"], voices={"en": "kokoro:af_heart"}, enable_vision=False,
                         review_script=True, reframe="smart", draft=True)
    job = JobRecord(id="review01", source_name="s.mp4", source_path=str(synthetic_video), options=options)
    logs: list[str] = []
    amounts: list[float] = []

    def progress(stage: str, amount: float, message: str) -> None:
        logs.append(message)
        amounts.append(amount)

    with pytest.raises(ReviewNeeded):
        run_job(job, progress)
    assert not list(settings.export_dir.rglob("*.mp4"))
    package = load_script("review01", "en")
    package.cues[0].narration = "This edited line must survive"
    save_script("review01", retime_package(package), key="edited")

    job.approved = True
    outputs = run_job(job, progress)
    lang = outputs["languages"]["en"]
    assert "This edited line must survive" in Path(lang["script"]).read_text(encoding="utf-8")
    assert len(lang["thumbnails"]) == 3 * len([k for k in ("long", "shorts") if lang.get(k)]) and all(Path(p).exists() for p in lang["thumbnails"])
    assert {"analysis", "voice", "render"} <= set(outputs["timings"])
    assert amounts == sorted(amounts[: len(amounts)]) or min(amounts) > 0
    meta = json.loads(Path(lang["metadata"]).read_text(encoding="utf-8"))
    assert meta["originality"]["narrated_share"] > 0.5

    stamp = Path(lang["shorts"]).stat().st_mtime_ns
    logs.clear()
    run_job(job, progress)
    assert Path(lang["shorts"]).stat().st_mtime_ns == stamp
    assert any("already rendered" in item for item in logs)


def test_source_hash_and_cache_clear(tmp_path: Path) -> None:
    one, two = tmp_path / "a.bin", tmp_path / "b.bin"
    one.write_bytes(b"x" * 5000)
    two.write_bytes(b"x" * 4999 + b"y")
    assert cache.source_hash(one) == cache.source_hash(one) != cache.source_hash(two)
    (settings.cache_dir / "voice").mkdir()
    (settings.cache_dir / "voice" / "k.wav").write_bytes(b"1" * 10)
    assert cache.clear_cache() == 10 and cache.cache_size() == 0


def wait_for(store: JobStore, job_id: str, *states: str) -> JobRecord:
    for _ in range(100):
        job = store.get(job_id)
        if job.status in states:
            return job
        time.sleep(0.05)
    raise AssertionError(job.status)


def test_queue_cancel_retry_edit_and_delete(studio_dirs: Path, monkeypatch) -> None:
    release = threading.Event()

    def fake_run(job, progress):
        progress("analysis", 0.1, "working")
        while not release.is_set():
            raise_if_cancelled()
            time.sleep(0.02)
        return {"languages": {}}

    monkeypatch.setattr("studio.jobs.run_job", fake_run)
    store = JobStore()
    source = settings.upload_dir / "one" / "a.mp4"
    source.parent.mkdir()
    source.write_bytes(b"v")
    first = store.create(source, "a.mp4", JobOptions(languages=["en"]), job_id="one").id
    second = store.create(source, "a.mp4", JobOptions(languages=["en"]), job_id="two").id
    wait_for(store, first, "running")
    with pytest.raises(JobStateError):
        store.delete(first)
    store.cancel(second)
    assert store.get(second).status == "cancelled"
    store.cancel(first)
    wait_for(store, first, "cancelled")

    release.set()
    time.sleep(0.05)
    store.retry(first)
    wait_for(store, first, "completed")

    cue = EditCue(role="hook", start=0, end=1, source_start=0, source_end=1, narration="old line")
    save_script(first, ScriptPackage(language="en", style="Explainer", hook="", script="", title="T", description="", cues=[cue]), key="k")
    time.sleep(0.05)
    edited = store.edit_script(first, "en", ScriptEdit(title="New", lines=["a better  line"], voice_speed=1.2))
    assert store.get(first).options.voice_speed == 1.2
    assert edited.hook == "a better line" and load_script(first, "en").title == "New"
    with pytest.raises(JobStateError):
        store.edit_script(first, "en", ScriptEdit(lines=["one", "two"]))

    export = settings.export_dir / first
    export.mkdir()
    store.delete(second)
    assert source.exists()  # The other job's upload is untouched.
    store.delete(first)
    assert store.get(first) is None and not source.exists() and export.exists()
    store._stop.set()


def test_preset_api_and_option_checks() -> None:
    from studio.main import app

    client = TestClient(app)
    body = {"name": "Urdu Facts", "options": {"languages": ["ur-PK"], "caption_color": "#00FFAA", "background_music": "C:/x.mp3"}}
    assert client.put("/api/presets", json=body).status_code == 200
    saved = client.get("/api/presets").json()["presets"]
    assert saved[0]["name"] == "Urdu Facts" and saved[0]["options"]["background_music"] is None
    assert client.delete("/api/presets/Urdu%20Facts").status_code == 200
    assert client.delete("/api/presets/Urdu%20Facts").status_code == 404
    assert client.post("/api/jobs/nope/cancel").status_code == 404
    bad = client.post("/api/jobs", files={"video": ("a.mp4", b"x")}, data={"options_json": '{"languages": ["../x"]}'})
    assert bad.status_code == 400


def test_freeze_check(tmp_path: Path) -> None:
    from studio.ffmpeg_tools import run_ffmpeg

    still, moving = tmp_path / "s.mp4", tmp_path / "m.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "color=red:s=320x180:d=3:r=24", str(still)])
    run_ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=320x180:d=3:r=24", str(moving)])
    assert find_freezes(still) and not find_freezes(moving)


def test_higher_output_frame_rate_keeps_the_real_speed(tmp_path: Path) -> None:
    import cv2

    from studio.editor import build_visual_timeline
    from studio.ffmpeg_tools import run_ffmpeg

    source, dest = tmp_path / "ramp.mp4", tmp_path / "out.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "color=black:s=160x90:d=8:r=15,geq=lum='20+25*T':cb=128:cr=128", str(source)])
    shots = [EditCue(start=0, end=2, source_start=5, source_end=7, narration=""),
             EditCue(start=2, end=4, source_start=1, source_end=3, narration="")]
    build_visual_timeline(source, shots, dest, duration=4.0, fps=30, source_duration=8.0, log=lambda _m: None)
    capture = cv2.VideoCapture(str(dest))
    for stamp, second in ((0.2, 5.2), (1.7, 6.7), (2.3, 1.3), (3.7, 2.7)):
        capture.set(cv2.CAP_PROP_POS_MSEC, stamp * 1000)
        ok, frame = capture.read()
        assert ok
        shown = capture_time(float(frame.mean()))
        assert shown == pytest.approx(second, abs=0.35)
    capture.release()


def capture_time(gray: float) -> float:
    """Undo limited-range conversion: luma = 20 + 25 * seconds."""
    return (gray * 219 / 255 + 16 - 20) / 25


def test_one_dropped_voice_line_never_becomes_a_tone(tmp_path: Path, monkeypatch) -> None:
    import soundfile as sf

    from studio.tts.base import SynthesisResult
    from studio.tts.router import TTSRouter
    from studio.voiceover import record_lines

    monkeypatch.setattr("studio.voiceover.time.sleep", lambda _s: None)
    calls: list[str] = []

    def synthesize(self, text, dest, *, allow_fallback, **kwargs):
        calls.append(text)
        if text == "second line" and not allow_fallback:
            raise RuntimeError("dropped")
        sf.write(str(dest), np.full(24000, 0.2, dtype=np.float32), 24000)
        engine = "fallback" if text == "second line" else "edge"
        return SynthesisResult(wav_path=dest, duration=1.0, words=[], engine=engine, voice="v", sample_rate=24000)

    monkeypatch.setattr(TTSRouter, "synthesize", synthesize)
    cues = [EditCue(start=0, end=1, source_start=0, source_end=1, narration=t) for t in ("first line", "second line")]
    with pytest.raises(RuntimeError, match="line 2"):
        record_lines(TTSRouter(), cues, tmp_path / "v.wav", language="ur-PK", voice_id="edge:ur-PK-AsadNeural", allow_fallback=True)
    assert calls.count("second line") == 6


def test_urdu_highlight_runs_are_in_visual_order(tmp_path: Path) -> None:
    dest = tmp_path / "u.ass"
    write_ass(dest, words=spoken("ایک دو تین"), cues=[], language="ur-PK", style="x", width=1080, height=1920, karaoke=True)
    first = [line for line in dest.read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue")][0]
    assert first.index("دو تین") < first.index("ایک")


def test_voice_speed_reaches_the_engine_and_the_line_cache(tmp_path: Path, monkeypatch) -> None:
    import soundfile as sf

    from studio.commentary import target_word_count
    from studio.tts.base import SynthesisResult
    from studio.tts.router import TTSRouter
    from studio.voiceover import record_lines

    speeds: list[float] = []

    def synthesize(self, text, dest, *, speed=1.0, **kwargs):
        speeds.append(speed)
        sf.write(str(dest), np.full(int(24000 / speed), 0.2, dtype=np.float32), 24000)
        return SynthesisResult(wav_path=dest, duration=1 / speed, words=[], engine="edge", voice="v", sample_rate=24000)

    monkeypatch.setattr(TTSRouter, "synthesize", synthesize)

    def record(speed: float) -> float:
        cue = EditCue(start=0, end=1, source_start=0, source_end=1, narration="one line")
        return record_lines(TTSRouter(), [cue], tmp_path / "v.wav", language="ur-PK", voice_id="edge:ur-PK-AsadNeural",
                            allow_fallback=False, speed=speed).duration

    normal, fast = record(1.0), record(1.25)
    assert fast == pytest.approx(normal / 1.25, abs=0.03)
    record(1.25)
    assert speeds == [1.0, 1.25]
    assert target_word_count(60, "en", 1.25) == pytest.approx(target_word_count(60, "en") * 1.25, abs=1)
    with pytest.raises(ValueError):
        JobOptions(voice_speed=3)


def test_link_job_downloads_once_and_continues(studio_dirs: Path, synthetic_video: Path, monkeypatch) -> None:
    import shutil

    from studio import pipeline

    calls: list[str] = []

    def fake_download(link, folder, log):
        calls.append(link)
        if len(calls) == 1:
            raise RuntimeError("no connection")
        folder.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(synthetic_video, folder / "source.mp4")), "My clip"

    monkeypatch.setattr(pipeline, "download", fake_download)
    monkeypatch.setattr("studio.jobs.run_job", lambda job, progress: {"file": str(pipeline._source(pipeline._Run(job, progress)))})
    store = JobStore()
    job = store.create(None, "youtu.be", JobOptions(), source_url="https://youtu.be/x")
    assert "no connection" in wait_for(store, job.id, "failed").error
    for _ in range(40):
        try:
            store.retry(job.id)
            break
        except JobStateError:
            time.sleep(0.05)
    else:
        raise AssertionError("the failed job never became idle")
    done = wait_for(store, job.id, "completed")
    assert done.source_name == "My clip" and Path(done.outputs["file"]).exists()
    store.retry(job.id, new_script=True)
    wait_for(store, job.id, "completed")
    assert len(calls) == 2


def test_link_errors_are_readable() -> None:
    from studio.link_import import LinkError, clean_link, explain

    assert clean_link(" www.tiktok.com/@a/video/1 ") == "https://www.tiktok.com/@a/video/1"
    with pytest.raises(LinkError):
        clean_link("hello")
    link = "https://www.youtube.com/watch?v=x"
    assert "limiting downloads" in explain("ERROR: [youtube] x: Sign in to confirm you\u2019re not a bot. Use --cookies", link)
    assert "signed-in" in explain("ERROR: This video is private", link)


def test_thumbnail_words_are_short_and_true():
    from studio.commentary import pick_thumbnail_texts
    from studio.schemas import ScriptPackage

    package = ScriptPackage(language="en-US", style="x", hook="h", script="Two boards and 4 nails.", title="Wall Shelf Build", description="d")
    picks = pick_thumbnail_texts(
        ["Wall Shelf Build", "ONLY 4 NAILS", "SAVES 90 DOLLARS", "This one is far too long to read on a phone", "WHY NO SCREWS?"], package
    )
    assert picks[0] == "ONLY 4 NAILS" and "WHY NO SCREWS?" in picks
    assert "SAVES 90 DOLLARS" not in picks and all(len(p) <= 30 for p in picks)


def test_blocked_links_get_a_clear_reason():
    from studio.link_import import explain

    assert "another link" in explain("ERROR: Your IP address is blocked from accessing this post", "https://www.tiktok.com/@a/video/1")
    assert "Import the file" in explain("The extractor is attempting impersonation", "https://www.dailymotion.com/video/x")


def test_translation_keeps_numbers_and_uses_the_language_model(monkeypatch):
    from studio import commentary, llm
    from studio.commentary import _digits, _numbers, localize_story
    from studio.schemas import EditCue, ScriptPackage

    assert _digits("a forty-five-degree cut and twenty screws") == "a 45-degree cut and 20 screws"
    assert _numbers("۴۵ ڈگری") == ["45"]
    monkeypatch.setattr(llm, "installed_models", lambda: {"gemma4:12b-it-qat"})
    monkeypatch.setattr(llm, "unload_ollama", lambda *_: None)
    used, answers = [], iter([
        {"lines": [{"id": 0, "text": "یہ 40 ڈگری کا کٹ ہے۔"}]},
        {"lines": [{"id": 0, "text": "یہ 45 ڈگری کا کٹ ہے۔"}]},
        {"hooks": ["دیکھیں"], "title": "شیلف", "description": "d", "tags": ["لکڑی"], "thumbnail_texts": ["صرف 4 کیلیں؟]"]},
        {"lines": []},
    ])

    def fake(model, prompt, schema, **kwargs):
        used.append(model)
        return next(answers, {"lines": []})

    monkeypatch.setattr(llm, "generate_json", fake)
    cue = EditCue(role="beat", start=0, end=3, source_start=0, source_end=3, narration="That is a forty-five-degree cut.")
    master = ScriptPackage(language="en-US", style="x", hook="h", script="s", title="Shelf", description="d", cues=[cue], thumbnail_texts=["ONLY 4 NAILS"])
    package = localize_story(master, language="ur-PK")
    assert package.cues[0].narration == "یہ 45 ڈگری کا کٹ ہے۔"
    assert package.thumbnail_texts == ["صرف 4 کیلیں؟"]
    assert set(used) == {"gemma4:12b-it-qat"}


def test_urdu_offers_checked_multilingual_voices():
    from studio.voices import default_voice_id, voices_for

    names = {voice["voice"] for voice in voices_for("ur-PK")}
    assert "en-US-AndrewMultilingualNeural" in names and "en-US-AvaMultilingualNeural" not in names
    assert default_voice_id("ur-PK") == "edge:ur-PK-AsadNeural"
