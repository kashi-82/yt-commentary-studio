"""Finding burned-in captions, repairing the picture, and the editing templates."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from studio import old_captions
from studio.captions import LOOKS, write_ass
from studio.editor import build_visual_timeline, render_format
from studio.ffmpeg_tools import make_multiscene_video, media_duration, run_ffmpeg
from studio.hardware import EncoderChoice
from studio.old_captions import Line, caption_band
from studio.schemas import EditCue, EditTemplate, WordTiming
from studio.templates import TEMPLATES, card_box, card_position, choose_template, overlay

SOFT = EncoderChoice(name="x", video_codec="libx264", preset="ultrafast",
                     extra_args=["-preset", "ultrafast", "-pix_fmt", "yuv420p"], hardware=False, reason="test")
WORDS = "the pool looks full but people stand under water and breathe easily because glass holds it".split()


def _word(text: str, y: float = 0.75) -> Line:
    half = 0.012 * len(text)
    return Line(0.5 - half, y - 0.02, 0.5 + half, y + 0.02, text)


def test_changing_words_in_one_place_are_captions() -> None:
    band = caption_band([[_word(word)] for word in WORDS])
    assert band and abs(band.middle - 0.75) < 0.01


def test_a_channel_name_and_scene_text_are_left_alone() -> None:
    logo = Line(0.07, 0.1, 0.38, 0.14, "DIY Woodworking")
    assert caption_band([[logo] for _ in range(20)]) is None
    dice = np.random.default_rng(3)
    signs = [[logo, Line(x := dice.uniform(0, 0.8), y := dice.uniform(0, 0.9), x + 0.1, y + 0.04, str(i * 37))]
             for i in range(20)]
    assert caption_band(signs) is None
    both = caption_band([[logo, _word(word)] for word in WORDS])
    assert both and both.top > 0.6


def test_two_line_captions_are_covered_whole() -> None:
    pairs = zip(WORDS[::2], WORDS[1::2])
    band = caption_band([[_word(a * 2, 0.70), _word(b * 2, 0.75)] for a, b in pairs])
    assert band and band.top < 0.69 and band.bottom > 0.76


class _FlatPainter:
    """Stands in for the network: fills the hole with the average colour around it."""

    def fill(self, pictures: np.ndarray, holes: np.ndarray) -> np.ndarray:
        out = pictures.copy()
        for picture, hole in zip(out, holes):
            picture[hole > 0] = picture[hole == 0].mean(axis=0)
        return out

    def close(self) -> None:
        pass


def test_repair_removes_the_words_and_nothing_else(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("rapidocr")
    import studio.inpaint

    monkeypatch.setattr(studio.inpaint, "Painter", _FlatPainter)
    width, height, count = 360, 640, 48
    dice = np.random.default_rng(1)
    ground = cv2.GaussianBlur(dice.integers(40, 190, (height, width + 100, 3), np.uint8), (0, 0), 9)
    source = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 24, (width, height))
    truth = []
    for index in range(count):
        frame = ground[:, index : index + width].copy()
        truth.append(frame.copy())
        word = ("happens", "swimming", "people", "illusion")[index // 12]
        (w, _), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_DUPLEX, 1.1, 3)
        for color, thick in (((0, 0, 0), 9), ((255, 255, 255), 3)):
            cv2.putText(frame, word, ((width - w) // 2, 480), cv2.FONT_HERSHEY_DUPLEX, 1.1, color, thick, cv2.LINE_AA)
        writer.write(frame)
    writer.release()

    clean, band = old_captions.clean_video(source, tmp_path / "cache", lambda _m: None)
    assert band and clean != source
    capture = cv2.VideoCapture(str(clean))
    for index in range(count):
        ok, frame = capture.read()
        assert ok
        change = np.abs(frame.astype(int) - truth[index].astype(int)).mean(axis=2)
        assert change[440:500].mean() < 9, index
        assert change[:380].mean() < 5, index
    assert not capture.read()[0]
    # The second run reads the saved answer.
    monkeypatch.setattr(old_captions, "_Finder", None)
    assert old_captions.clean_video(source, tmp_path / "cache", lambda _m: None) == (clean, band)


def test_every_template_names_real_captions() -> None:
    assert set(EditTemplate.__args__) == {"Auto", *TEMPLATES}
    for item in TEMPLATES.values():
        assert item.captions_shorts in LOOKS and item.captions_long in LOOKS


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_keep_the_exact_length(name: str, tmp_path: Path) -> None:
    template = TEMPLATES[name]
    source = make_multiscene_video(tmp_path / "s.mp4", scenes=4, scene_duration=2.0)
    shots = [
        EditCue(start=i * 0.8, end=(i + 1) * 0.8, source_start=i * 1.2, source_end=i * 1.2 + 1, narration="")
        for i in range(5)
    ]
    visual = tmp_path / "v.mp4"
    build_visual_timeline(source, shots, visual, duration=4.0, fps=30, source_duration=8.0, template=template)
    assert abs(media_duration(visual) - 4.0) < 0.05
    silence = tmp_path / "a.wav"
    run_ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "4", str(silence)])
    styles, events = overlay(template, title="A title", language="en-US", width=1080, height=1920, duration=4, color="#ffd700")
    ass = write_ass(tmp_path / "c.ass", words=[WordTiming(word="Hello", start=0, end=1)], cues=[], language="en-US",
                    style=template.captions_shorts, width=1080, height=1920, extra_styles=styles, extra_events=events)
    band = template.band
    out = render_format(visual, silence, ass, tmp_path / "o.mp4", width=270, height=480, fps=30, mode="shorts",
                        encoder=SOFT, grade=template.grade, card=template.card, band=band)
    assert abs(media_duration(out) - 4.0) < 0.1
    assert not (tmp_path / "card_mask.png").exists()


def test_new_captions_sit_where_the_old_ones_were(tmp_path: Path) -> None:
    def margin(center: float | None) -> int:
        path = write_ass(tmp_path / "m.ass", words=[WordTiming(word="Hi", start=0, end=1)], cues=[], language="en-US",
                         style="Highlight Box", width=1080, height=1920, center=center)
        line = next(x for x in path.read_text(encoding="utf-8").splitlines() if x.startswith("Style: Default"))
        return int(line.split(",")[21])

    assert margin(None) == 430
    assert abs((1920 - margin(0.6)) / 1920 - 0.6) < 0.03
    assert margin(0.99) == 240  # Never under the app's own buttons.
    x, y, w, h = card_box(1080, 1920)
    assert abs(card_position(0.5, 1080, 1920) * 1920 - (y + h / 2)) < 1


def test_auto_template_uses_the_model_and_survives_without_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from studio import llm
    from studio.schemas import AnalysisResult, SceneCut

    analysis = AnalysisResult.model_construct(
        duration=10, full_text="", scenes=[SceneCut(index=0, start=0, end=5, summary="A man sands a wooden shelf")]
    )
    monkeypatch.setattr(llm, "generate_json", lambda *a, **k: {"template": "Satisfying Flow"})
    assert choose_template(analysis, style="Documentary", log=lambda _m: None).name == "Satisfying Flow"

    def broken(*_a, **_k):
        raise RuntimeError("no model")

    monkeypatch.setattr(llm, "generate_json", broken)
    assert choose_template(analysis, style="Explainer", log=lambda _m: None).name == "Clean Tutorial"


def test_painted_part_gets_the_detail_of_its_surroundings_but_a_plain_wall_stays_plain() -> None:
    from studio import old_captions

    rng = np.random.default_rng(0)
    crop = np.zeros((800, 800, 3), np.uint8)
    crop[:, :400] = np.clip(rng.normal(100, 22, (800, 400, 3)), 0, 255)  # Like grass.
    crop[:, 400:] = (200, 60, 60)  # A plain wall in another colour.
    hole = np.zeros((800, 800), np.uint8)
    hole[330:470, 200:600] = 255
    patch = old_captions._patch(hole)
    paint = crop.astype(np.float32)
    paint[330:470, 200:400] = 100
    before = paint[patch].copy()
    after = old_captions._with_texture(before, crop, hole, patch, old_captions._donors(hole[None], 100), 12)
    whole = paint.copy()
    whole[patch] = after
    assert whole[350:450, 230:360].std() > 14
    assert np.abs(whole[350:450, 500:580] - (200, 60, 60)).max() < 3
