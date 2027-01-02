"""The real footage is found inside somebody else's layout, and put in the studio's own frame."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from studio import footage, frames
from studio.old_captions import Band, Line, headline_bands
from studio.templates import TEMPLATES, overlay, plain_title


def _scenes(count: int, height: int, width: int) -> np.ndarray:
    dice = np.random.default_rng(3)
    shots = []
    for _ in range(count):
        rough = dice.integers(20, 235, (height // 24 + 2, width // 24 + 2, 3), np.uint8)
        fine = dice.normal(0, 14, (height, width, 3))
        shots.append(np.clip(cv2.resize(rough, (width, height), interpolation=cv2.INTER_CUBIC) + fine, 0, 255))
    return np.stack(shots).astype(np.uint8)


def _layout(kind: str, scenes: np.ndarray, top: int, left: int, size: tuple[int, int]) -> np.ndarray:
    count, h, w, _ = scenes.shape
    out = np.zeros((count, *size, 3), np.uint8)
    for index, scene in enumerate(scenes):
        if kind == "blur":
            out[index] = cv2.GaussianBlur(cv2.resize(scene, size[::-1]), (0, 0), 14)
        elif kind == "white":
            out[index] = 250
        cv2.putText(out[index], "SOMEBODY ELSE", (60, 70), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 200, 255), 3)
        cv2.putText(out[index], f"part {index}", (150, size[0] - 60), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 200, 255), 3)
        out[index, top : top + h, left : left + w] = scene
    return out


@pytest.mark.parametrize("kind", ["black", "white", "blur"])
@pytest.mark.parametrize("left", [0, 40])
def test_the_footage_is_found_in_a_layout(kind: str, left: int) -> None:
    stack = _layout(kind, _scenes(14, 500, 540 - 2 * left), 210, left, (960, 540))
    found = footage.find_window(stack)
    assert np.abs(np.array(found) - (left, 210, 540 - left, 710)).max() <= 2


def test_footage_without_a_layout_stays_whole() -> None:
    assert footage.find_window(_scenes(14, 960, 540)) == (0, 0, 540, 960)
    # A still camera: only a small part moves, and there are straight lines in the scene.
    room = _scenes(1, 960, 540)[0]
    room[600:] = room[600:] // 3
    still = np.stack([room] * 14)
    for index, frame in enumerate(still):
        frame[640:760, 30 * index : 30 * index + 100] = 255
    assert footage.find_window(still) == (0, 0, 540, 960)


def test_words_are_cut_away_only_when_enough_is_left() -> None:
    low, middle = Band(0.70, 0.75, 0.2, 0.8, 0.05), Band(0.47, 0.52, 0.2, 0.8, 0.05)
    even = np.ones(100)
    start, end = footage.clear_part([low], even, tall=True)
    assert start == 0 and 0.66 < end < 0.70
    assert footage.clear_part([middle], even, tall=True) is None
    action = np.concatenate([np.zeros(70), np.ones(30)])
    assert footage.clear_part([low], action, tall=True) is None


def test_the_cut_keeps_every_pixel(tmp_path: Path) -> None:
    source = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 24, (270, 480))
    for frame in _layout("black", _scenes(30, 250, 270), 106, 0, (480, 270)):
        writer.write(frame)
    writer.release()
    cut = footage.Cut(0, 106, 270, 250, layout=True)
    footage.write_cut(source, tmp_path / "out.mp4", cut)
    before, after = cv2.VideoCapture(str(source)), cv2.VideoCapture(str(tmp_path / "out.mp4"))
    for _ in range(30):
        one, two = before.read()[1][106:356], after.read()[1]
        assert two.shape == one.shape and np.abs(one.astype(int) - two).mean() < 2.5
    assert not after.read()[0]


def test_a_still_headline_is_found_but_not_the_name_of_the_maker() -> None:
    dice = np.random.default_rng(0)
    pictures = [dice.integers(0, 255, (960, 540, 3), np.uint8) for _ in range(12)]
    headline, name = Line(0.25, 0.68, 0.75, 0.71, "That random seller"), Line(0.3, 0.9, 0.7, 0.93, "@maker")
    found = headline_bands([[headline, name]] * 12, pictures)
    assert len(found) == 1 and abs(found[0].top - 0.68) < 0.01
    assert not headline_bands([[headline]] * 12, [pictures[0]] * 12)  # A sign in a scene that stands still.


@pytest.mark.parametrize("name", list(frames.DESIGNS))
@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (360, 640)])
def test_every_design_has_room_for_picture_headline_and_captions(name: str, size: tuple[int, int]) -> None:
    width, height = size
    for shape in (0.5625, 0.8, 1.0, 1.33, 1.78):
        layout = frames.plan_layout(frames.DESIGNS[name], width, height, shape)
        x, y, w, h = layout.pane
        assert x >= 0 and x + w <= width and y > layout.headline[0] and y + h < height
        assert not (w % 2 or h % 2)
        assert layout.inside or (y + h) / height < layout.captions < 0.96
    front = frames.draw_front(name, layout, back="#102030", accent="#ffcc00", turn=1)
    assert front.size == size


def test_the_headline_is_ours_and_stays() -> None:
    template = TEMPLATES["Viral Punch"]
    layout = frames.plan_layout(frames.DESIGNS[template.design], 1080, 1920, 1.0)
    styles, events = overlay(template, title="He tried food for the first time 😱 #shorts", language="en-US", width=1080,
                             height=1920, duration=20, color="#ffe600", frame=layout)
    line = next(item for item in events if ",Title," in item)
    assert "0:00:20.00" in line and "#" not in line.split("}", 1)[1] and "😱" not in line
    assert plain_title("Best film 🔥 #movie #shorts") == "Best film"


@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080)])
@pytest.mark.parametrize("language", ["en-US", "ur-PK"])
def test_the_frame_is_rendered_around_the_footage(tmp_path: Path, size: tuple[int, int], language: str) -> None:
    from studio.captions import write_ass
    from studio.editor import render_format
    from studio.ffmpeg_tools import run_ffmpeg, video_stream
    from studio.schemas import WordTiming
    from studio.template_preview import SOFTWARE

    width, height = size
    run_ffmpeg(["-f", "lavfi", "-i", "color=0x00c000:s=540x540:r=30:d=1", "-pix_fmt", "yuv420p", str(tmp_path / "v.mp4")])
    run_ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "1", str(tmp_path / "a.wav")])
    template = TEMPLATES["Night Cinema"]
    layout = frames.plan_layout(frames.DESIGNS[template.design], width, height, 1.0)
    styles, events = overlay(template, title="یہ آدمی درد محسوس نہیں کرتا، مگر کیوں؟" if language == "ur-PK" else "The secret", language=language, width=width,
                             height=height, duration=1, color="#ffb347", frame=layout)
    ass = write_ass(tmp_path / "c.ass", words=[WordTiming(word="one", start=0, end=1)], cues=[], language=language,
                    style=template.captions_shorts, width=width, height=height, under=layout.under,
                    extra_styles=styles, extra_events=events)
    back, second = template.tones
    parts = frames.save_parts(tmp_path, template.design, layout, back=back, second=second, accent="#ffb347", turn=1)
    made = render_format(tmp_path / "v.mp4", tmp_path / "a.wav", ass, tmp_path / "out.mp4", width=width, height=height, fps=30,
                         mode="shorts", encoder=SOFTWARE, grade=template.grade, frame=(layout, *parts))
    stream = video_stream(made)
    assert (stream["width"], stream["height"]) == size and 0.8 < float(stream["duration"]) < 1.3
    capture = cv2.VideoCapture(str(made))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 15)
    picture = capture.read()[1]
    cv2.imwrite(str(tmp_path / "seen.jpg"), picture)
    x, y, w, h = layout.pane
    inside, above = picture[y + 20 : y + h - 20, x + 20 : x + w - 20].reshape(-1, 3), picture[: y - 60]
    assert inside.mean(axis=0)[1] > inside.mean(axis=0)[2] + 60  # The green footage.
    assert above.max() > 170  # The headline.
    below = picture[layout.under :]
    assert below.max() > 200  # The caption.
