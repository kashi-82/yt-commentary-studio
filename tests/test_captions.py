from pathlib import Path
from typing import get_args

import pytest

from studio.captions import LOOKS, write_ass
from studio.schemas import CaptionStyle, EditCue, JobOptions, WordTiming


def test_documentary_ass_contains_dialogue(tmp_path: Path) -> None:
    words = [
        WordTiming(word="Watch", start=0.0, end=0.3),
        WordTiming(word="closely", start=0.3, end=0.7),
        WordTiming(word="now", start=0.7, end=1.0),
    ]
    cues = [
        EditCue(
            start=0.0,
            end=1.0,
            source_start=0.0,
            source_end=1.0,
            narration="Watch closely now",
            chapter="Open",
            lower_third="The hidden detail",
        )
    ]
    dest = tmp_path / "captions.ass"
    write_ass(
        dest,
        words=words,
        cues=cues,
        language="en",
        style="Documentary Clean",
        width=1920,
        height=1080,
        karaoke=False,
    )
    text = dest.read_text(encoding="utf-8")
    assert "Dialogue:" in text
    assert "Watch closely now" in text
    assert "Open" in text
    assert "Fontsize, PrimaryColour" in text
    assert ",58," in text


def test_karaoke_ass_highlights_words(tmp_path: Path) -> None:
    words = [
        WordTiming(word="Hook", start=0.0, end=0.25),
        WordTiming(word="first", start=0.25, end=0.5),
    ]
    dest = tmp_path / "karaoke.ass"
    write_ass(
        dest,
        words=words,
        cues=[],
        language="ur",
        style="Bold Word-Highlight Karaoke",
        width=1080,
        height=1920,
        karaoke=True,
    )
    text = dest.read_text(encoding="utf-8")
    assert "Noto Nastaliq Urdu" in text
    assert r"\c&H0000D7FF&" in text


def _events(tmp_path: Path, style: str, language: str, words: list[str], size=(1080, 1920)) -> tuple[str, list[str]]:
    timed = [WordTiming(word=word, start=i * 0.3, end=i * 0.3 + 0.28) for i, word in enumerate(words)]
    dest = tmp_path / "look.ass"
    write_ass(dest, words=timed, cues=[], language=language, style=style, width=size[0], height=size[1])
    text = dest.read_text(encoding="utf-8")
    return text, [line for line in text.splitlines() if line.startswith("Dialogue")]


def test_every_selectable_style_has_a_look() -> None:
    assert set(get_args(CaptionStyle)) == set(LOOKS)


@pytest.mark.parametrize("style", list(LOOKS))
@pytest.mark.parametrize("language", ["en", "ur", "hi"])
def test_styles_keep_letters_joined_and_show_every_word(tmp_path: Path, style: str, language: str) -> None:
    words = ["one", "two", "three", "four", "five"]
    text, events = _events(tmp_path, style, language, words)
    default = next(line for line in text.splitlines() if line.startswith("Style: Default")).split(",")
    if language != "en":
        assert "Noto" in default[1]
        assert float(default[13]) == 0  # Spacing would break joined scripts.
    shown = " ".join(events).lower()
    assert all(word in shown for word in words)


def test_single_word_style_shows_one_word_at_a_time(tmp_path: Path) -> None:
    _, events = _events(tmp_path, "One Word Punch", "en", ["hello", "big", "world"])
    assert [event.rsplit("}", 1)[1] for event in events] == ["HELLO", "BIG", "WORLD"]


def test_shorts_keep_their_own_caption_choice() -> None:
    old = JobOptions.model_validate({"caption_style": "Documentary Clean"})
    assert old.caption_style_shorts == "Bold Word-Highlight Karaoke"
