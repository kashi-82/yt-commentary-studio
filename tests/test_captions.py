from pathlib import Path

from studio.captions import write_ass
from studio.schemas import EditCue, WordTiming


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
