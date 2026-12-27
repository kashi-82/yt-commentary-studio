from pathlib import Path

from studio.tts.router import TTSRouter
from studio.voices import default_voice_id, parse_voice_id


def test_urdu_defaults_to_edge_neural() -> None:
    engine, voice = parse_voice_id(default_voice_id("ur"))
    assert engine == "edge"
    assert voice.startswith("ur-PK-")


def test_router_resolves_extra_catalog_languages() -> None:
    router = TTSRouter()
    for language, prefix in (
        ("tr-TR", "tr-TR-"),
        ("ja-JP", "ja-JP-"),
        ("id-ID", "id-ID-"),
        ("ru-RU", "ru-RU-"),
        ("ar-SA", "ar-SA-"),
        ("ur-PK", "ur-PK-"),
    ):
        engine, voice = router.resolve(language, default_voice_id(language), allow_fallback=True)
        assert engine.name in {"kokoro", "edge", "fallback"}
        if engine.name == "edge":
            assert voice.startswith(prefix)


def test_router_uses_fallback_when_neural_engines_are_forced_off(tmp_path: Path, monkeypatch) -> None:
    router = TTSRouter()
    monkeypatch.setattr(router.kokoro, "available", lambda: False)
    monkeypatch.setattr(router.edge, "available", lambda: False)
    dest = tmp_path / "line.wav"
    result = router.synthesize(
        "This is a fallback narration line.",
        dest,
        language="en",
        voice_id="kokoro:af_heart",
        allow_fallback=True,
    )
    assert dest.exists()
    assert result.engine == "fallback"
    assert result.duration > 0.4
    assert result.words
    assert result.words[0].start == 0.0


def test_clone_engine_stays_disabled_in_phase_one() -> None:
    router = TTSRouter()
    assert router.clone.available() is False
