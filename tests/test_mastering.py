from pathlib import Path

from studio.ffmpeg_tools import media_duration
from studio.mastering import master_voice, mix_commentary
from studio.tts.fallback_engine import FallbackEngine


def test_master_voice_writes_broadcast_wav(tmp_path: Path) -> None:
    raw = tmp_path / "raw.wav"
    synth = FallbackEngine().synthesize(
        "Studio mastering should keep this line intelligible and punchy.",
        raw,
        language="en",
        voice="fallback",
    )
    mastered = tmp_path / "master.wav"
    path, words, duration = master_voice(raw, mastered, words=synth.words)
    assert path.exists()
    assert duration > 0.3
    assert words
    assert words[-1].end <= duration + 0.05


def test_mix_commentary_ducks_ambient(tmp_path: Path, synthetic_video: Path) -> None:
    from studio.ffmpeg_tools import extract_wav

    raw = tmp_path / "raw.wav"
    FallbackEngine().synthesize("Mix this voice over the original bed.", raw, language="en", voice="fallback")
    mastered = tmp_path / "master.wav"
    master_voice(raw, mastered)
    ambient = tmp_path / "ambient.wav"
    extract_wav(synthetic_video, ambient, sample_rate=48000, mono=True)
    mixed = tmp_path / "mix.wav"
    mix_commentary(mastered, mixed, ambient=ambient, duck=True)
    assert mixed.exists()
    assert media_duration(mixed) > 0.3
