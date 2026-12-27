from studio.vram import SequentialVramManager


def test_only_one_model_is_resident_at_a_time() -> None:
    manager = SequentialVramManager(budget_mb=6144)
    live: list[str] = []

    def loader(name: str):
        def _load():
            live.append(name)
            assert manager.current in {None, name}
            return {"name": name}

        return _load

    with manager.occupy("whisper", loader("whisper")):
        assert manager.current == "whisper"
        assert live == ["whisper"]
    assert manager.current is None

    with manager.occupy("ollama:qwen2.5vl:3b", loader("vision")):
        assert manager.current == "ollama:qwen2.5vl:3b"
    assert manager.current is None

    with manager.occupy("kokoro", loader("kokoro")):
        assert manager.current == "kokoro"
    assert manager.current is None
    assert manager.history.count("loaded:whisper") == 1
    assert any(item.startswith("released:") for item in manager.history)


def test_release_clears_holder_even_after_manual_load() -> None:
    manager = SequentialVramManager()
    with manager.occupy("demucs", lambda: object()):
        assert manager.current == "demucs"
        manager.release()
        assert manager.current is None
