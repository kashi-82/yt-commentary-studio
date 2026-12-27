from studio.hardware import detect_encoder, ffmpeg_available, probe_nvenc, system_report


def test_ffmpeg_is_available() -> None:
    assert ffmpeg_available()


def test_encoder_falls_back_when_nvenc_cannot_open() -> None:
    detect_encoder.cache_clear()
    ok, reason = probe_nvenc()
    choice = detect_encoder()
    if ok:
        assert choice.video_codec == "h264_nvenc"
        assert choice.hardware is True
    else:
        assert choice.video_codec == "libx264"
        assert choice.hardware is False
        assert "libx264" in choice.reason or "NVENC" in choice.reason
        assert reason


def test_system_report_includes_encoder_and_vram_budget() -> None:
    report = system_report()
    assert report["ffmpeg"] is True
    assert "encoder" in report
    assert report["vram_budget_mb"] == 6144
    assert report["target_gpu"].startswith("NVIDIA GeForce GTX 1660 SUPER")
