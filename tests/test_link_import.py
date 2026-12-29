from __future__ import annotations

from pathlib import Path

import pytest

from studio import link_import
from studio.link_import import (
    LinkError,
    clean_link,
    download_youtube,
    format_quality,
    normalize_youtube_url,
    quality_accepted,
)


@pytest.mark.parametrize(
    ("raw", "video_id"),
    [
        ("https://youtube.com/shorts/ObpcnTd2gOs", "ObpcnTd2gOs"),
        ("https://www.youtube.com/shorts/ObpcnTd2gOs?si=abc123", "ObpcnTd2gOs"),
        ("https://youtu.be/ObpcnTd2gOs?si=track", "ObpcnTd2gOs"),
        ("https://www.youtube.com/watch?v=ObpcnTd2gOs&si=xyz&feature=share", "ObpcnTd2gOs"),
        ("https://m.youtube.com/watch?v=ObpcnTd2gOs&si=1", "ObpcnTd2gOs"),
        ("https://music.youtube.com/watch?v=ObpcnTd2gOs&si=playlist", "ObpcnTd2gOs"),
        ("youtube.com/embed/ObpcnTd2gOs", "ObpcnTd2gOs"),
        ("https://www.youtube.com/live/ObpcnTd2gOs?si=live", "ObpcnTd2gOs"),
    ],
)
def test_youtube_urls_normalize_to_one_watch_link(raw: str, video_id: str) -> None:
    assert normalize_youtube_url(raw if "://" in raw else f"https://{raw}") == f"https://www.youtube.com/watch?v={video_id}"
    assert clean_link(raw) == f"https://www.youtube.com/watch?v={video_id}"


def test_non_youtube_links_stay_unchanged() -> None:
    assert clean_link(" www.tiktok.com/@a/video/1 ") == "https://www.tiktok.com/@a/video/1"


def test_quality_selection_keeps_the_best_picture_and_rejects_low_client_results() -> None:
    formats = [
        {"vcodec": "none", "acodec": "mp4a", "height": 0},
        {"vcodec": "avc1", "height": 360, "width": 640},
        {"vcodec": "vp9", "height": 1080, "width": 1920, "fps": 60},
        {"vcodec": "avc1", "height": 720, "width": 1280, "fps": 30},
    ]
    best_height, best_short = format_quality(formats)
    assert best_height == 1080 and best_short == 1080
    assert quality_accepted(1080, 1080, best_height, best_short)
    assert not quality_accepted(360, 360, best_height, best_short)
    assert not quality_accepted(720, 720, best_height, best_short)
    assert quality_accepted(480, 480, 480, 480)
    short_formats = [{"vcodec": "avc1", "height": 1920, "width": 1080}]
    short_height, short_side = format_quality(short_formats)
    assert short_height == 1920 and short_side == 1080
    assert quality_accepted(1920, 1080, short_height, short_side)
    assert not quality_accepted(640, 360, short_height, short_side)
    assert link_import.quality_ready_to_stop(1920, 1080, 0, 0, 1920, 1080)
    assert link_import.quality_ready_to_stop(1080, 1080, 0, 0)
    assert not link_import.quality_ready_to_stop(360, 360, 0, 0, 360, 360)


def test_js_runtime_finds_windows_node_when_it_is_not_on_path(monkeypatch, tmp_path: Path) -> None:
    node = tmp_path / "node.exe"
    node.write_text("", encoding="utf-8")
    monkeypatch.setattr(link_import.shutil, "which", lambda _name: None)
    monkeypatch.setattr(link_import, "_windows_runtime_candidates", lambda name: [node] if name == "node" else [])
    assert link_import.find_js_runtime("node") == str(node)
    assert link_import.js_runtimes()["node"]["path"] == str(node)


def _fake_file(folder: Path, name: str = "source.mp4") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b"fake-video")
    return path


def _isolate_youtube_download(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(link_import.settings, "data_dir", tmp_path)
    monkeypatch.setattr(link_import, "BACKOFF_SECONDS", 0)
    monkeypatch.setattr(link_import, "cookie_browsers", lambda: [])
    monkeypatch.setattr(link_import, "link_settings", lambda: {"cookie_browser": "off"})
    monkeypatch.setattr(link_import, "js_runtimes", lambda: {"node": {"path": "node"}})
    monkeypatch.setattr(link_import, "ejs_available", lambda: True)
    monkeypatch.setattr(link_import, "_ensure_mp4", lambda path, log: path)


def _info(height: int, width: int, title: str = "Short") -> dict:
    return {
        "title": title,
        "formats": [{"vcodec": "avc1", "height": height, "width": width}],
        "height": height,
        "width": width,
    }


def test_youtube_fallback_skips_a_low_res_client_and_keeps_the_best(monkeypatch, tmp_path: Path) -> None:
    _isolate_youtube_download(monkeypatch, tmp_path)
    monkeypatch.setattr(link_import, "YOUTUBE_CLIENTS", (None, "web_embedded", "tv"))
    probes: list[str] = []
    downloads: list[str] = []
    sizes: dict[str, tuple[int, int, int]] = {}

    def fake_probe(link, folder, log, *, client, browser, progress):
        label = client or "default"
        probes.append(label)
        if label == "default":
            raise link_import_download_error("Sign in to confirm you're not a bot")
        if label == "web_embedded":
            return _info(360, 640)
        return {
            "title": "Short",
            "formats": [
                {"vcodec": "avc1", "height": 360, "width": 640},
                {"vcodec": "vp9", "height": 1080, "width": 1920, "fps": 60},
            ],
            "height": 1080,
            "width": 1920,
        }

    def fake_download(link, folder, log, *, client, browser, progress, info=None):
        label = client or "default"
        downloads.append(label)
        path = _fake_file(folder)
        sizes[str(path)] = (1920, 1080, 1080) if label == "tv" else (640, 360, 360)
        return info or _info(1080, 1920), path

    def fake_quality(path: Path) -> tuple[int, int, int]:
        if str(path) in sizes:
            return sizes[str(path)]
        return (1920, 1080, 1080) if downloads and downloads[-1] == "tv" else (640, 360, 360)

    monkeypatch.setattr(link_import, "_youtube_probe", fake_probe)
    monkeypatch.setattr(link_import, "_youtube_download", fake_download)
    monkeypatch.setattr(link_import, "file_quality", fake_quality)

    logs: list[str] = []
    path, title = download_youtube("https://www.youtube.com/watch?v=ObpcnTd2gOs", tmp_path, logs.append)
    assert title == "Short"
    assert path.exists()
    assert probes == ["default", "web_embedded", "tv"]
    assert downloads == ["tv"]
    assert any("1080" in line and "tv" in line for line in logs)
    assert any("360" in line for line in logs)


def link_import_download_error(message: str):
    from yt_dlp.utils import DownloadError

    return DownloadError(message)


def test_youtube_failure_lists_every_attempt(monkeypatch, tmp_path: Path) -> None:
    _isolate_youtube_download(monkeypatch, tmp_path)
    monkeypatch.setattr(link_import, "YOUTUBE_CLIENTS", (None, "web_embedded"))
    downloads: list[str] = []

    def always_blocked(link, folder, log, *, client, browser, progress):
        raise link_import_download_error("HTTP Error 429: Sign in to confirm you're not a bot")

    def no_download(link, folder, log, *, client, browser, progress, info=None):
        downloads.append(client or "default")
        raise AssertionError("blocked clients must not download")

    monkeypatch.setattr(link_import, "_youtube_probe", always_blocked)
    monkeypatch.setattr(link_import, "_youtube_download", no_download)
    with pytest.raises(LinkError) as caught:
        download_youtube("https://www.youtube.com/watch?v=ObpcnTd2gOs", tmp_path, lambda _line: None)
    message = str(caught.value)
    assert "default (blocked)" in message
    assert "web_embedded (blocked)" in message
    assert "limiting downloads" in message
    assert "browser cookies (turned off)" in message
    assert "Use a file from this PC" in message
    assert downloads == []


def test_cookies_are_tried_only_after_cookie_less_attempts(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(link_import.settings, "data_dir", tmp_path)
    monkeypatch.setattr(link_import, "BACKOFF_SECONDS", 0)
    monkeypatch.setattr(link_import, "YOUTUBE_CLIENTS", (None,))
    monkeypatch.setattr(link_import, "COOKIE_CLIENTS", (None,))
    monkeypatch.setattr(link_import, "cookie_browsers", lambda: ["edge"])
    monkeypatch.setattr(link_import, "link_settings", lambda: {"cookie_browser": "auto"})
    monkeypatch.setattr(link_import, "_ensure_mp4", lambda path, log: path)
    probes: list[tuple[str | None, str | None]] = []
    downloads: list[tuple[str | None, str | None]] = []

    def fake_probe(link, folder, log, *, client, browser, progress):
        probes.append((client, browser))
        if not browser:
            raise link_import_download_error("HTTP Error 429")
        return _info(1080, 1920, "Clip")

    def fake_download(link, folder, log, *, client, browser, progress, info=None):
        downloads.append((client, browser))
        path = _fake_file(folder)
        return info or _info(1080, 1920, "Clip"), path

    monkeypatch.setattr(link_import, "_youtube_probe", fake_probe)
    monkeypatch.setattr(link_import, "_youtube_download", fake_download)
    monkeypatch.setattr(link_import, "file_quality", lambda _path: (1920, 1080, 1080))
    path, title = download_youtube("https://www.youtube.com/watch?v=ObpcnTd2gOs", tmp_path, lambda _line: None)
    assert title == "Clip" and path.exists()
    assert probes == [(None, None), (None, "edge")]
    assert downloads == [(None, "edge")]


def test_youtube_stops_after_the_first_accepted_result(monkeypatch, tmp_path: Path) -> None:
    _isolate_youtube_download(monkeypatch, tmp_path)
    monkeypatch.setattr(link_import, "YOUTUBE_CLIENTS", (None, "web_embedded", "tv", "ios_producer"))
    probes: list[str] = []
    downloads: list[str] = []

    def fake_probe(link, folder, log, *, client, browser, progress):
        label = client or "default"
        probes.append(label)
        if label == "default":
            raise link_import_download_error("Sign in to confirm you're not a bot")
        return _info(1920, 1080)

    def fake_download(link, folder, log, *, client, browser, progress, info=None):
        downloads.append(client or "default")
        return info or _info(1920, 1080), _fake_file(folder)

    monkeypatch.setattr(link_import, "_youtube_probe", fake_probe)
    monkeypatch.setattr(link_import, "_youtube_download", fake_download)
    monkeypatch.setattr(link_import, "file_quality", lambda _path: (1080, 1920, 1080))
    logs: list[str] = []
    path, title = download_youtube("https://www.youtube.com/watch?v=TxFsSFkgdLg", tmp_path, logs.append)
    assert title == "Short" and path.exists()
    assert probes == ["default", "web_embedded"]
    assert downloads == ["web_embedded"]
    assert "tv" not in probes and "ios_producer" not in probes
    assert any("web_embedded" in line and "1080x1920" in line for line in logs)


def test_remembered_youtube_client_is_tried_first(monkeypatch, tmp_path: Path) -> None:
    _isolate_youtube_download(monkeypatch, tmp_path)
    monkeypatch.setattr(link_import, "YOUTUBE_CLIENTS", (None, "web_embedded", "tv"))
    link_import.remember_youtube_client("web_embedded")
    assert link_import.youtube_client_order()[0] == "web_embedded"
    probes: list[str] = []
    downloads: list[str] = []

    def fake_probe(link, folder, log, *, client, browser, progress):
        probes.append(client or "default")
        return _info(1920, 1080)

    def fake_download(link, folder, log, *, client, browser, progress, info=None):
        downloads.append(client or "default")
        return info or _info(1920, 1080), _fake_file(folder)

    monkeypatch.setattr(link_import, "_youtube_probe", fake_probe)
    monkeypatch.setattr(link_import, "_youtube_download", fake_download)
    monkeypatch.setattr(link_import, "file_quality", lambda _path: (1080, 1920, 1080))
    path, title = download_youtube("https://www.youtube.com/watch?v=TxFsSFkgdLg", tmp_path, lambda _line: None)
    assert title == "Short" and path.exists()
    assert probes == ["web_embedded"]
    assert downloads == ["web_embedded"]
    saved = link_import._read_settings_file()
    assert saved["last_youtube_client"] == "web_embedded"


def test_youtube_does_not_download_twice_after_full_quality(monkeypatch, tmp_path: Path) -> None:
    _isolate_youtube_download(monkeypatch, tmp_path)
    monkeypatch.setattr(
        link_import,
        "YOUTUBE_CLIENTS",
        (None, "web_embedded", "tv", "mweb", "ios", "web", "android", "ios_producer"),
    )
    probes: list[str] = []
    downloads: list[str] = []

    def fake_probe(link, folder, log, *, client, browser, progress):
        label = client or "default"
        probes.append(label)
        if label == "default":
            raise link_import_download_error("Sign in to confirm you're not a bot")
        if label in {"web_embedded", "ios_producer"}:
            return _info(1920, 1080)
        raise link_import_download_error("Requested format is not available")

    def fake_download(link, folder, log, *, client, browser, progress, info=None):
        downloads.append(client or "default")
        return info or _info(1920, 1080), _fake_file(folder)

    monkeypatch.setattr(link_import, "_youtube_probe", fake_probe)
    monkeypatch.setattr(link_import, "_youtube_download", fake_download)
    monkeypatch.setattr(link_import, "file_quality", lambda _path: (1080, 1920, 1080))
    path, _title = download_youtube("https://www.youtube.com/watch?v=TxFsSFkgdLg", tmp_path, lambda _line: None)
    assert path.exists()
    assert downloads == ["web_embedded"]
    assert probes == ["default", "web_embedded"]
    assert "ios_producer" not in downloads


def test_saving_cookie_choice_keeps_the_remembered_client(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(link_import.settings, "data_dir", tmp_path)
    link_import.remember_youtube_client("web_embedded")
    link_import.save_link_settings("off")
    saved = link_import._read_settings_file()
    assert saved["cookie_browser"] == "off"
    assert saved["last_youtube_client"] == "web_embedded"
    assert link_import.link_settings() == {"cookie_browser": "off"}


def test_daily_downloader_check_runs_at_most_once_a_day(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(link_import.settings, "data_dir", tmp_path)
    calls = {"n": 0}

    def fake_latest(package: str) -> str:
        calls["n"] += 1
        return "2026.12.12" if package == "yt-dlp" else "0.9.0"

    monkeypatch.setattr(link_import, "latest_pypi_version", fake_latest)
    monkeypatch.setattr(link_import, "_installed_version", lambda package: "2026.12.12" if package == "yt-dlp" else "0.9.0")
    first = link_import.maybe_update_downloader()
    second = link_import.maybe_update_downloader()
    assert first["checked"] is True and first["updated"] is False
    assert second["skipped"] is True
    assert calls["n"] == 2


def test_link_settings_endpoint_round_trip(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from studio.main import app

    monkeypatch.setattr(link_import.settings, "data_dir", tmp_path)
    client = TestClient(app)
    saved = client.put("/api/system/link-settings", json={"cookie_browser": "off"})
    assert saved.status_code == 200
    assert saved.json()["cookie_browser"] == "off"
    assert client.get("/api/system/link-settings").json()["cookie_browser"] == "off"
    assert client.put("/api/system/link-settings", json={"cookie_browser": "safari"}).status_code == 400
    page = client.get("/").text
    assert 'id="cookieBrowser"' in page
