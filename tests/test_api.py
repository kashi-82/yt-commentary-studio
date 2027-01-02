from fastapi.testclient import TestClient

from studio.main import app


client = TestClient(app)


def test_index_serves_studio_ui() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "YT Commentary Studio" in response.text
    assert "Render video" in response.text
    assert 'id="topOnly"' in response.text
    assert "captionLooks" in response.text and "studio.css?v=" in response.text
    assert 'id="voiceSearch"' in response.text
    assert 'id="previewAudio"' in response.text
    assert 'id="updateBtn"' in response.text
    assert "Check for updates" in response.text
    assert 'id="replaceOld"' in response.text
    assert 'id="checkSource"' in response.text
    assert 'id="autoResume"' in response.text
    assert 'id="exportRoot"' in response.text
    assert 'id="browseExport"' in response.text
    assert "Remove the old layout and text" in response.text
    assert 'id="stripTemplate"' not in response.text
    assert 'data-gender="male"' in response.text
    assert 'data-gender="female"' in response.text
    for stage in ("analysis", "commentary", "voice", "render"):
        assert f'data-stage="{stage}"' in response.text


def test_health_and_catalog() -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["ffmpeg"] is True
    assert "encoder" in body
    catalog = client.get("/api/catalog").json()
    codes = {item["code"] for item in catalog["languages"]}
    isos = {item["iso"] for item in catalog["languages"]}
    assert {"en-US", "ur-PK", "hi-IN", "ar-SA", "de-DE", "tr-TR", "ja-JP"} <= codes
    assert {"en", "ur", "hi", "ar", "de"} <= isos
    assert catalog["counts"]["languages"] >= 100
    assert catalog["counts"]["voices"] >= 300
    assert catalog["counts"]["kokoro"] == 54
    assert catalog["voices"]["ur-PK"][0]["engine"] == "edge"
    assert catalog["voices"]["en-US"][0]["tier"] == "ultra"
    assert catalog["voices"]["en-US"][0]["badge"] == "🔥"


def test_voices_endpoint_includes_tiers_and_sorts_premium_first() -> None:
    payload = client.get("/api/voices").json()
    voices = payload["voices"]
    assert len(voices) == payload["counts"]["voices"]
    assert all("tier" in item and "badge" in item and "display_label" in item for item in voices)
    ranks = [{"ultra": 0, "recommended": 1, "standard": 2}[item["tier"]] for item in voices]
    assert ranks == sorted(ranks)
    assert voices[0]["tier"] == "ultra"
    assert voices[0]["badge"] == "🔥"
    labels = {item["voice"]: item for item in voices}
    andrew = labels["en-US-AndrewMultilingualNeural"]
    assert andrew["tier"] == "ultra"
    assert andrew["badge"] == "🔥"
    assert andrew["display_label"].startswith("🔥 Andrew Multilingual")
    asad = labels["ur-PK-AsadNeural"]
    assert asad["tier"] == "recommended"
    assert asad["badge"] == "⭐"
    assert "Highly Realistic" in asad["display_label"]
    heart = labels["af_heart"]
    assert heart["tier"] == "ultra"
    assert heart["badge"] == "🔥"
    top = client.get("/api/voices", params={"top": True}).json()["voices"]
    assert top
    assert all(item["tier"] in {"ultra", "recommended"} for item in top)
    assert all(item["badge"] in {"🔥", "⭐"} for item in top)
    assert all(item["gender"] in {"male", "female"} for item in voices)
    males = client.get("/api/voices", params={"gender": "male", "language": "en-US", "top": True}).json()["voices"]
    females = client.get("/api/voices", params={"gender": "female"}).json()["voices"]
    assert males and all(item["gender"] == "male" for item in males)
    assert females and all(item["gender"] == "female" for item in females)
    assert all(item["tier"] in {"ultra", "recommended"} for item in males)


def test_catalog_search_for_additional_languages() -> None:
    for query, locale in (
        ("turkish", "tr-TR"),
        ("japanese", "ja-JP"),
        ("indonesian", "id-ID"),
        ("russian", "ru-RU"),
        ("arabic", "ar-SA"),
        ("urdu", "ur-PK"),
    ):
        result = client.get("/api/catalog", params={"q": query}).json()
        codes = {item["code"] for item in result["languages"]}
        assert locale in codes
        assert result["voices"][locale]


def test_preview_requires_voice_and_returns_audio(monkeypatch, tmp_path) -> None:
    missing = client.post("/api/preview", json={"language": "en-US"})
    assert missing.status_code == 422

    def fake_synthesize(self, text, dest, **kwargs):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"RIFF....WAVEfmt ")
        return None

    monkeypatch.setattr("studio.main.TTSRouter.synthesize", fake_synthesize)
    response = client.post(
        "/api/preview",
        json={"language": "ur-PK", "voice_id": "edge:ur-PK-AsadNeural"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/")
    assert response.content


def test_missing_job_is_404() -> None:
    assert client.get("/api/jobs/does-not-exist").status_code == 404


def test_update_status_reports_branch_and_commit() -> None:
    health = client.get("/api/health").json()
    assert health["revision"]["branch"]
    assert health["revision"]["commit"]
    status = client.get("/api/system/update-status").json()
    assert status["branch"] == health["revision"]["branch"]
    assert "behind" in status
    assert "update_available" in status


def test_caption_preview_is_a_video_for_each_shape() -> None:
    names = [item["name"] for item in client.get("/api/caption-styles").json()["styles"]]
    assert len(names) >= 9
    for shape in ("shorts", "long", "card"):
        response = client.get("/api/caption-preview", params={"style": names[-1], "shape": shape, "language": "ur-PK"})
        assert response.status_code == 200
        assert response.content[4:8] == b"ftyp"
    assert client.get("/api/caption-preview", params={"style": "Nope"}).status_code == 422
    assert client.get("/api/caption-preview", params={"style": names[0], "color": "red"}).status_code == 422


def test_job_needs_a_file_or_a_usable_link() -> None:
    for link in ("", "not a link", "http://127.0.0.1:8000/x", "http://192.168.1.5/a.mp4", "file:///c:/x.mp4", "http://localhost/x"):
        assert client.post("/api/jobs", data={"link": link}).status_code == 400
    both = client.post("/api/jobs", data={"link": "https://youtu.be/x"}, files={"video": ("a.mp4", b"x")})
    assert both.status_code == 400


def test_quit_only_works_for_the_app_window(monkeypatch) -> None:
    monkeypatch.delenv("YTCS_APP_WINDOW", raising=False)
    assert client.post("/api/system/quit").status_code == 403
    assert client.get("/api/ping").json()["app"] == "YT Commentary Studio"


def test_new_code_in_the_folder_shows_as_an_update(monkeypatch) -> None:
    from studio import updater

    assert updater.update_status(fetch=False)["running_commit"] == updater.RUNNING["commit"]
    parent = updater._run(["git", "rev-parse", "HEAD~1"]).stdout.strip()
    if not parent:
        return
    monkeypatch.setitem(updater.RUNNING, "full_commit", parent)
    status = client.get("/api/system/update-status", params={"fetch": False}).json()
    assert status["update_available"] and status["changes"]
