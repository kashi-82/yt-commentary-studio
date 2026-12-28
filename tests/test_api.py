from fastapi.testclient import TestClient

from studio.main import app


client = TestClient(app)


def test_index_serves_studio_ui() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "YT Commentary Studio" in response.text
    assert "Render commentary export" in response.text
    assert "Top Realistic Only" in response.text
    assert "🔥 Ultra-Realistic · ⭐ Top Pick" in response.text
    assert 'id="voiceSearch"' in response.text
    assert 'id="previewAudio"' in response.text
    assert 'id="updateBtn"' in response.text
    assert "Check / Update" in response.text
    assert 'data-gender="male"' in response.text
    assert 'data-gender="female"' in response.text
    assert "Script &amp; EDL" in response.text
    assert "Voice &amp; Master" in response.text
    assert "Edit &amp; Export" in response.text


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
