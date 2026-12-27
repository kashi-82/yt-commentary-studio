from fastapi.testclient import TestClient

from studio.main import app


client = TestClient(app)


def test_index_serves_studio_ui() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "YT Commentary Studio" in response.text
    assert "Render commentary export" in response.text


def test_health_and_catalog() -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["ffmpeg"] is True
    assert "encoder" in body
    catalog = client.get("/api/catalog").json()
    codes = {item["code"] for item in catalog["languages"]}
    assert {"en", "ur", "hi", "ar", "de"} <= codes
    assert catalog["voices"]["ur"][0]["engine"] == "edge"


def test_missing_job_is_404() -> None:
    assert client.get("/api/jobs/does-not-exist").status_code == 404
