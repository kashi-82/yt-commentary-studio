"""Readable project folders, destination choice, and upload metadata."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from studio.config import settings
from studio.main import app
from studio.projects import assign_project, folder_name, safe_title, work_dir
from studio.schemas import JobOptions, ScriptPackage
from studio.upload_meta import fallback_metadata, write_metadata

client = TestClient(app)


def test_folder_names_are_safe_for_windows() -> None:
    assert safe_title('A: title? with / slash') == "A title with slash"
    assert safe_title("CON") == "video"
    assert " " in folder_name(1_704_067_200, "My clip")
    assert ":" not in folder_name(1_704_067_200, "My clip")


def test_project_folder_is_unique_and_holds_work(studio_dirs: Path) -> None:
    first = assign_project("aaa111", "Same title", 1_704_067_200)
    second = assign_project("bbb222", "Same title", 1_704_067_200)
    assert first != second
    assert first.parent == settings.export_dir
    assert (first / "work").is_dir()
    (studio_dirs / "jobs_dir" / "aaa111.json").write_text(json.dumps({"project_dir": str(first)}), encoding="utf-8")
    assert work_dir("aaa111") == first / "work"


def test_destination_setting_is_remembered(studio_dirs: Path, tmp_path: Path) -> None:
    chosen = tmp_path / "My Projects"
    saved = client.put("/api/system/export-settings", json={"export_root": str(chosen)})
    assert saved.status_code == 200
    assert Path(saved.json()["export_root"]) == chosen
    assert client.get("/api/system/export-settings").json()["export_root"] == str(chosen)
    bad = client.put("/api/system/export-settings", json={"export_root": "relative-folder"})
    assert bad.status_code == 400


def test_upload_metadata_files_and_limits(tmp_path: Path) -> None:
    package = ScriptPackage(
        language="en",
        style="Explainer",
        hook="The glass pool is not what it seems.",
        script="The glass pool is not what it seems. People stand under the water.",
        title="Why the glass pool looks empty",
        description="A short explanation of the glass pool illusion.",
        tags=["pool", "illusion"],
    )
    data = fallback_metadata(package, "both")
    assert data["shorts"]["hashtags"][0].lower() == "#shorts"
    assert 5 <= len(data["shorts"]["hashtags"]) <= 15
    assert len(data["long"]["title"]) < 100
    assert 3 <= len(data["long"]["hashtags"]) <= 5
    assert "," in data["long"]["tags"]
    write_metadata(tmp_path, package, "both", data)
    assert (tmp_path / "Shorts - caption.txt").read_text(encoding="utf-8").strip()
    assert "Title:" in (tmp_path / "Long - title & description.txt").read_text(encoding="utf-8")
    saved = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert saved["upload"]["shorts"]["caption"]


def test_old_export_path_still_serves(studio_dirs: Path) -> None:
    folder = settings.export_dir / "oldjob" / "en"
    folder.mkdir(parents=True)
    (folder / "script.txt").write_text("old", encoding="utf-8")
    response = client.get("/media/oldjob/en/script.txt")
    assert response.status_code == 200
    assert response.text == "old"


def test_open_folder_reports_the_project_path(studio_dirs: Path) -> None:
    from studio.jobs import store

    source = settings.upload_dir / "one" / "a.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"v" * 20)
    job = store.create(source, "Holiday clip.mp4", JobOptions(languages=["en"]), job_id="folder1")
    assert job.project_dir
    assert Path(job.project_dir).name.endswith("Holiday clip.mp4") or "Holiday clip" in Path(job.project_dir).name
    opened = client.post("/api/jobs/folder1/open-folder")
    assert opened.status_code == 200
    assert opened.json()["path"] == job.project_dir
    for _ in range(80):
        if store.get("folder1").status not in {"queued", "running"}:
            break
        time.sleep(0.05)
