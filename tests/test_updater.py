"""The in-app update keeps local commits and edits, then follows GitHub."""

from __future__ import annotations

import subprocess
from pathlib import Path

from studio import updater


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    remote = tmp_path / "remote.git"
    local = tmp_path / "local"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(remote), str(local)], check=True, capture_output=True)
    _git(local, "config", "user.email", "studio@example.com")
    _git(local, "config", "user.name", "Studio")
    (local / "readme.txt").write_text("one\n", encoding="utf-8")
    _git(local, "add", "readme.txt")
    _git(local, "commit", "-m", "start")
    _git(local, "branch", "-M", "roadmap-quality-and-speed")
    _git(local, "push", "-u", "origin", "roadmap-quality-and-speed")
    return local, remote


def test_diverged_update_backs_up_local_commits(tmp_path: Path, monkeypatch) -> None:
    local, remote = _repo(tmp_path)
    other = tmp_path / "other"
    subprocess.run(["git", "clone", str(remote), str(other)], check=True, capture_output=True)
    _git(other, "config", "user.email", "studio@example.com")
    _git(other, "config", "user.name", "Studio")
    _git(other, "checkout", "roadmap-quality-and-speed")
    (other / "readme.txt").write_text("github\n", encoding="utf-8")
    _git(other, "commit", "-am", "github change")
    _git(other, "push", "origin", "roadmap-quality-and-speed")

    (local / "mine.txt").write_text("pc\n", encoding="utf-8")
    _git(local, "add", "mine.txt")
    _git(local, "commit", "-m", "pc change")
    local_tip = _git(local, "rev-parse", "HEAD")

    monkeypatch.setattr(updater, "ROOT", local)
    monkeypatch.setattr(updater, "RUNNING", {"branch": "roadmap-quality-and-speed", "commit": "old", "full_commit": "old"})
    monkeypatch.setattr(updater, "install_requirements", lambda: {"ok": True, "results": []})
    monkeypatch.setattr(updater, "_refresh_models", lambda: {"ok": True})
    monkeypatch.setattr("studio.link_import.upgrade_downloader", lambda: {"ok": True, "changed": False})

    result = updater.apply_update()
    assert result["ok"]
    assert result["backup"]["branch"].startswith("local-backup-")
    assert result["backup"]["pushed"]
    assert _git(local, "rev-parse", "HEAD") == _git(local, "rev-parse", "origin/roadmap-quality-and-speed")
    assert (local / "readme.txt").read_text(encoding="utf-8") == "github\n"
    assert not (local / "mine.txt").exists()
    assert _git(local, "rev-parse", result["backup"]["branch"]) == local_tip
    assert "saved" in result["message"]


def test_unsaved_edits_are_stashed_before_update(tmp_path: Path, monkeypatch) -> None:
    local, remote = _repo(tmp_path)
    other = tmp_path / "other"
    subprocess.run(["git", "clone", str(remote), str(other)], check=True, capture_output=True)
    _git(other, "config", "user.email", "studio@example.com")
    _git(other, "config", "user.name", "Studio")
    _git(other, "checkout", "roadmap-quality-and-speed")
    (other / "readme.txt").write_text("github\n", encoding="utf-8")
    _git(other, "commit", "-am", "github change")
    _git(other, "push", "origin", "roadmap-quality-and-speed")
    (local / "readme.txt").write_text("edited\n", encoding="utf-8")

    monkeypatch.setattr(updater, "ROOT", local)
    monkeypatch.setattr(updater, "RUNNING", {"branch": "roadmap-quality-and-speed", "commit": "old", "full_commit": "old"})
    monkeypatch.setattr(updater, "install_requirements", lambda: {"ok": True, "results": []})
    monkeypatch.setattr(updater, "_refresh_models", lambda: {"ok": True})
    monkeypatch.setattr("studio.link_import.upgrade_downloader", lambda: {"ok": True, "changed": False})

    result = updater.apply_update()
    assert result["ok"] and result["backup"]["stash"].startswith("update-backup-")
    assert (local / "readme.txt").read_text(encoding="utf-8") == "github\n"
    stashes = _git(local, "stash", "list")
    assert result["backup"]["stash"] in stashes
