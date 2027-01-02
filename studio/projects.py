"""One readable folder per project, under a destination the owner can choose."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from studio.checkpoint import save_studio_settings, studio_settings
from studio.config import settings

WINDOWS_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def safe_title(name: str, limit: int = 60) -> str:
    """A Windows-safe folder piece. Spaces stay, because the owner's paths use them."""
    text = WINDOWS_BAD.sub(" ", name or "")
    text = re.sub(r"\s+", " ", text).strip(" .")
    text = text[:limit].rstrip(" .")
    if not text or text.upper() in RESERVED:
        text = "video"
    return text


def folder_name(created_at: float, title: str) -> str:
    day = datetime.fromtimestamp(created_at or 0).strftime("%Y-%m-%d")
    return f"{day} - {safe_title(title)}"


def destination_root(override: str = "") -> Path:
    chosen = (override or "").strip() or str(studio_settings().get("export_root") or "").strip()
    root = Path(chosen) if chosen else settings.export_dir
    if not root.is_absolute():
        raise ValueError("Choose a full folder path.")
    return root


def validate_destination(path: str) -> Path:
    root = destination_root(path)
    if root.exists() and not root.is_dir():
        raise ValueError("That path is a file, not a folder.")
    root.mkdir(parents=True, exist_ok=True)
    probe = root / ".studio-write-check"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink(missing_ok=True)
    return root


def remember_destination(path: str) -> Path:
    root = validate_destination(path)
    save_studio_settings(export_root=str(root))
    return root


def unique_folder(base: Path, name: str, job_id: str) -> Path:
    candidate = base / name
    if not candidate.exists():
        return candidate
    marked = base / f"{name} ({job_id[:6]})"
    if not marked.exists():
        return marked
    index = 2
    while True:
        extra = base / f"{name} ({job_id[:6]}-{index})"
        if not extra.exists():
            return extra
        index += 1


def assign_project(job_id: str, title: str, created_at: float, override: str = "") -> Path:
    base = validate_destination(override) if override.strip() else destination_root()
    if override.strip():
        save_studio_settings(export_root=str(base))
    folder = unique_folder(base, folder_name(created_at, title), job_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "work").mkdir(parents=True, exist_ok=True)
    (folder / "project.json").write_text(
        json.dumps({"id": job_id, "title": title, "folder": str(folder)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return folder


def rename_project(folder: Path, job_id: str, title: str, created_at: float) -> Path:
    """Use the downloaded title once, before the folder fills up."""
    wanted = folder_name(created_at, title)
    if folder.name == wanted or folder.name.startswith(wanted + " ("):
        return folder
    dest = unique_folder(folder.parent, wanted, job_id)
    folder.rename(dest)
    note = dest / "project.json"
    if note.exists():
        data = json.loads(note.read_text(encoding="utf-8"))
        data["title"] = title
        data["folder"] = str(dest)
        note.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


def work_dir(job_id: str, project_dir: str = "") -> Path:
    if project_dir:
        path = Path(project_dir) / "work"
    else:
        path = _project_from_record(job_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def export_root(job_id: str, project_dir: str = "") -> Path:
    if project_dir:
        path = Path(project_dir)
    else:
        found = _record_project(job_id)
        path = found if found else settings.export_dir / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _record_project(job_id: str) -> Path | None:
    try:
        data = json.loads((settings.jobs_dir / f"{job_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    folder = str(data.get("project_dir") or "")
    return Path(folder) if folder else None


def _project_from_record(job_id: str) -> Path:
    found = _record_project(job_id)
    if found:
        return found / "work"
    return settings.jobs_dir / job_id


def open_folder(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        subprocess.Popen(["explorer", str(path)], stdin=subprocess.DEVNULL)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)], stdin=subprocess.DEVNULL)
    else:
        subprocess.Popen(["xdg-open", str(path)], stdin=subprocess.DEVNULL)


def pick_folder() -> str | None:
    """Native Windows folder dialog. Other systems type the path instead."""
    if sys.platform != "win32":
        return None
    script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$dialog = New-Object System.Windows.Forms.FolderBrowserDialog; "
        "$dialog.Description = 'Choose the folder for commentary projects'; "
        "if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $dialog.SelectedPath }"
    )
    done = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        check=False,
    )
    chosen = (done.stdout or "").strip()
    return chosen or None
