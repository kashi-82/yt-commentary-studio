"""In-app git update helpers for the local Windows studio."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from studio.config import settings

ROOT = settings.root


def _run(args: list[str], *, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def current_revision() -> dict[str, str]:
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip() or "unknown"
    commit = _run(["git", "rev-parse", "--short", "HEAD"]).stdout.strip() or "unknown"
    full = _run(["git", "rev-parse", "HEAD"]).stdout.strip() or ""
    return {"branch": branch, "commit": commit, "full_commit": full}


def update_status(*, fetch: bool = True) -> dict[str, Any]:
    info = current_revision()
    fetched = False
    behind = 0
    remote_commit = info["commit"]
    error = None
    if fetch:
        fetch_result = _run(["git", "fetch", "--quiet"], timeout=90)
        fetched = fetch_result.returncode == 0
        if not fetched:
            error = (fetch_result.stderr or fetch_result.stdout or "git fetch failed").strip()[-400:]
    upstream = _run(["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
    if upstream.returncode == 0:
        count = _run(["git", "rev-list", "--count", "HEAD..@{u}"])
        if count.returncode == 0:
            try:
                behind = int((count.stdout or "0").strip() or 0)
            except ValueError:
                behind = 0
        remote = _run(["git", "rev-parse", "--short", "@{u}"])
        if remote.returncode == 0:
            remote_commit = remote.stdout.strip() or remote_commit
    return {
        **info,
        "behind": behind,
        "update_available": behind > 0,
        "remote_commit": remote_commit,
        "fetched": fetched,
        "error": error,
    }


def requirements_changed(before_commit: str) -> bool:
    if not before_commit:
        return False
    diff = _run(["git", "diff", "--name-only", f"{before_commit}..HEAD"])
    names = {line.strip() for line in (diff.stdout or "").splitlines()}
    return bool(names & {"requirements.txt", "requirements-ml.txt"})


def install_requirements() -> dict[str, Any]:
    python = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    executable = str(python if python.exists() else Path(sys.executable))
    results = []
    for req in ("requirements.txt", "requirements-ml.txt"):
        path = ROOT / req
        if not path.exists():
            continue
        proc = _run([executable, "-m", "pip", "install", "-r", str(path)], timeout=600)
        results.append(
            {
                "file": req,
                "ok": proc.returncode == 0,
                "detail": (proc.stderr or proc.stdout or "")[-500:],
            }
        )
    return {"python": executable, "results": results, "ok": all(item["ok"] for item in results) if results else True}


def apply_update() -> dict[str, Any]:
    before = current_revision()
    pull = _run(["git", "pull", "--ff-only"], timeout=120)
    after = current_revision()
    changed = before["full_commit"] != after["full_commit"]
    pip_result = None
    if pull.returncode == 0 and changed and requirements_changed(before["full_commit"]):
        pip_result = install_requirements()
    return {
        "ok": pull.returncode == 0,
        "updated": changed and pull.returncode == 0,
        "before": before,
        "after": after,
        "pip": pip_result,
        "restart_required": changed and pull.returncode == 0,
        "detail": (pull.stderr or pull.stdout or "").strip()[-800:],
    }
