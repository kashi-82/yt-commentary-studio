"""In-app git update helpers for the local Windows studio."""

from __future__ import annotations

import os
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
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        stdin=subprocess.DEVNULL,
        # A check in the background must never open a sign-in window.
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"},
    )


def current_revision() -> dict[str, str]:
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip() or "unknown"
    commit = _run(["git", "rev-parse", "--short", "HEAD"]).stdout.strip() or "unknown"
    full = _run(["git", "rev-parse", "HEAD"]).stdout.strip() or ""
    return {"branch": branch, "commit": commit, "full_commit": full}


# The version this process runs. The folder can move ahead of it while the studio is open.
RUNNING = current_revision()


def changes_since(commit: str, until: str = "HEAD") -> list[str]:
    if not commit:
        return []
    log = _run(["git", "log", "--no-merges", "--format=%s", "-n", "20", f"{commit}..{until}"])
    return [line for line in log.stdout.splitlines() if line] if log.returncode == 0 else []


def update_status(*, fetch: bool = True) -> dict[str, Any]:
    """An update is either newer code already in this folder or commits waiting at the remote."""
    info = current_revision()
    fetched = False
    behind = 0
    remote_commit = info["commit"]
    error = None
    has_upstream = _run(["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"]).returncode == 0
    if fetch and has_upstream:
        fetch_result = _run(["git", "fetch", "--quiet"], timeout=90)
        fetched = fetch_result.returncode == 0
        if not fetched:
            error = (fetch_result.stderr or fetch_result.stdout or "git fetch failed").strip()[-400:]
    if has_upstream:
        count = _run(["git", "rev-list", "--count", "HEAD..@{u}"])
        behind = int(count.stdout.strip() or 0) if count.returncode == 0 else 0
        remote = _run(["git", "rev-parse", "--short", "@{u}"])
        remote_commit = remote.stdout.strip() or remote_commit
    on_disk = bool(info["full_commit"]) and info["full_commit"] != RUNNING["full_commit"]
    return {
        **info,
        "running_commit": RUNNING["commit"],
        "behind": behind,
        "update_available": behind > 0 or on_disk,
        "changes": changes_since(RUNNING["full_commit"], "@{u}" if behind else "HEAD"),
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
    pull = None
    if update_status(fetch=True)["behind"]:
        pull = _run(["git", "pull", "--ff-only"], timeout=120)
        if pull.returncode:
            return {"ok": False, "restart_required": False, "detail": (pull.stderr or pull.stdout).strip()[-800:]}
    after = current_revision()
    changed = after["full_commit"] != RUNNING["full_commit"]
    pip_result = None
    if changed and requirements_changed(RUNNING["full_commit"]):
        pip_result = install_requirements()
    from studio.link_import import upgrade_downloader

    downloader = upgrade_downloader()
    return {
        "ok": True,
        "updated": changed,
        "before": RUNNING,
        "after": after,
        "pip": pip_result,
        "downloader": downloader,
        "restart_required": changed,
        "detail": pull.stdout.strip()[-800:] if pull else "",
    }
