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


def _target_ref() -> str:
    """GitHub is the source of truth. Fall back to the branch's own upstream."""
    branch = current_revision()["branch"]
    remote = f"origin/{branch}" if branch and branch != "HEAD" else "origin/roadmap-quality-and-speed"
    if _run(["git", "rev-parse", "--verify", remote]).returncode == 0:
        return remote
    if _run(["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"]).returncode == 0:
        return "@{u}"
    return remote


def update_status(*, fetch: bool = True) -> dict[str, Any]:
    """An update is either newer code already in this folder or commits waiting at the remote."""
    info = current_revision()
    fetched = False
    behind = 0
    ahead = 0
    remote_commit = info["commit"]
    error = None
    target = _target_ref()
    has_target = _run(["git", "rev-parse", "--verify", target]).returncode == 0
    if fetch and _run(["git", "remote", "get-url", "origin"]).returncode == 0:
        fetch_result = _run(["git", "fetch", "--quiet", "origin"], timeout=90)
        fetched = fetch_result.returncode == 0
        if not fetched:
            error = (fetch_result.stderr or fetch_result.stdout or "git fetch failed").strip()[-400:]
        target = _target_ref()
        has_target = _run(["git", "rev-parse", "--verify", target]).returncode == 0
    if has_target:
        count = _run(["git", "rev-list", "--count", f"HEAD..{target}"])
        behind = int(count.stdout.strip() or 0) if count.returncode == 0 else 0
        ahead_count = _run(["git", "rev-list", "--count", f"{target}..HEAD"])
        ahead = int(ahead_count.stdout.strip() or 0) if ahead_count.returncode == 0 else 0
        remote = _run(["git", "rev-parse", "--short", target])
        remote_commit = remote.stdout.strip() or remote_commit
    dirty = bool(_run(["git", "status", "--porcelain"]).stdout.strip())
    on_disk = bool(info["full_commit"]) and info["full_commit"] != RUNNING["full_commit"]
    return {
        **info,
        "running_commit": RUNNING["commit"],
        "behind": behind,
        "ahead": ahead,
        "diverged": ahead > 0 and behind > 0,
        "dirty": dirty,
        "update_available": behind > 0 or on_disk or ahead > 0,
        "changes": changes_since(RUNNING["full_commit"], target if behind else "HEAD"),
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


def _stamp() -> str:
    from datetime import datetime

    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _backup_local_work() -> dict[str, Any]:
    """Keep unpushed commits and unsaved edits before the folder moves to GitHub."""
    stamp = _stamp()
    note: dict[str, Any] = {"branch": "", "pushed": False, "stash": "", "detail": ""}
    dirty = bool(_run(["git", "status", "--porcelain"]).stdout.strip())
    if dirty:
        stash = f"update-backup-{stamp}"
        saved = _run(["git", "stash", "push", "-u", "-m", stash], timeout=120)
        if saved.returncode:
            return {**note, "ok": False, "detail": (saved.stderr or saved.stdout or "could not save local edits").strip()[-400:]}
        note["stash"] = stash
    target = _target_ref()
    ahead = _run(["git", "rev-list", "--count", f"{target}..HEAD"])
    local_commits = int(ahead.stdout.strip() or 0) if ahead.returncode == 0 else 0
    if local_commits:
        branch = f"local-backup-{stamp}"
        made = _run(["git", "branch", branch, "HEAD"])
        if made.returncode:
            return {**note, "ok": False, "detail": (made.stderr or made.stdout or "could not save local commits").strip()[-400:]}
        note["branch"] = branch
        pushed = _run(["git", "push", "origin", f"refs/heads/{branch}:refs/heads/{branch}"], timeout=120)
        note["pushed"] = pushed.returncode == 0
        if not note["pushed"]:
            note["detail"] = (pushed.stderr or pushed.stdout or "the backup branch stayed on this PC").strip()[-300:]
    note["ok"] = True
    return note


def apply_update() -> dict[str, Any]:
    status = update_status(fetch=True)
    target = _target_ref()
    backup = None
    moved = None
    message = ""
    if status["ahead"] or status["dirty"]:
        backup = _backup_local_work()
        if not backup.get("ok"):
            return {"ok": False, "restart_required": False, "detail": backup.get("detail") or "Local work could not be saved."}
        branch = current_revision()["branch"]
        if branch == "HEAD" or not branch:
            branch = "roadmap-quality-and-speed"
        moved = _run(["git", "checkout", "-B", branch, target], timeout=60)
        if moved.returncode:
            return {"ok": False, "restart_required": False, "detail": (moved.stderr or moved.stdout).strip()[-800:]}
        parts = ["This folder had local work, so it was saved before the GitHub update."]
        if backup.get("branch"):
            where = "and pushed to GitHub" if backup.get("pushed") else "on this PC"
            parts.append(f"Local commits are on branch {backup['branch']} {where}.")
        if backup.get("stash"):
            parts.append(f"Unsaved edits are in git stash {backup['stash']}.")
        message = " ".join(parts)
    elif status["behind"]:
        moved = _run(["git", "merge", "--ff-only", target], timeout=120)
        if moved.returncode:
            return {"ok": False, "restart_required": False, "detail": (moved.stderr or moved.stdout).strip()[-800:]}
    after = current_revision()
    changed = after["full_commit"] != RUNNING["full_commit"]
    pip_result = None
    models = None
    if changed:
        # Always install, so a folder that missed an earlier requirements change still gets the packages.
        pip_result = install_requirements()
        models = _refresh_models()
    from studio.link_import import upgrade_downloader

    downloader = upgrade_downloader()
    return {
        "ok": True,
        "updated": changed,
        "before": RUNNING,
        "after": after,
        "pip": pip_result,
        "models": models,
        "downloader": downloader,
        "backup": backup,
        "restart_required": changed,
        "message": message,
        "detail": (moved.stdout.strip()[-800:] if moved else "") or message,
    }


def _refresh_models() -> dict[str, Any]:
    """Kokoro weights are small and skipped when they are already there. The Story pack is not pulled unasked."""
    script = ROOT / "scripts" / "download_models.py"
    if not script.exists():
        return {"ok": True, "skipped": True}
    python = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    executable = str(python if python.exists() else Path(sys.executable))
    proc = _run([executable, str(script)], timeout=600)
    return {"ok": proc.returncode == 0, "detail": (proc.stderr or proc.stdout or "")[-400:]}
