"""Open the studio like a normal app: its own window, no terminal.

The desktop shortcut runs this with pythonw. It starts the local server when needed, opens a window,
and stops the server after the window is closed and the last render has finished.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from studio.config import ROOT, settings

URL = f"http://localhost:{settings.port}"
LOG = settings.data_dir / "studio.log"
START_LIMIT = 90
BROWSERS = (
    r"Microsoft\Edge\Application\msedge.exe",
    r"Google\Chrome\Application\chrome.exe",
)


def server_up() -> bool:
    try:
        with urllib.request.urlopen(f"{URL}/api/ping", timeout=2) as response:
            return json.load(response).get("app") == settings.app_name
    except (OSError, ValueError):
        return False


def start_server() -> subprocess.Popen:
    # python.exe with a hidden console, so FFmpeg and the other tools do not flash windows of their own.
    python = Path(sys.executable).with_name("python.exe")
    with LOG.open("w", encoding="utf-8") as log:
        return subprocess.Popen(
            [str(python), "-m", "studio"],
            cwd=ROOT,
            env={**os.environ, "YTCS_APP_WINDOW": "1", "PYTHONUTF8": "1"},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def find_browser() -> Path | None:
    roots = [os.environ.get(name) for name in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    for relative in BROWSERS:
        for root in roots:
            if root and (Path(root) / relative).exists():
                return Path(root) / relative
    return None


def open_window(browser: Path) -> subprocess.Popen:
    # The waiting page goes to the studio as soon as it answers.
    waiting = (ROOT / "studio" / "static" / "starting.html").as_uri()
    target = URL if server_up() else f"{waiting}?port={settings.port}"
    return subprocess.Popen([
        str(browser),
        f"--app={target}",
        # Its own profile, so the process lives exactly as long as the window.
        f"--user-data-dir={settings.data_dir / 'window'}",
        "--window-size=1440,920",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-mode",
    ])


class WindowLock:
    """Held while a studio window is open, across processes."""

    def __init__(self) -> None:
        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.CreateMutexW.restype = ctypes.c_void_p
        self._handle = None

    def take(self) -> bool:
        handle = self._kernel.CreateMutexW(None, False, f"YTCommentaryStudio-{settings.port}")
        if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
            self._kernel.CloseHandle(ctypes.c_void_p(handle))
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        if self._handle:
            self._kernel.CloseHandle(ctypes.c_void_p(self._handle))
            self._handle = None


def ask_server_to_quit() -> int:
    request = urllib.request.Request(f"{URL}/api/system/quit", data=b"", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except OSError:
        return 0


def show_error(message: str) -> None:
    ctypes.windll.user32.MessageBoxW(None, message, settings.app_name, 0x10)


def main() -> None:
    browser = find_browser()
    lock = WindowLock()
    if not lock.take():
        # A window is already open or opening, so this one joins it.
        if browser:
            open_window(browser)
        return
    server = None if server_up() else start_server()
    window = open_window(browser) if browser else None
    limit = time.monotonic() + START_LIMIT
    while not server_up():
        if (server and server.poll() is not None) or time.monotonic() > limit:
            show_error(f"The studio could not start. The reason is at the end of this file:\n\n{LOG}")
            return
        time.sleep(0.5)
    if not window:
        webbrowser.open(URL)
        return
    window.wait()
    lock.release()
    # A render that is still running finishes first. A window opened meanwhile takes over.
    while lock.take():
        if ask_server_to_quit() != 409:
            return
        lock.release()
        time.sleep(5)


if __name__ == "__main__":
    main()
