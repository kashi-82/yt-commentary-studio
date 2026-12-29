"""Download the source video of a job from a link, with yt-dlp."""

from __future__ import annotations

import ipaddress
import re
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from studio.config import settings
from studio.ffmpeg_tools import JobCancelled, raise_if_cancelled

LogFn = Callable[[str], None]
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
UPDATE_HINT = "If every link from this site fails, press Update link downloader under the links and try again."


class _Quiet:
    """yt-dlp errors reach the user through explain(), not the console."""

    def debug(self, message: str) -> None: ...
    def warning(self, message: str) -> None: ...
    def error(self, message: str) -> None: ...


class LinkError(RuntimeError):
    """The link cannot be used, in words the user can act on."""


class SiteBusy(LinkError):
    """The site limits this connection for now. The same link can work later."""


def clean_link(value: str) -> str:
    """Return a usable public web address or raise LinkError."""
    link = value.strip()
    if link and not re.match(r"[a-z][a-z0-9+.-]*:", link, re.I):
        link = f"https://{link}"
    try:
        parts = urlsplit(link)
        host = (parts.hostname or "").lower()
    except ValueError:
        host = ""
        parts = None
    if not parts or parts.scheme not in {"http", "https"} or "." not in host or re.search(r"\s", link):
        raise LinkError(f"This is not a video link: {value.strip()[:80] or 'empty'}")
    try:
        private = not ipaddress.ip_address(host).is_global
    except ValueError:
        private = host.endswith((".local", ".localhost", ".internal"))
    if private:
        raise LinkError("Links to this computer or your home network are not supported.")
    return link


def site_name(link: str) -> str:
    return (urlsplit(link).hostname or "link").removeprefix("www.").removeprefix("m.")


def download(link: str, folder: Path, log: LogFn) -> tuple[Path, str]:
    """Save the video into the folder. Returns its path and its title."""
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError

    folder.mkdir(parents=True, exist_ok=True)
    shown = {"at": 0.0}

    def progress(state: dict) -> None:
        raise_if_cancelled()
        if (state.get("downloaded_bytes") or 0) > settings.max_upload_bytes:
            raise LinkError("This video is larger than the 8 GB studio limit.")
        if state.get("status") != "downloading" or time.monotonic() - shown["at"] < 2:
            return
        shown["at"] = time.monotonic()
        done, total = state.get("downloaded_bytes") or 0, state.get("total_bytes") or state.get("total_bytes_estimate")
        log(f"Downloading: {done / total:.0%} of {total / 1e6:.0f} MB" if total else f"Downloading: {done / 1e6:.0f} MB")

    options = {
        "logger": _Quiet(),
        "outtmpl": str(folder / "source.%(ext)s"),
        # Up to 1080p on the short side, which is all the exports use.
        "format": "bestvideo*+bestaudio/best",
        "format_sort": ["res:1080", "fps", "vcodec:h264", "acodec:aac"],
        "merge_output_format": "mp4/mkv",
        "noplaylist": True,
        "extract_flat": "in_playlist",
        "playlist_items": "1-2",
        "js_runtimes": {"deno": {}, "node": {}},
        "progress_hooks": [progress],
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 30,
        "windowsfilenames": True,
        "cachedir": str(settings.cache_dir / "links"),
    }
    try:
        with YoutubeDL(options) as ydl:
            raise_if_cancelled()
            info = ydl.extract_info(link, download=False)
            if info and info.get("_type") == "playlist":
                entries = [entry for entry in info.get("entries") or [] if entry]
                if len(entries) != 1:
                    raise LinkError("This link opens a list of videos. Paste the link of one video.")
                target = entries[0].get("webpage_url") or entries[0].get("url")
                info = entries[0] if entries[0].get("formats") else ydl.extract_info(target, download=False)
            if not info:
                raise LinkError("No video was found at this link.")
            if info.get("is_live") or info.get("live_status") == "is_upcoming":
                raise LinkError("This is a live stream. Use the link after the stream has ended.")
            raise_if_cancelled()
            ydl.process_ie_result(info, download=True)
    except (LinkError, JobCancelled):
        raise
    except DownloadError as exc:
        raise_if_cancelled()
        kind = SiteBusy if is_busy(str(exc)) or is_offline(str(exc)) else LinkError
        raise kind(explain(str(exc), link)) from exc
    files = [path for path in folder.glob("source.*") if path.suffix.lower() in VIDEO_TYPES]
    if not files:
        raise LinkError("This link has no video that the studio can use.")
    title = " ".join(str(info.get("title") or "").split())[:120]
    return max(files, key=lambda path: path.stat().st_size), title or site_name(link)


def is_busy(message: str) -> bool:
    low = message.lower()
    return "not a bot" in low or "429" in low


def is_offline(message: str) -> bool:
    """The PC had no internet for a moment, for example right after it woke up."""
    return any(word in message.lower() for word in ("getaddrinfo", "timed out", "failed to resolve", "connection reset"))


def explain(message: str, link: str) -> str:
    """Turn a yt-dlp error into one the user can act on."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", message).removeprefix("ERROR:").strip()
    low = text.lower()
    site = site_name(link)
    if "drm" in low:
        return f"{site} protects this video, so it cannot be downloaded."
    if is_busy(text):
        return f"{site} is limiting downloads from this internet connection right now. Try again later, or import the file."
    if "ip address is blocked" in low:
        return f"{site} does not allow this video on this internet connection. Try another link, or import the file."
    if "impersonat" in low:
        return f"{site} does not allow automatic downloads. Import the file instead."
    if any(word in low for word in ("log in", "login", "sign in", "private", "cookies", "registered users")):
        return f"{site} only shows this video to signed-in people. Use a public link, or import the file."
    if "unsupported url" in low:
        return f"No video was found at this {site} link. Copy the link of the video itself."
    if any(word in low for word in ("unavailable", "removed", "404", "not available", "does not exist")):
        return f"This video is not available on {site}. It may be deleted or blocked in your country."
    if any(word in low for word in ("getaddrinfo", "timed out", "connection", "resolve")):
        return f"Could not reach {site}. Check the internet connection."
    return f"The download from {site} failed: {text.splitlines()[0][:200] if text else 'unknown error'}. {UPDATE_HINT}"
