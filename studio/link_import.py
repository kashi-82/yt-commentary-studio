"""Download the source video of a job from a link, with yt-dlp."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlsplit

from studio.config import settings
from studio.ffmpeg_tools import JobCancelled, raise_if_cancelled, video_stream, which_ffmpeg

LogFn = Callable[[str], None]
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
UPDATE_HINT = "If every link from this site fails, press Update link downloader under the links and try again."
YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
VIDEO_ID = re.compile(r"^[0-9A-Za-z_-]{11}$")
# Cookie-less clients, in the order the studio tries them. None means yt-dlp's own default clients.
YOUTUBE_CLIENTS: tuple[str | None, ...] = (
    None,
    "web_embedded",
    "tv",
    "mweb",
    "android_vr",
    "ios",
    "web",
    "android",
    "web_safari",
    "tv_downgraded",
    "tv_samsung",
    "visionos",
    "ios_producer",
)
COOKIE_CLIENTS: tuple[str | None, ...] = (None, "web_embedded", "web", "mweb", "tv")
COOKIE_CHOICES = ("auto", "off", "chrome", "edge", "firefox")
BACKOFF_SECONDS = 0
SETTINGS_NAME = "link_settings.json"
LAST_CLIENT_KEY = "last_youtube_client"
DEFAULT_CLIENT_NAME = "default"
FULL_SHORT_SIDE = 1080
PROBE_SOCKET_TIMEOUT = 5
DOWNLOAD_SOCKET_TIMEOUT = 15
CONCURRENT_FRAGMENTS = 8


class _Quiet:
    """yt-dlp errors reach the user through explain(), not the console."""

    def debug(self, message: str) -> None: ...
    def warning(self, message: str) -> None: ...
    def error(self, message: str) -> None: ...


class LinkError(RuntimeError):
    """The link cannot be used, in words the user can act on."""


class SiteBusy(LinkError):
    """The site limits this connection for now. The same link can work later."""


def settings_path() -> Path:
    return settings.data_dir / SETTINGS_NAME


def _read_settings_file() -> dict:
    path = settings_path()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _write_settings_file(payload: dict) -> None:
    settings.ensure_dirs()
    settings_path().write_text(json.dumps(payload, indent=2), encoding="utf-8")


def link_settings() -> dict[str, str]:
    raw = _read_settings_file()
    choice = str(raw.get("cookie_browser") or "auto")
    if choice not in COOKIE_CHOICES:
        choice = "auto"
    return {"cookie_browser": choice}


def save_link_settings(cookie_browser: str) -> dict[str, str]:
    choice = (cookie_browser or "auto").strip().lower()
    if choice not in COOKIE_CHOICES:
        raise LinkError("Choose auto, off, chrome, edge, or firefox for YouTube cookies.")
    payload = _read_settings_file()
    payload["cookie_browser"] = choice
    _write_settings_file(payload)
    return {"cookie_browser": choice}


def _client_store_name(client: str | None) -> str:
    return client or DEFAULT_CLIENT_NAME


def remembered_youtube_client() -> tuple[bool, str | None]:
    """Return (found, client). client is None when the remembered choice is yt-dlp's default."""
    raw = _read_settings_file().get(LAST_CLIENT_KEY)
    if raw is None or raw == "":
        return False, None
    name = str(raw)
    if name == DEFAULT_CLIENT_NAME:
        return True, None
    known = {item for item in YOUTUBE_CLIENTS if item} | {item for item in COOKIE_CLIENTS if item}
    if name in known:
        return True, name
    return False, None


def remember_youtube_client(client: str | None) -> None:
    payload = _read_settings_file()
    payload.setdefault("cookie_browser", link_settings()["cookie_browser"])
    payload[LAST_CLIENT_KEY] = _client_store_name(client)
    _write_settings_file(payload)


def youtube_client_order() -> tuple[str | None, ...]:
    """Cookie-less clients, with the last working client first."""
    found, remembered = remembered_youtube_client()
    if not found:
        return YOUTUBE_CLIENTS
    ordered = [remembered]
    for client in YOUTUBE_CLIENTS:
        if client != remembered:
            ordered.append(client)
    return tuple(ordered)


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
    if is_youtube_host(host) and youtube_video_id(link):
        return normalize_youtube_url(link)
    return link


def site_name(link: str) -> str:
    return (urlsplit(link).hostname or "link").removeprefix("www.").removeprefix("m.")


def is_youtube_host(host: str) -> bool:
    host = (host or "").lower().removeprefix("www.")
    return host in {item.removeprefix("www.") for item in YOUTUBE_HOSTS} or host.endswith(".youtube.com")


def youtube_video_id(link: str) -> str | None:
    parts = urlsplit(link)
    host = (parts.hostname or "").lower()
    if not is_youtube_host(host):
        return None
    path = parts.path or ""
    query = parse_qs(parts.query)
    if host.removeprefix("www.") == "youtu.be":
        candidate = path.strip("/").split("/")[0]
        return candidate if VIDEO_ID.match(candidate) else None
    if query.get("v"):
        candidate = query["v"][0]
        return candidate if VIDEO_ID.match(candidate) else None
    pieces = [piece for piece in path.split("/") if piece]
    if len(pieces) >= 2 and pieces[0] in {"shorts", "embed", "live", "v", "e"}:
        candidate = pieces[1]
        return candidate if VIDEO_ID.match(candidate) else None
    return None


def normalize_youtube_url(link: str) -> str:
    """Turn Shorts, youtu.be, embed, music, and tracking links into one watch URL."""
    video_id = youtube_video_id(link)
    if not video_id:
        raise LinkError("No video was found at this youtube.com link. Copy the link of the video itself.")
    return f"https://www.youtube.com/watch?v={video_id}"


def _windows_runtime_candidates(name: str) -> list[Path]:
    home = Path.home()
    local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    program = Path(os.environ.get("ProgramFiles") or r"C:\Program Files")
    program_x86 = Path(os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)")
    exe = f"{name}.exe"
    if name == "node":
        return [
            program / "nodejs" / exe,
            program_x86 / "nodejs" / exe,
            local / "Programs" / "nodejs" / exe,
            local / "nodejs" / exe,
        ]
    if name == "deno":
        return [home / ".deno" / "bin" / exe, local / "deno" / "bin" / exe, program / "deno" / exe]
    if name == "bun":
        return [home / ".bun" / "bin" / exe, local / "bun" / "bin" / exe]
    return []


def find_js_runtime(name: str) -> str | None:
    """Find node, deno, or bun on PATH and in the usual Windows install folders."""
    found = shutil.which(name)
    if found:
        return found
    for candidate in _windows_runtime_candidates(name):
        if candidate.is_file():
            return str(candidate)
    return None


def js_runtimes() -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    for name in ("node", "deno", "bun"):
        path = find_js_runtime(name)
        if path:
            found[name] = {"path": path}
    return found


def ejs_available() -> bool:
    try:
        import yt_dlp_ejs  # noqa: F401
    except ImportError:
        return False
    return True


def browser_profile_dirs() -> dict[str, list[Path]]:
    home = Path.home()
    local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    roaming = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming")
    if sys.platform == "win32":
        return {
            "chrome": [local / "Google" / "Chrome" / "User Data"],
            "edge": [local / "Microsoft" / "Edge" / "User Data"],
            "firefox": [roaming / "Mozilla" / "Firefox" / "Profiles"],
        }
    if sys.platform == "darwin":
        support = home / "Library" / "Application Support"
        return {
            "chrome": [support / "Google" / "Chrome"],
            "edge": [support / "Microsoft Edge"],
            "firefox": [support / "Firefox" / "Profiles"],
        }
    return {
        "chrome": [home / ".config" / "google-chrome", home / ".config" / "chromium"],
        "edge": [home / ".config" / "microsoft-edge"],
        "firefox": [home / ".mozilla" / "firefox"],
    }


def _profile_ready(folder: Path) -> bool:
    if not folder.exists():
        return False
    markers = ("Default", "Profile 1", "Profiles", "cookies.sqlite", "Local State")
    return any((folder / marker).exists() for marker in markers) or any(folder.glob("*/cookies.sqlite"))


def installed_browsers() -> list[str]:
    found = []
    for name, folders in browser_profile_dirs().items():
        if any(_profile_ready(folder) for folder in folders):
            found.append(name)
    return found


def cookie_browsers() -> list[str]:
    choice = link_settings()["cookie_browser"]
    if choice == "off":
        return []
    installed = installed_browsers()
    if choice == "auto":
        return installed
    return [choice] if choice in COOKIE_CHOICES[2:] else []


def format_quality(formats: list[dict] | None, info: dict | None = None) -> tuple[int, int]:
    """Best offered height and short side from a yt-dlp format list."""
    best_height = int((info or {}).get("height") or 0)
    best_short = 0
    width = int((info or {}).get("width") or 0)
    height = int((info or {}).get("height") or 0)
    if width and height:
        best_short = min(width, height)
    for item in formats or []:
        if str(item.get("vcodec") or "none") == "none":
            continue
        item_h = int(item.get("height") or 0)
        item_w = int(item.get("width") or 0)
        best_height = max(best_height, item_h)
        if item_w and item_h:
            best_short = max(best_short, min(item_w, item_h))
        elif item_h:
            best_short = max(best_short, item_h)
    return best_height, best_short


def file_quality(path: Path) -> tuple[int, int, int]:
    stream = video_stream(path)
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    return width, height, min(width, height) if width and height else height


def quality_accepted(file_height: int, file_short: int, best_height: int, best_short: int) -> bool:
    """Keep a download only when it matches the best picture the video offers."""
    if file_height <= 0 and file_short <= 0:
        return False
    if best_height and file_height and file_height < best_height:
        return False
    if best_short >= 720 and file_short and file_short < 720:
        return False
    if best_short and file_short and file_short < best_short:
        return False
    return True


def quality_ready_to_stop(
    height: int,
    short: int,
    best_height: int,
    best_short: int,
    listed_height: int = 0,
    listed_short: int = 0,
) -> bool:
    """True when this picture is good enough to stop trying more clients."""
    got_height = height or listed_height
    got_short = short or listed_short or got_height
    if got_height <= 0 and got_short <= 0:
        return False
    compare_height = best_height or listed_height
    compare_short = best_short or listed_short
    if compare_height or compare_short:
        if not quality_accepted(got_height, got_short, compare_height, compare_short):
            return False
        if best_height or best_short:
            # Known best from earlier probes: stop only when this result is full quality
            # or it already matches a best that is itself below 1080 after the chain ends.
            if got_short >= FULL_SHORT_SIDE or got_height >= FULL_SHORT_SIDE:
                return True
            return False
    if got_short >= FULL_SHORT_SIDE or got_height >= FULL_SHORT_SIDE:
        return True
    listed_max_height = listed_height
    listed_max_short = listed_short or listed_height
    if listed_max_height and got_height >= listed_max_height and (
        listed_max_short >= FULL_SHORT_SIDE or listed_max_height >= FULL_SHORT_SIDE
    ):
        return True
    return False


def _clear_sources(folder: Path) -> None:
    for path in folder.glob("source.*"):
        path.unlink(missing_ok=True)


def _source_file(folder: Path) -> Path | None:
    files = [path for path in folder.glob("source.*") if path.suffix.lower() in VIDEO_TYPES]
    return max(files, key=lambda path: path.stat().st_size) if files else None


def _ensure_mp4(path: Path, log: LogFn) -> Path:
    if path.suffix.lower() == ".mp4":
        return path
    dest = path.with_suffix(".mp4")
    command = [which_ffmpeg(), "-y", "-i", str(path), "-c", "copy", "-movflags", "+faststart", str(dest)]
    done = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if done.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
        path.unlink(missing_ok=True)
        log("Remuxed the download to MP4 without re-encoding.")
        return dest
    return path


def _base_options(folder: Path, progress: Callable[[dict], None]) -> dict:
    runtimes = js_runtimes()
    options = {
        "logger": _Quiet(),
        "outtmpl": str(folder / "source.%(ext)s"),
        "format": "bv*+ba/b",
        "format_sort": ["res", "fps", "vcodec:h264", "acodec:m4a", "acodec:aac"],
        "merge_output_format": "mp4",
        "noplaylist": True,
        "extract_flat": "in_playlist",
        "playlist_items": "1-2",
        "js_runtimes": runtimes or {"deno": {}, "node": {}},
        "progress_hooks": [progress],
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 3,
        "fragment_retries": 5,
        "extractor_retries": 2,
        "socket_timeout": DOWNLOAD_SOCKET_TIMEOUT,
        "windowsfilenames": True,
        "cachedir": str(settings.cache_dir / "links"),
        "overwrites": True,
        "sleep_interval_requests": 0,
        "concurrent_fragment_downloads": CONCURRENT_FRAGMENTS,
    }
    aria2 = shutil.which("aria2c")
    if aria2:
        options["external_downloader"] = aria2
        options["external_downloader_args"] = {"aria2c": ["-x", "8", "-s", "8", "-k", "1M"]}
    if not ejs_available():
        options["remote_components"] = {"ejs:github"}
    return options


def _progress_hook(log: LogFn) -> Callable[[dict], None]:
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

    return progress


def _client_label(client: str | None, browser: str | None = None) -> str:
    name = client or "default"
    return f"{name} + {browser} cookies" if browser else name


def _resolve_info(ydl, link: str) -> dict:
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
    return info


def _extract_once(link: str, folder: Path, options: dict) -> tuple[dict, Path]:
    from yt_dlp import YoutubeDL

    _clear_sources(folder)
    with YoutubeDL(options) as ydl:
        info = _resolve_info(ydl, link)
        raise_if_cancelled()
        ydl.process_ie_result(info, download=True)
    path = _source_file(folder)
    if not path:
        raise LinkError("This link has no video that the studio can use.")
    return info, path


def _youtube_options(
    folder: Path,
    progress: Callable[[dict], None],
    *,
    client: str | None,
    browser: str | None,
    probing: bool,
) -> dict:
    options = _base_options(folder, progress)
    if probing:
        options["skip_download"] = True
        options["socket_timeout"] = PROBE_SOCKET_TIMEOUT
        options["retries"] = 1
        options["fragment_retries"] = 1
        options["extractor_retries"] = 1
        options.pop("external_downloader", None)
        options.pop("external_downloader_args", None)
    if client:
        options["extractor_args"] = {"youtube": {"player_client": [client]}}
    if browser:
        options["cookiesfrombrowser"] = (browser,)
    return options


def _youtube_probe(
    link: str,
    folder: Path,
    log: LogFn,
    *,
    client: str | None,
    browser: str | None,
    progress: Callable[[dict], None],
) -> dict:
    from yt_dlp import YoutubeDL

    options = _youtube_options(folder, progress, client=client, browser=browser, probing=True)
    with YoutubeDL(options) as ydl:
        return _resolve_info(ydl, link)


def _youtube_download(
    link: str,
    folder: Path,
    log: LogFn,
    *,
    client: str | None,
    browser: str | None,
    progress: Callable[[dict], None],
    info: dict | None = None,
) -> tuple[dict, Path]:
    from yt_dlp import YoutubeDL

    options = _youtube_options(folder, progress, client=client, browser=browser, probing=False)
    _clear_sources(folder)
    with YoutubeDL(options) as ydl:
        resolved = info if info and info.get("formats") else _resolve_info(ydl, link)
        if resolved.get("is_live") or resolved.get("live_status") == "is_upcoming":
            raise LinkError("This is a live stream. Use the link after the stream has ended.")
        raise_if_cancelled()
        ydl.process_ie_result(resolved, download=True)
    path = _source_file(folder)
    if not path:
        raise LinkError("This link has no video that the studio can use.")
    return resolved, path


def _youtube_attempt(
    link: str,
    folder: Path,
    log: LogFn,
    *,
    client: str | None,
    browser: str | None,
    progress: Callable[[dict], None],
) -> tuple[dict, Path]:
    return _youtube_download(link, folder, log, client=client, browser=browser, progress=progress)


def _sleep_backoff() -> None:
    if BACKOFF_SECONDS > 0:
        time.sleep(BACKOFF_SECONDS)


def download_youtube(link: str, folder: Path, log: LogFn) -> tuple[Path, str]:
    from yt_dlp.utils import DownloadError

    folder.mkdir(parents=True, exist_ok=True)
    progress = _progress_hook(log)
    runtimes = js_runtimes()
    if runtimes:
        log("JavaScript runtime: " + ", ".join(f"{name} ({item['path']})" for name, item in runtimes.items()))
    else:
        log("No Node, Deno, or Bun runtime was found. YouTube downloads may fail until one is installed.")
    log("EJS helper scripts: " + ("ready" if ejs_available() else "missing, will try the remote helper"))

    attempts: list[str] = []
    best_height = 0
    best_short = 0
    last_error = ""
    saw_busy = False
    title = site_name(link)
    held: tuple[Path, str, int, int, int, str, str | None] | None = None
    fallback: tuple[str | None, str | None, dict, int, int] | None = None

    def note_error(label: str, message: str) -> None:
        nonlocal last_error, saw_busy
        last_error = message
        saw_busy = saw_busy or is_busy(message) or "failed to extract any player response" in message.lower()
        reason = "blocked" if is_busy(message) or "failed to extract any player response" in message.lower() else "failed"
        attempts.append(f"{label} ({reason})")
        short = re.sub(r"\s+", " ", message).strip()[:160]
        log(f"YouTube attempt {label}: {reason}. {short}")

    def catch_client_error(label: str, exc: Exception) -> None:
        if isinstance(exc, (LinkError, JobCancelled)):
            raise exc
        raise_if_cancelled()
        note_error(label, str(exc))

    def keep_file(path: Path, info: dict, client: str | None, browser: str | None, width: int, height: int, short: int) -> None:
        nonlocal held, title
        label = _client_label(client, browser)
        title = " ".join(str(info.get("title") or "").split())[:120] or title
        kept = folder / f"candidate_{client or 'default'}_{browser or 'anon'}{path.suffix.lower() or '.mp4'}"
        path.replace(kept)
        if held is None or short > held[4] or (short == held[4] and height > held[3]):
            if held:
                held[0].unlink(missing_ok=True)
            held = (kept, title, width, height, short, label, client)
        else:
            kept.unlink(missing_ok=True)
        _clear_sources(folder)

    def finish_held() -> tuple[Path, str] | None:
        if not held:
            return None
        if not (
            quality_accepted(held[3], held[4], best_height, best_short)
            or quality_ready_to_stop(held[3], held[4], best_height, best_short)
        ):
            return None
        remember_youtube_client(held[6])
        path = _ensure_mp4(held[0], log)
        width, height, _short = file_quality(path)
        log(f"YouTube download used {held[5]} at {width}x{height}")
        return path, held[1]

    def download_choice(client: str | None, browser: str | None, info: dict | None) -> bool:
        """Download once from the chosen client. True when the file is good enough to stop."""
        nonlocal best_height, best_short
        label = _client_label(client, browser)
        try:
            got, path = _youtube_download(
                link, folder, log, client=client, browser=browser, progress=progress, info=info
            )
        except (DownloadError, Exception) as exc:
            catch_client_error(label, exc)
            return False
        offered_h, offered_short = format_quality(got.get("formats"), got)
        best_height = max(best_height, offered_h)
        best_short = max(best_short, offered_short)
        width, height, short = file_quality(path)
        log(f"YouTube attempt {label}: got {width}x{height}")
        if not quality_accepted(height, short, offered_h or height, offered_short or short):
            attempts.append(f"{label} ({width}x{height}, below the formats this client listed)")
        keep_file(path, got, client, browser, width, height, short)
        return quality_ready_to_stop(height, short, best_height, best_short, offered_h, offered_short)

    def consider_probe(client: str | None, browser: str | None) -> bool:
        """Probe one client. Download immediately when the listed picture is already full quality."""
        nonlocal best_height, best_short, fallback
        label = _client_label(client, browser)
        try:
            info = _youtube_probe(link, folder, log, client=client, browser=browser, progress=progress)
        except (DownloadError, Exception) as exc:
            catch_client_error(label, exc)
            return False
        offered_h, offered_short = format_quality(info.get("formats"), info)
        best_height = max(best_height, offered_h)
        best_short = max(best_short, offered_short)
        log(f"YouTube probe {label}: listed {offered_h}p" if offered_h else f"YouTube probe {label}: formats ready")
        if fallback is None or offered_short > fallback[4] or (offered_short == fallback[4] and offered_h > fallback[3]):
            fallback = (client, browser, info, offered_h, offered_short)
        if quality_ready_to_stop(offered_h, offered_short, best_height, best_short, offered_h, offered_short):
            return download_choice(client, browser, info)
        return False

    def run_plan(plan: list[tuple[str | None, str | None]]) -> bool:
        for index, (client, browser) in enumerate(plan):
            if index:
                _sleep_backoff()
            if consider_probe(client, browser):
                return True
        return False

    def held_matches_best() -> bool:
        return bool(held) and quality_accepted(held[3], held[4], best_height, best_short)

    def download_fallback_if_needed() -> None:
        if fallback and not held_matches_best():
            download_choice(fallback[0], fallback[1], fallback[2])

    plan: list[tuple[str | None, str | None]] = [(client, None) for client in youtube_client_order()]
    if run_plan(plan):
        finished = finish_held()
        if finished:
            return finished

    download_fallback_if_needed()
    finished = finish_held()
    if finished:
        return finished

    browsers = cookie_browsers()
    if browsers and not held_matches_best():
        log("Cookie-less YouTube downloads did not return the best quality. Trying this PC's own browser cookies.")
        for browser in browsers:
            cookie_plan = [(client, browser) for client in COOKIE_CLIENTS]
            if run_plan(cookie_plan):
                finished = finish_held()
                if finished:
                    return finished
            if held_matches_best() and held and held[4] >= 720:
                break
        download_fallback_if_needed()
        finished = finish_held()
        if finished:
            return finished
    if link_settings()["cookie_browser"] == "off":
        attempts.append("browser cookies (turned off)")
    elif not browsers:
        attempts.append("browser cookies (no Chrome, Edge, or Firefox profile found)")

    finished = finish_held()
    if finished:
        return finished
    if held:
        held[0].unlink(missing_ok=True)

    tried = "; ".join(attempts) or "none"
    if saw_busy:
        detail = "youtube.com is limiting downloads from this internet connection right now. Try again later, or import the file."
    else:
        detail = explain(last_error, link) if last_error else "No usable video was returned."
    raise LinkError(
        f"youtube.com could not download this video in full quality. Tried: {tried}. {detail} "
        f"Use a file from this PC, or press Update link downloader."
    )


def download_generic(link: str, folder: Path, log: LogFn) -> tuple[Path, str]:
    from yt_dlp.utils import DownloadError

    folder.mkdir(parents=True, exist_ok=True)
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
        "progress_hooks": [_progress_hook(log)],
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
        info, path = _extract_once(link, folder, options)
    except (LinkError, JobCancelled):
        raise
    except DownloadError as exc:
        raise_if_cancelled()
        kind = SiteBusy if is_busy(str(exc)) or is_offline(str(exc)) else LinkError
        raise kind(explain(str(exc), link)) from exc
    title = " ".join(str(info.get("title") or "").split())[:120]
    return path, title or site_name(link)


def download(link: str, folder: Path, log: LogFn) -> tuple[Path, str]:
    """Save the video into the folder. Returns its path and its title."""
    link = clean_link(link)
    if is_youtube_host(urlsplit(link).hostname or ""):
        return download_youtube(link, folder, log)
    return download_generic(link, folder, log)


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


def _installed_version(package: str) -> str:
    try:
        from importlib.metadata import version

        return version(package)
    except Exception:
        return ""


def _version_tuple(value: str) -> tuple[int, ...]:
    parts = []
    for piece in re.split(r"[^\d]+", value or ""):
        if piece:
            parts.append(int(piece))
    return tuple(parts)


def latest_pypi_version(package: str) -> str:
    import httpx

    response = httpx.get(f"https://pypi.org/pypi/{package}/json", timeout=20)
    response.raise_for_status()
    return str(response.json()["info"]["version"])


def upgrade_downloader() -> dict:
    """Upgrade yt-dlp and the EJS helper scripts inside this studio's Python."""
    python = sys.executable
    done = subprocess.run(
        [python, "-m", "pip", "install", "--upgrade", "yt-dlp[default]", "yt-dlp-ejs"],
        capture_output=True,
        text=True,
        timeout=300,
        stdin=subprocess.DEVNULL,
    )
    output = (done.stdout or "") + (done.stderr or "")
    return {
        "ok": done.returncode == 0,
        "changed": "Successfully installed" in output,
        "yt_dlp": _installed_version("yt-dlp"),
        "yt_dlp_ejs": _installed_version("yt-dlp-ejs"),
        "detail": output[-500:],
    }


def maybe_update_downloader(*, force: bool = False) -> dict:
    """Check PyPI at most once a day and upgrade the link downloader when it is behind."""
    stamp = settings.data_dir / "ytdlp_check.json"
    now = time.time()
    if not force and stamp.exists():
        try:
            last = float(json.loads(stamp.read_text(encoding="utf-8")).get("checked_at") or 0)
        except (OSError, ValueError, TypeError):
            last = 0
        if now - last < 24 * 60 * 60:
            return {"checked": False, "skipped": True, "reason": "already checked today"}
    settings.ensure_dirs()
    result: dict = {"checked": True, "updated": False}
    try:
        current = _installed_version("yt-dlp")
        latest = latest_pypi_version("yt-dlp")
        ejs_current = _installed_version("yt-dlp-ejs")
        ejs_latest = latest_pypi_version("yt-dlp-ejs")
        result.update({"current": current, "latest": latest, "ejs_current": ejs_current, "ejs_latest": ejs_latest})
        behind = (not current) or _version_tuple(latest) > _version_tuple(current)
        ejs_behind = (not ejs_current) or _version_tuple(ejs_latest) > _version_tuple(ejs_current)
        if behind or ejs_behind:
            upgrade = upgrade_downloader()
            result["updated"] = bool(upgrade.get("ok") and upgrade.get("changed"))
            result["upgrade"] = {"ok": upgrade["ok"], "changed": upgrade["changed"]}
    except Exception as exc:
        result["error"] = str(exc)[:200]
    stamp.write_text(json.dumps({"checked_at": now, **{k: result[k] for k in result if k != "upgrade"}}), encoding="utf-8")
    return result
