"""Download the Kokoro voice weights and, with --story, the large model of the Story script writer (about 17 GB)."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "models"
FILES = {
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"Already present: {dest.name}")
        return
    print(f"Downloading {dest.name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"Saved {dest}")


# Apache 2.0 model, MIT program. Fixed versions, so everybody gets the files that were tested.
STORY_MODEL = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/resolve/7b92b5b28818151e8669af2e45e88d6086f490dd/"
STORY_PROGRAM = "https://github.com/ggml-org/llama.cpp/releases/download/b13793/"
STORY_EYES = "gemma-4-26B-A4B-it-qat-mmproj-F16.gguf"
STORY_FILES = {
    "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf": (
        STORY_MODEL + "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        "a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891",
    ),
    STORY_EYES: (STORY_MODEL + "mmproj-F16.gguf", "d00f211a7d4f7fb19bd9b75d8e9342eccffb5920b08fd9562167560fdfcc5dd1"),
}
STORY_ZIPS = {
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    "llama-b13793-bin-win-cuda-12.4-x64.zip": "9c59e654f9dce1ccab97d9b6e3079b62c5dcdfcd59037d7665f4fb2dd17afd9e",
}


def download_checked(url: str, dest: Path, sha256: str) -> None:
    """Continue a broken download, and keep the file only when its checksum is right."""
    if dest.exists():
        print(f"Already present: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(30):
        done = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as answer, part.open("ab" if answer.status == 206 else "wb") as out:
                left = int(answer.headers.get("Content-Length") or 0)
                print(f"Downloading {dest.name}, {left / 1e9:.1f} GB to go ...")
                while block := answer.read(1 << 22):
                    out.write(block)
                    left -= len(block)
            if left <= 0:
                break
        except urllib.error.HTTPError as exc:
            if exc.code == 416:  # Nothing left to load.
                break
            raise
        except OSError as exc:
            print(f"The connection broke ({exc}), trying again")
        time.sleep(min(2 * attempt + 1, 30))
    with part.open("rb") as handle:
        found = hashlib.file_digest(handle, "sha256").hexdigest()
    if found != sha256:
        part.unlink()
        raise SystemExit(f"{dest.name} arrived damaged and was removed. Run this again.")
    part.replace(dest)
    print(f"Saved {dest}")


def download_story() -> None:
    sys.path.insert(0, str(ROOT))
    from studio.config import settings

    folder = settings.big_models_dir
    program = folder / "llama-server"
    if not (program / "llama-server.exe").exists():
        for name, sha256 in STORY_ZIPS.items():
            download_checked(STORY_PROGRAM + name, folder / name, sha256)
            with zipfile.ZipFile(folder / name) as archive:
                archive.extractall(program)
            (folder / name).unlink()
    small = folder / STORY_EYES.replace("F16", "Q8")
    for name, (url, sha256) in STORY_FILES.items():
        if name != STORY_EYES or not small.exists():
            download_checked(url, folder / name, sha256)
    if not small.exists():
        # The part that reads pictures runs almost twice as fast in this format, and saw the same things in the tests.
        part = small.with_name(small.name + ".part")
        subprocess.run([str(program / "llama-quantize.exe"), str(folder / STORY_EYES), str(part), "Q8_0"], check=True)
        part.replace(small)
        (folder / STORY_EYES).unlink()


def main() -> int:
    if "--story" in sys.argv[1:]:
        download_story()
        return 0
    DEST.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        download(url, DEST / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
