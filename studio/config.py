"""Runtime configuration for the local studio."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="YTCS_", extra="ignore")

    app_name: str = "YT Commentary Studio"
    host: str = "127.0.0.1"
    port: int = 8000

    root: Path = ROOT
    data_dir: Path = ROOT / "data"
    upload_dir: Path = ROOT / "data" / "uploads"
    jobs_dir: Path = ROOT / "data" / "jobs"
    models_dir: Path = ROOT / "data" / "models"
    export_dir: Path = ROOT / "exports"
    cache_dir: Path = ROOT / "data" / "cache"
    presets_dir: Path = ROOT / "data" / "presets"
    fonts_dir: Path = ROOT / "studio" / "assets" / "fonts"

    ollama_url: str = "http://127.0.0.1:11434"
    ollama_vision_model: str = "qwen3.5:4b"
    ollama_script_model: str = "qwen3.5:4b"
    # Larger and slower, but far better outside English. Used for translation and thumbnail words.
    ollama_language_model: str = "gemma4:12b-it-qat"

    # The large models that watch the video and write the script, see studio/llama.py. They need a fast disk.
    big_models_dir: Path = Path.home() / ".cache" / "yt-commentary-studio"
    watch_model: str = "gemma4-26b"
    story_model: str = "gemma4-26b"

    vision_max_side: int = 768

    whisper_model: str = "large-v3-turbo"
    whisper_compute_cuda: str = "int8_float16"
    whisper_compute_cpu: str = "int8"
    whisper_fallback_model: str = "small"

    kokoro_model: Path = ROOT / "data" / "models" / "kokoro-v1.0.onnx"
    kokoro_voices: Path = ROOT / "data" / "models" / "voices-v1.0.bin"

    vram_budget_mb: int = 6144
    max_upload_bytes: int = 8 * 1024 * 1024 * 1024

    longform_width: int = 1920
    longform_height: int = 1080
    shorts_width: int = 1080
    shorts_height: int = 1920
    output_fps: int = 60

    nvenc_cq: int = 18
    nvenc_preset: str = "p6"
    x264_crf: int = 18
    x264_preset: str = "medium"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.upload_dir,
            self.jobs_dir,
            self.models_dir,
            self.export_dir,
            self.cache_dir,
            self.presets_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
