"""Channel presets: one saved set of options per channel."""

from __future__ import annotations

from studio.cache import digest, write_atomic
from studio.config import settings
from studio.schemas import ChannelPreset


def _path(name: str):
    return settings.presets_dir / f"{digest(name.strip().lower())}.json"


def list_presets() -> list[ChannelPreset]:
    found = []
    for path in settings.presets_dir.glob("*.json"):
        try:
            found.append(ChannelPreset.model_validate_json(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(found, key=lambda item: item.name.lower())


def save_preset(preset: ChannelPreset) -> ChannelPreset:
    preset.name = preset.name.strip()
    # A music file belongs to one job's upload, not to the channel.
    preset.options.background_music = None
    write_atomic(_path(preset.name), preset.model_dump_json(indent=2))
    return preset


def delete_preset(name: str) -> bool:
    path = _path(name)
    if not path.exists():
        return False
    path.unlink()
    return True
