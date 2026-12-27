"""Language and voice presets for the dual TTS router."""

from __future__ import annotations

from typing import Any


LANGUAGES: dict[str, dict[str, Any]] = {
    "en": {
        "label": "English",
        "rtl": False,
        "kokoro_lang": "en-us",
        "default_engine": "kokoro",
        "caption_font": "Noto Sans",
    },
    "ur": {
        "label": "Urdu",
        "rtl": True,
        "kokoro_lang": None,
        "default_engine": "edge",
        "caption_font": "Noto Nastaliq Urdu",
    },
    "hi": {
        "label": "Hindi",
        "rtl": False,
        "kokoro_lang": "hi",
        "default_engine": "kokoro",
        "caption_font": "Noto Sans",
    },
    "es": {
        "label": "Spanish",
        "rtl": False,
        "kokoro_lang": "es",
        "default_engine": "kokoro",
        "caption_font": "Noto Sans",
    },
    "ar": {
        "label": "Arabic",
        "rtl": True,
        "kokoro_lang": None,
        "default_engine": "edge",
        "caption_font": "Noto Naskh Arabic",
    },
    "fr": {
        "label": "French",
        "rtl": False,
        "kokoro_lang": "fr-fr",
        "default_engine": "kokoro",
        "caption_font": "Noto Sans",
    },
    "de": {
        "label": "German",
        "rtl": False,
        "kokoro_lang": None,
        "default_engine": "edge",
        "caption_font": "Noto Sans",
    },
    "pt": {
        "label": "Portuguese",
        "rtl": False,
        "kokoro_lang": "pt-br",
        "default_engine": "kokoro",
        "caption_font": "Noto Sans",
    },
}


VOICE_PRESETS: dict[str, list[dict[str, str]]] = {
    "en": [
        {"id": "kokoro:af_heart", "engine": "kokoro", "voice": "af_heart", "label": "Kokoro Heart (F, fast)"},
        {"id": "kokoro:am_michael", "engine": "kokoro", "voice": "am_michael", "label": "Kokoro Michael (M, fast)"},
        {"id": "kokoro:af_bella", "engine": "kokoro", "voice": "af_bella", "label": "Kokoro Bella (F, fast)"},
        {"id": "edge:en-US-JennyNeural", "engine": "edge", "voice": "en-US-JennyNeural", "label": "Edge Jenny (F, neural)"},
        {"id": "edge:en-US-GuyNeural", "engine": "edge", "voice": "en-US-GuyNeural", "label": "Edge Guy (M, neural)"},
        {"id": "edge:en-US-AriaNeural", "engine": "edge", "voice": "en-US-AriaNeural", "label": "Edge Aria (F, neural)"},
    ],
    "ur": [
        {"id": "edge:ur-PK-UzmaNeural", "engine": "edge", "voice": "ur-PK-UzmaNeural", "label": "Uzma (F, Pakistan)"},
        {"id": "edge:ur-PK-AsadNeural", "engine": "edge", "voice": "ur-PK-AsadNeural", "label": "Asad (M, Pakistan)"},
        {"id": "edge:ur-IN-GulNeural", "engine": "edge", "voice": "ur-IN-GulNeural", "label": "Gul (F, India)"},
        {"id": "edge:ur-IN-SalmanNeural", "engine": "edge", "voice": "ur-IN-SalmanNeural", "label": "Salman (M, India)"},
    ],
    "hi": [
        {"id": "kokoro:hf_alpha", "engine": "kokoro", "voice": "hf_alpha", "label": "Kokoro Alpha (F, fast)"},
        {"id": "kokoro:hm_omega", "engine": "kokoro", "voice": "hm_omega", "label": "Kokoro Omega (M, fast)"},
        {"id": "edge:hi-IN-SwaraNeural", "engine": "edge", "voice": "hi-IN-SwaraNeural", "label": "Edge Swara (F, neural)"},
        {"id": "edge:hi-IN-MadhurNeural", "engine": "edge", "voice": "hi-IN-MadhurNeural", "label": "Edge Madhur (M, neural)"},
    ],
    "es": [
        {"id": "kokoro:ef_dora", "engine": "kokoro", "voice": "ef_dora", "label": "Kokoro Dora (F, fast)"},
        {"id": "kokoro:em_alex", "engine": "kokoro", "voice": "em_alex", "label": "Kokoro Alex (M, fast)"},
        {"id": "edge:es-ES-ElviraNeural", "engine": "edge", "voice": "es-ES-ElviraNeural", "label": "Edge Elvira (F, neural)"},
        {"id": "edge:es-MX-DaliaNeural", "engine": "edge", "voice": "es-MX-DaliaNeural", "label": "Edge Dalia (F, neural)"},
    ],
    "ar": [
        {"id": "edge:ar-SA-HamedNeural", "engine": "edge", "voice": "ar-SA-HamedNeural", "label": "Hamed (M, Saudi)"},
        {"id": "edge:ar-SA-ZariyahNeural", "engine": "edge", "voice": "ar-SA-ZariyahNeural", "label": "Zariyah (F, Saudi)"},
        {"id": "edge:ar-EG-SalmaNeural", "engine": "edge", "voice": "ar-EG-SalmaNeural", "label": "Salma (F, Egypt)"},
        {"id": "edge:ar-EG-ShakirNeural", "engine": "edge", "voice": "ar-EG-ShakirNeural", "label": "Shakir (M, Egypt)"},
    ],
    "fr": [
        {"id": "kokoro:ff_siwis", "engine": "kokoro", "voice": "ff_siwis", "label": "Kokoro Siwis (F, fast)"},
        {"id": "edge:fr-FR-DeniseNeural", "engine": "edge", "voice": "fr-FR-DeniseNeural", "label": "Edge Denise (F, neural)"},
        {"id": "edge:fr-FR-HenriNeural", "engine": "edge", "voice": "fr-FR-HenriNeural", "label": "Edge Henri (M, neural)"},
    ],
    "de": [
        {"id": "edge:de-DE-KatjaNeural", "engine": "edge", "voice": "de-DE-KatjaNeural", "label": "Katja (F, neural)"},
        {"id": "edge:de-DE-ConradNeural", "engine": "edge", "voice": "de-DE-ConradNeural", "label": "Conrad (M, neural)"},
        {"id": "edge:de-DE-AmalaNeural", "engine": "edge", "voice": "de-DE-AmalaNeural", "label": "Amala (F, neural)"},
        {"id": "edge:de-DE-KillianNeural", "engine": "edge", "voice": "de-DE-KillianNeural", "label": "Killian (M, neural)"},
    ],
    "pt": [
        {"id": "kokoro:pf_dora", "engine": "kokoro", "voice": "pf_dora", "label": "Kokoro Dora (F, fast)"},
        {"id": "kokoro:pm_alex", "engine": "kokoro", "voice": "pm_alex", "label": "Kokoro Alex (M, fast)"},
        {"id": "edge:pt-BR-FranciscaNeural", "engine": "edge", "voice": "pt-BR-FranciscaNeural", "label": "Edge Francisca (F, neural)"},
        {"id": "edge:pt-BR-AntonioNeural", "engine": "edge", "voice": "pt-BR-AntonioNeural", "label": "Edge Antonio (M, neural)"},
    ],
}


def default_voice_id(language: str) -> str:
    presets = VOICE_PRESETS.get(language) or VOICE_PRESETS["en"]
    return presets[0]["id"]


def parse_voice_id(voice_id: str) -> tuple[str, str]:
    if ":" in voice_id:
        engine, voice = voice_id.split(":", 1)
        return engine, voice
    return "edge", voice_id


def catalog() -> dict[str, Any]:
    return {
        "languages": [
            {"code": code, **{k: v for k, v in meta.items() if k != "kokoro_lang"}}
            for code, meta in LANGUAGES.items()
        ],
        "voices": VOICE_PRESETS,
    }
