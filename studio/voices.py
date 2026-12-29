"""Full Kokoro-82M + Edge neural voice catalog with offline snapshot and live refresh."""

from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from studio.config import settings

SNAPSHOT_PATH = Path(__file__).resolve().parent / "data" / "edge_voices.json"
LIVE_CACHE_PATH = settings.data_dir / "edge_voices.cache.json"

PINNED_LOCALES = [
    "en-US",
    "ur-PK",
    "hi-IN",
    "es-ES",
    "ar-SA",
    "fr-FR",
    "de-DE",
    "pt-BR",
    "tr-TR",
    "id-ID",
    "ru-RU",
    "ja-JP",
    "ko-KR",
    "it-IT",
    "zh-CN",
]

ISO_DEFAULT_LOCALE = {
    "en": "en-US",
    "ur": "ur-PK",
    "hi": "hi-IN",
    "es": "es-ES",
    "ar": "ar-SA",
    "fr": "fr-FR",
    "de": "de-DE",
    "pt": "pt-BR",
    "tr": "tr-TR",
    "id": "id-ID",
    "ru": "ru-RU",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "it": "it-IT",
    "zh": "zh-CN",
    "fa": "fa-IR",
    "he": "he-IL",
    "ps": "ps-AF",
}

# Kokoro-82M v1.0 — all 54 voices.
KOKORO_VOICES: list[dict[str, str]] = [
    {"voice": "af_heart", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Heart"},
    {"voice": "af_alloy", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Alloy"},
    {"voice": "af_aoede", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Aoede"},
    {"voice": "af_bella", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Bella"},
    {"voice": "af_jessica", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Jessica"},
    {"voice": "af_kore", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Kore"},
    {"voice": "af_nicole", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Nicole"},
    {"voice": "af_nova", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Nova"},
    {"voice": "af_river", "iso": "en", "locale": "en-US", "gender": "Female", "label": "River"},
    {"voice": "af_sarah", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Sarah"},
    {"voice": "af_sky", "iso": "en", "locale": "en-US", "gender": "Female", "label": "Sky"},
    {"voice": "am_adam", "iso": "en", "locale": "en-US", "gender": "Male", "label": "Adam"},
    {"voice": "am_echo", "iso": "en", "locale": "en-US", "gender": "Male", "label": "Echo"},
    {"voice": "am_eric", "iso": "en", "locale": "en-US", "gender": "Male", "label": "Eric"},
    {"voice": "am_fenrir", "iso": "en", "locale": "en-US", "gender": "Male", "label": "Fenrir"},
    {"voice": "am_liam", "iso": "en", "locale": "en-US", "gender": "Male", "label": "Liam"},
    {"voice": "am_michael", "iso": "en", "locale": "en-US", "gender": "Male", "label": "Michael"},
    {"voice": "am_onyx", "iso": "en", "locale": "en-US", "gender": "Male", "label": "Onyx"},
    {"voice": "am_puck", "iso": "en", "locale": "en-US", "gender": "Male", "label": "Puck"},
    {"voice": "am_santa", "iso": "en", "locale": "en-US", "gender": "Male", "label": "Santa"},
    {"voice": "bf_alice", "iso": "en", "locale": "en-GB", "gender": "Female", "label": "Alice"},
    {"voice": "bf_emma", "iso": "en", "locale": "en-GB", "gender": "Female", "label": "Emma"},
    {"voice": "bf_isabella", "iso": "en", "locale": "en-GB", "gender": "Female", "label": "Isabella"},
    {"voice": "bf_lily", "iso": "en", "locale": "en-GB", "gender": "Female", "label": "Lily"},
    {"voice": "bm_daniel", "iso": "en", "locale": "en-GB", "gender": "Male", "label": "Daniel"},
    {"voice": "bm_fable", "iso": "en", "locale": "en-GB", "gender": "Male", "label": "Fable"},
    {"voice": "bm_george", "iso": "en", "locale": "en-GB", "gender": "Male", "label": "George"},
    {"voice": "bm_lewis", "iso": "en", "locale": "en-GB", "gender": "Male", "label": "Lewis"},
    {"voice": "jf_alpha", "iso": "ja", "locale": "ja-JP", "gender": "Female", "label": "Alpha"},
    {"voice": "jf_gongitsune", "iso": "ja", "locale": "ja-JP", "gender": "Female", "label": "Gongitsune"},
    {"voice": "jf_nezumi", "iso": "ja", "locale": "ja-JP", "gender": "Female", "label": "Nezumi"},
    {"voice": "jf_tebukuro", "iso": "ja", "locale": "ja-JP", "gender": "Female", "label": "Tebukuro"},
    {"voice": "jm_kumo", "iso": "ja", "locale": "ja-JP", "gender": "Male", "label": "Kumo"},
    {"voice": "zf_xiaobei", "iso": "zh", "locale": "zh-CN", "gender": "Female", "label": "Xiaobei"},
    {"voice": "zf_xiaoni", "iso": "zh", "locale": "zh-CN", "gender": "Female", "label": "Xiaoni"},
    {"voice": "zf_xiaoxiao", "iso": "zh", "locale": "zh-CN", "gender": "Female", "label": "Xiaoxiao"},
    {"voice": "zf_xiaoyi", "iso": "zh", "locale": "zh-CN", "gender": "Female", "label": "Xiaoyi"},
    {"voice": "zm_yunjian", "iso": "zh", "locale": "zh-CN", "gender": "Male", "label": "Yunjian"},
    {"voice": "zm_yunxi", "iso": "zh", "locale": "zh-CN", "gender": "Male", "label": "Yunxi"},
    {"voice": "zm_yunxia", "iso": "zh", "locale": "zh-CN", "gender": "Male", "label": "Yunxia"},
    {"voice": "zm_yunyang", "iso": "zh", "locale": "zh-CN", "gender": "Male", "label": "Yunyang"},
    {"voice": "ef_dora", "iso": "es", "locale": "es-ES", "gender": "Female", "label": "Dora"},
    {"voice": "em_alex", "iso": "es", "locale": "es-ES", "gender": "Male", "label": "Alex"},
    {"voice": "em_santa", "iso": "es", "locale": "es-ES", "gender": "Male", "label": "Santa"},
    {"voice": "ff_siwis", "iso": "fr", "locale": "fr-FR", "gender": "Female", "label": "Siwis"},
    {"voice": "hf_alpha", "iso": "hi", "locale": "hi-IN", "gender": "Female", "label": "Alpha"},
    {"voice": "hf_beta", "iso": "hi", "locale": "hi-IN", "gender": "Female", "label": "Beta"},
    {"voice": "hm_omega", "iso": "hi", "locale": "hi-IN", "gender": "Male", "label": "Omega"},
    {"voice": "hm_psi", "iso": "hi", "locale": "hi-IN", "gender": "Male", "label": "Psi"},
    {"voice": "if_sara", "iso": "it", "locale": "it-IT", "gender": "Female", "label": "Sara"},
    {"voice": "im_nicola", "iso": "it", "locale": "it-IT", "gender": "Male", "label": "Nicola"},
    {"voice": "pf_dora", "iso": "pt", "locale": "pt-BR", "gender": "Female", "label": "Dora"},
    {"voice": "pm_alex", "iso": "pt", "locale": "pt-BR", "gender": "Male", "label": "Alex"},
    {"voice": "pm_santa", "iso": "pt", "locale": "pt-BR", "gender": "Male", "label": "Santa"},
]

KOKORO_LANG_BY_PREFIX = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "cmn",
}

KOKORO_ISO = {item["iso"] for item in KOKORO_VOICES}

# Libra TTS. Every voice speaks every one of these languages.
LIBRA_LANGUAGES = {"en", "ur", "hi", "ar", "es", "fr", "de", "it", "pt", "ru", "id", "ja", "ko", "zh", "pa", "bn"}
LIBRA_VOICES = {
    "omar": "Male", "jon": "Male", "bob": "Male", "sam": "Male",
    "nina": "Female", "sofia": "Female", "aliya": "Female", "maya": "Female",
}
# How a Libra voice delivers the lines, by commentary style.
MOODS = (
    "documentary", "warm", "cheerful", "excited", "calm", "serious", "dramatic", "wry", "tender", "sad", "frightened", "whispering"
)
STYLE_MOOD = {
    "Documentary": "documentary",
    "Storytelling": "warm",
    "Explainer": "documentary",
    "High-Retention Hook": "excited",
    "Movie Recap": "dramatic",
    "Funny Reaction": "wry",
    "Mystery": "serious",
    "Expert Breakdown": "documentary",
    "News Report": "serious",
    "Motivational": "dramatic",
}


def with_mood(voice_id: str, mood: str, style: str) -> str:
    """Add the delivery to a Libra voice. The other engines have one way of speaking."""
    if not voice_id.startswith("libra:") or "+" in voice_id:
        return voice_id
    chosen = STYLE_MOOD.get(style, "documentary") if mood == "Auto" else mood
    return f"{voice_id}+{chosen}" if chosen in MOODS else voice_id


RTL_ISO = {"ar", "ur", "fa", "he", "ps", "yi", "sd", "dv", "ug", "ckb"}

TIER_ORDER = {"ultra": 0, "recommended": 1, "standard": 2}
TIER_BADGE = {"ultra": "🔥", "recommended": "⭐", "standard": ""}
TIER_LABEL = {
    "ultra": "Ultra Realistic",
    "recommended": "Highly Realistic",
    "standard": "Standard",
}

ULTRA_EDGE = {
    "en-US-AndrewMultilingualNeural",
    "en-US-AvaMultilingualNeural",
    "en-US-BrianMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
    "en-US-SteffanNeural",
    "en-US-ChristopherNeural",
    "en-GB-RyanNeural",
    "en-GB-SoniaNeural",
}
ULTRA_KOKORO = {"af_heart", "af_bella", "am_michael", "bm_george", "bf_emma"}

RECOMMENDED_EDGE = {
    "ur-PK-AsadNeural",
    "ur-PK-UzmaNeural",
    "hi-IN-MadhurNeural",
    "hi-IN-SwaraNeural",
    "ar-SA-HamedNeural",
    "ar-SA-ZariyahNeural",
    "es-ES-AlvaroNeural",
    "es-ES-ElviraNeural",
    "es-MX-JorgeNeural",
    "es-MX-DaliaNeural",
    "fr-FR-HenriNeural",
    "fr-FR-DeniseNeural",
    "fr-FR-YvesNeural",
    "fr-FR-YvetteNeural",
    "de-DE-ConradNeural",
    "de-DE-KatjaNeural",
    "de-DE-ChristophNeural",
    "de-DE-TanjaNeural",
    "pt-BR-AntonioNeural",
    "pt-BR-FranciscaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-US-AriaNeural",
    "en-GB-OliverNeural",
    "en-GB-HollieNeural",
    "ja-JP-KeitaNeural",
    "ja-JP-NanamiNeural",
    "ko-KR-InJoonNeural",
    "ko-KR-SunHiNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-XiaoxiaoNeural",
    "it-IT-DiegoNeural",
    "it-IT-IsabellaNeural",
    "tr-TR-AhmetNeural",
    "tr-TR-EmelNeural",
    "id-ID-ArdiNeural",
    "id-ID-GadisNeural",
    "ru-RU-DmitryNeural",
    "ru-RU-SvetlanaNeural",
    "en-AU-NatashaNeural",
    "en-IN-NeerjaNeural",
    "en-IN-NeerjaExpressiveNeural",
    "en-IN-PrabhatNeural",
    "en-CA-ClaraNeural",
    "en-CA-LiamNeural",
    "es-US-AlonsoNeural",
    "es-US-PalomaNeural",
    "ar-EG-SalmaNeural",
    "ar-EG-ShakirNeural",
    "zh-TW-HsiaoChenNeural",
    "zh-TW-YunJheNeural",
    "zh-HK-HiuMaanNeural",
    "zh-HK-WanLungNeural",
    "pt-PT-DuarteNeural",
    "pt-PT-RaquelNeural",
    "fr-CA-SylvieNeural",
    "fr-CA-AntoineNeural",
    "de-AT-IngridNeural",
    "de-AT-JonasNeural",
    "ur-IN-GulNeural",
    "ur-IN-SalmanNeural",
    "nl-NL-ColetteNeural",
    "nl-NL-MaartenNeural",
    "pl-PL-MarekNeural",
    "pl-PL-ZofiaNeural",
    "vi-VN-HoaiMyNeural",
    "vi-VN-NamMinhNeural",
    "th-TH-PremwadeeNeural",
    "th-TH-NiwatNeural",
    "uk-UA-PolinaNeural",
    "uk-UA-OstapNeural",
    "bn-IN-TanishaaNeural",
    "bn-IN-BashkarNeural",
    "ms-MY-YasminNeural",
    "ms-MY-OsmanNeural",
}
RECOMMENDED_KOKORO = {
    "af_nicole",
    "am_fenrir",
    "bm_fable",
    "hf_alpha",
    "hm_omega",
    "jf_alpha",
    "zf_xiaoxiao",
    "zm_yunxi",
    "ef_dora",
    "ff_siwis",
    "pf_dora",
    "if_sara",
}

# Voices that speak several languages, checked by transcribing them back. Ava reads Urdu as Arabic, so it is left out there.
MULTILINGUAL_FOR = {
    "ur-PK": ("Andrew", "Emma", "Brian", "William"),
    "hi-IN": ("Andrew", "Ava", "Emma", "Brian"),
}

FONT_PREFS: dict[str, list[str]] = {
    "ur": ["Noto Nastaliq Urdu", "Noto Naskh Arabic", "Noto Sans Arabic"],
    "ar": ["Noto Naskh Arabic", "Noto Sans Arabic"],
    "fa": ["Noto Naskh Arabic", "Noto Sans Arabic"],
    "ps": ["Noto Naskh Arabic", "Noto Sans Arabic"],
    "he": ["Noto Sans Hebrew"],
    "hi": ["Noto Sans Devanagari"],
    "mr": ["Noto Sans Devanagari"],
    "ne": ["Noto Sans Devanagari"],
    "bn": ["Noto Sans Bengali"],
    "gu": ["Noto Sans Gujarati"],
    "ta": ["Noto Sans Tamil"],
    "te": ["Noto Sans Telugu"],
    "kn": ["Noto Sans Kannada"],
    "ml": ["Noto Sans Malayalam"],
    "ja": ["Noto Sans CJK JP", "Noto Sans JP", "Droid Sans Fallback"],
    "zh": ["Noto Sans CJK SC", "Noto Sans SC", "Droid Sans Fallback"],
    "ko": ["Noto Sans CJK KR", "Noto Sans KR", "Droid Sans Fallback"],
    "th": ["Noto Sans Thai"],
    "am": ["Noto Sans Ethiopic"],
    "ka": ["Noto Sans Georgian"],
    "km": ["Noto Sans Khmer"],
    "lo": ["Noto Sans Lao"],
    "my": ["Noto Sans Myanmar"],
    "si": ["Noto Sans Sinhala"],
    "hy": ["Noto Sans Armenian"],
}

_lock = threading.RLock()
_live_voices: list[dict[str, Any]] | None = None
_catalog_cache: dict[str, Any] | None = None


def iso_of(code: str) -> str:
    raw = (code or "en").strip()
    if not raw:
        return "en"
    return raw.replace("_", "-").split("-")[0].lower()


def resolve_language(code: str) -> str:
    """Accept ISO codes, locales, or common language names and return a catalog locale."""
    raw = (code or "en").strip()
    catalog_data = catalog()
    locales = {item["code"] for item in catalog_data["languages"]}
    if raw in locales:
        return raw
    lowered = raw.lower().replace("_", "-")
    for item in catalog_data["languages"]:
        if item["code"].lower() == lowered:
            return item["code"]
        if item["label"].lower() == raw.lower() or item.get("language_name", "").lower() == raw.lower():
            return item["code"]
    iso = iso_of(raw)
    if iso in ISO_DEFAULT_LOCALE and ISO_DEFAULT_LOCALE[iso] in locales:
        return ISO_DEFAULT_LOCALE[iso]
    for item in catalog_data["languages"]:
        if item["iso"] == iso:
            return item["code"]
    return "en-US"


def language_info(code: str) -> dict[str, Any]:
    locale = resolve_language(code)
    for item in catalog()["languages"]:
        if item["code"] == locale:
            return item
    iso = iso_of(code)
    return {
        "code": locale,
        "iso": iso,
        "label": code,
        "language_name": code,
        "rtl": iso in RTL_ISO,
        "caption_font": caption_font_for(iso),
        "kokoro_lang": None,
        "default_engine": "edge",
        "pinned": False,
    }


def caption_font_for(iso: str) -> str:
    prefs = FONT_PREFS.get(iso, ["Noto Sans"])
    installed = _installed_fonts()
    for name in prefs:
        if not installed or name in installed:
            return name
    return prefs[0]


def kokoro_lang_for_voice(voice: str, language: str | None = None) -> str:
    prefix = (voice or "a")[:1].lower()
    if prefix in KOKORO_LANG_BY_PREFIX:
        return KOKORO_LANG_BY_PREFIX[prefix]
    info = language_info(language or "en")
    return info.get("kokoro_lang") or "en-us"


def default_voice_id(language: str) -> str:
    locale = resolve_language(language)
    presets = catalog()["voices"].get(locale) or catalog()["voices"].get("en-US") or []
    if not presets:
        return "edge:en-US-JennyNeural"
    return presets[0]["id"]


def parse_voice_id(voice_id: str) -> tuple[str, str]:
    if ":" in voice_id:
        engine, voice = voice_id.split(":", 1)
        return engine, voice
    return "edge", voice_id


def voices_for(language: str) -> list[dict[str, Any]]:
    locale = resolve_language(language)
    return list(catalog()["voices"].get(locale) or [])


def catalog(*, refresh: bool = False) -> dict[str, Any]:
    global _catalog_cache
    with _lock:
        if refresh:
            refresh_edge_voices()
        if _catalog_cache is None or refresh:
            _catalog_cache = _build_catalog(_load_edge_voices())
        return _catalog_cache


def search_catalog(
    query: str = "",
    *,
    engine: str | None = None,
    gender: str | None = None,
    pinned_only: bool = False,
    top_only: bool = False,
) -> dict[str, Any]:
    data = catalog()
    needle = (query or "").strip().lower()
    engine = (engine or "").strip().lower() or None
    gender = normalize_gender(gender) if gender else None
    if gender == "unknown":
        gender = None
    languages = []
    voices: dict[str, list[dict[str, Any]]] = {}
    for lang in data["languages"]:
        if pinned_only and not lang.get("pinned"):
            continue
        lang_voices = []
        for voice in data["voices"].get(lang["code"], []):
            if engine and voice.get("engine") != engine:
                continue
            if gender and str(voice.get("gender", "")).lower() != gender:
                continue
            if top_only and voice.get("tier") not in {"ultra", "recommended"}:
                continue
            hay = " ".join(
                str(voice.get(key, ""))
                for key in (
                    "id",
                    "label",
                    "display_label",
                    "voice",
                    "engine",
                    "gender",
                    "locale",
                    "country",
                    "language_name",
                    "tier",
                    "badge",
                )
            ).lower()
            lang_hay = " ".join(
                str(lang.get(key, ""))
                for key in ("code", "iso", "label", "language_name", "country", "locale")
            ).lower()
            if needle and needle not in hay and needle not in lang_hay:
                continue
            lang_voices.append(voice)
        lang_match = (not needle) or needle in " ".join(
            str(lang.get(key, "")) for key in ("code", "iso", "label", "language_name", "country")
        ).lower()
        if lang_voices:
            languages.append(lang)
            voices[lang["code"]] = lang_voices
        elif lang_match and not engine and not gender and not top_only:
            languages.append(lang)
            voices[lang["code"]] = list(data["voices"].get(lang["code"], []))
    return {
        "query": query,
        "languages": languages,
        "voices": voices,
        "counts": {
            "languages": len(languages),
            "voices": len({item["id"] for items in voices.values() for item in items}),
        },
    }


def refresh_edge_voices() -> bool:
    """Try a live Edge voice list and keep it in memory + local cache."""
    global _live_voices, _catalog_cache
    try:
        import asyncio
        import edge_tts

        live = asyncio.run(edge_tts.list_voices())
    except Exception:
        return False
    slim = [_slim_edge(item) for item in live if item.get("ShortName")]
    if len(slim) < 50:
        return False
    with _lock:
        _live_voices = slim
        _catalog_cache = None
        try:
            LIVE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            LIVE_CACHE_PATH.write_text(
                json.dumps({"source": "live", "count": len(slim), "voices": slim}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
    return True


def _load_edge_voices() -> list[dict[str, Any]]:
    if _live_voices:
        return list(_live_voices)
    if LIVE_CACHE_PATH.exists():
        try:
            payload = json.loads(LIVE_CACHE_PATH.read_text(encoding="utf-8"))
            voices = payload.get("voices") or []
            if len(voices) >= 50:
                return voices
        except Exception:
            pass
    payload = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    return list(payload.get("voices") or [])


def _build_catalog(edge_voices: list[dict[str, Any]]) -> dict[str, Any]:
    languages: dict[str, dict[str, Any]] = {}
    voices: dict[str, list[dict[str, Any]]] = {}

    for raw in edge_voices:
        locale = str(raw.get("Locale") or "")
        short = str(raw.get("ShortName") or "")
        if not locale or not short:
            continue
        iso = iso_of(locale)
        locale_name = str(raw.get("LocaleName") or locale)
        language_name, country = _split_locale_name(locale_name)
        languages.setdefault(
            locale,
            {
                "code": locale,
                "iso": iso,
                "locale": locale,
                "label": locale_name,
                "language_name": language_name,
                "country": country,
                "rtl": iso in RTL_ISO,
                "caption_font": caption_font_for(iso),
                "kokoro_lang": _kokoro_lang_for_iso(iso, locale),
                "default_engine": "kokoro" if iso in KOKORO_ISO else "edge",
                "pinned": locale in PINNED_LOCALES,
            },
        )
        gender = str(raw.get("Gender") or "")
        short_name = short.split("-")[-1].replace("Neural", "")
        voices.setdefault(locale, []).append(
            {
                "id": f"edge:{short}",
                "engine": "edge",
                "voice": short,
                "label": f"Edge {short_name} ({_gender_letter(gender)}, {country or locale})",
                "gender": gender,
                "locale": locale,
                "country": country,
                "language_name": language_name,
            }
        )

    extra = {item["voice"]: item for items in voices.values() for item in items if "Multilingual" in item["voice"]}
    for locale, names in MULTILINGUAL_FOR.items():
        for name in names:
            source = next((v for short, v in extra.items() if short.endswith(f"-{name}MultilingualNeural")), None)
            if source and locale in languages:
                info = languages[locale]
                voices[locale].append(
                    {
                        **source,
                        "label": f"Edge {name} ({_gender_letter(source['gender'])}, natural multilingual)",
                        "locale": locale,
                        "country": info["country"],
                        "language_name": info["language_name"],
                    }
                )

    kokoro_by_locale: dict[str, list[dict[str, Any]]] = {}
    for item in KOKORO_VOICES:
        locale = item["locale"]
        if locale not in languages:
            continue
        gender = item["gender"]
        kokoro_by_locale.setdefault(locale, []).append(
            {
                "id": f"kokoro:{item['voice']}",
                "engine": "kokoro",
                "voice": item["voice"],
                "label": f"Kokoro {item['label']} ({_gender_letter(gender)}, fast)",
                "gender": gender,
                "locale": locale,
                "country": languages[locale]["country"],
                "language_name": languages[locale]["language_name"],
            }
        )

    for locale, info in languages.items():
        if info["iso"] not in LIBRA_LANGUAGES:
            continue
        for name, gender in LIBRA_VOICES.items():
            voices.setdefault(locale, []).append(
                {
                    "id": f"libra:{name}",
                    "engine": "libra",
                    "voice": name,
                    "label": f"Libra {name.title()}",
                    "gender": gender,
                    "locale": locale,
                    "country": info["country"],
                    "language_name": info["language_name"],
                }
            )

    for locale, items in list(voices.items()):
        edge = [v for v in items if v["engine"] != "kokoro"]
        merged = [_decorate_voice(v) for v in (kokoro_by_locale.get(locale, []) + edge)]
        voices[locale] = _sort_voices(merged)
        if locale in MULTILINGUAL_FOR:
            # The first voice is the default, so native speakers lead. The multilingual ones are there to choose from.
            voices[locale].sort(key=lambda voice: not voice["voice"].startswith(locale))

        # Libra is slower and takes a download on first use, so it is a choice and not the default.
        first = next((i for i, voice in enumerate(voices[locale]) if voice["engine"] != "libra"), 0)
        voices[locale].insert(0, voices[locale].pop(first))

    ordered = sorted(
        languages.values(),
        key=lambda item: (
            0 if item["code"] in PINNED_LOCALES else 1,
            PINNED_LOCALES.index(item["code"]) if item["code"] in PINNED_LOCALES else 99,
            item["label"].lower(),
        ),
    )
    kokoro_count = sum(1 for items in voices.values() for voice in items if voice["engine"] == "kokoro")
    edge_count = sum(1 for items in voices.values() for voice in items if voice["engine"] == "edge")
    return {
        "languages": ordered,
        "voices": voices,
        "pinned": PINNED_LOCALES,
        "counts": {
            "languages": len(ordered),
            "iso_languages": len({item["iso"] for item in ordered}),
            "voices": kokoro_count + edge_count + len(LIBRA_VOICES),
            "libra": len(LIBRA_VOICES),
            "kokoro": kokoro_count,
            "edge": edge_count,
        },
        "source": "live" if _live_voices else "snapshot",
    }


def classify_voice(engine: str, voice: str) -> tuple[str, str]:
    name = voice or ""
    if engine == "libra":
        return "ultra", TIER_BADGE["ultra"]
    if engine == "kokoro":
        if name in ULTRA_KOKORO:
            return "ultra", TIER_BADGE["ultra"]
        if name in RECOMMENDED_KOKORO:
            return "recommended", TIER_BADGE["recommended"]
        return "standard", ""
    upper = name
    if (
        upper in ULTRA_EDGE
        or "MultilingualNeural" in upper
        or "DragonHD" in upper
        or upper.endswith("HDNeural")
        or "HDNeural" in upper
    ):
        return "ultra", TIER_BADGE["ultra"]
    if upper in RECOMMENDED_EDGE:
        return "recommended", TIER_BADGE["recommended"]
    return "standard", ""


def normalize_gender(value: str | None) -> str:
    raw = (value or "").strip().lower()
    if raw.startswith("f"):
        return "female"
    if raw.startswith("m"):
        return "male"
    return raw or "unknown"


def _decorate_voice(voice: dict[str, Any]) -> dict[str, Any]:
    tier, badge = classify_voice(str(voice.get("engine") or ""), str(voice.get("voice") or ""))
    decorated = dict(voice)
    decorated["tier"] = tier
    decorated["badge"] = badge
    decorated["gender"] = normalize_gender(str(voice.get("gender") or ""))
    decorated["display_label"] = _display_label(decorated)
    decorated["label"] = decorated["display_label"]
    return decorated


def _display_label(voice: dict[str, Any]) -> str:
    badge = voice.get("badge") or ""
    gender = str(voice.get("gender") or "unknown").title()
    engine = {"kokoro": "Kokoro", "libra": "Libra, on this PC"}.get(str(voice.get("engine")), "Edge")
    tier_label = TIER_LABEL.get(str(voice.get("tier") or "standard"), "Standard")
    raw = str(voice.get("voice") or "")
    if voice.get("engine") == "libra":
        pretty = raw.title()
    elif voice.get("engine") == "kokoro":
        pretty = raw.split("_", 1)[-1].replace("_", " ").title()
    else:
        pretty = raw.split("-")[-1].replace("MultilingualNeural", " Multilingual").replace("Neural", "").strip()
    prefix = f"{badge} " if badge else ""
    return f"{prefix}{pretty} — {gender} ({engine} · {tier_label})"


def _sort_voices(voices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        voices,
        key=lambda item: (
            TIER_ORDER.get(str(item.get("tier") or "standard"), 9),
            {"kokoro": 0, "edge": 1}.get(str(item.get("engine")), 2),
            str(item.get("display_label") or item.get("label") or ""),
        ),
    )


def voices_payload(*, refresh: bool = False) -> dict[str, Any]:
    data = catalog(refresh=refresh)
    flat = []
    for locale, items in data["voices"].items():
        for voice in items:
            flat.append({**voice, "language": locale})
    flat = _sort_voices(flat)
    return {
        "voices": flat,
        "by_language": data["voices"],
        "languages": data["languages"],
        "counts": {**data["counts"], "voices": len(flat)},
        "pinned": data["pinned"],
        "source": data["source"],
        "legend": {
            "ultra": {"badge": "🔥", "label": "Ultra-Realistic"},
            "recommended": {"badge": "⭐", "label": "Top Pick"},
        },
    }


def _kokoro_lang_for_iso(iso: str, locale: str) -> str | None:
    if iso == "en":
        return "en-gb" if locale == "en-GB" else "en-us"
    return {
        "es": "es",
        "fr": "fr-fr",
        "hi": "hi",
        "it": "it",
        "ja": "ja",
        "pt": "pt-br",
        "zh": "cmn",
    }.get(iso)


def _split_locale_name(locale_name: str) -> tuple[str, str]:
    if "(" in locale_name and locale_name.endswith(")"):
        language, country = locale_name.rsplit("(", 1)
        return language.strip(), country[:-1].strip()
    return locale_name, ""


def _gender_letter(gender: str) -> str:
    value = (gender or "").lower()
    if value.startswith("f"):
        return "F"
    if value.startswith("m"):
        return "M"
    return "?"


def _slim_edge(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "ShortName": item.get("ShortName"),
        "Gender": item.get("Gender"),
        "Locale": item.get("Locale"),
        "LocaleName": item.get("LocaleName"),
        "FriendlyName": item.get("FriendlyName"),
        "Status": item.get("Status"),
    }


@lru_cache(maxsize=1)
def _installed_fonts() -> set[str]:
    names: set[str] = set()
    try:
        import subprocess

        result = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, check=False)
        for line in (result.stdout or "").splitlines():
            for part in line.split(","):
                names.add(part.strip())
    except Exception:
        pass
    return names


class _LanguageMap(dict):
    """Dict-like view so older `LANGUAGES.get(code)` callers keep working."""

    def get(self, key, default=None):  # type: ignore[override]
        if key is None:
            return default
        try:
            return language_info(str(key))
        except Exception:
            return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        iso = iso_of(key)
        return any(item["code"] == key or item["iso"] == iso for item in catalog()["languages"])


class _VoiceMap(dict):
    def get(self, key, default=None):  # type: ignore[override]
        if key is None:
            return default if default is not None else []
        found = voices_for(str(key))
        return found if found else (default if default is not None else [])


LANGUAGES = _LanguageMap()
VOICE_PRESETS = _VoiceMap()
