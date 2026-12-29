from studio.voices import (
    MULTILINGUAL_FOR,
    catalog,
    classify_voice,
    default_voice_id,
    parse_voice_id,
    resolve_language,
    search_catalog,
    voices_for,
    voices_payload,
)


def test_catalog_loads_full_kokoro_and_edge_snapshot() -> None:
    data = catalog()
    assert data["counts"]["languages"] >= 100
    assert data["counts"]["iso_languages"] >= 70
    assert data["counts"]["kokoro"] == 54
    assert data["counts"]["edge"] >= 300
    assert data["counts"]["voices"] == data["counts"]["kokoro"] + data["counts"]["edge"] + data["counts"]["libra"]
    kokoro_ids = {
        voice["voice"]
        for items in data["voices"].values()
        for voice in items
        if voice["engine"] == "kokoro"
    }
    assert "af_heart" in kokoro_ids
    assert "bm_george" in kokoro_ids
    assert len(kokoro_ids) == 54


def test_every_voice_has_tier_and_badge() -> None:
    data = catalog()
    allowed = {
        "ultra": "🔥",
        "recommended": "⭐",
        "standard": "",
    }
    for items in data["voices"].values():
        for voice in items:
            assert voice["tier"] in allowed
            assert voice["badge"] == allowed[voice["tier"]]
            assert voice["gender"] in {"male", "female"}
            if voice["badge"]:
                assert voice["display_label"].startswith(voice["badge"])
            else:
                assert not voice["display_label"].startswith(("🔥", "⭐"))


def test_flagship_and_top_pick_classification() -> None:
    assert classify_voice("edge", "en-US-AndrewMultilingualNeural") == ("ultra", "🔥")
    assert classify_voice("edge", "en-US-AvaMultilingualNeural") == ("ultra", "🔥")
    assert classify_voice("edge", "en-US-BrianMultilingualNeural") == ("ultra", "🔥")
    assert classify_voice("edge", "en-US-EmmaMultilingualNeural") == ("ultra", "🔥")
    assert classify_voice("edge", "en-US-SteffanNeural") == ("ultra", "🔥")
    assert classify_voice("edge", "en-US-ChristopherNeural") == ("ultra", "🔥")
    assert classify_voice("kokoro", "af_heart") == ("ultra", "🔥")
    assert classify_voice("kokoro", "af_bella") == ("ultra", "🔥")
    assert classify_voice("kokoro", "am_michael") == ("ultra", "🔥")
    assert classify_voice("kokoro", "bm_george") == ("ultra", "🔥")
    assert classify_voice("kokoro", "bf_emma") == ("ultra", "🔥")
    assert classify_voice("edge", "ur-PK-AsadNeural") == ("recommended", "⭐")
    assert classify_voice("edge", "hi-IN-SwaraNeural") == ("recommended", "⭐")
    assert classify_voice("edge", "en-US-JennyNeural") == ("recommended", "⭐")
    assert classify_voice("edge", "en-US-AnaNeural") == ("standard", "")
    assert classify_voice("kokoro", "af_sky") == ("standard", "")


def test_voices_are_sorted_ultra_then_recommended_then_standard() -> None:
    data = catalog()
    order = {"ultra": 0, "recommended": 1, "standard": 2}
    for locale, items in data["voices"].items():
        ranks = [order[voice["tier"]] for voice in items]
        if locale in MULTILINGUAL_FOR:
            # Native voices lead there, because the first voice is the default.
            native = [v["voice"].startswith(locale) for v in items]
            assert native == sorted(native, reverse=True), locale
            continue
        # The first voice is the default, and Libra is only there to choose, so it never comes first when others exist.
        if any(voice["engine"] != "libra" for voice in items):
            assert items[0]["engine"] != "libra", locale
        assert ranks[1:] == sorted(ranks[1:]), locale
        if any(voice["tier"] == "ultra" and voice["engine"] != "libra" for voice in items):
            assert items[0]["tier"] == "ultra"
    payload = voices_payload()
    ranks = [order[voice["tier"]] for voice in payload["voices"]]
    assert ranks == sorted(ranks)
    ultra_count = sum(1 for voice in payload["voices"] if voice["tier"] == "ultra")
    recommended_count = sum(1 for voice in payload["voices"] if voice["tier"] == "recommended")
    standard_count = sum(1 for voice in payload["voices"] if voice["tier"] == "standard")
    assert ultra_count >= 10
    assert recommended_count >= 20
    assert standard_count >= 20
    assert recommended_count < len(payload["voices"]) / 2


def test_language_aliases_and_default_voices() -> None:
    assert resolve_language("en") == "en-US"
    assert resolve_language("ur") == "ur-PK"
    assert resolve_language("Turkish") == "tr-TR"
    engine, voice = parse_voice_id(default_voice_id("ur"))
    assert engine == "edge"
    assert voice.startswith("ur-PK-")
    for language in ("tr", "ja", "id", "ru", "ar", "ur", "hi"):
        presets = voices_for(language)
        assert presets, language
        assert presets[0]["id"] == default_voice_id(language)


def test_search_and_top_realistic_filter() -> None:
    urdu = search_catalog("urdu")
    assert {item["code"] for item in urdu["languages"]} >= {"ur-PK"}
    top = search_catalog("", top_only=True)
    assert top["counts"]["voices"] < catalog()["counts"]["voices"]
    for items in top["voices"].values():
        assert items
        assert all(voice["tier"] in {"ultra", "recommended"} for voice in items)
