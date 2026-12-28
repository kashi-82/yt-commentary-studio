"""Stage 2 — Ollama vision summaries and multilingual commentary + EDL."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Callable

import httpx

from studio.config import settings
from studio.schemas import AnalysisResult, EditCue, SceneCut, ScriptPackage
from studio.voices import iso_of, language_info
from studio.vram import unload_ollama, vram_manager

LogFn = Callable[[str], None]


STYLE_GUIDE = {
    "Documentary": "measured, cinematic, authoritative, curious",
    "Storytelling": "narrative arc, emotional stakes, vivid sensory detail",
    "Explainer": "clear cause-and-effect, concrete examples, no jargon walls",
    "High-Retention Hook": "pattern interrupts, open loops, punchy stakes every few seconds",
}


def build_commentary(
    analysis: AnalysisResult,
    *,
    language: str,
    style: str,
    enable_vision: bool = True,
    log: LogFn | None = None,
) -> ScriptPackage:
    log = log or (lambda _msg: None)
    scenes = list(analysis.scenes)
    if enable_vision:
        log("Running Ollama vision pass on scene keyframes")
        scenes = summarize_scenes(scenes, log=log)
        analysis.scenes = scenes

    log(f"Writing {language} {style} script")
    package = generate_script(analysis, language=language, style=style, log=log)
    if not package.cues:
        package.cues = build_fallback_cues(analysis, package)
    package = ensure_coverage(package, analysis, language=language, style=style, log=log)
    return package


def summarize_scenes(scenes: list[SceneCut], *, log: LogFn | None = None) -> list[SceneCut]:
    log = log or (lambda _msg: None)
    if not _ollama_ready():
        log("Ollama is offline; using visual placeholders")
        for scene in scenes:
            scene.summary = scene.summary or f"Scene {scene.index + 1} from {scene.start:.1f}s to {scene.end:.1f}s"
        return scenes

    def _load():
        return settings.ollama_vision_model

    updated: list[SceneCut] = []
    with vram_manager.occupy(f"ollama:{settings.ollama_vision_model}", _load, unloader=lambda _m: unload_ollama(settings.ollama_vision_model)):
        for scene in scenes:
            summary = scene.summary
            if scene.keyframe and Path(scene.keyframe).exists():
                try:
                    summary = _vision_caption(Path(scene.keyframe), scene)
                except Exception as exc:
                    log(f"Vision caption failed for scene {scene.index}: {exc}")
                    summary = summary or f"Visual beat {scene.index + 1}"
            scene.summary = summary or f"Visual beat {scene.index + 1}"
            updated.append(scene)
    return updated


WORDS_PER_SECOND = {
    "en": 2.45,
    "es": 2.50,
    "fr": 2.40,
    "de": 2.25,
    "pt": 2.40,
    "it": 2.40,
    "ur": 2.20,
    "hi": 2.20,
    "ar": 2.15,
    "tr": 2.25,
    "id": 2.35,
    "ru": 2.20,
    "ja": 3.10,
    "ko": 2.90,
    "zh": 3.20,
}


def words_per_second(language: str) -> float:
    return WORDS_PER_SECOND.get(iso_of(language), 2.35)


def spoken_units(text: str, language: str) -> int:
    iso = iso_of(language)
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    if iso in {"ja", "zh", "ko"}:
        compact = re.sub(r"\s+", "", cleaned)
        return max(len(compact) // 2, 1)
    return max(len(cleaned.split()), 1)


def target_word_count(duration: float, language: str) -> int:
    return max(int(round(max(duration, 1.0) * words_per_second(language))), 12)


def timeline_coverage(cues: list[EditCue], source_duration: float) -> float:
    if source_duration <= 0:
        return 1.0
    spans = sorted(
        (max(0.0, cue.source_start), min(source_duration, max(cue.source_end, cue.source_start)))
        for cue in cues
    )
    covered = 0.0
    cursor = 0.0
    for start, end in spans:
        if end <= cursor:
            continue
        covered += end - max(start, cursor)
        cursor = max(cursor, end)
    return min(covered / source_duration, 1.0)


def script_coverage(package: ScriptPackage, analysis: AnalysisResult) -> float:
    source_duration = max(analysis.duration, 0.1)
    spoken = spoken_units(package.script, package.language) / max(words_per_second(package.language), 0.1)
    spoken_ratio = min(spoken / source_duration, 1.0)
    cue_ratio = timeline_coverage(package.cues, source_duration) if package.cues else 0.0
    last_end = max((cue.source_end for cue in package.cues), default=0.0)
    reach = min(last_end / source_duration, 1.0)
    return min(spoken_ratio, max(cue_ratio, reach))


def _scene_windows(analysis: AnalysisResult) -> list[SceneCut]:
    scenes = list(analysis.scenes or [])
    duration = max(analysis.duration, 1.0)
    if not scenes:
        windows: list[SceneCut] = []
        cursor = 0.0
        index = 0
        while cursor < duration - 0.05:
            end = min(duration, cursor + 4.0)
            windows.append(SceneCut(index=index, start=cursor, end=end, summary=f"Scene {index + 1}"))
            cursor = end
            index += 1
        return windows
    # Split very long scenes so a 7B model still narrates every stretch of footage.
    expanded: list[SceneCut] = []
    for scene in scenes:
        start = scene.start
        while start < scene.end - 0.05:
            end = min(scene.end, start + 8.0)
            expanded.append(
                SceneCut(
                    index=len(expanded),
                    start=start,
                    end=end,
                    keyframe=scene.keyframe,
                    summary=scene.summary,
                )
            )
            start = end
    return expanded or [SceneCut(index=0, start=0.0, end=duration, summary="full source")]


def _chunk_scenes(scenes: list[SceneCut], window: float = 45.0) -> list[list[SceneCut]]:
    chunks: list[list[SceneCut]] = []
    current: list[SceneCut] = []
    chunk_start = scenes[0].start if scenes else 0.0
    for scene in scenes:
        if current and scene.end - chunk_start > window:
            chunks.append(current)
            current = []
            chunk_start = scene.start
        current.append(scene)
    if current:
        chunks.append(current)
    return chunks or [scenes]


def _transcript_for_window(analysis: AnalysisResult, start: float, end: float) -> str:
    bits = [
        segment.text.strip()
        for segment in analysis.transcript
        if segment.text and segment.end >= start and segment.start <= end
    ]
    return " ".join(bits).strip()


def generate_script(
    analysis: AnalysisResult,
    *,
    language: str,
    style: str,
    log: LogFn | None = None,
) -> ScriptPackage:
    log = log or (lambda _msg: None)
    if _ollama_ready():
        def _load():
            return settings.ollama_script_model

        try:
            with vram_manager.occupy(
                f"ollama:{settings.ollama_script_model}",
                _load,
                unloader=lambda _m: unload_ollama(settings.ollama_script_model),
            ):
                parsed = _ollama_script_chunked(analysis, language=language, style=style, log=log)
            if parsed:
                return parsed
            log("Ollama JSON parse failed; using structured fallback script")
        except Exception as exc:
            log(f"Ollama script generation failed ({exc}); using fallback")
    else:
        log("Ollama is offline; writing a structured fallback commentary script")
    return fallback_script(analysis, language=language, style=style)


def fallback_script(analysis: AnalysisResult, *, language: str, style: str) -> ScriptPackage:
    lang_label = language_info(language).get("label", language)
    topic = _topic_from_analysis(analysis)
    hook = _localized_hook(language, topic, style)
    scenes = _scene_windows(analysis)
    beats: list[str] = []
    wps = words_per_second(language)
    for index, scene in enumerate(scenes):
        bit = (
            _transcript_for_window(analysis, scene.start, scene.end)
            or scene.summary
            or f"scene {scene.index + 1}"
        )
        beat = _scene_beat(language, index, bit, style)
        need = max(int((scene.end - scene.start) * wps), 8)
        extra = 0
        while spoken_units(beat, language) < need and extra < 3:
            extra += 1
            beat = f"{beat} {_scene_beat(language, index + extra, bit, style)}"
        beats.append(beat)

    script = " ".join([hook, *beats])
    target = target_word_count(analysis.duration, language)
    # Keep writing until the spoken length can cover the source timeline.
    guard = 0
    while spoken_units(script, language) < int(target * 0.9) and guard < 12:
        scene = scenes[guard % len(scenes)]
        bit = scene.summary or _transcript_for_window(analysis, scene.start, scene.end) or topic
        extra_beat = _scene_beat(language, len(beats) + guard, bit, style)
        beats.append(extra_beat)
        script = " ".join([hook, *beats])
        guard += 1
    if spoken_units(script, language) > int(target * 1.25):
        beats = [_trim_to_units(beat, max(int(target / max(len(beats), 1)), 8), language) for beat in beats]
        script = " ".join([hook, *beats])

    title = _localized_title(language, topic, style)
    description = (
        f"{title}\n\n{hook}\n\n"
        f"A {style.lower()} commentary in {lang_label}, rewritten for native pacing.\n"
        f"#commentary #{language} #documentary"
    )
    tags = list(dict.fromkeys(["commentary", style.lower(), language, "documentary", "explainer", "storytelling"]))
    package = ScriptPackage(
        language=language,
        style=style,
        hook=hook,
        script=script,
        beats=beats,
        title=title[:95],
        description=description,
        tags=tags,
        cues=[],
    )
    package.cues = build_fallback_cues(analysis, package)
    return package


def build_fallback_cues(analysis: AnalysisResult, package: ScriptPackage) -> list[EditCue]:
    scenes = _scene_windows(analysis)
    lines = [package.hook, *package.beats] if package.beats else [package.script]
    lines = [ln.strip() for ln in lines if ln and ln.strip()]
    if not lines:
        lines = [package.script or "Watch closely."]
    # Spread narration across every scene window so the source timeline is covered.
    while len(lines) < len(scenes):
        lines.append(lines[-1])
    cues: list[EditCue] = []
    cursor = 0.0
    pans = ["left", "right", "up", "center", "down"]
    source_duration = max(analysis.duration, 1.0)
    for i, line in enumerate(lines):
        scene = scenes[min(i, len(scenes) - 1)] if i < len(scenes) else scenes[-1]
        if i >= len(scenes):
            # Extra beats continue through the last stretch instead of freezing one scene.
            scene = scenes[i % len(scenes)]
        units = max(spoken_units(line, package.language), 4)
        dur = max(units / words_per_second(package.language), 1.6)
        source_start = scene.start if i < len(scenes) else min(scene.start, source_duration - 0.4)
        source_end = max(scene.end, source_start + 0.4)
        cues.append(
            EditCue(
                start=cursor,
                end=cursor + dur,
                source_start=source_start,
                source_end=min(source_end, source_duration),
                narration=line,
                zoom=1.12 if i == 0 or i % 3 == 0 else 1.07,
                pan=pans[i % len(pans)],
                punch_in=(i == 0 or i % 4 == 0),
                emphasis=[w for w in line.split() if len(w) > 5][:3],
                chapter=f"Part {i + 1}" if i == 0 or i % 3 == 0 else None,
                lower_third=(scene.summary or "")[:48] or None,
            )
        )
        cursor += dur
    if cues:
        # Stretch cue source windows so the last cue reaches the end of the source.
        cues[0].source_start = 0.0
        cues[-1].source_end = source_duration
        if len(cues) >= 2:
            span = source_duration / len(cues)
            for index, cue in enumerate(cues):
                cue.source_start = min(index * span, max(source_duration - 0.4, 0.0))
                cue.source_end = source_duration if index == len(cues) - 1 else min(source_duration, (index + 1) * span + 0.15)
    return cues


def ensure_coverage(
    package: ScriptPackage,
    analysis: AnalysisResult,
    *,
    language: str,
    style: str,
    log: LogFn | None = None,
) -> ScriptPackage:
    log = log or (lambda _msg: None)
    coverage = script_coverage(package, analysis)
    if coverage >= 0.75 and package.cues:
        log(f"Commentary coverage {coverage:.0%} of {analysis.duration:.1f}s source")
        return package
    log(f"Coverage {coverage:.0%} is below 75%; expanding commentary across remaining scenes")
    filler = fallback_script(analysis, language=language, style=style)
    if spoken_units(package.script, language) < spoken_units(filler.script, language):
        package.script = f"{package.script} {filler.script}".strip()
        package.beats = list(package.beats) + list(filler.beats)
        if not package.hook:
            package.hook = filler.hook
    package.cues = build_fallback_cues(analysis, package)
    log(f"Expanded commentary coverage to {script_coverage(package, analysis):.0%}")
    return package


def _ollama_ready() -> bool:
    try:
        response = httpx.get(f"{settings.ollama_url}/api/tags", timeout=1.5)
        return response.status_code == 200
    except Exception:
        return False


def _vision_caption(image: Path, scene: SceneCut) -> str:
    payload = {
        "model": settings.ollama_vision_model,
        "prompt": (
            "Describe this video frame in two compact sentences for a documentary editor. "
            "Name the subject, action, setting, and any on-screen text. "
            f"Scene window: {scene.start:.2f}-{scene.end:.2f}s."
        ),
        "images": [base64.b64encode(image.read_bytes()).decode("ascii")],
        "stream": False,
        "keep_alive": 0,
    }
    response = httpx.post(f"{settings.ollama_url}/api/generate", json=payload, timeout=120.0)
    response.raise_for_status()
    return (response.json().get("response") or "").strip()


def _ollama_script_chunked(
    analysis: AnalysisResult,
    *,
    language: str,
    style: str,
    log: LogFn | None = None,
) -> ScriptPackage | None:
    log = log or (lambda _msg: None)
    scenes = _scene_windows(analysis)
    chunks = _chunk_scenes(scenes, window=45.0)
    packages: list[ScriptPackage] = []
    for index, chunk in enumerate(chunks):
        log(f"Writing commentary window {index + 1}/{len(chunks)} ({chunk[0].start:.1f}-{chunk[-1].end:.1f}s)")
        raw = _ollama_script(analysis, language=language, style=style, scenes=chunk, window_index=index)
        parsed = _parse_script_json(raw, language=language, style=style, analysis=analysis)
        if parsed:
            packages.append(parsed)
    if not packages:
        return None
    merged = packages[0]
    for extra in packages[1:]:
        merged.script = f"{merged.script} {extra.script}".strip()
        merged.beats.extend(extra.beats)
        merged.cues.extend(extra.cues)
        if extra.title and merged.title == "Untitled commentary":
            merged.title = extra.title
    if not merged.cues:
        merged.cues = build_fallback_cues(analysis, merged)
    return merged


def _ollama_script(
    analysis: AnalysisResult,
    *,
    language: str,
    style: str,
    scenes: list[SceneCut] | None = None,
    window_index: int = 0,
) -> str:
    lang_label = language_info(language).get("label", language)
    window = scenes or analysis.scenes
    scene_lines = [
        f"- {s.start:.2f}-{s.end:.2f}s: {s.summary or 'untitled scene'}"
        for s in window
    ]
    window_start = window[0].start if window else 0.0
    window_end = window[-1].end if window else analysis.duration
    transcript = _transcript_for_window(analysis, window_start, window_end) or analysis.full_text[:4000] or "(no speech detected)"
    target_words = target_word_count(max(window_end - window_start, 1.0), language)
    hook_line = (
        "Open with a 3-5 second curiosity/stakes hook."
        if window_index == 0
        else "Continue the narration from the previous window without repeating the hook."
    )
    prompt = f"""
You are a senior YouTube commentary writer. Write ORIGINAL {lang_label} narration.
Do NOT literally translate. Adapt culture, idioms, and spoken rhythm for native {lang_label} viewers.
Style: {style} ({STYLE_GUIDE.get(style, style)}).
{hook_line}
Cover EVERY scene in this window from {window_start:.2f}s to {window_end:.2f}s.
Write about {target_words} spoken words so the narration lasts as long as this footage.
Never summarize the whole video in two sentences.
Return ONLY valid JSON with keys:
hook, script, beats (array of spoken paragraphs), title, description, tags (array),
cues (array of objects with start, end, source_start, source_end, narration, zoom, pan,
punch_in, emphasis, chapter, lower_third).
Cue start/end are commentary timeline seconds. source_start/source_end refer to the original video.
zoom is 1.04-1.18. pan is left|right|up|down|center.

SOURCE DURATION: {analysis.duration:.2f}
WINDOW: {window_start:.2f}-{window_end:.2f}
TRANSCRIPT:
{transcript}

SCENES:
{chr(10).join(scene_lines) or "- full video"}
""".strip()
    payload = {
        "model": settings.ollama_script_model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": 0,
        "format": "json",
        "options": {"temperature": 0.7, "num_ctx": 4096},
    }
    response = httpx.post(f"{settings.ollama_url}/api/generate", json=payload, timeout=180.0)
    response.raise_for_status()
    return (response.json().get("response") or "").strip()


def _parse_script_json(
    raw: str,
    *,
    language: str,
    style: str,
    analysis: AnalysisResult,
) -> ScriptPackage | None:
    data = _extract_json(raw)
    if not data:
        return None
    cues = []
    for item in data.get("cues") or []:
        try:
            cues.append(
                EditCue(
                    start=float(item.get("start", 0)),
                    end=float(item.get("end", 0)),
                    source_start=float(item.get("source_start", 0)),
                    source_end=float(item.get("source_end", analysis.duration)),
                    narration=str(item.get("narration") or ""),
                    zoom=float(item.get("zoom") or 1.08),
                    pan=str(item.get("pan") or "center"),
                    punch_in=bool(item.get("punch_in")),
                    emphasis=list(item.get("emphasis") or []),
                    chapter=item.get("chapter"),
                    lower_third=item.get("lower_third"),
                )
            )
        except Exception:
            continue
    script = str(data.get("script") or data.get("hook") or "").strip()
    if not script:
        return None
    return ScriptPackage(
        language=language,
        style=style,
        hook=str(data.get("hook") or script.split(".")[0]),
        script=script,
        beats=[str(b) for b in (data.get("beats") or [])],
        title=str(data.get("title") or "Untitled commentary")[:95],
        description=str(data.get("description") or script),
        tags=[str(t) for t in (data.get("tags") or [])][:15],
        cues=cues,
    )


def _extract_json(raw: str) -> dict[str, Any] | None:
    raw = raw.strip()
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None


def _topic_from_analysis(analysis: AnalysisResult) -> str:
    if analysis.full_text:
        words = analysis.full_text.split()
        return " ".join(words[:6]).strip(" .,")
    if analysis.scenes and analysis.scenes[0].summary:
        return analysis.scenes[0].summary[:80]
    return "this footage"


def _localized_hook(language: str, topic: str, style: str) -> str:
    iso = iso_of(language)
    hooks = {
        "en": f"Stop scrolling — what happens in the next few seconds changes how you see {topic}.",
        "ur": f"ذرا رکیں — اگلے چند سیکنڈ میں جو ہوگا وہ {topic} کو دیکھنے کا انداز بدل دے گا۔",
        "hi": f"रुकिए — अगले कुछ सेकंड में जो होगा, वह {topic} को देखने का नज़रिया बदल देगा।",
        "es": f"Espera — lo que ocurre en los próximos segundos cambia por completo cómo ves {topic}.",
        "ar": f"توقّف لحظة — ما سيحدث في الثواني القادمة سيغيّر نظرتك إلى {topic}.",
        "fr": f"Attendez — ce qui se passe dans les prochaines secondes change votre regard sur {topic}.",
        "de": f"Kurz innehalten — was in den nächsten Sekunden passiert, verändert den Blick auf {topic}.",
        "pt": f"Espera — o que acontece nos próximos segundos muda a forma como você vê {topic}.",
        "tr": f"Dur — önümüzdeki birkaç saniyede olanlar {topic} konusuna bakışını değiştirecek.",
        "id": f"Tunggu — apa yang terjadi dalam beberapa detik ke depan mengubah cara kamu melihat {topic}.",
        "ru": f"Подождите — то, что произойдёт в ближайшие секунды, изменит ваш взгляд на {topic}.",
        "ja": f"止まってください。この数秒で起きることが、{topic}の見え方を変えます。",
        "ko": f"잠깐만요. 앞으로 몇 초 동안 벌어질 일이 {topic}을 보는 방식을 바꿉니다.",
        "it": f"Aspetta: quello che succede nei prossimi secondi cambia il modo in cui vedi {topic}.",
        "zh": f"先别划走。接下来几秒发生的事，会改变你看待{topic}的方式。",
        "fa": f"کمی صبر کنید — آنچه در چند ثانیه آینده رخ می‌دهد نگاه شما به {topic} را عوض می‌کند.",
        "he": f"רגע — מה שיקרה בשניות הקרובות ישנה את הדרך שבה אתם רואים את {topic}.",
        "ps": f"لږ تم شئ — په راتلونکو څو ثانیو کې چې څه کېږي، ستاسو د {topic} لید به بدل کړي.",
    }
    hook = hooks.get(iso)
    if not hook:
        label = language_info(language).get("language_name") or language_info(language).get("label") or language
        hook = f"[{label}] Stop scrolling — what happens in the next few seconds changes how you see {topic}."
    if style == "High-Retention Hook":
        return hook
    if style == "Explainer":
        explain = {
            "en": f"Here is the simple version of {topic}, and why the details actually matter.",
            "ur": f"{topic} کی سادہ وضاحت یہ ہے، اور تفصیل اس لیے اہم ہے کیونکہ نتیجہ یہیں سے بدلتا ہے۔",
            "hi": f"{topic} का सरल रूप यही है, और बारीकियाँ इसलिए मायने रखती हैं क्योंकि नतीजा यहीं बदलता है।",
        }
        return explain.get(iso, hook)
    return hook


def _scene_beat(language: str, index: int, bit: str, style: str) -> str:
    iso = iso_of(language)
    cleaned = bit.strip().rstrip(".!?")[:140]
    templates = {
        "en": "Scene {n}: {bit}. Watch what changes here and why it matters.",
        "ur": "منظر {n}: {bit}۔ یہاں جو بدلتا ہے اسے غور سے دیکھیں۔",
        "hi": "दृश्य {n}: {bit}। यहाँ जो बदलता है, उसे ध्यान से देखें।",
        "ar": "المشهد {n}: {bit}. راقب ما الذي يتغيّر هنا ولماذا يهم.",
        "es": "Escena {n}: {bit}. Mira qué cambia aquí y por qué importa.",
    }
    template = templates.get(iso) or "Scene {n}: {bit}. Watch what changes here and why it matters."
    return template.format(n=index + 1, bit=cleaned)


def _trim_to_units(text: str, limit: int, language: str) -> str:
    iso = iso_of(language)
    if iso in {"ja", "zh", "ko"}:
        compact = text.strip()
        return compact[: max(limit * 2, 8)]
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]).rstrip(".,;:") + "."


def _localized_beat(language: str, index: int, bit: str, style: str) -> str:
    iso = iso_of(language)
    templates = {
        "en": "Watch this beat closely: {bit}. The important part is not the surface action, it is the consequence.",
        "ur": "اس لمحے کو غور سے دیکھیں: {bit}۔ اصل بات سطح پر نظر آنے والی حرکت نہیں، اس کا نتیجہ ہے۔",
        "hi": "इस पल को ध्यान से देखें: {bit}। असली बात सतह पर दिखने वाली हरकत नहीं, उसका असर है।",
        "es": "Mira este momento con calma: {bit}. Lo importante no es el gesto, es la consecuencia.",
        "ar": "انظر إلى هذه اللحظة بهدوء: {bit}. المهم ليس الحركة الظاهرة، بل أثرها.",
        "fr": "Regardez ce moment de près : {bit}. L'essentiel n'est pas le geste, c'est la conséquence.",
        "de": "Schau dir diesen Moment genau an: {bit}. Entscheidend ist nicht die Geste, sondern die Folge.",
        "pt": "Olhe este momento com atenção: {bit}. O importante não é o gesto, é a consequência.",
        "tr": "Bu ana dikkat et: {bit}. Önemli olan görünen hareket değil, sonucudur.",
        "id": "Perhatikan momen ini: {bit}. Yang penting bukan gerakannya, melainkan akibatnya.",
        "ru": "Посмотрите на этот момент внимательно: {bit}. Важно не само действие, а его последствие.",
        "ja": "この瞬間をよく見てください。{bit}。大切なのは表面の動きではなく、その結果です。",
        "ko": "이 장면을 자세히 보세요. {bit}. 중요한 것은 겉으로 보이는 동작이 아니라 그 결과입니다.",
        "it": "Guarda questo momento con attenzione: {bit}. Conta la conseguenza, non solo il gesto.",
        "zh": "请仔细看这一幕：{bit}。关键不在表面动作，而在它带来的结果。",
        "fa": "این لحظه را با دقت ببینید: {bit}. مهم حرکت ظاهری نیست، پیامد آن است.",
        "he": "הביטו ברגע הזה מקרוב: {bit}. מה שחשוב הוא לא המחווה, אלא התוצאה.",
        "ps": "دې شیبې ته په غور وګورئ: {bit}. مهمه خبره ظاهري حرکت نه، بلکې پایله ده.",
    }
    cleaned = bit.strip().rstrip(".!?")[:180]
    template = templates.get(iso)
    if not template:
        label = language_info(language).get("language_name") or language
        template = f"[{label}] Watch this beat closely: {{bit}}. The important part is the consequence."
    return template.format(bit=cleaned)


def _localized_title(language: str, topic: str, style: str) -> str:
    iso = iso_of(language)
    titles = {
        "en": f"{topic}: the detail most people miss",
        "ur": f"{topic}: وہ تفصیل جو اکثر لوگ نظرانداز کر دیتے ہیں",
        "hi": f"{topic}: वह बात जो ज़्यादातर लोग छोड़ देते हैं",
        "es": f"{topic}: el detalle que casi nadie nota",
        "ar": f"{topic}: التفصيل الذي يغفله معظم الناس",
        "fr": f"{topic} : le détail que presque personne ne voit",
        "de": f"{topic}: das Detail, das die meisten übersehen",
        "pt": f"{topic}: o detalhe que quase ninguém percebe",
        "tr": f"{topic}: çoğu kişinin kaçırdığı ayrıntı",
        "id": f"{topic}: detail yang sering terlewat",
        "ru": f"{topic}: деталь, которую почти никто не замечает",
        "ja": f"{topic}：多くの人が見逃すポイント",
        "ko": f"{topic}: 대부분이 놓치는 디테일",
        "it": f"{topic}: il dettaglio che quasi nessuno nota",
        "zh": f"{topic}：多数人忽略的细节",
        "fa": f"{topic}: جزئیاتی که بیشتر مردم از دست می‌دهند",
        "he": f"{topic}: הפרט שרוב האנשים מפספסים",
        "ps": f"{topic}: هغه تفصيل چې ډېری خلک یې له پامه غورځوي",
    }
    if iso in titles:
        return titles[iso]
    label = language_info(language).get("language_name") or language
    return f"{topic}: the detail most people miss ({label})"
