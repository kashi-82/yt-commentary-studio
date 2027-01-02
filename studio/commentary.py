"""Stage 2 — Ollama vision summaries and multilingual commentary + EDL."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Callable

from studio import llama, llm
from studio.config import settings
from studio.ffmpeg_tools import JobCancelled
from studio.schemas import AnalysisResult, EditCue, SceneCut, ScriptBrief, ScriptPackage
from studio.script_lint import SCRIPT_RANGES, lint_lines, score_hook
from studio.variety import SHAPES, Plan, likeness, phrases, repeated_phrase
from studio.voices import iso_of, language_info

LogFn = Callable[[str], None]


STYLE_GUIDE = {
    "Documentary": "measured, cinematic, authoritative, curious",
    "Storytelling": "narrative arc, emotional stakes, vivid sensory detail",
    "Explainer": "clear cause-and-effect, concrete examples, no jargon walls",
    "High-Retention Hook": "quick and direct, spoken like a friend with news. A new surprise or reason every few seconds, "
                           "and each answer opens the next question. Full sentences, never clipped fragments",
    "Movie Recap": "a friend retelling a film scene: present tense, who wants what, what stands in the way, and the turn. "
                   "Say what a look or a silence means. Call people by what is visible when no name is given",
    "Funny Reaction": "dry, playful and quick. Tease the situation, never the person's looks. One small joke per moment, "
                      "short sentences, comic understatement",
    "Mystery": "quiet and tense. One clue at a time, facts before theories, and clear words for what is not known",
    "Expert Breakdown": "a professional who has done this for years: names the technique, says what a beginner would miss, "
                        "and judges the quality",
    "News Report": "neutral and exact. The most important fact first, then who, what, where and why it matters. No opinions",
    "Motivational": "warm and direct. The effort behind each step, one honest lesson from what happens, no empty slogans",
}


def build_commentary(
    analysis: AnalysisResult,
    *,
    language: str,
    style: str,
    enable_vision: bool = True,
    brief: ScriptBrief | None = None,
    speed: float = 1.0,
    plan: Plan | None = None,
    quality: str = "Fast",
    known: str = "",
    log: LogFn | None = None,
) -> ScriptPackage:
    log = log or (lambda _msg: None)
    if enable_vision and any(not scene.summary for scene in analysis.scenes):
        log("Running Ollama vision pass on scene keyframes")
        analysis.scenes = summarize_scenes(list(analysis.scenes), log=log)

    log(f"Writing {language} {style} script")
    package = generate_script(analysis, language=language, style=style, brief=brief, speed=speed, plan=plan, quality=quality, known=known, log=log)
    if not package.cues:
        package.cues = build_fallback_cues(analysis, package)
    coverage = script_coverage(package, analysis, speed=speed)
    log(f"Commentary covers {coverage:.0%} of {analysis.duration:.1f}s source")
    return package


def pick_vision_scenes(scenes: list[SceneCut], *, per_minute: float = 6.0, floor: int = 12) -> list[int]:
    """Choose which scenes earn a caption: all of them for short clips, an even spread for long ones."""
    usable = [i for i, s in enumerate(scenes) if s.keyframe and Path(s.keyframe).exists()]
    if not usable:
        return []
    duration = max(scenes[-1].end - scenes[0].start, 1.0)
    limit = max(int(duration / 60.0 * per_minute), floor)
    if len(usable) <= limit:
        return usable
    # One pick per equal time slot, preferring the longest scene that starts in it.
    slot = duration / limit
    best: dict[int, int] = {}
    for i in usable:
        key = min(int((scenes[i].start - scenes[0].start) / slot), limit - 1)
        if key not in best or _span(scenes[i]) > _span(scenes[best[key]]):
            best[key] = i
    return sorted(best.values())


def _span(scene: SceneCut) -> float:
    return scene.end - scene.start


def summarize_scenes(scenes: list[SceneCut], *, log: LogFn | None = None) -> list[SceneCut]:
    log = log or (lambda _msg: None)
    if not _ollama_ready():
        log("WARNING: Ollama is offline, so the script will be written without looking at the video")
        return scenes
    model = settings.ollama_vision_model
    picks = pick_vision_scenes(scenes)
    failed = 0
    with llm.loaded(model):
        for count, index in enumerate(picks, start=1):
            scene = scenes[index]
            if scene.summary:
                continue
            log(f"Looking at scene {count}/{len(picks)}")
            try:
                scene.summary = _vision_caption(Path(scene.keyframe), scene)
            except JobCancelled:
                raise
            except Exception as exc:
                failed += 1
                log(f"Vision caption failed for scene {index}: {exc}")
    if failed:
        log(f"WARNING: {failed} of {len(picks)} scenes could not be described")
    # Scenes that were skipped borrow the nearest description so the writer has context.
    known = [i for i in picks if scenes[i].summary]
    for index, scene in enumerate(scenes):
        if not scene.summary and known:
            nearest = min(known, key=lambda i: abs(i - index))
            scene.summary = scenes[nearest].summary
    return scenes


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


def target_word_count(duration: float, language: str, speed: float = 1.0) -> int:
    """Words that fill the duration. A faster voice needs more of them."""
    return max(int(round(max(duration, 1.0) * words_per_second(language) * speed)), 12)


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


def script_coverage(package: ScriptPackage, analysis: AnalysisResult, *, speed: float = 1.0) -> float:
    source_duration = max(analysis.duration, 0.1)
    spoken = spoken_units(package.script, package.language) / max(words_per_second(package.language) * speed, 0.1)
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
    brief: ScriptBrief | None = None,
    speed: float = 1.0,
    plan: Plan | None = None,
    quality: str = "Fast",
    known: str = "",
    log: LogFn | None = None,
) -> ScriptPackage:
    log = log or (lambda _msg: None)
    if not has_material(analysis):
        # A model with nothing to go on invents a story, which is worse than a plain template.
        log("WARNING: nothing is known about this video (no scene descriptions and no speech); used a basic template script")
    elif _ollama_ready() or llama.is_local(llm.writer_model(quality)):
        models = [llm.writer_model(quality), settings.ollama_script_model]
        if quality == "Story":
            models.insert(1, llm.writer_model("Best"))
        for model in dict.fromkeys(models):
            try:
                with llm.loaded(model):
                    return write_story(
                        analysis, language=language, style=style, brief=brief or ScriptBrief(), speed=speed,
                        plan=plan, model=model, known=known, log=log,
                    )
            except JobCancelled:
                raise
            except Exception as exc:
                reason = str(exc)
                log(f"{model} could not write the script: {reason}")
        log(f"WARNING: script model failed ({reason}); used a basic template script instead")
    else:
        log("WARNING: Ollama is offline; used a basic template script instead")
    return fallback_script(analysis, language=language, style=style)


def has_material(analysis: AnalysisResult) -> bool:
    return any(s.summary for s in analysis.scenes) or any(t.words for t in analysis.transcript)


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
                lower_third=None,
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


def _ollama_ready() -> bool:
    return llm.ollama_ready()


def _vision_caption(image: Path, scene: SceneCut) -> str:
    from PIL import Image

    with Image.open(image) as frame:
        frame = frame.convert("RGB")
        frame.thumbnail((settings.vision_max_side, settings.vision_max_side))
        buffer = io.BytesIO()
        frame.save(buffer, "JPEG", quality=88)
    text = llm.generate(
        settings.ollama_vision_model,
        "In one or two plain sentences, say exactly what is happening in this video frame: who or what, "
        "the action, the tool in use and what it does to the material. Name only what is clearly visible; do not guess. "
        "Ignore watermarks. Do not mention the frame, image or camera.",
        images=[buffer.getvalue()],
        temperature=0.1,
        num_predict=90,
    )
    return " ".join(text.split())


OUTLINE_SCHEMA = {
    "type": "object",
    "properties": {
        "truth": {"type": "string"},
        "angle": {"type": "string"},
        "payoff": {"type": "string"},
        "facts": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "title": {"type": "string"},
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
    },
    "required": ["truth", "angle", "payoff", "facts", "title", "description", "tags"],
}

HOOKS_SCHEMA = {
    "type": "object",
    "properties": {"hooks": {"type": "array", "items": {"type": "string"}, "minItems": 6, "maxItems": 6}},
    "required": ["hooks"],
}

NOTES_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["id", "text"],
            },
        }
    },
    "required": ["notes"],
}

THUMBNAIL_SCHEMA = {
    "type": "object",
    "properties": {"texts": {"type": "array", "items": {"type": "string"}, "minItems": 8, "maxItems": 8}},
    "required": ["texts"],
}

BEATS_SCHEMA = {
    "type": "object",
    "properties": {
        "beats": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scene": {"type": "integer"},
                    "text": {"type": "string"},
                    "emphasis": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
                },
                "required": ["scene", "text", "emphasis"],
            },
        },
        "label": {"type": "string"},
    },
    "required": ["beats", "label"],
}

FALSE_SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "wrong": {"type": "string"}},
                "required": ["id", "wrong"],
            },
        }
    },
    "required": ["lines"],
}
REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["id", "text"],
            },
        }
    },
    "required": ["lines"],
}

REGISTER = {
    "en": "Use contractions and short clauses, the way a sharp friend explains something.",
    "es": "Usa español hablado natural, con frases cortas. Trata al espectador de tú.",
    "ur": "روزمرہ کی بول چال والی اردو لکھیں۔ ہندی کے الفاظ کی جگہ اردو کے عام الفاظ استعمال کریں۔",
    "hi": "बोलचाल की हिंदी लिखें। आम अंग्रेज़ी शब्द देवनागरी में चल सकते हैं।",
    "ar": "اكتب بعربية فصحى سهلة ومحكية بجمل قصيرة.",
}


LOCALIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "hooks": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "title": {"type": "string"},
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
        "thumbnail_texts": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
    },
    "required": ["hooks", "title", "description", "tags", "thumbnail_texts"],
}


def _exactly(schema: dict[str, Any], field: str, count: int) -> dict[str, Any]:
    """Force the list length, so the model cannot skip or merge moments."""
    fields = dict(schema["properties"])
    fields[field] = {**fields[field], "minItems": count, "maxItems": count}
    return {**schema, "properties": fields}


def _native_only(text: str, language: str) -> str:
    """Drop the English glosses in brackets that the model likes to add after a translated term."""
    if iso_of(language) in SCRIPT_RANGES:
        text = re.sub(r"\s*\([A-Za-z][^)]*\)", "", text)
    return " ".join(text.split())


def localize_story(
    master: ScriptPackage, *, language: str, brief: ScriptBrief | None = None, log: LogFn | None = None
) -> ScriptPackage:
    """Retell a finished English script in another language, line by line.

    Small local models plan far better in English, so the facts and the order come from there.
    """
    log = log or (lambda _msg: None)
    brief = brief or ScriptBrief()
    label = language_info(language).get("label", language)
    rules = "\n".join(
        line
        for line in (
            f"You are a popular YouTube narrator and a native speaker of {label}. "
            f"Retell this English narration in the {label} people really speak.",
            REGISTER.get(iso_of(language), ""),
            "First understand what happens in the video, then say it the way a local would. Never translate word for word.",
            "Pick the meaning that fits the video: in woodworking, nails are the metal ones, not fingernails.",
            "Keep every fact and the order. Do not add claims. Each line must be a complete, correct sentence of similar length.",
            f"Write only in the normal {label} script, with no Latin letters. For tools and materials use the word locals say, "
            "even when it comes from English, spelled in that script. Keep digits as digits.",
            f"Channel voice: {brief.channel_notes[:600]}" if brief.channel_notes else "",
        )
        if line
    )
    model = llm.language_model()
    package = master.model_copy(deep=True, update={"language": language})
    log(f"Retelling the script in {label}")
    with llm.loaded(model):
        # Digits survive translation; spelled-out numbers sometimes change.
        english = [_digits(cue.narration) for cue in package.cues]
        texts = list(english)
        size = 14
        for offset in range(0, len(texts), size):
            batch = english[offset : offset + size]
            listing = "\n".join(f"[{i}] {text}" for i, text in enumerate(batch))
            data = llm.generate_json(
                model,
                f"{rules}\n\nVIDEO: {master.title}\n\nReturn one line per number, with the same id.\n\nLINES:\n{listing}",
                _exactly(REWRITE_SCHEMA, "lines", len(batch)),
                temperature=0.3,
                num_predict=2000,
            )
            for order, item in enumerate(data["lines"]):
                text = _native_only(str(item.get("text") or ""), language)
                if not text:
                    raise ValueError("a line came back empty")
                texts[offset + order] = text
        log(f"Proofreading the {label} script")
        texts = _proofread(model, label, language, master.title, english, texts, log)
        data = llm.generate_json(
            model,
            f"""{rules}

This is the information for the same video. Write each item in natural {label}.
title: at most 70 characters, makes people curious. thumbnail_texts: one for each English text, 2 to 4 short, punchy words
that a native speaker would put on a thumbnail. Keep numbers in digits.

SCRIPT: {" ".join(texts)[:1500]}
TITLE: {master.title}
DESCRIPTION: {master.description}
HOOK OPTIONS: {" | ".join(master.hook_options[:3])}
THUMBNAIL TEXTS: {" | ".join(master.thumbnail_texts)}
TAGS: {", ".join(master.tags)}""",
            LOCALIZE_SCHEMA,
            temperature=0.3,
            num_predict=2000,
        )
        # The model sometimes leaves list brackets and quotes at the ends of short texts.
        clean = lambda name: [t for t in (_native_only(str(x), language).strip("[]{}\"',، ") for x in data.get(name) or []) if t]
        package.title = (_native_only(str(data.get("title") or ""), language) or master.title)[:95]
        package.description = _native_only(str(data.get("description") or ""), language) or master.description
        package.hook_options = clean("hooks")
        package.tags = list(dict.fromkeys(tag.lstrip("#").strip() for tag in clean("tags")))
        thumbs = list(zip(master.thumbnail_texts, clean("thumbnail_texts")))
        checked = _proofread(
            model, label, language, master.title, [master.title, *(a for a, _ in thumbs)], [package.title, *(b for _, b in thumbs)], log
        )
        package.title = checked[0][:95]
        # A wrong number on the thumbnail is worse than one design fewer.
        package.thumbnail_texts = [b for (a, _), b in zip(thumbs, checked[1:]) if _numbers(a) == _numbers(b)]
        texts = _repair_lines(texts, rules=rules, language=language, brief=brief, log=log, model=model)
    for cue, text in zip(package.cues, texts):
        cue.narration = text
        # The English emphasis words do not exist in the new line.
        cue.emphasis = []
    return retime_package(package)


def _proofread(
    model: str, label: str, language: str, title: str, english: list[str], texts: list[str], log: LogFn
) -> list[str]:
    """Second look by the same model. It returns only what it corrects, which keeps this pass short."""
    fixed = list(texts)
    size = 14
    for offset in range(0, len(texts), size):
        part = range(offset, min(offset + size, len(texts)))
        wrong = [i - offset for i in part if _numbers(english[i]) != _numbers(texts[i])]
        listing = "\n".join(f"[{i - offset}] English: {english[i]}\n    {label}: {texts[i]}" for i in part)
        try:
            data = llm.generate_json(
                model,
                f"""You are a strict {label} editor. These {label} lines will be read aloud in a video.
Look for wrong words, words that do not exist, spelling, gender and number agreement, and phrases no native speaker would say.
Return only the lines that need a correction, with their id and the full corrected line. Return an empty list if all are correct.
Keep the facts, the length, the {label} script, and every number in the same digits as the English.
{f"The numbers are wrong or missing in these lines: {wrong}" if wrong else ""}
VIDEO: {title}
{listing}""",
                REWRITE_SCHEMA,
                temperature=0.1,
                num_predict=2000,
            )
        except JobCancelled:
            raise
        except Exception as exc:
            log(f"Proofreading skipped: {exc}")
            break
        for item in data.get("lines") or []:
            index = item.get("id")
            text = _native_only(str(item.get("text") or ""), language)
            if not isinstance(index, int) or not 0 <= index < len(part) or not text:
                continue
            at = offset + index
            # A correction may not break a number that was right.
            if _numbers(english[at]) == _numbers(text) or _numbers(english[at]) != _numbers(fixed[at]):
                fixed[at] = text
    return fixed


_ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: i * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_NUMBER_WORDS = re.compile(
    rf"\b(?:({'|'.join(_TENS)})(?:[- ]({'|'.join(list(_ONES)[1:10])}))?|({'|'.join(list(_ONES)[11:])}))\b(?! (?:hundred|thousand|million))", re.I
)


def _digits(text: str) -> str:
    """Write the numbers from eleven to ninety-nine as digits: "forty-five" becomes "45"."""

    def swap(match: re.Match[str]) -> str:
        tens, one, teen = match.groups()
        return str(_ONES[teen.lower()] if teen else _TENS[tens.lower()] + (_ONES[one.lower()] if one else 0))

    return _NUMBER_WORDS.sub(swap, text)


def _numbers(text: str) -> list[str]:
    """All numbers in a line in one form, whichever digits the language uses."""
    return sorted(str(int(number)) for number in re.findall(r"\d+", text))


def _voice_rules(language: str, style: str, brief: ScriptBrief) -> str:
    label = language_info(language).get("label", language)
    lines = [
        f"Write ORIGINAL spoken narration in {label}. Never translate word for word from English.",
        f"Style: {style} ({STYLE_GUIDE.get(style, style)}).",
        REGISTER.get(iso_of(language), ""),
        "Tie each line to what is happening on screen, then add what the picture does not say: why it is done, "
        "what it prevents, or what comes next.",
        "The original speech knows the footage better than the picture notes. Where they disagree, believe the speech, "
        "but never copy its sentences.",
        "Stay true to the material below. Never contradict it, and never invent failures, accidents, names, numbers or quotes.",
        "No greetings, no hype, no talk of the video, scene or camera. Vary sentence length. Statements beat questions.",
    ]
    if brief.channel_notes:
        lines.append(f"Channel voice: {brief.channel_notes[:600]}")
    if brief.banned_phrases:
        lines.append("Never use: " + "; ".join(brief.banned_phrases[:30]))
    if brief.example_scripts:
        lines.append("Match the tone of these examples, not their content:")
        lines.extend(f"---\n{item[:700]}" for item in brief.example_scripts[:2])
    return "\n".join(line for line in lines if line)


def _evenly(items: list[Any], limit: int) -> list[Any]:
    if len(items) <= limit:
        return items
    return [items[int(i * len(items) / limit)] for i in range(limit)]


def write_story(
    analysis: AnalysisResult,
    *,
    language: str,
    style: str,
    brief: ScriptBrief,
    speed: float = 1.0,
    plan: Plan | None = None,
    model: str | None = None,
    known: str = "",
    log: LogFn,
) -> ScriptPackage:
    """Outline first, then one call per 45-second window, then fix only the weak lines.

    known: what studio.story found out about the video.
    """
    model = model or settings.ollama_script_model
    rules = _voice_rules(language, style, brief)
    scenes = _scene_windows(analysis)
    duration = max(analysis.duration, 1.0)

    log("Planning the angle and hooks")
    overview = "\n".join(f"- {s.start:.0f}s: {s.summary}" for s in _evenly([s for s in scenes if s.summary], 40))
    speech = "\n".join(f"- {t.start:.0f}s: {t.text}" for t in _evenly([t for t in analysis.transcript if t.words], 60))
    schema, telling = OUTLINE_SCHEMA, ""
    if plan and plan.shapes:
        schema = {
            **OUTLINE_SCHEMA,
            "properties": {
                "truth": {"type": "string"},
                "shape": {"type": "string", "enum": plan.shapes},
                **OUTLINE_SCHEMA["properties"],
            },
            "required": ["shape", *OUTLINE_SCHEMA["required"]],
        }
        telling = "shape: the story shape that fits this footage best.\n" + "\n".join(
            f"- {name}: {SHAPES[name]}" for name in plan.shapes
        )
        if plan.titles:
            telling += "\nThe title must be built differently from these earlier titles: " + " | ".join(plan.titles[-6:])
    outline = llm.generate_json(
        model,
        f"""You plan YouTube commentary that keeps people watching.
{rules}

First work out what is really going on. The picture notes come from single frames, so they can miss a trick, a joke or
an illusion and describe only how it looks. The original speech knows. Believe it where the two differ.
truth: two plain sentences that explain what this really is and how it works or why it is done.
Copy places and directions exactly from the speech, such as on top, inside or empty.
angle: one sentence on what makes this result worth watching. It must fit the truth.
payoff: the finished result shown at the end. facts: what is done, in order, each with its practical reason.
title: under 70 characters, names the subject. tags: search terms.
{telling}

LENGTH: {duration:.0f} seconds
ORIGINAL SPEECH:
{speech[:6000] or "- none"}
PICTURE NOTES:
{overview[:6000] or "- no visual notes"}
{"CHECKED FACTS, which are right where anything above differs:" + chr(10) + known if known else ""}""",
        schema,
        temperature=0.6,
        num_predict=1100,
    )
    shape = str(outline.get("shape") or "")
    if shape in SHAPES:
        log(f"Story shape: {shape}")
        rules += f"\nStory shape: {SHAPES[shape]}"
    ranked = write_hooks(
        outline, f"{overview[:1500]}\nORIGINAL SPEECH:\n{speech[:1500] or '- none'}",
        language=language, brief=brief, plan=plan, rules=rules, model=model,
    )
    hook = ranked[0] if ranked else _localized_hook(language, _topic_from_analysis(analysis), style)

    beats: list[dict[str, Any]] = []
    chunks = _chunk_scenes(scenes, window=45.0)
    for index, chunk in enumerate(chunks):
        log(f"Writing part {index + 1}/{len(chunks)} ({chunk[0].start:.0f}-{chunk[-1].end:.0f}s)")
        beats.extend(
            _write_window(
                analysis,
                chunk,
                rules=rules,
                outline=outline,
                hook=hook,
                previous=beats[-1]["text"] if beats else hook,
                first=index == 0,
                last=index == len(chunks) - 1,
                language=language,
                speed=speed,
                chapter=len(chunks) > 1,
                model=model,
            )
        )
    if not beats:
        raise ValueError("the model returned no narration")

    lines = [hook, *[b["text"] for b in beats]]
    material = (
        f"THE TRUTH: {outline.get('truth')}\n{known}\nORIGINAL SPEECH:\n{speech[:2000] or '- none'}\n"
        f"PICTURE NOTES, which may only describe how it looks:\n{overview[:2400] or '- no visual notes'}"
    )
    log("Checking the script against the footage")
    lines = _repair_lines(
        lines, false=find_false_lines(lines, material, model=model, log=log), material=material, rules=rules, language=language, brief=brief, log=log, model=model,
        used=set().union(*(phrases(text) for text in plan.scripts)) if plan else None,
    )
    hook = lines[0]
    for beat, text in zip(beats, lines[1:]):
        beat["text"] = text
    package = _package_from_beats(
        analysis, language=language, style=style, outline=outline, hook=hook, hooks=ranked, beats=beats
    )
    package.shape = shape
    package.thumbnail_texts = write_thumbnail_texts(package, model)
    return package


def write_hooks(
    outline: dict[str, Any], moments: str, *, language: str, brief: ScriptBrief, plan: Plan | None, rules: str,
    model: str | None = None,
) -> list[str]:
    """Six short openings, best first. The viewer decides in two or three seconds, so this gets its own calls."""
    model = model or settings.ollama_script_model
    earlier = plan.hooks[-8:] if plan else []
    data = llm.generate_json(
        model,
        f"""You write only the first spoken line of short videos. A stranger is about to scroll past.
{rules}

Write 6 different openings. Each is ONE sentence of 5 to 10 words that takes under 3 seconds to say.
Each must be true for this video, name something real in it, and leave one thing the viewer needs to find out.
Use each of these ideas once:
1. A contradiction: two things that should not go together.
2. A consequence: what happens if one small thing is wrong or missing.
3. An exact number or size from the facts.
4. The strange detail that nobody would notice.
5. The result, said so plainly that it sounds impossible.
6. The person or thing on screen, and what is really happening to it.
Good for a bread video: "This bread never touched an oven." "One spoon too much ruins everything." "He bakes it under hot sand."
Bad: "Discover how bread is made." "You won't believe this bread." "Watch as he makes amazing bread."
{"Do not sound like these earlier openings: " + " | ".join(earlier) if earlier else ""}

TRUTH: {outline.get("truth")}
ANGLE: {outline.get("angle")}
ENDING: {outline.get("payoff")}
FACTS: {"; ".join(str(f) for f in outline.get("facts") or [])[:900]}
MOMENTS:
{moments}""",
        HOOKS_SCHEMA,
        temperature=0.8,
        num_predict=600,
    )
    hooks = list(dict.fromkeys(" ".join(str(h).split()).strip('"') for h in data.get("hooks") or [] if str(h).strip()))
    ranked = sorted(
        hooks,
        key=lambda h: score_hook(h, language, extra_banned=brief.banned_phrases) - 6 * likeness(h, earlier),
        reverse=True,
    )
    top = ranked[:5]
    if len(top) < 2:
        return ranked
    verdict = llm.generate_json(
        model,
        f"""A stranger hears one of these lines at the start of a video. Choose the one that stops them from scrolling.
It must be clear without any context, sound like a person talking, and be true. Never choose a line that the moments
or the original speech contradict.
{moments}
LINES:
""" + "\n".join(f"[{i}] {text}" for i, text in enumerate(top)),
        {"type": "object", "properties": {"best": {"type": "integer", "minimum": 0, "maximum": len(top) - 1}}, "required": ["best"]},
        temperature=0.0,
        num_predict=20,
    )
    best = verdict.get("best")
    if isinstance(best, int) and 0 <= best < len(top):
        ranked.insert(0, ranked.pop(best))
    return ranked


def add_notes(package: ScriptPackage, log: LogFn) -> None:
    """Put a short fact on screen for about every third line."""
    label = language_info(package.language).get("label", package.language)
    lines = [(i, cue) for i, cue in enumerate(package.cues) if cue.role != "hook"]
    count = max(len(lines) // 3, 1)
    listing = "\n".join(f"[{i}] {cue.narration}" for i, cue in lines)
    try:
        data = llm.generate_json(
            llm.language_model(),
            f"""These lines are spoken in a video. Choose the {count} lines where a small text on screen helps the viewer most.
Write that text in {label}: 2 to 5 words with the key fact of that line, such as a size, a material, a name or a rule.
Use only what the line says. Do not repeat the whole line. Do not choose two lines in a row.

{listing}""",
            NOTES_SCHEMA,
            temperature=0.2,
            num_predict=60 * count + 100,
        )
    except JobCancelled:
        raise
    except Exception as exc:
        log(f"On-screen facts skipped: {exc}")
        return
    allowed, last = dict(lines), -9
    for item in sorted(data.get("notes") or [], key=lambda item: item.get("id") or 0):
        index, text = item.get("id"), _native_only(str(item.get("text") or ""), package.language).strip(" .\"'")
        if index not in allowed or index - last < 2 or not 1 <= len(text.split()) <= 6 or len(text) > 34:
            continue
        # A number that the line never says would be a made-up fact.
        if set(_numbers(text)) - set(_numbers(_digits(allowed[index].narration))):
            continue
        allowed[index].note, last = text, index


def write_thumbnail_texts(package: ScriptPackage, model: str | None = None) -> list[str]:
    """Three short thumbnail lines that make people curious without lying about the video."""
    label = language_info(package.language).get("label", package.language)
    model = model or llm.language_model()
    data = llm.generate_json(
        model,
        f"""You write the big words on YouTube thumbnails. Write 8 different ones in {label} for this video.
Each has 2 to 4 short words, at most 22 characters, and must be true for this video.
Make the viewer need to know more. Use a different idea each time:
a surprising result, a mistake to avoid, a bold claim the video proves, a number from the script, a question, what nobody tells you.
Good for a cooking video: "ONLY 3 INGREDIENTS", "STOP FRYING IT", "WAIT FOR IT", "WHY SO CRISPY?"
Bad: the title again, a plain label such as "Bread Recipe", "Amazing", "Must watch".

TITLE: {package.title}
SCRIPT: {package.script[:2500]}""",
        THUMBNAIL_SCHEMA,
        temperature=0.5,
        num_predict=300,
    )
    options = [" ".join(str(t).split()) for t in data.get("texts") or []]
    # The same small model is a better judge than writer, so it checks its own claims.
    checked = llm.generate_json(
        model,
        f"""Check these thumbnail texts against the video script.
keep: the numbers of the texts that are correct {label}, make sense alone, and claim nothing the script does not say.

SCRIPT: {package.script[:2500]}
TEXTS:
""" + "\n".join(f"[{i}] {text}" for i, text in enumerate(options)),
        {"type": "object", "properties": {"keep": {"type": "array", "items": {"type": "integer"}, "maxItems": 8}}, "required": ["keep"]},
        temperature=0.0,
        num_predict=80,
    )
    kept = [options[i] for i in dict.fromkeys(checked.get("keep") or []) if 0 <= i < len(options)]
    return pick_thumbnail_texts(kept, package)


def pick_thumbnail_texts(options: list[str], package: ScriptPackage) -> list[str]:
    title = {word.lower().strip(".,:!?") for word in package.title.split()}
    digits = set(re.findall(r"\d+", package.script + " " + package.title))
    ranked: dict[str, float] = {}
    for text in options:
        text = " ".join(text.strip(" \"'.").split())
        words = text.split()
        if not 1 < len(words) <= 5 or len(text) > 30 or set(re.findall(r"\d+", text)) - digits:
            continue  # Too long to read small, or a number that the video never mentions.
        if any(sign in text and sign not in package.script for sign in "$€£"):
            continue  # The model likes to turn every price into dollars.
        fresh = sum(word.lower().strip(".,:!?") not in title for word in words) / len(words)
        ranked[text] = fresh + 0.4 * any(c.isdigit() for c in text) + 0.2 * text.endswith("?") - 0.03 * max(len(text) - 14, 0)
    return sorted(ranked, key=ranked.get, reverse=True)[:3]


def _write_window(
    analysis: AnalysisResult,
    chunk: list[SceneCut],
    *,
    rules: str,
    outline: dict[str, Any],
    hook: str,
    previous: str,
    first: bool,
    last: bool,
    language: str,
    speed: float,
    chapter: bool,
    model: str,
) -> list[dict[str, Any]]:
    start, end = chunk[0].start, chunk[-1].end
    target = target_word_count(end - start, language, speed)
    # The hook is spoken too, so the first window gets fewer words.
    if first:
        target = max(target - spoken_units(hook, language), 10)
    groups = _group_scenes(chunk, language)
    spoken = " ".join(
        t.text for t in analysis.transcript if t.words and t.end >= start and t.start <= end
    )
    scene_lines = "\n".join(
        f"[{i}] about {max(int((g[-1].end - g[0].start) / max(end - start, 0.1) * target), 5)} words: "
        + " Then: ".join(dict.fromkeys(s.summary for s in g if s.summary))[:420]
        for i, g in enumerate(groups)
    )
    ending = (
        f"The last beat must deliver the payoff: {outline.get('payoff')}. End on a complete thought, no call to subscribe."
        if last
        else "End this part with a reason to keep watching."
    )
    prompt = f"""You write the narration for part of a YouTube video.
{rules}

TRUTH: {outline.get("truth")}
Everything you write must fit the truth. A moment below may only describe how it looks. Then say what it really is.
ANGLE: {outline.get("angle")}
FACTS: {"; ".join(str(f) for f in outline.get("facts") or [])[:900]}
The line just spoken was: "{previous}"
Continue from it without repeating it.

Write exactly {len(groups)} beats, one per numbered moment, in order. scene = its number.
Every beat is one or two complete sentences that fit its own moment.
Tell ONE story to a friend, not a list of pictures. Each beat follows from the one before with because, but, so, until
or that is why, and gives a reason, a consequence or an answer. The viewer already sees the picture, so never report it.
Bad, a list of pictures: "He holds a jar. The jar is glass. He walks past the oven."
Good, one story: "He never lights the oven, because the sand is already hotter than any flame. So the dough goes straight in, and it has ninety seconds."
Say plainly who and what it is about. No vague drama such as "hides the trick", "a total lie" or "breaks the silence".
Total about {target} words. Never put a heading in front of a beat. emphasis: one or two words copied from that beat. label: a 2-4 word chapter name.
{ending}

MOMENTS:
{scene_lines}
ORIGINAL SPEECH HERE:
{spoken[:2500] or "none"}"""

    best: list[dict[str, Any]] = []
    for attempt in range(2):
        extra = "" if attempt == 0 else f"\nThe last draft was too short. Reach {target} words by explaining more, not by padding."
        data = llm.generate_json(
            model,
            prompt + extra,
            _exactly(BEATS_SCHEMA, "beats", len(groups)),
            temperature=0.6,
            num_predict=min(400 + target * 5, 1800),
        )
        draft = []
        for order, item in enumerate(data.get("beats") or []):
            text = _without_heading(" ".join(str(item.get("text") or "").split()))
            if not text or order >= len(groups):
                continue
            group = groups[order]
            known = {w.strip(".,;:!?").lower() for w in text.split()}
            draft.append(
                {
                    "text": text,
                    "source_start": group[0].start,
                    "source_end": group[-1].end,
                    "emphasis": [
                        str(w).strip(".,;:!? ") for w in item.get("emphasis") or [] if str(w).strip(".,;:!? ").lower() in known
                    ][:2],
                    "chapter": None,
                }
            )
        if draft and chapter:
            draft[0]["chapter"] = str(data.get("label") or "").strip()[:36] or None
        if draft:
            draft[-1]["source_end"] = end
        if _units(draft, language) > _units(best, language):
            best = draft
        if _units(best, language) >= target * 0.75:
            break
    return best


def _without_heading(text: str) -> str:
    """Drop a title that the model put in front of a line, such as "Jig Alignment. Stop guessing the angle."."""
    match = re.match(r"([A-Z][\w'-]*(?: (?:and|of|the|to|[A-Z][\w'-]*)){1,4})[.:] +(?=\S+ \S+)", text)
    if not match or not match.group(1).split()[-1][0].isupper():
        return text
    return text[match.end():]


def _units(beats: list[dict[str, Any]], language: str) -> int:
    return sum(spoken_units(b["text"], language) for b in beats)


def _group_scenes(chunk: list[SceneCut], language: str, minimum: float = 3.2) -> list[list[SceneCut]]:
    """Join quick cuts so every beat has room for a full spoken sentence."""
    groups: list[list[SceneCut]] = []
    for scene in chunk:
        if groups and groups[-1][-1].end - groups[-1][0].start < minimum:
            groups[-1].append(scene)
        else:
            groups.append([scene])
    if len(groups) > 1 and groups[-1][-1].end - groups[-1][0].start < minimum:
        groups[-2].extend(groups.pop())
    return groups


def find_false_lines(lines: list[str], material: str, *, model: str, log: LogFn) -> dict[int, str]:
    """Lines that state something the footage does not show or the speech contradicts, with the reason."""
    listing = "\n".join(f"[{i}] {line}" for i, line in enumerate(lines[:40]))
    try:
        data = llm.generate_json(
            model,
            f"""You check a video script against what is known about the footage.
KNOWN:
{material}

SCRIPT:
{listing}

List only the lines that contradict the truth or that a viewer could prove wrong: an action, object, feeling, number or cause that is not in KNOWN
or contradicts it. Also list a line that makes no sense by itself. Opinions, jokes, questions and plain common knowledge are fine. Give the id and, in a few words,
what is wrong. Return an empty list when everything holds.""",
            FALSE_SCHEMA,
            temperature=0.0,
            num_predict=400,
        )
    except JobCancelled:
        raise
    except Exception as exc:
        log(f"Fact check skipped: {exc}")
        return {}
    return {
        item["id"]: f'not true for this footage: {" ".join(str(item.get("wrong") or "").split())[:160]}'
        for item in data.get("lines") or []
        if isinstance(item.get("id"), int) and 0 <= item["id"] < len(lines)
    }


def _repair_lines(lines: list[str], *, rules: str, language: str, brief: ScriptBrief, log: LogFn, model: str | None = None,
                  used: set[tuple[str, ...]] | None = None, false: dict[int, str] | None = None,
                  material: str = "") -> list[str]:
    """used: word runs from the latest videos, which this one should not repeat. false: lines that failed the fact check."""
    false = false or {}

    def check(items: list[str]) -> dict[int, list[str]]:
        found = lint_lines(items, language, extra_banned=brief.banned_phrases)
        said: set[tuple[str, ...]] = set()
        for index, line in enumerate(items):
            twice = repeated_phrase(line, said)
            if twice:
                found.setdefault(index, []).append(f'the script already said "{twice}", so say what is new here')
            said |= phrases(line)
            worn = repeated_phrase(line, used) if used else ""
            if worn:
                found.setdefault(index, []).append(f'an earlier video already said "{worn}", so say it differently')
        for index, reason in false.items():
            if items[index] == lines[index]:
                found.setdefault(index, []).append(reason)
        return found

    problems = check(lines)
    if not problems:
        return lines
    log(f"Rewriting {len(problems)} weak line(s)")
    fixed = list(lines)
    items = sorted(problems.items())
    for offset in range(0, len(items), 12):
        batch = items[offset : offset + 12]
        listing = "\n".join(f'[{i}] {lines[i]}\n    fix: {"; ".join(reasons)}' for i, reasons in batch)
        try:
            data = llm.generate_json(
                model or settings.ollama_script_model,
                f"{rules}\n\nRewrite only the numbered lines, each to fix its problem. Keep the language and the length. "
                "Say something concrete: who, what or why. No filler such as \"you'll want to see this\". "
                f"Return the same id for each.\n\n"
                + (f"Say only what this material supports:\n{material}\n\n" if false else "")
                + (f"The whole script, so the new lines fit in:\n{' '.join(lines)[:1500]}\n\n" if len(lines) > 1 else "")
                + f"LINES TO REWRITE:\n{listing}",
                _exactly(REWRITE_SCHEMA, "lines", len(batch)),
                temperature=0.6,
                num_predict=1200,
            )
        except JobCancelled:
            raise
        except Exception as exc:
            log(f"Rewrite pass skipped: {exc}")
            break
        allowed = {i for i, _ in batch}
        for item in data.get("lines") or []:
            index = item.get("id")
            text = " ".join(str(item.get("text") or "").split())
            if index not in allowed or not text:
                continue
            trial = list(fixed)
            trial[index] = text
            before = len(check(fixed).get(index, []))
            after = len(check(trial).get(index, []))
            if after < before:
                fixed = trial
    return fixed


def _package_from_beats(
    analysis: AnalysisResult,
    *,
    language: str,
    style: str,
    outline: dict[str, Any],
    hook: str,
    hooks: list[str],
    beats: list[dict[str, Any]],
) -> ScriptPackage:
    duration = max(analysis.duration, 1.0)
    # The hook plays over the ending, so the first thing on screen is the result.
    tail = min(max(duration * 0.12, 2.0), 5.0)
    cues = [
        EditCue(
            role="hook",
            start=0.0,
            end=0.0,
            source_start=max(duration - tail, 0.0),
            source_end=duration,
            narration=hook,
            punch_in=True,
            pan="center",
        )
    ]
    pans = ["right", "center", "left", "up", "center", "down"]
    for index, beat in enumerate(beats):
        cues.append(
            EditCue(
                role="payoff" if index == len(beats) - 1 else "beat",
                start=0.0,
                end=0.0,
                source_start=beat["source_start"],
                source_end=beat["source_end"],
                narration=beat["text"],
                emphasis=beat["emphasis"],
                chapter=beat["chapter"],
                pan=pans[index % len(pans)],
                punch_in=index % 4 == 3 or index == len(beats) - 1,
            )
        )
    package = ScriptPackage(
        language=language,
        style=style,
        hook=hook,
        script="",
        beats=[b["text"] for b in beats],
        title=str(outline.get("title") or "Untitled commentary")[:95],
        description=str(outline.get("description") or hook),
        tags=list(dict.fromkeys(str(t).lstrip("#").strip() for t in outline.get("tags") or [] if str(t).strip()))[:15],
        cues=cues,
        hook_options=hooks[:5],
    )
    return retime_package(package)


def retime_package(package: ScriptPackage) -> ScriptPackage:
    """Make the cues the single source of truth: script, beats, hook and planned times follow them."""
    package.cues = [cue for cue in package.cues if cue.narration.strip()]
    cursor = 0.0
    rate = max(words_per_second(package.language), 0.1)
    for cue in package.cues:
        cue.start = cursor
        cursor += max(spoken_units(cue.narration, package.language) / rate, 0.6)
        cue.end = cursor
    package.script = " ".join(cue.narration.strip() for cue in package.cues)
    if package.cues and package.cues[0].role == "hook":
        package.hook = package.cues[0].narration
        package.beats = [cue.narration for cue in package.cues[1:]]
    return package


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
