"""Watch the video as one story, then write the script from what really happens in it.

One model looks at pictures in order, looks again where something decisive goes by too fast, and explains the story.
Another writes three versions, judges them, and polishes the best one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from studio import cache, commentary, llm
from studio.config import settings
from studio.ffmpeg_tools import JobCancelled, raise_if_cancelled
from studio.schemas import AnalysisResult, SceneCut, ScriptBrief, ScriptPackage
from studio.variety import SHAPES, Plan, likeness, phrases

LogFn = Callable[[str], None]
VERSION = 1  # Raise it when the way of looking changes.
STEP = 10  # Pictures in one question.
SIDE = 640  # Small pieces are lost in smaller pictures.
LOOKS = 2  # Moments to look at again.
THINK = 800  # Tokens for reasoning before the two answers that matter most.
CLOSE_LENGTH = 24.0  # Seconds.
CLOSE_STEP = 0.5
# Longer videos are written in parts by studio.commentary, with the same notes.
ONE_PIECE = 150.0


class Moment(BaseModel):
    at: float
    text: str


class Watched(BaseModel):
    """What the video shows and what it means."""

    version: int = VERSION
    model: str = ""
    moments: list[Moment] = Field(default_factory=list)
    close: list[str] = Field(default_factory=list)  # Answers from a second look.
    says: str = ""
    story: str = ""
    hidden: str = ""
    doubt: str = ""


MOMENTS_SCHEMA = {
    "type": "object",
    "properties": {
        "moments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"picture": {"type": "integer"}, "happens": {"type": "string"}},
                "required": ["picture", "happens"],
            },
        }
    },
    "required": ["moments"],
}
ACTIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "end": {"type": "number"}, "action": {"type": "string"}, "object": {"type": "string"},
                    "result": {"type": "string"}, "look_again": {"type": "integer", "minimum": 0, "maximum": 10},
                },
                "required": ["end", "action", "object", "result", "look_again"],
            },
        }
    },
    "required": ["actions"],
}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"pictures": {"type": "array", "items": {"type": "string"}}, "answer": {"type": "string"}},
    "required": ["pictures", "answer"],
}
STORY_SCHEMA = {
    "type": "object",
    "properties": {name: {"type": "string"} for name in ("says", "story", "hidden", "doubt")},
    "required": ["says", "story", "hidden", "doubt"],
}
DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "idea": {"type": "string"},
        "hook": {"type": "string"},
        "beats": {"type": "array", "items": {"type": "string"}},
        "title": {"type": "string"},
    },
    "required": ["idea", "hook", "beats", "title"],
}
FINAL_SCHEMA = {
    **DRAFT_SCHEMA,
    "properties": {
        **DRAFT_SCHEMA["properties"],
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
    },
    "required": [*DRAFT_SCHEMA["required"], "description", "tags"],
}
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "best": {"type": "integer", "minimum": 0, "maximum": 2},
        "problems": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {"sentence": {"type": "string"}, "wrong": {"type": "string"}},
                "required": ["sentence", "wrong"],
            },
        },
    },
    "required": ["best", "problems"],
}
ANGLES = [
    "Open on the strangest true fact in the video and hold back its reason until the last third.",
    "Open on what is at risk or what somebody wants, let every part raise it, and pay it off at the end.",
    "Open in the middle of the decisive moment, as if telling a friend what you just saw, then explain how it came to that.",
]


# --- Watching ----------------------------------------------------------------


def watch(source: Path, analysis: AnalysisResult, folder: Path, log: LogFn, *, spare_mb: int = 0) -> Watched:
    """Look at the whole video in order. The result is saved, because the same video is never watched twice.

    spare_mb: card memory to leave for other work that runs at the same time.
    """
    saved = watched(folder)
    if saved:
        log("Reused what the studio saw in this video")
        return saved
    duration, model = max(analysis.duration, 1.0), settings.watch_model
    speech = _speech(analysis, 6000)
    seen = Watched(model=model)
    with llm.loaded(model, spare_mb=spare_mb):
        # A short video is seen from start to end without gaps. In a longer one the gaps are closed by looking again.
        close = duration <= CLOSE_LENGTH
        count = max(int(duration / CLOSE_STEP), 4) if close else int(np.clip(duration / 3.5, 20, 60))
        pictures = _pictures(source, np.linspace(min(0.2, duration / 4), max(duration - 0.15, 0.1), count), SIDE)
        groups = -(-len(pictures) // STEP)
        for index in range(groups):
            part = pictures[index * len(pictures) // groups : (index + 1) * len(pictures) // groups]
            log(f"Watching {part[0][0]:.0f}-{part[-1][0]:.0f}s of {duration:.0f}s")
            seen.moments += _look(model, part, speech, seen.moments[-3:])
        for look in [] if close else _what_to_check(model, seen, speech, duration, duration / count, log):
            log(f"Looking again at {look[0]:.0f}-{look[1]:.0f}s")
            seen.close.append(_look_closer(model, source, *look))
        log("Working out the story")
        _understand(model, seen, speech)
    cache.write_atomic(folder / "watched.json", seen.model_dump_json(indent=1))
    return seen


def watched(folder: Path) -> Watched | None:
    """The saved result, when there is one."""
    try:
        saved = Watched.model_validate_json((folder / "watched.json").read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None
    return saved if saved.version == VERSION and saved.model == settings.watch_model and saved.story else None


def _speech(analysis: AnalysisResult, limit: int) -> str:
    return "\n".join(f"{t.start:.0f}s: {t.text}" for t in analysis.transcript if t.words)[:limit]


def _pictures(source: Path, times: Any, side: int) -> list[tuple[float, bytes]]:
    capture = cv2.VideoCapture(str(source))
    out = []
    try:
        for at in times:
            raise_if_cancelled()
            capture.set(cv2.CAP_PROP_POS_MSEC, float(at) * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            scale = min(side / max(frame.shape[:2]), 1.0)
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            out.append((float(at), cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()))
    finally:
        capture.release()
    if not out:
        raise RuntimeError("no picture could be read from the video")
    return out


def _look(model: str, part: list[tuple[float, bytes]], speech: str, before: list[Moment]) -> list[Moment]:
    count = len(part)
    data = llm.generate_json(
        model,
        f"""These {count} pictures are one stretch of a video, in order, from {part[0][0]:.0f}s to {part[-1][0]:.0f}s.
Words spoken in the whole video (written down by a machine, so names and numbers can be wrong):
{speech[:1800] or "none"}
{"Just before this: " + "; ".join(m.text for m in before) if before else ""}

moments: one for each picture, in order, picture = 0 to {count - 1}. In at most 20 plain English words, what is different from the
picture before it. Follow the thing that the video is about: where exactly it is, and whether it is whole, breaking, in
pieces, falling or gone. Look for small pieces of it on skin, clothes, in the air and on the ground.
Name people by what they wear, and objects exactly. Say when a new place or new people begin. Say only what can be seen: a
hand reaching out does not always hold something, and a thing near a face is not being eaten.""",
        commentary._exactly(MOMENTS_SCHEMA, "moments", count),
        images=[data for _, data in part],
        labels=[f"Picture {i}, {at:.1f}s:" for i, (at, _) in enumerate(part)],
        temperature=0.0,
        num_predict=900,
        repeat_penalty=1.08,
    )
    return [Moment(at=at, text=" ".join(str(m["happens"]).split())) for (at, _), m in zip(part, data["moments"])]


def _notes(seen: Watched) -> str:
    return "\n".join(f"{m.at:.1f}s: {m.text}" for m in seen.moments)


def _worth(action: dict[str, Any]) -> tuple[bool, int]:
    return "missing" not in action["result"].lower(), -action["look_again"]


def _what_to_check(
    model: str, seen: Watched, speech: str, duration: float, step: float, log: LogFn
) -> list[tuple[float, float, str, str]]:
    """What breaks, falls or appears does so in a moment, often between two pictures. It is where an action ends."""
    try:
        data = llm.generate_json(
            model,
            f"""These notes come from pictures taken every {step:.1f} seconds of a video, so something quick can be missed between them.
SPEECH:
{speech[:3500] or "none"}
NOTES:
{_notes(seen)}

actions: only the actions whose outcome decides the story and is quick to happen and easy to miss: something is pressed, hit, cut,
dropped, opened, thrown, swapped or poured. At most 5. Talking, pointing, smiling, walking, holding and handing over do not
count. Return an empty list when the video is mostly a conversation.
end: the second of the last note that still shows it being done.
action: who does what to what, in at most 12 words.
object: the thing it is done with or to, such as "the glass". Name the thing, not a body part, also when the speech names it and
the notes only show a hand.
result: what came of it, in at most 8 words, or "missing" when no note says so.
look_again: 0 to 10, how much the story depends on seeing the result. High when the speech announces it or the result is
missing or odd. Low for small gestures and talk.""",
            ACTIONS_SCHEMA,
            temperature=0.0,
            num_predict=500,
        )
    except JobCancelled:
        raise
    except Exception as exc:
        log(f"The second look was skipped: {exc}")
        return []
    reach = min(step, 1.5)
    looks: list[tuple[float, float, str, str]] = []
    for item in sorted(data["actions"], key=_worth):
        end = min(max(float(item["end"]), 0.0), duration)
        # What broke or fell is seen just after the action, so most of the pictures come from there.
        start, stop = max(end - reach * 0.5, 0.0), min(end + reach * 1.4, duration)
        if item["look_again"] >= 7 and all(abs(start - other[0]) > reach for other in looks):
            looks.append((start, stop, item["action"].rstrip(". "), item["object"].strip()))
    return sorted(looks[:LOOKS])


def _look_closer(model: str, source: Path, start: float, end: float, action: str, thing: str) -> str:
    pictures = _pictures(source, np.linspace(start, max(end - 0.1, start), 8), SIDE)
    data = llm.generate_json(
        model,
        f"""These pictures follow each other closely, from {start:.1f}s to {end:.1f}s of a video.
From pictures further apart it looked like this: {action}. That may be incomplete.
pictures: for each picture, in at most 15 words, what is different from the picture before it. Look for {thing} and for small
pieces of it on skin, clothes, in the air and on the ground.
answer: what happened to {thing}, in at most 40 plain English words, and at which second. Say so if the pictures do not show it.""",
        commentary._exactly(ANSWER_SCHEMA, "pictures", len(pictures)),
        images=[data for _, data in pictures],
        labels=[f"{at:.1f}s:" for at, _ in pictures],
        temperature=0.0,
        num_predict=700,
        # Without it the model writes the same line for every picture and misses the one that matters.
        repeat_penalty=1.05,
    )
    return f"{start:.1f}-{end:.1f}s: {action}. {' '.join(str(data['answer']).split())}"


def _understand(model: str, seen: Watched, speech: str) -> None:
    timeline = sorted(
        [(m.at, f"{m.at:.1f}s: {m.text}") for m in seen.moments]
        + [(float(text.split("-")[0]), f"CLOSE LOOK {text}") for text in seen.close]
    )
    notes = "\n".join(text for _, text in timeline)
    data = llm.generate_json(
        model,
        f"""You are a careful story editor. Work out what truly happens in this video before anyone writes about it.
SPEECH with times (a machine wrote it down in the original language. It mishears words and does not mark who speaks.
In Hindi and Urdu, dedh sau is 150, dhai sau is 250, dedh hazaar and pandrah sau are 1500):
{speech[:5000] or "none"}
PICTURE NOTES with times, from pictures seconds apart, so a quick moment can be missing or described wrongly. A CLOSE LOOK comes
from pictures taken quickly one after the other: believe it over the notes around it.
{notes[:9000]}

Where two sources seem to contradict each other, look for the reading that fits all of them. What the speech says happens
usually did happen, unless a close look clearly shows otherwise.
Pieces of a thing that appear where it was just pressed, hit or dropped mean that it broke there.
Keep each event with its own people, place and time, and never move a result from one scene to another.
says: go through the speech in order and say in plain English who says what, at most 150 words. Work out misheard words from
the context. Keep the exact numbers, and write the currency with every price (rupees when Hindi or Urdu is spoken).
Tell who offers which price, and who asks for less.
story: what happens from start to end in 5 to 8 plain English sentences: who wants what, what each person tries, how it turns
out, and how it ends. Keep the numbers with their currency. Work out who appears again in a later scene, for example the person whom the speech is about.
hidden: what is funny, clever, ironic or surprising here that a quick viewer could miss. It must follow from the notes. Do not
suspect a trick or a staged scene unless it is shown.
doubt: what stays unclear, in at most 40 words.""",
        STORY_SCHEMA,
        temperature=0.2,
        num_predict=1500,
        think=THINK,
    )
    for name in ("says", "story", "hidden", "doubt"):
        setattr(seen, name, " ".join(str(data[name]).split()))


def fits_one_piece(analysis: AnalysisResult) -> bool:
    return analysis.duration <= ONE_PIECE


def describe_scenes(analysis: AnalysisResult, seen: Watched) -> None:
    """The template choice and the writer for long videos read their notes from the scenes."""
    for scene in analysis.scenes:
        inside = [m.text for m in seen.moments if scene.start <= m.at < scene.end]
        if not inside:
            middle = (scene.start + scene.end) / 2
            inside = [min(seen.moments, key=lambda m: abs(m.at - middle)).text]
        scene.summary = " ".join(inside[:3])


# --- Writing -----------------------------------------------------------------


def facts(seen: Watched) -> str:
    return (
        f"WHAT REALLY HAPPENS: {seen.story}\nWHAT MAKES IT GOOD: {seen.hidden}\n"
        f"WHO SAYS WHAT: {seen.says or 'nobody speaks'}\nNOT KNOWN, so never claim it: {seen.doubt or 'nothing'}"
    )


def parts_of(analysis: AnalysisResult, seen: Watched) -> list[tuple[float, float, str]]:
    """Stretches of the video that change where the picture changes.

    A long video gets longer parts, not more: with one sentence for each part the model writes a list instead of a story.
    """
    duration = max(analysis.duration, 1.0)
    length = float(np.clip(duration / 7, 3.6, 12.0))
    count = max(int(round(duration / length)), 1)
    cuts = [scene.start for scene in analysis.scenes if scene.start > 0]
    edges = [0.0]
    for index in range(1, count):
        edge = duration * index / count
        near = min(cuts, key=lambda cut: abs(cut - edge), default=edge)
        edge = near if abs(near - edge) < length * 0.35 else edge
        if edge - edges[-1] >= 2.2 and duration - edge >= 2.2:
            edges.append(edge)
    edges.append(duration)
    out = []
    for start, end in zip(edges, edges[1:]):
        inside = [m.text for m in seen.moments if start <= m.at < end]
        if not inside:
            inside = [min(seen.moments, key=lambda m: abs(m.at - (start + end) / 2)).text]
        out.append((start, end, " Then ".join(dict.fromkeys(inside))))
    return out


def write(
    analysis: AnalysisResult, seen: Watched, *, language: str, style: str, brief: ScriptBrief, speed: float,
    plan: Plan | None, log: LogFn,
) -> ScriptPackage:
    model, duration = settings.story_model, max(analysis.duration, 1.0)
    parts = parts_of(analysis, seen)
    target = commentary.target_word_count(duration, language, speed)
    hook_room = 8
    room = [max(int((end - start) / duration * target) - (hook_room if i == 0 else 0), 6) for i, (start, end, _) in enumerate(parts)]
    listing = "\n".join(
        f"[{i}] {start:.0f}-{end:.0f}s, {int(words * 0.75)} to {words} words. On screen: {text}"
        for i, ((start, end, text), words) in enumerate(zip(parts, room))
    )
    base = f"""You write the spoken commentary for a short video. People watch it to the end because of your words.
{commentary._voice_rules(language, style, brief)}

{facts(seen)}

HOW A GREAT SCRIPT WORKS
- hook: one spoken sentence of 5 to 11 words. It names something real on screen and opens a question that the video answers.
- The first beat takes the hook further with something new. It never repeats it, not even in other words.
- Every beat follows from the one before: because, but, so, until. If two beats could swap places, the script is a list. Rewrite it.
- Say each thing once. When a number changes, such as a falling price, build it up to its last and most surprising value.
- After the first mention say he, she or it, or a fitting nickname. Never start two sentences the same way.
- Say what the viewer cannot see: what a person wants, why it matters, what almost went wrong, what it is like, what it means.
- Keep the turning points and the exact numbers of the story. They are what people remember.
- Use concrete words and one fresh comparison. Mix short and long sentences, at most three in a beat, no dashes.
  Talk like a sharp, funny friend, not like an advert or a documentary.
- The last beat pays off the hook with the real result and one thought worth repeating to a friend. No question to the audience, no call to subscribe.
- Only facts from above. Never invent a reason, a number, a feeling or a science fact. Never tell the viewer that something is unclear.
- Never use: showcase, unique ability, massive, extreme, incredible, test the limits, sets the stage, camaraderie, "this shows".

Write exactly {len(parts)} beats, one for each part of the video, in order. Each beat fits what is on screen in its part.
The voice has room for about {target} words in all. Stay between the two numbers of each part: a part with more room gets two or three
sentences that carry the story on, never filler.
PARTS:
{listing}
"""
    shapes = [name for name in (plan.shapes if plan else []) if name in SHAPES][:3]
    ways = [SHAPES[name] for name in shapes] + ANGLES[len(shapes) :]
    earlier = plan.hooks[-8:] if plan else []
    fresh = ""
    if earlier:
        fresh = "\nThe hook must not sound like these from earlier videos: " + " | ".join(earlier)
        fresh += "\nThe title must be built differently from these: " + " | ".join(plan.titles[-6:])
    budget = min(500 + target * 4, 2400)
    drafts = []
    for index, way in enumerate(ways):
        log(f"Writing version {index + 1} of {len(ways)}")
        drafts.append(
            llm.generate_json(
                model,
                f"{base}\nTHIS VERSION: {way}{fresh}\nidea: the one-sentence story you tell. Then hook, beats, title (under 60 characters).",
                commentary._exactly(DRAFT_SCHEMA, "beats", len(parts)),
                temperature=0.9,
                num_predict=budget,
            )
        )
    log("Choosing the best version")
    shown = "\n\n".join(f"VERSION {i}\n{d['hook']} " + " ".join(_beats(d)) for i, d in enumerate(drafts))
    verdict = llm.generate_json(
        model,
        f"""{base}
Now you are the strict editor. These versions were written:
{shown}

best: the number of the version that a stranger would watch to the end, and that tells the real story with its turning points.
problems: the sentences of that version to improve, each copied exactly, with what is wrong: a claim that is not in the facts,
a vague or empty sentence, a sentence that only describes the picture, a missing turning point, a weak hook, a weak ending.""",
        VERDICT_SCHEMA,
        temperature=0.1,
        num_predict=600,
    )
    best = min(max(int(verdict.get("best") or 0), 0), len(drafts) - 1)
    chosen = drafts[best]
    problems = [f'"{p["sentence"]}": {p["wrong"]}' for p in verdict.get("problems") or []]
    problems += _wrong_length(_beats(chosen), room, language)
    log("Polishing the script")
    final = llm.generate_json(
        model,
        f"""{base}
This version was chosen:
HOOK: {chosen["hook"]}
""" + "\n".join(f"[{i}] {text}" for i, text in enumerate(_beats(chosen))) + f"""

The editor found:
{chr(10).join("- " + p for p in problems) or "- nothing"}
You may take a better line from the other versions:
{shown}

Write the final version. Fix every problem, keep what is already strong, and read it aloud in your head: it must sound like
one person telling one story.{fresh}
idea, hook, beats, title (under 60 characters), description (two sentences for the video page), tags (search terms).""",
        commentary._exactly(FINAL_SCHEMA, "beats", len(parts)),
        temperature=0.5,
        num_predict=budget + 300,
    )
    lines = [" ".join(str(final["hook"]).split()), *_beats(final)]
    log("Checking the script against the footage")
    material = facts(seen)
    false = commentary.find_false_lines(lines, material, model=model, log=log)
    if likeness(lines[1], [lines[0]]) > 0.6:
        false.setdefault(1, "it repeats the hook, so say the next thing instead")
    before = lines
    lines = commentary._repair_lines(
        lines, false=false, material=material, rules=commentary._voice_rules(language, style, brief), language=language,
        brief=brief, log=log, model=model, used=set().union(*(phrases(text) for text in plan.scripts)) if plan else None,
    )
    if commentary.spoken_units(lines[0], language) > 12 and 0 not in false:
        lines[0] = before[0]  # A repair tends to make the opening longer, and that costs viewers.
    package = commentary._package_from_beats(
        analysis, language=language, style=style, outline=final, hook=lines[0],
        hooks=list(dict.fromkeys([lines[0], *(" ".join(str(d["hook"]).split()) for d in drafts)])),
        beats=[
            {"text": text, "source_start": start, "source_end": end, "emphasis": _strong_words(text), "chapter": None}
            for line, part in zip(lines[1:], parts)
            for text, start, end in _sentences(line, part[0], part[1])
        ],
    )
    package.shape = shapes[best] if best < len(shapes) else ""
    package.thumbnail_texts = commentary.write_thumbnail_texts(package, model)
    return package


def _beats(draft: dict[str, Any]) -> list[str]:
    """The model likes to copy the number in front of a part."""
    return [re.sub(r"^\[\d+\]\s*", "", " ".join(str(text).split())) for text in draft["beats"]]


def _sentences(text: str, start: float, end: float) -> list[tuple[str, float, float]]:
    """One cut for each sentence, so the picture moves on with the voice. Very short ones stay with the next."""
    pieces: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+", text):
        if pieces and (len(pieces[-1].split()) < 5 or len(piece.split()) < 4):
            pieces[-1] += f" {piece}"
        else:
            pieces.append(piece)
    # A cut needs time to be seen.
    while len(pieces) > max(int((end - start) / 2.2), 1):
        pieces[-2:] = [" ".join(pieces[-2:])]
    out, at, total = [], start, max(len(text), 1)
    for index, piece in enumerate(pieces):
        until = end if index == len(pieces) - 1 else at + (end - start) * (len(piece) + 1) / total
        out.append((piece, at, until))
        at = until
    return out


def _wrong_length(beats: list[str], room: list[int], language: str) -> list[str]:
    found = []
    for index, (text, most) in enumerate(zip(beats, room)):
        words = commentary.spoken_units(text, language)
        if words > most * 1.25:
            found.append(f"beat {index} has {words} words, but there is room for {most}")
        elif words < most * 0.6:
            found.append(f"beat {index} has only {words} words, but the part lasts for {most}. Carry the story on")
    return found


def _strong_words(text: str) -> list[str]:
    """Numbers and the longest word, for the caption highlight."""
    words = [word.strip(".,;:!?\"'") for word in text.split()]
    numbers = [word for word in words if any(c.isdigit() for c in word)]
    longest = sorted((word for word in words if len(word) > 5), key=len, reverse=True)
    return list(dict.fromkeys(numbers + longest))[:2]
