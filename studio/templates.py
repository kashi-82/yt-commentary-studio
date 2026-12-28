"""Editing templates: pace, movement, transitions, color, frame and captions that belong together."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from studio import llm
from studio.captions import ass_color, ass_time, escape_text
from studio.config import settings
from studio.ffmpeg_tools import JobCancelled
from studio.schemas import AnalysisResult
from studio.voices import language_info

AUTO = "Auto"
LIGHT_GRADE = "eq=contrast=1.06:saturation=1.08:brightness=0.012"


@dataclass(frozen=True)
class Template:
    name: str
    blurb: str
    suits: str  # Tells the automatic choice when to use it.
    pace: float = 1.0  # Shot length. Above 1 is calmer.
    energy: float = 1.0  # Strength of the zoom on each shot.
    transition: str = ""  # FFmpeg xfade name used on every cut. Empty keeps hard cuts.
    transition_seconds: float = 0.3
    grade: str = LIGHT_GRADE
    bars: bool = False  # Black cinema bars.
    progress: bool = False  # A line that fills while the video plays.
    card: bool = False  # Rounded picture on a blurred background.
    title: str = ""  # stay: the whole video. open: the first seconds.
    captions_shorts: str = "Bold Word-Highlight Karaoke"
    captions_long: str = "Documentary Clean"
    color: str = "#ffd700"


TEMPLATES = {
    item.name: item
    for item in (
        Template("Classic", "Clean cuts, gentle zooms and a light grade", "anything that fits no other template"),
        Template("Viral Punch", "Fast cuts, strong zooms, a hook title and a progress bar",
                 "surprising facts, hacks, challenges, high-energy clips", pace=0.72, energy=1.9, transition="zoomin",
                 transition_seconds=0.16, grade="eq=contrast=1.12:saturation=1.28:brightness=0.01,unsharp=5:5:0.5",
                 progress=True, title="open", captions_shorts="Impact Pop", captions_long="Highlight Box", color="#ffe600"),
        Template("Cinematic Story", "Slow moves, soft fades, film color and cinema bars",
                 "travel, nature, people, emotional or historical stories", pace=1.4, energy=0.8, transition="fade",
                 transition_seconds=0.5,
                 grade="eq=contrast=1.08:saturation=0.94,colorbalance=rs=-0.06:bs=0.08:rh=0.07:bh=-0.07,vignette=PI/5",
                 bars=True, captions_shorts="Cinematic Serif", captions_long="Cinematic Serif", color="#f2d49b"),
        Template("Clean Tutorial", "Smooth slides, natural color and a progress line",
                 "how-to, step by step work, tools, cooking, software", pace=1.15, energy=0.55, transition="smoothleft",
                 grade="eq=contrast=1.03:saturation=1.05:brightness=0.02", progress=True,
                 captions_shorts="Highlight Box", captions_long="Subtitle Bar", color="#2ed3a7"),
        Template("Spotlight Card", "A rounded card on a blurred background, with the title on top",
                 "explainers, news, reactions, low-quality or mixed footage", transition="smoothup", transition_seconds=0.28,
                 energy=0.8, card=True, title="stay", captions_shorts="Word Reveal", captions_long="Word Reveal"),
        Template("Dark Mystery", "Cold dark color, film grain and dips to black",
                 "mystery, crime, horror, unexplained or tense events", pace=1.2, energy=1.3, transition="fadeblack",
                 transition_seconds=0.36,
                 grade="eq=contrast=1.16:saturation=0.62:brightness=-0.05,colorbalance=bs=0.09:bm=0.04:rs=-0.04,"
                       "vignette=PI/3.8,noise=alls=7:allf=t",
                 captions_shorts="One Word Punch", captions_long="Documentary Clean", color="#ff4b3e"),
        Template("Satisfying Flow", "Warm bright color with every shot gliding into the next",
                 "crafts, woodworking, restoration, food, relaxing or satisfying processes", pace=1.25, energy=0.7,
                 transition="smoothup", transition_seconds=0.42,
                 grade="eq=contrast=1.04:saturation=1.18:brightness=0.025,colorbalance=rm=0.04:bm=-0.04",
                 color="#ff9f43"),
        Template("Retro Film", "Faded vintage color, grain and white flashes",
                 "nostalgia, history, old footage, classic cars, vintage items", energy=0.9, transition="fadewhite",
                 transition_seconds=0.26, grade="curves=preset=vintage,eq=saturation=0.85,vignette=PI/4.6,noise=alls=10:allf=t",
                 captions_shorts="Subtitle Bar", captions_long="Subtitle Bar", color="#ffd98a"),
    )
}


def get_template(name: str) -> Template:
    return TEMPLATES.get(name) or TEMPLATES["Classic"]


def choose_template(analysis: AnalysisResult, *, style: str, log: Callable[[str], None]) -> Template:
    """Let the local model match the footage to a template."""
    scenes = [scene.summary for scene in analysis.scenes if scene.summary][:12]
    options = [name for name in TEMPLATES if name != "Classic"]
    if scenes or analysis.full_text.strip():
        listing = "\n".join(f"- {name}: {TEMPLATES[name].suits}" for name in options)
        prompt = (
            "Choose the editing template that fits this video best.\n\n"
            f"Templates:\n{listing}\n\nScenes:\n" + "\n".join(f"- {scene}" for scene in scenes)
            + f"\n\nOriginal speech: {analysis.full_text[:800] or 'none'}\nCommentary style: {style}\n"
            'Answer as JSON: {"template": "<name>"}'
        )
        schema = {
            "type": "object",
            "properties": {"template": {"type": "string", "enum": options}},
            "required": ["template"],
        }
        try:
            answer = llm.generate_json(settings.ollama_script_model, prompt, schema, temperature=0.0, num_predict=60)
            chosen = TEMPLATES[answer["template"]]
            log(f"Chose the {chosen.name} template for this video")
            return chosen
        except JobCancelled:
            raise
        except Exception as exc:
            log(f"The template could not be chosen by the model ({exc}), so the script style decides")
    fallback = {
        "Storytelling": "Cinematic Story", "Explainer": "Clean Tutorial", "High-Retention Hook": "Viral Punch"
    }.get(style, "Classic")
    log(f"Chose the {fallback} template for this video")
    return TEMPLATES[fallback]


# --- Frame ------------------------------------------------------------------


def card_box(width: int, height: int) -> tuple[int, int, int, int]:
    """x, y, width and height of the card."""
    if height > width:
        w, h = round(width * 0.852 / 2) * 2, round(height * 0.75 / 2) * 2
        return (width - w) // 2, round(height * 0.158), w, h
    w, h = round(width * 0.867 / 2) * 2, round(height * 0.867 / 2) * 2
    return (width - w) // 2, (height - h) // 2, w, h


def card_position(y: float, width: int, height: int) -> float:
    """Where a height of the full picture (0-1) lands once the picture is on the card."""
    _, top, w, h = card_box(width, height)
    scale = max(w / width, h / height)
    return (top + h / 2 + (y - 0.5) * height * scale) / height


def card_mask(dest: Path, width: int, height: int) -> Path:
    from PIL import Image, ImageDraw

    _, _, w, h = card_box(width, height)
    big = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(big).rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), radius=int(min(width, height) * 0.045) * 2, fill=255)
    dest.parent.mkdir(parents=True, exist_ok=True)
    big.resize((w, h), Image.LANCZOS).save(dest)
    return dest


# --- Drawn on top, in the same file as the captions --------------------------


def _shape(start: float, end: float, color: str, tags: str, box: tuple[int, int, int, int], layer: int) -> str:
    x0, y0, x1, y1 = box
    return (
        f"Dialogue: {layer},{ass_time(start)},{ass_time(end)},Shape,,0,0,0,,"
        f"{{\\an7\\pos(0,0)\\1c{ass_color(color)}&{tags}\\p1}}m {x0} {y0} l {x1} {y0} {x1} {y1} {x0} {y1}"
    )


def overlay(
    template: Template, *, title: str, language: str, width: int, height: int, duration: float, color: str
) -> tuple[list[str], list[str]]:
    """Extra ASS styles and events for the bars, the progress line and the title."""
    vertical = height > width
    styles = ["Style: Shape,Arial,20,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1"]
    events: list[str] = []
    if template.bars:
        bar = round(height * (0.055 if vertical else 0.105))
        for box in ((0, 0, width, bar), (0, height - bar, width, height)):
            events.append(_shape(0, duration, "#000000", "", box, 0))
    if template.progress:
        thick = 14 if vertical else 10
        full = (0, 0, width, thick)
        events.append(_shape(0, duration, "#ffffff", "\\1a&HB0&", full, 2))
        grow = f"\\clip(0,0,0,{thick})\\t(0,{int(duration * 1000)},\\clip(0,0,{width},{thick}))"
        events.append(_shape(0, duration, color, grow, full, 3))
    # On a wide frame the card leaves no room above it.
    if title and template.title and vertical:
        font = language_info(language).get("caption_font") or "Noto Sans"
        latin, nastaliq = font == "Noto Sans", "Nastaliq" in font
        size = (150 if nastaliq else 78) * min(1.0, (30 / max(len(title), 1)) ** 0.5)
        size = round(max(size, 84 if nastaliq else 48))
        stay = template.title == "stay"
        back = "&H00000000" if stay else ass_color(color)
        text = "&H00FFFFFF" if stay else "&H00101010"
        edge = "1,0,3" if stay else "3,18,0"
        # The middle of the free space above the card, or below the app buttons for an opening title.
        top = round(height * (0.158 / 2 + 0.014)) if stay else round(height * 0.2)
        styles.append(
            f"Style: Title,{'Segoe UI Black' if latin else font},{size},{text},{text},{back},{back},0,0,0,0,100,100,0,0,"
            f"{edge},5,80,80,0,1"
        )
        end = duration if stay else min(2.6, duration)
        tags = f"\\an5\\pos({width // 2},{top})" + ("\\fad(200,0)" if stay else "\\fad(0,180)\\fscx80\\fscy80\\t(0,120,\\fscx100\\fscy100)")
        events.append(f"Dialogue: 4,{ass_time(0)},{ass_time(end)},Title,,0,0,0,,{{{tags}}}{escape_text(title)}")
    return styles, events
