"""Editing templates: pace, movement, transitions, color, frame and captions that belong together."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

from studio import frames, llm
from studio.captions import ass_color, ass_time, escape_text
from studio.config import settings
from studio.ffmpeg_tools import JobCancelled
from studio.schemas import AnalysisResult, EditCue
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
    band: bool = False  # In a tall video the picture sits in the middle and melts into a blurred copy.
    title: str = ""  # stay: the whole video. open: the first seconds. strip: a white headline in the first seconds.
    marker: str = ""  # circle or arrow: points at the subject in the opening.
    captions_shorts: str = "Bold Word-Highlight Karaoke"
    captions_long: str = "Documentary Clean"
    color: str = "#ffd700"
    category: str = "Commentary"
    # Used in turn, so two videos with the same template do not look the same.
    more_captions: tuple[str, ...] = ()
    more_colors: tuple[str, ...] = ()
    more_transitions: tuple[str, ...] = ()
    # The studio's own frame around the footage: a design from frames.py in this template's colors.
    design: str = "clean"
    back: str = ""  # Empty keeps the colors of the design.
    second: str = ""
    headline: bool = True
    turn: int = 0
    accent: str = ""  # Second color of the frame. Empty takes `color`.

    @property
    def tones(self) -> tuple[str, str]:
        design = frames.DESIGNS[self.design]
        return self.back or design.back, self.second or design.second


CATEGORIES = ("Movie Explainer", "Commentary", "Documentary", "Tutorial")

TEMPLATES = {
    item.name: item
    for item in (
        Template("Classic", "Clean cuts, gentle zooms and a light grade", "anything that fits no other template",
                 design="clean"),
        Template("Viral Punch", "Fast cuts, strong zooms, a hook title and a progress bar",
                 "surprising facts, hacks, challenges, high-energy clips", pace=0.72, energy=1.9, transition="zoomin",
                 transition_seconds=0.16, grade="eq=contrast=1.12:saturation=1.28:brightness=0.01,unsharp=5:5:0.5",
                 progress=True, title="open", captions_shorts="Impact Pop", captions_long="Highlight Box", color="#ffe600",
                 more_captions=("Stacked Impact", "Comic Burst"), more_colors=("#35e0ff", "#ff5a36"),
                 more_transitions=("smoothup", "circleopen"),
                 design="pop"),
        Template("Color Punch", "One big word at a time in changing colors, hard cuts, a red circle on the subject",
                 "amazing places, strange objects, people doing something unusual, short clips", pace=0.8, energy=1.6,
                 grade="eq=contrast=1.1:saturation=1.3:brightness=0.015,unsharp=5:5:0.4", marker="circle",
                 captions_shorts="Color Switch", captions_long="Color Switch", color="#ffd400",
                 more_captions=("One Word Punch",), more_colors=("#ff4fa3", "#ff7a1a"),
                 design="comic"),
        Template("Arrow Reaction", "A red arrow, comic captions and quick zooms for funny moments",
                 "funny moments, fails, animals, reactions, pranks", pace=0.78, energy=1.7, transition="zoomin",
                 transition_seconds=0.14, grade="eq=contrast=1.08:saturation=1.22:brightness=0.02", marker="arrow", title="open",
                 captions_shorts="Comic Burst", captions_long="Comic Burst", color="#ffe14d",
                 more_captions=("Color Switch", "Impact Pop"), more_colors=("#6dff8b", "#ff6ad5"),
                 more_transitions=("squeezeh", "slideup"),
                 design="comic", back="#7a2ff2", second="#651fd6"),
        Template("Hot Take", "Muted picture, loud stacked words, made for strong opinions",
                 "opinions, reviews, criticism, debates, comparisons", pace=0.9, energy=1.3,
                 grade="eq=contrast=1.16:saturation=0.45:brightness=-0.01", title="strip",
                 captions_shorts="Stacked Impact", captions_long="Headline Condensed", color="#ff3b30",
                 more_captions=("One Word Punch", "Headline Condensed"), more_colors=("#ffd60a", "#32d6ff"),
                 design="pop", back="#d92b2b", second="#b81f22"),
        Template("Spotlight Card", "A rounded card on a blurred background, with the title on top",
                 "explainers, reactions, low-quality or mixed footage", transition="smoothup", transition_seconds=0.28,
                 energy=0.8, card=True, title="stay", captions_shorts="Word Reveal", captions_long="Word Reveal",
                 more_captions=("Highlight Box", "Underline Sweep"), more_colors=("#7cf0c5", "#ff9f6e"),
                 more_transitions=("smoothleft", "fade"),
                 design="glow"),
        Template("News Desk", "A white headline, a calm picture and printed-card captions",
                 "news, events, politics, business, sports reports", pace=1.0, energy=0.6, transition="wipeleft",
                 transition_seconds=0.22, grade="eq=contrast=1.05:saturation=1.0:brightness=0.01", title="strip", progress=True,
                 captions_shorts="White Card", captions_long="Subtitle Bar", color="#e5282d",
                 more_captions=("Subtitle Bar",), more_colors=("#1f7ae0", "#0fa968"), more_transitions=("slideleft", "smoothleft"),
                 design="news"),
        Template("Movie Band", "The scene in the middle, melting into blur, with a headline and glowing words",
                 "scenes from films and series, story recaps, dialogue scenes, emotional moments", pace=1.1, energy=0.7,
                 band=True, title="strip", grade="eq=contrast=1.1:saturation=1.1:brightness=0.01,unsharp=5:5:0.35",
                 captions_shorts="Soft Glow Capitals", captions_long="Soft Glow Capitals", color="#ffffff",
                 category="Movie Explainer", more_captions=("Cinematic Serif", "Word Reveal"),
                 more_colors=("#f2d49b", "#9fe3ff"),
                 design="cinema", back="#0d1118", second="#1b2738"),
        Template("Night Cinema", "Cinema bars, teal shadows, warm skin tones and slow fades",
                 "films, series, drama, action scenes, trailers", pace=1.15, energy=0.9, transition="fade",
                 transition_seconds=0.35, bars=True,
                 grade="eq=contrast=1.12:saturation=1.02:brightness=-0.02,colorbalance=rs=-0.09:bs=0.11:rh=0.09:bh=-0.08,vignette=PI/5",
                 captions_shorts="Headline Condensed", captions_long="Headline Condensed", color="#ffb347",
                 category="Movie Explainer", more_captions=("Soft Glow Capitals", "Cinematic Serif"),
                 more_colors=("#59d8e6", "#ff6b5e"), more_transitions=("fadeblack", "dissolve"),
                 design="cinema"),
        Template("Suspense File", "Cold color, a red circle on the clue and typewriter words",
                 "thriller or crime films, clues, investigations, plot twists", pace=1.05, energy=1.2, transition="fadeblack",
                 transition_seconds=0.3, marker="circle", title="open",
                 grade="eq=contrast=1.14:saturation=0.72:brightness=-0.03,colorbalance=bs=0.07:bm=0.03:rs=-0.03,vignette=PI/4.2",
                 captions_shorts="Typewriter", captions_long="Typewriter", color="#ff4d42", category="Movie Explainer",
                 more_captions=("One Word Punch", "Headline Condensed"), more_colors=("#f2e9d8", "#ffcf33"),
                 more_transitions=("dissolve", "hblur"),
                 design="case"),
        Template("Poster Frame", "The scene on a rounded card with the film title above, like a poster",
                 "film reviews, rankings, character explanations, animated films", pace=1.05, energy=0.8, card=True, title="stay",
                 transition="dissolve", transition_seconds=0.3, grade="eq=contrast=1.08:saturation=1.12:brightness=0.005",
                 captions_shorts="Underline Sweep", captions_long="Underline Sweep", color="#ffc94d", category="Movie Explainer",
                 more_captions=("Word Reveal", "Headline Condensed"), more_colors=("#ff7b7b", "#8ad8ff"),
                 more_transitions=("smoothup", "circleopen"),
                 design="glow", back="#1a0d10", second="#5a1626"),
        Template("Cinematic Story", "Slow moves, soft fades, film color and cinema bars",
                 "travel, people, emotional or historical stories", pace=1.4, energy=0.8, transition="fade",
                 transition_seconds=0.5,
                 grade="eq=contrast=1.08:saturation=0.94,colorbalance=rs=-0.06:bs=0.08:rh=0.07:bh=-0.07,vignette=PI/5",
                 bars=True, captions_shorts="Cinematic Serif", captions_long="Cinematic Serif", color="#f2d49b",
                 category="Documentary", more_captions=("Soft Glow Capitals", "Documentary Clean"),
                 more_colors=("#cfe8ff", "#ffb48a"), more_transitions=("dissolve", "fadeblack"),
                 design="contour", back="#3a2418", second="#5e3a24"),
        Template("Dark Mystery", "Cold dark color, film grain and dips to black",
                 "mystery, horror, unexplained or tense events", pace=1.2, energy=1.3, transition="fadeblack",
                 transition_seconds=0.36,
                 grade="eq=contrast=1.16:saturation=0.62:brightness=-0.05,colorbalance=bs=0.09:bm=0.04:rs=-0.04,"
                       "vignette=PI/3.8,noise=alls=7:allf=t",
                 captions_shorts="One Word Punch", captions_long="Documentary Clean", color="#ff4b3e",
                 category="Documentary", more_captions=("Typewriter", "Soft Glow Capitals"),
                 more_colors=("#d8f04a", "#9db8ff"), more_transitions=("dissolve", "hblur"),
                 design="case", back="#15101f", second="#281c3a"),
        Template("Nature Epic", "Rich greens and blues with very slow, wide movement",
                 "animals, landscapes, oceans, weather, space", pace=1.5, energy=0.6, transition="dissolve",
                 transition_seconds=0.6,
                 grade="eq=contrast=1.07:saturation=1.22:brightness=0.005,colorbalance=gm=0.03:bs=0.05,vignette=PI/6",
                 captions_shorts="Documentary Clean", captions_long="Cinematic Serif", color="#b9f27c",
                 category="Documentary", more_captions=("Cinematic Serif", "Soft Glow Capitals"),
                 more_colors=("#8fe3ff", "#ffe08a"), more_transitions=("fade", "smoothleft"),
                 design="contour"),
        Template("Archive Story", "Black and white with film grain and typewriter words",
                 "biographies, wars, old events, true stories from the past", pace=1.25, energy=0.75, transition="fade",
                 transition_seconds=0.4, grade="hue=s=0.08,eq=contrast=1.14:brightness=-0.01,vignette=PI/4.6,noise=alls=9:allf=t",
                 captions_shorts="Typewriter", captions_long="Typewriter", color="#e8c77a", category="Documentary",
                 more_captions=("Cinematic Serif", "Headline Condensed"), more_colors=("#f1f1ee", "#ff8d6b"),
                 more_transitions=("fadeblack", "dissolve"),
                 design="paper"),
        Template("Clean Report", "Natural color, neat text with a moving underline and a thin progress line",
                 "science, technology, facts, places, how things are made", pace=1.1, energy=0.7, transition="smoothleft",
                 transition_seconds=0.3, grade="eq=contrast=1.05:saturation=1.06:brightness=0.01", progress=True,
                 captions_shorts="Underline Sweep", captions_long="Underline Sweep", color="#4db8ff", category="Documentary",
                 more_captions=("Documentary Clean", "Subtitle Bar"), more_colors=("#5fe0a8", "#ffb84d"),
                 more_transitions=("fade", "smoothup"),
                 design="clean", back="#eaf2fb", second="#cfe0f2"),
        Template("Retro Film", "Faded vintage color, grain and white flashes",
                 "nostalgia, old footage, classic cars, vintage items", energy=0.9, transition="fadewhite",
                 transition_seconds=0.26, grade="curves=preset=vintage,eq=saturation=0.85,vignette=PI/4.6,noise=alls=10:allf=t",
                 captions_shorts="Subtitle Bar", captions_long="Subtitle Bar", color="#ffd98a", category="Documentary",
                 more_captions=("Typewriter", "Marker Note"), more_colors=("#ff9f7a", "#a8e0c8"), more_transitions=("dissolve",),
                 design="retro"),
        Template("Clean Tutorial", "Smooth slides, natural color and a progress line",
                 "how-to, step by step work, tools, cooking, software", pace=1.15, energy=0.55, transition="smoothleft",
                 grade="eq=contrast=1.03:saturation=1.05:brightness=0.02", progress=True,
                 captions_shorts="Highlight Box", captions_long="Subtitle Bar", color="#2ed3a7", category="Tutorial",
                 more_captions=("Underline Sweep", "White Card"), more_colors=("#ffb020", "#5aa9ff"),
                 more_transitions=("smoothup", "slideleft"),
                 design="clean", back="#effaf4", second="#d3efe0"),
        Template("Workshop Close-up", "Warm wood tones, tight zooms and a circle on the detail that matters",
                 "woodworking, repairs, machines, tools, restoration", pace=0.95, energy=1.4, transition="smoothup",
                 transition_seconds=0.24, marker="circle",
                 grade="eq=contrast=1.09:saturation=1.12:brightness=0.01,colorbalance=rm=0.05:bm=-0.05,unsharp=5:5:0.5",
                 captions_shorts="Bold Word-Highlight Karaoke", captions_long="Documentary Clean", color="#ffa526",
                 category="Tutorial", more_captions=("Marker Note", "Highlight Box"), more_colors=("#ffe45c", "#7fe08a"),
                 more_transitions=("zoomin", "slideup"),
                 design="blueprint"),
        Template("Step Notes", "Hand-written notes on a rounded card, friendly and easy to follow",
                 "recipes, crafts, school topics, life tips, beauty", pace=1.1, energy=0.6, transition="slideleft",
                 transition_seconds=0.26, card=True, title="stay", grade="eq=contrast=1.02:saturation=1.1:brightness=0.03",
                 captions_shorts="Marker Note", captions_long="Marker Note", color="#ffd84a", category="Tutorial",
                 more_captions=("Highlight Box", "White Card"), more_colors=("#8be9c1", "#ff9ec4"),
                 more_transitions=("smoothleft", "smoothup"),
                 design="notes"),
        Template("Satisfying Flow", "Warm bright color with every shot gliding into the next",
                 "crafts, food, cleaning, relaxing or satisfying processes", pace=1.25, energy=0.7,
                 transition="smoothup", transition_seconds=0.42,
                 grade="eq=contrast=1.04:saturation=1.18:brightness=0.025,colorbalance=rm=0.04:bm=-0.04",
                 color="#ff9f43", category="Tutorial", more_captions=("Word Reveal", "Marker Note"),
                 more_colors=("#ffe07a", "#8ee6d0"), more_transitions=("smoothleft", "dissolve"),
                 design="glow", back="#ffe3cf", second="#ffb996"),
    )
}


def variant(template: Template, turn: int, *, captions: bool) -> Template:
    """The same template in its next version. captions: also change the caption style and color."""
    pick = lambda first, more: (first, *more)[turn % (len(more) + 1)]
    changes: dict = {
        "transition": pick(template.transition, template.more_transitions),
        "pace": round(template.pace * (1.0, 0.92, 1.07)[turn % 3], 3),
        "turn": turn,
        "accent": pick("", template.more_colors),
    }
    if captions:
        changes["color"] = pick(template.color, template.more_colors)
        changes["captions_shorts"] = pick(template.captions_shorts, template.more_captions)
        changes["captions_long"] = pick(template.captions_long, template.more_captions)
    return replace(template, **changes)


# What each commentary style falls back to when the model cannot choose.
STYLE_TEMPLATES = {
    "Storytelling": ("Cinematic Story", "Archive Story"),
    "Explainer": ("Clean Tutorial", "Clean Report"),
    "High-Retention Hook": ("Viral Punch", "Color Punch"),
    "Movie Recap": ("Movie Band", "Night Cinema", "Poster Frame"),
    "Funny Reaction": ("Arrow Reaction", "Color Punch"),
    "Mystery": ("Dark Mystery", "Suspense File"),
    "Expert Breakdown": ("Clean Report", "Workshop Close-up"),
    "News Report": ("News Desk", "Clean Report"),
    "Motivational": ("Cinematic Story", "Hot Take"),
}


def get_template(name: str) -> Template:
    return TEMPLATES.get(name) or TEMPLATES["Classic"]


def choose_template(
    analysis: AnalysisResult, *, style: str, log: Callable[[str], None], avoid: Sequence[str] = (), model: str = "",
) -> Template:
    """Let the local model match the footage to a template. avoid: templates of the latest videos."""
    scenes = [scene.summary for scene in analysis.scenes if scene.summary][:12]
    options = [name for name in TEMPLATES if name != "Classic" and name not in avoid]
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
            answer = llm.generate_json(model or settings.ollama_script_model, prompt, schema, temperature=0.0, num_predict=60)
            chosen = TEMPLATES[answer["template"]]
            log(f"Chose the {chosen.name} template for this video")
            return chosen
        except JobCancelled:
            raise
        except Exception as exc:
            log(f"The template could not be chosen by the model ({exc}), so the script style decides")
    wanted = STYLE_TEMPLATES.get(style, ("Clean Report", "Classic"))
    fallback = next((name for name in wanted if name not in avoid), wanted[0])
    log(f"Chose the {fallback} template for this video")
    return TEMPLATES[fallback]


# --- Frame ------------------------------------------------------------------


def card_box(width: int, height: int, *, band: bool = False) -> tuple[int, int, int, int]:
    """x, y, width and height of the card, or of the band."""
    if band:
        h = round(height * 0.6 / 2) * 2
        return 0, round(height * 0.2), width, h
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


def card_mask(dest: Path, width: int, height: int, *, band: bool = False) -> Path:
    from PIL import Image, ImageDraw

    _, _, w, h = card_box(width, height, band=band)
    if band:
        # The top and bottom fade out over a seventh of the band.
        soft = h * 0.14
        column = Image.new("L", (1, h))
        edge = lambda y: min(min(y, h - 1 - y) / soft, 1.0)
        column.putdata([round(255 * edge(y) ** 2 * (3 - 2 * edge(y))) for y in range(h)])
        dest.parent.mkdir(parents=True, exist_ok=True)
        column.resize((w, h)).save(dest)
        return dest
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


ABOVE_BARS = 0.83  # Height of the captions on a wide frame with cinema bars.


def overlay(
    template: Template, *, title: str, language: str, width: int, height: int, duration: float, color: str,
    subject: tuple[float, float, float, float] | None = None, credit: str = "", watermark: str = "",
    frame: frames.Layout | None = None,
) -> tuple[list[str], list[str]]:
    """Extra ASS styles and events for the bars, the progress line, the title, the marker and the small texts.

    subject: left, top, right and bottom of the thing to point at, as shares of the finished frame.
    """
    vertical = height > width
    styles = ["Style: Shape,Arial,20,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1"]
    events: list[str] = []
    if template.bars and not frame:
        bar = round(height * (0.055 if vertical else 0.105))
        for box in ((0, 0, width, bar), (0, height - bar, width, height)):
            events.append(_shape(0, duration, "#000000", "", box, 0))
    if template.progress:
        thick = 14 if vertical else 10
        x0, y1, x1 = (frame.pane[0], frame.pane[1] + frame.pane[3], frame.pane[0] + frame.pane[2]) if frame else (0, thick, width)
        full = (x0, y1 - thick, x1, y1)
        events.append(_shape(0, duration, "#ffffff", "\\1a&HB0&", full, 2))
        grow = f"\\clip({x0},{y1 - thick},{x0},{y1})\\t(0,{int(duration * 1000)},\\clip({x0},{y1 - thick},{x1},{y1}))"
        events.append(_shape(0, duration, color, grow, full, 3))
    # On a wide frame the card leaves no room above it.
    if frame:
        if title and template.headline:
            style, written = _headline(template, frame, title, language=language, duration=duration, color=template.accent or template.color)
            styles.append(style)
            events += written
    elif title and template.title and vertical:
        font = language_info(language).get("caption_font") or "Noto Sans"
        latin, nastaliq = font == "Noto Sans", "Nastaliq" in font
        size = (150 if nastaliq else 78) * min(1.0, (30 / max(len(title), 1)) ** 0.5)
        size = round(max(size, 84 if nastaliq else 48))
        stay, strip = template.title == "stay", template.title == "strip"
        if strip and latin:
            title = title.upper()
        back = "&H00000000" if stay else "&H00FFFFFF" if strip else ass_color(color)
        text = "&H00FFFFFF" if stay else "&H00101010"
        edge = "1,0,3" if stay else "3,18,0"
        # The middle of the free space above the card, or below the app buttons for an opening title.
        top = round(height * (0.158 / 2 + 0.014)) if stay else round(height * (0.165 if strip else 0.2))
        styles.append(
            f"Style: Title,{'Segoe UI Black' if latin else font},{size},{text},{text},{back},{back},0,0,0,0,100,100,0,0,"
            f"{edge},5,80,80,0,1"
        )
        end = duration if stay else min(4.0 if strip else 2.6, duration)
        tags = f"\\an5\\pos({width // 2},{top})" + ("\\fad(200,0)" if stay else "\\fad(0,180)\\fscx80\\fscy80\\t(0,120,\\fscx100\\fscy100)")
        events.append(f"Dialogue: 4,{ass_time(0)},{ass_time(end)},Title,,0,0,0,,{{{tags}}}{escape_text(title)}")
    small = language_info(language).get("caption_font") or "Noto Sans"
    left, above, right = width * 0.045, height * (0.075 if vertical else 0.045), width * 0.955
    below = height * (0.12 if vertical else 0.045)
    if frame:
        x, y, w, _ = frame.pane
        left, above, right, below = x + 26, y + 26, x + w - 26, y + 26
    for name, words, size, spot in (
        # Above the captions and clear of the app buttons in a tall video.
        ("Credit", credit, 34 if vertical else 26, f"\\an7\\pos({round(left)},{round(above)})"),
        ("Watermark", watermark, 40 if vertical else 30, f"\\an9\\pos({round(right)},{round(below)})"),
    ):
        if words:
            font = "Segoe UI Semibold" if words.isascii() else small
            styles.append(f"Style: {name},{font},{size},&H30FFFFFF,&H30FFFFFF,&H60000000,&H90000000,0,0,0,0,100,100,0,0,1,1.5,1,7,20,20,0,1")
            events.append(f"Dialogue: 2,{ass_time(0)},{ass_time(duration)},{name},,0,0,0,,{{{spot}}}{escape_text(words)}")
    if subject and template.marker:
        events += _marker(template.marker, subject, width, height, min(1.9, duration))
    return styles, events


def plain_title(title: str) -> str:
    """Without hashtags and emoji, which the headline fonts cannot draw."""
    title = re.sub(r"#\S+", "", title)
    title = "".join(sign for sign in title if unicodedata.category(sign) not in ("So", "Cs", "Sk", "Cn") and sign != "\ufe0f")
    return re.sub(r"\s+", " ", title).strip(" -|:·")


def _headline(
    template: Template, frame: frames.Layout, title: str, *, language: str, duration: float, color: str
) -> tuple[str, list[str]]:
    """The headline of the studio's own frame. It stays for the whole video, with its last line in the accent color."""
    design, width = frames.DESIGNS[template.design], frame.width
    title = plain_title(title)
    light = frames.bright(frames.rgb(template.tones[0]))
    ink = design.ink if frames.bright(frames.rgb(design.ink)) != light else "#15171c" if light else "#ffffff"
    other = language_info(language).get("caption_font") or "Noto Sans"
    top, bottom = frame.headline
    unit = min(frame.width, frame.height) / 1080
    high, room = bottom - top - round(34 * unit), width - round(150 * unit)
    if other in NATIVE:
        file, pitch, largest = NATIVE[other]
        design = replace(design, file=file, pitch=pitch, size=largest, upper=False)
    if other == "Noto Sans" or other in NATIVE:
        lines, size = frames.headline_lines(title, design, (room, high), fonts=settings.fonts_dir, scale=unit)
        font = design.font if other == "Noto Sans" else other
        # libass measures a font by its full line height, which is larger than the letters.
        pitch, size = size * design.pitch, round(size * LINE_HEIGHT[design.file])
    else:
        nastaliq = "Nastaliq" in other
        lines, font, pitch = [title], other, 0.0
        size = round((118 if nastaliq else 74) * unit * min(1.0, (30 / max(len(title), 1)) ** 0.5))
    words = [escape_text(line) for line in lines]
    far = sum(abs(a - b) for a, b in zip(frames.rgb(color), frames.rgb(template.tones[0])))
    if len(words) > 1 and far > 260 and not light:
        words[-1] = f"{{\\1c{ass_color(color)}&}}{words[-1]}"
    style = f"Style: Title,{font},{size},{ass_color(ink)},{ass_color(ink)},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,70,70,0,1"
    middle = (top + bottom) // 2 - round(6 * unit)
    events = []
    for index, line in enumerate(words):
        # Each line has its own place, because fonts bring very different line heights.
        at = round(middle + (index - (len(words) - 1) / 2) * pitch)
        start, side = 0.08 * index, width // 2
        tags = f"\\an5\\fad(160,0)\\move({side},{at + round(40 * unit)},{side},{at},0,240)"
        events.append(f"Dialogue: 4,{ass_time(start)},{ass_time(duration)},Title,,0,0,0,,{{{tags}}}{line}")
    return style, events


# Headline fonts of other scripts: file, distance of two lines and largest size.
NATIVE = {
    "Noto Nastaliq Urdu": ("NotoNastaliqUrdu-Bold.ttf", 1.45, 96),
    "Noto Sans Devanagari": ("NotoSansDevanagari-Bold.ttf", 1.25, 88),
    "Noto Naskh Arabic": ("NotoNaskhArabic-Bold.ttf", 1.35, 96),
}


def _line_heights() -> dict[str, float]:
    from PIL import ImageFont

    found = {}
    for file in {design.file for design in frames.DESIGNS.values()} | {item[0] for item in NATIVE.values()}:
        up, down = ImageFont.truetype(str(settings.fonts_dir / file), 1000).getmetrics()
        found[file] = (up + down) / 1000
    return found


LINE_HEIGHT = _line_heights()


def note_events(
    cues: Sequence[EditCue], *, language: str, width: int, height: int, color: str, frame: frames.Layout | None = None
) -> tuple[list[str], list[str]]:
    """Short facts that slide in at the left while their line is spoken."""
    noted = [cue for cue in cues if cue.note and cue.role != "hook"]
    if not noted:
        return [], []
    vertical = height > width
    font = language_info(language).get("caption_font") or "Noto Sans"
    latin, nastaliq = font == "Noto Sans", "Nastaliq" in font
    size = round((46 if vertical else 36) * (1.9 if nastaliq else 1.25 if not latin else 1))
    pad = 16 if vertical else 12
    styles = [
        f"Style: Note,{'Poppins SemiBold' if latin else font},{size},&H00FFFFFF,&H00FFFFFF,&H18141210,&H18141210,"
        f"0,0,0,0,100,100,0,0,3,{pad},0,7,0,0,0,1"
    ]
    x, y = round(width * 0.075), round(height * (0.27 if vertical else 0.14))
    if frame:
        x, y = frame.pane[0] + 52, frame.pane[1] + 90
    events = []
    for cue in noted:
        start, end = cue.start + 0.35, min(cue.start + 3.2, cue.end)
        if end - start < 1.0:
            continue
        tags = f"\\an7\\move({x - 70},{y},{x},{y},0,180)\\fad(120,150)"
        events.append(f"Dialogue: 5,{ass_time(start)},{ass_time(end)},Note,,0,0,0,,{{{tags}}}{escape_text(cue.note)}")
        tall = round(size * (1.05 if nastaliq else 1.35)) + pad
        bar = (x - pad - 10, y - pad, x - pad, y + tall)
        events.append(_shape(start + 0.12, end, color, "\\fad(120,150)", bar, 5))
    return styles, events


MARKER_RED = "#ff2d20"


def _marker(kind: str, box: tuple[float, float, float, float], width: int, height: int, end: float) -> list[str]:
    """A hand-drawn style circle around the subject, or an arrow that points at it."""
    x0, y0, x1, y1 = box[0] * width, box[1] * height, box[2] * width, box[3] * height
    cx, cy, line = (x0 + x1) / 2, (y0 + y1) / 2, round(min(width, height) * 0.011)
    unit = min(width, height)
    if kind == "circle":
        rx = min(max((x1 - x0) * 0.6, unit * 0.11), width * 0.44)
        ry = min(max((y1 - y0) * 0.58, unit * 0.11), height * 0.3)
        # Kept inside the frame, so it always reads as a circle.
        cx = min(max(cx, rx + line * 2), width - rx - line * 2)
        cy = min(max(cy, ry + line * 2), height - ry - line * 2)
        kx, ky = rx * 0.5523, ry * 0.5523
        path = (
            f"m {rx:.0f} 0 b {rx + kx:.0f} 0 {2 * rx:.0f} {ry - ky:.0f} {2 * rx:.0f} {ry:.0f} "
            f"b {2 * rx:.0f} {ry + ky:.0f} {rx + kx:.0f} {2 * ry:.0f} {rx:.0f} {2 * ry:.0f} "
            f"b {rx - kx:.0f} {2 * ry:.0f} 0 {ry + ky:.0f} 0 {ry:.0f} b 0 {ry - ky:.0f} {rx - kx:.0f} 0 {rx:.0f} 0"
        )
        tags = (
            f"\\an5\\pos({cx:.0f},{cy:.0f})\\1a&HFF&\\bord{line}\\3c{ass_color(MARKER_RED)}&\\shad0"
            "\\fscx135\\fscy135\\frz-7\\fad(60,160)\\t(0,200,\\fscx100\\fscy100\\frz-3)"
        )
    else:
        # Comes from the side with more room and stops just before the subject.
        side = -1 if cx > width / 2 else 1
        size = unit * 0.24
        tip_x = min(max(cx + side * (x1 - x0) * 0.32, width * 0.06), width * 0.94)
        tip_y = max(y0 + (y1 - y0) * 0.22, height * 0.24)
        # Drawn pointing left and down towards its own origin.
        shape = [(0, 0), (0.52, -0.08), (0.37, -0.25), (0.98, -0.72), (0.8, -0.95), (0.2, -0.46), (0.07, -0.55)]
        points = [(round(side * a * size), round(b * size)) for a, b in shape]
        left, top = min(p[0] for p in points), min(p[1] for p in points)
        path = "m " + " l ".join(f"{a - left} {b - top}" for a, b in points)
        px, py, away = tip_x + left, tip_y + top, size * 0.22
        tags = (
            f"\\an7\\move({px + side * away:.0f},{py - away:.0f},{px:.0f},{py:.0f},0,220)\\1c{ass_color(MARKER_RED)}&"
            f"\\bord{max(line // 2, 3)}\\3c&HFFFFFF&\\shad4\\4a&H80&\\fad(50,160)"
        )
    return [f"Dialogue: 6,{ass_time(0.15)},{ass_time(end)},Shape,,0,0,0,,{{{tags}\\p1}}{path}"]
