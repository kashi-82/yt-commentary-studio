"""Pydantic models for jobs, scripts, and edit decisions."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator


OutputFormat = Literal["long", "shorts", "both"]
CommentaryStyle = Literal["Documentary", "Storytelling", "Explainer", "High-Retention Hook"]
# Beyond this range the voices start to slur or drag.
VoiceSpeed = Annotated[float, Field(ge=0.75, le=1.5)]
CaptionStyle = Literal[
    "Documentary Clean",
    "Bold Word-Highlight Karaoke",
    "Impact Pop",
    "Highlight Box",
    "One Word Punch",
    "Word Reveal",
    "Neon Glow",
    "Subtitle Bar",
    "Cinematic Serif",
]
EditTemplate = Literal[
    "Auto",
    "Classic",
    "Viral Punch",
    "Cinematic Story",
    "Clean Tutorial",
    "Spotlight Card",
    "Dark Mystery",
    "Satisfying Flow",
    "Retro Film",
]


class WordTiming(BaseModel):
    word: str
    start: float
    end: float


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str
    words: list[WordTiming] = Field(default_factory=list)


class SceneCut(BaseModel):
    index: int
    start: float
    end: float
    keyframe: str | None = None
    summary: str = ""


class AnalysisResult(BaseModel):
    duration: float
    width: int
    height: int
    fps: float
    language: str | None = None
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    full_text: str = ""
    scenes: list[SceneCut] = Field(default_factory=list)
    source_wav: str
    ambient_wav: str | None = None
    vocals_removed: bool = False


class EditCue(BaseModel):
    role: Literal["hook", "beat", "payoff"] = "beat"
    start: float
    end: float
    source_start: float
    source_end: float
    narration: str
    zoom: float = 1.08
    pan: str = "center"
    punch_in: bool = False
    emphasis: list[str] = Field(default_factory=list)
    chapter: str | None = None
    lower_third: str | None = None
    word_count: int = 0


class ScriptPackage(BaseModel):
    language: str
    style: str
    hook: str
    script: str
    beats: list[str] = Field(default_factory=list)
    title: str
    description: str
    tags: list[str] = Field(default_factory=list)
    cues: list[EditCue] = Field(default_factory=list)
    hook_options: list[str] = Field(default_factory=list)
    thumbnail_texts: list[str] = Field(default_factory=list)


class ScriptBrief(BaseModel):
    """Channel-level guidance for the script writer."""

    channel_notes: str = ""
    banned_phrases: list[str] = Field(default_factory=list)
    example_scripts: list[str] = Field(default_factory=list)


class ScriptEdit(BaseModel):
    """What the review screen may change before the voice is recorded."""

    title: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    lines: list[str]
    thumbnail_texts: list[str] | None = Field(default=None, max_length=3)
    voice_speed: VoiceSpeed | None = None


class PreviewRequest(BaseModel):
    language: str = "en-US"
    voice_id: str
    text: str | None = None
    speed: VoiceSpeed = 1.0


class JobOptions(BaseModel):
    output_format: OutputFormat = "both"
    languages: list[str] = Field(default_factory=lambda: ["en"])
    voices: dict[str, str] = Field(default_factory=dict)
    style: CommentaryStyle = "Documentary"
    caption_style: CaptionStyle = "Documentary Clean"
    caption_style_shorts: CaptionStyle = "Bold Word-Highlight Karaoke"
    template: EditTemplate = "Classic"
    replace_old_captions: bool = True
    remove_vocals: bool = True
    duck_ambient: bool = True
    background_music: str | None = None
    enable_vision: bool = True
    allow_fallback_tts: bool = True
    cinematic_color: bool = True
    transition_sfx: bool = True
    review_script: bool = False
    reframe: Literal["smart", "center", "blur"] = "smart"
    fps: Literal[30, 60] = 60
    draft: bool = False
    make_thumbnails: bool = True
    voice_speed: VoiceSpeed = 1.0
    caption_color: str = Field(default="#FFD700", pattern=r"^#[0-9A-Fa-f]{6}$")
    source_rights: str = ""
    brief: ScriptBrief = Field(default_factory=ScriptBrief)

    @field_validator("languages")
    @classmethod
    def _safe_languages(cls, value: list[str]) -> list[str]:
        # Language codes become folder names.
        if any(not code.replace("-", "").isalnum() for code in value):
            raise ValueError("Unknown language code")
        return list(dict.fromkeys(value))


class JobRecord(BaseModel):
    id: str
    status: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Waiting to start"
    logs: list[str] = Field(default_factory=list)
    source_name: str = ""
    source_path: str = ""
    source_url: str = ""
    options: JobOptions = Field(default_factory=JobOptions)
    outputs: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0
    timings: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    approved: bool = False


class ChannelPreset(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    options: JobOptions
