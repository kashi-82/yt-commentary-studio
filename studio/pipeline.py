"""End-to-end job pipeline with sequential GPU occupancy."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

from studio.analysis import analyze_source
from studio.commentary import build_commentary
from studio.config import settings
from studio.editor import render_language_outputs
from studio.mastering import master_voice
from studio.schemas import JobOptions, JobRecord
from studio.tts.router import TTSRouter
from studio.voices import default_voice_id
from studio.vram import vram_manager

ProgressFn = Callable[[str, float, str], None]


def run_job(job: JobRecord, progress: ProgressFn) -> dict:
    options = job.options
    work = settings.jobs_dir / job.id
    work.mkdir(parents=True, exist_ok=True)
    source = Path(job.source_path)
    export_root = settings.export_dir / job.id
    export_root.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        progress(job.stage, job.progress, message)

    progress("analysis", 0.06, "Stage 1 — analyzing video and audio")
    job.stage = "analysis"
    analysis = analyze_source(
        source,
        work / "analysis",
        remove_vocals=options.remove_vocals,
        log=log,
    )
    (work / "analysis.json").write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
    vram_manager.release()

    outputs: dict = {"export_root": str(export_root), "languages": {}}
    languages = options.languages or ["en"]
    router = TTSRouter()

    for index, language in enumerate(languages):
        base = 0.18 + (0.78 * index / max(len(languages), 1))
        progress("commentary", base, f"Stage 2 — writing {language} commentary")
        job.stage = "commentary"
        package = build_commentary(
            analysis,
            language=language,
            style=options.style,
            enable_vision=options.enable_vision,
            log=log,
        )
        vram_manager.release()

        lang_dir = work / language
        lang_dir.mkdir(parents=True, exist_ok=True)
        (lang_dir / "script.json").write_text(package.model_dump_json(indent=2), encoding="utf-8")

        progress("voice", base + 0.12, f"Stage 3 — synthesizing {language} voice")
        job.stage = "voice"
        voice_id = options.voices.get(language) or default_voice_id(language)
        raw_wav = lang_dir / "voice_raw.wav"
        synth = router.synthesize(
            package.script,
            raw_wav,
            language=language,
            voice_id=voice_id,
            allow_fallback=options.allow_fallback_tts,
        )
        log(f"{language} voice engine={synth.engine} voice={synth.voice} duration={synth.duration:.2f}s")
        vram_manager.release()

        progress("master", base + 0.18, f"Mastering {language} voice to broadcast loudness")
        job.stage = "master"
        mastered = lang_dir / "voice_master.wav"
        _, words, duration = master_voice(raw_wav, mastered, words=synth.words)
        (lang_dir / "words.json").write_text(
            json.dumps([w.model_dump() for w in words], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        progress("render", base + 0.24, f"Stage 4 — rendering {language} video")
        job.stage = "render"
        music = Path(options.background_music) if options.background_music else None
        lang_export = export_root / language
        rendered = render_language_outputs(
            source=source,
            work_dir=lang_dir / "render",
            export_dir=lang_export,
            package=package,
            words=words,
            commentary_wav=mastered,
            ambient_wav=Path(analysis.ambient_wav) if analysis.ambient_wav and options.duck_ambient else None,
            music_path=music if music and music.exists() else None,
            output_format=options.output_format,
            caption_style=options.caption_style,
            duck_ambient=options.duck_ambient,
            source_duration=analysis.duration,
            cinematic_color=options.cinematic_color,
            transition_sfx=options.transition_sfx,
            log=log,
        )
        rendered["title"] = package.title
        rendered["description"] = package.description
        rendered["tags"] = package.tags
        rendered["engine"] = synth.engine
        rendered["voice"] = synth.voice
        rendered["duration"] = duration
        outputs["languages"][language] = rendered

    progress("done", 1.0, "Export complete")
    job.stage = "done"
    (export_root / "job.json").write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")
    return outputs


def copy_source_into_job(upload_path: Path, job_id: str) -> Path:
    dest_dir = settings.upload_dir / job_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / upload_path.name
    if upload_path.resolve() != dest.resolve():
        shutil.copy2(upload_path, dest)
    return dest
