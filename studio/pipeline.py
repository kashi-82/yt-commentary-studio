"""End-to-end job pipeline with sequential GPU occupancy.

Finished steps are kept on disk, so a retried job continues where it stopped.
"""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Callable

from studio import cache, checkpoint, llm, story
from studio.align import align_words
from studio.analysis import analyze_source
from studio.commentary import (
    add_notes,
    build_commentary,
    build_fallback_cues,
    fallback_script,
    has_material,
    localize_story,
    summarize_scenes,
)
from studio.config import settings
from studio.editor import render_language_outputs
from studio.ffmpeg_tools import JobCancelled, raise_if_cancelled
from studio.footage import VERSION as FOOTAGE_VERSION
from studio.footage import Cut
from studio.link_import import download, site_name
from studio.mastering import master_voice
from studio.old_captions import VERSION as CAPTIONS_VERSION
from studio.old_captions import Band, clean_in_own_process, footage_in_own_process
from studio.source_frame import write_cut_preview
from studio.schemas import AnalysisResult, JobOptions, JobRecord, ScriptPackage
from studio.subject import find_subject
from studio.templates import AUTO, TEMPLATES, Template, choose_template, get_template, variant
from studio.thumbnails import make_thumbnails
from studio.tts.router import TTSRouter
from studio.voiceover import record_lines
from studio.variety import Plan, plan_for, remember, save_plan, turn_for, upload_check
from studio.voices import default_voice_id, iso_of, with_mood
from studio.vram import unload_ollama, vram_manager

ProgressFn = Callable[[str, float, str], None]
WARNING = "WARNING:"
# Raise these when the writer or the renderer changes, so old results are not reused.
SCRIPT_VERSION = 6  # 6: the hook stays on the opening footage, and the script fits the clip.
RENDER_VERSION = 8  # 8: the voice is fitted to the footage length.
THUMBNAIL_VERSION = 1


class ReviewNeeded(Exception):
    """The scripts are ready and the user asked to approve them before recording."""


class _Run:
    """Progress, warnings and stage times for one job."""

    def __init__(self, job: JobRecord, progress: ProgressFn) -> None:
        self.job = job
        self._progress = progress
        self._amount = job.progress
        self.template: Template = TEMPLATES["Classic"]
        self.old_band: Band | None = None
        self.plan: Plan | None = None
        self.repair_failed = False
        self.cut: Cut | None = None  # What was kept of a video that had somebody else's layout.
        self.repaint: Future | None = None  # The caption repair that runs while the voice is recorded.
        self.seen: story.Watched | None = None  # Only for the "Story" writer.
        job.timings = {}
        job.warnings = []

    def step(self, stage: str, amount: float, message: str) -> None:
        raise_if_cancelled()
        self.job.stage = stage
        self._amount = amount
        self._progress(stage, amount, message)

    def log(self, message: str) -> None:
        if message.startswith(WARNING):
            text = message[len(WARNING):].strip()
            if text not in self.job.warnings:
                self.job.warnings.append(text)
        self._progress(self.job.stage, self._amount, message)

    @contextmanager
    def timed(self, name: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            spent = time.perf_counter() - started
            self.job.timings[name] = round(self.job.timings.get(name, 0.0) + spent, 2)


def script_path(job_id: str, language: str) -> Path:
    from studio.projects import work_dir

    return work_dir(job_id) / language / "script.json"


def load_script(job_id: str, language: str) -> ScriptPackage | None:
    try:
        return ScriptPackage.model_validate_json(script_path(job_id, language).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_script(job_id: str, package: ScriptPackage, *, key: str) -> None:
    path = script_path(job_id, package.language)
    cache.write_atomic(path, package.model_dump_json(indent=2))
    cache.write_atomic(path.with_name("script_key.txt"), key)


def _script_key(job_id: str, language: str) -> str:
    try:
        return script_path(job_id, language).with_name("script_key.txt").read_text(encoding="utf-8")
    except OSError:
        return ""


def run_job(job: JobRecord, progress: ProgressFn) -> dict:
    run = _Run(job, progress)
    try:
        return _run_steps(run)
    finally:
        # The next job must find the card free. A cancelled job stops its repair at once.
        if run.repaint:
            wait([run.repaint])


def _run_steps(run: _Run) -> dict:
    job, options = run.job, run.job.options
    from studio.projects import export_root as project_export
    from studio.projects import rename_project, work_dir

    work = work_dir(job.id, job.project_dir)
    source = _source(run)
    if job.project_dir and job.source_name:
        renamed = rename_project(Path(job.project_dir), job.id, job.source_name, job.created_at)
        job.project_dir = str(renamed)
        work = work_dir(job.id, job.project_dir)
        record = settings.jobs_dir / f"{job.id}.json"
        if record.exists():
            try:
                saved = json.loads(record.read_text(encoding="utf-8"))
                saved["project_dir"] = job.project_dir
                saved["source_name"] = job.source_name
                cache.write_atomic(record, json.dumps(saved, indent=2, ensure_ascii=False))
            except (OSError, ValueError):
                pass
    checkpoint.mark(job.id, "download", path=str(source), name=job.source_name)
    source = _only_footage(run, source, work)
    export_root = project_export(job.id, job.project_dir)
    languages = options.languages or ["en"]

    if options.vary:
        run.plan = plan_for(job.id, work)

    folder = cache.analysis_dir(source, remove_vocals=options.remove_vocals)
    analysis = _analyze(run, source, folder, options)
    packages: dict[str, ScriptPackage] = {}
    _watch(run, source, folder, analysis)
    # The small model describes the scenes and chooses the template, so it stays loaded in between.
    name = f"ollama:{settings.ollama_vision_model}"
    shared = settings.ollama_vision_model == settings.ollama_script_model
    if run.seen:
        holder = _writer_loaded(run)
    else:
        holder = vram_manager.occupy(name, lambda: name) if shared else nullcontext()
    with holder:
        if options.enable_vision and not run.seen:
            _look(run, folder, analysis)
        cache.save_analysis(work, analysis)
        checkpoint.mark(job.id, "analysis", folder=str(folder))
        run.template = _template(run, analysis, work)
        # English first, because the other languages retell it.
        ordered = sorted(languages, key=lambda code: iso_of(code) != "en")
        for index, language in enumerate(ordered):
            run.step("commentary", 0.34 + 0.16 * index / len(ordered), f"Stage 2 — writing {language} commentary")
            with run.timed("script"):
                packages[language] = _script(run, analysis, language, options, packages)
            checkpoint.mark(job.id, "commentary", languages=list(packages))
        _remember(run, packages[ordered[0]])
    vram_manager.release()

    if options.review_script and not job.approved:
        raise ReviewNeeded()

    if options.replace_old_captions and (run.cut is None or run.cut.left):
        # The voices need little of the card. The large models need all of it, so this waited for them.
        helper = ThreadPoolExecutor(1)
        run.repaint = helper.submit(_repaint, run, source, folder)
        helper.shutdown(wait=False)

    outputs: dict = {"export_root": str(export_root), "languages": {}}
    router = TTSRouter()
    share = 0.48 / len(languages)
    for index, language in enumerate(languages):
        outputs["languages"][language] = _produce(
            run,
            router=router,
            source=source,
            analysis=analysis,
            package=packages[language],
            lang_dir=work / language,
            export_dir=export_root / language,
            base=0.5 + share * index,
            share=share,
        )

    outputs["timings"] = dict(job.timings)
    outputs["warnings"] = list(job.warnings)
    cache.write_atomic(export_root / "job.json", json.dumps(outputs, indent=2, ensure_ascii=False))
    run.step("done", 1.0, "Export complete")
    return outputs


def _source(run: _Run) -> Path:
    """The uploaded file, or the video behind the job's link."""
    job = run.job
    if job.source_url and not (job.source_path and Path(job.source_path).exists()):
        reused = _reuse_download(job.id)
        if reused:
            job.source_path = str(reused)
            run.log("Reused the video already downloaded for this job")
        else:
            run.step("download", 0.02, f"Downloading the video from {site_name(job.source_url)}")
            with run.timed("download"):
                path, title = download(job.source_url, settings.upload_dir / job.id, run.log)
            job.source_path, job.source_name = str(path), title
            run.log(f"Downloaded {title}")
    return Path(job.source_path)


def _reuse_download(job_id: str) -> Path | None:
    """A finished download left by an earlier run. Partial files are ignored."""
    folder = settings.upload_dir / job_id
    if not folder.exists():
        return None
    from studio.link_import import VIDEO_TYPES

    ready = [
        path
        for path in folder.iterdir()
        if path.suffix.lower() in VIDEO_TYPES and not path.name.startswith("part_") and checkpoint.file_ready(path)
    ]
    return max(ready, key=lambda path: path.stat().st_size) if ready else None


def _only_footage(run: _Run, source: Path, work: Path) -> Path:
    """Cut somebody else's layout and words away first, so that no later step sees them."""
    if not run.job.options.replace_old_captions:
        return source
    run.step("analysis", 0.03, "Finding the real footage in the video")
    with run.timed("footage"):
        try:
            footage, run.cut = footage_in_own_process(
                source, settings.cache_dir / "footage" / cache.source_hash(source), run.log
            )
        except JobCancelled:
            raise
        except Exception as exc:
            run.log(f"{WARNING} the old layout of the video could not be removed: {exc}")
            run.repair_failed = True
            return source
    cut = run.cut
    if cut.layout:
        run.log(f"Removed the old layout. The footage is {cut.width}x{cut.height}")
    if cut.words:
        run.log("Cut away the old words on the picture")
    try:
        write_cut_preview(source, cut, work / "source_detect.jpg")
    except Exception as exc:
        run.log(f"The source-frame preview was skipped: {exc}")
    checkpoint.mark(
        run.job.id,
        "footage",
        path=str(footage),
        layout=cut.layout,
        words=cut.words,
        preview=str(work / "source_detect.jpg"),
    )
    return footage


def _template(run: _Run, analysis: AnalysisResult, work: Path) -> Template:
    """The chosen template, in a version that the latest videos did not use, with the user's own extras."""
    options, plan = run.job.options, run.plan
    if options.template != AUTO:
        template = get_template(options.template)
    else:
        note = work / "template.txt"
        try:
            # A retry keeps the first choice.
            template = TEMPLATES[note.read_text(encoding="utf-8")]
        except (OSError, KeyError):
            template = choose_template(analysis, style=options.style, log=run.log, avoid=plan.templates if plan else (),
                                       model=settings.story_model if run.seen else "")
            cache.write_atomic(note, template.name)
    if plan:
        if plan.template != template.name:
            plan.template, plan.turn = template.name, turn_for(template.name, run.job.id)
            save_plan(work, plan)
        # Captions the user picked stay as they are.
        template = variant(template, plan.turn, captions=options.template == AUTO)
    changes: dict = {}
    if options.marker != "Auto":
        changes["marker"] = "" if options.marker == "Off" else options.marker.lower()
    if options.headline == "Off":
        changes["title"], changes["headline"] = "", False
    elif options.headline == "On" and not template.title:
        changes["title"] = "strip"
    return replace(template, **changes)


def _remember(run: _Run, package: ScriptPackage) -> None:
    """Later videos are compared with this one."""
    if run.plan:
        remember(
            run.job.id, shape=package.shape, hook=package.hook, title=package.title, script=package.script[:6000],
            template=run.template.name, style=run.job.options.style,
        )


def _repaint(run: _Run, source: Path, folder: Path) -> tuple[Path, Band | None]:
    with run.timed("old captions"):
        return clean_in_own_process(source, folder, run.log)


def _without_old_captions(run: _Run, source: Path) -> Path:
    if not run.repaint:
        return source
    if not run.repaint.done():
        run.log("Waiting for the picture behind the old captions")
    try:
        clean, run.old_band = run.repaint.result()
        return clean
    except JobCancelled:
        raise
    except Exception as exc:
        run.log(f"{WARNING} the old captions in the video could not be removed: {exc}")
        run.repair_failed = True
        return source


def _analyze(run: _Run, source: Path, folder: Path, options: JobOptions) -> AnalysisResult:
    run.step("analysis", 0.04, "Stage 1 — analyzing video and audio")
    with run.timed("analysis"):
        analysis = cache.load_analysis(folder)
        if analysis:
            run.log("Reused the saved analysis of this video")
        else:
            before = len(run.job.warnings)
            analysis = analyze_source(source, folder, remove_vocals=options.remove_vocals, log=run.log)
            # A run that had to fall back is worth trying again next time.
            if len(run.job.warnings) == before:
                cache.save_analysis(folder, analysis)
        vram_manager.release()
    return analysis


def _watch(run: _Run, source: Path, folder: Path, analysis: AnalysisResult) -> None:
    """For the "Story" writer: watch the whole video. Without its models the "Best" writer takes over."""
    options = run.job.options
    if options.script_quality != "Story" or not options.enable_vision:
        return
    if not llm.story_ready():
        run.log(f"{WARNING} the models of the Story writer are not on this PC, so the Best writer was used. "
                "Run: python scripts/download_models.py --story")
        return
    run.step("analysis", 0.16, "Watching the whole video")
    with run.timed("vision"):
        try:
            seen = story.watch(source, analysis, folder, run.log)
        except JobCancelled:
            raise
        except Exception as exc:
            run.log(f"{WARNING} the video could not be watched as a whole ({exc}), so the Best writer was used")
            return
        finally:
            vram_manager.release()
    story.describe_scenes(analysis, seen)
    run.seen = seen


@contextmanager
def _writer_loaded(run: _Run):
    """The large writer needs a while to load, so it stays from the template choice to the last language."""
    with ExitStack() as stack:
        try:
            stack.enter_context(llm.loaded(settings.story_model))
        except JobCancelled:
            raise
        except Exception as exc:
            # Every step tries for itself and has its own way out.
            run.log(f"{WARNING} the Story writer could not start: {exc}")
        yield


def _look(run: _Run, folder: Path, analysis: AnalysisResult) -> None:
    cache.load_summaries(folder, analysis)
    if all(scene.summary for scene in analysis.scenes):
        run.log("Reused the saved scene descriptions")
        return
    run.step("analysis", 0.16, "Looking at the scenes with the local vision model")
    with run.timed("vision"):
        try:
            analysis.scenes = summarize_scenes(analysis.scenes, log=run.log)
        finally:
            # Also runs after a cancel, so the finished scenes are not described again.
            cache.save_summaries(folder, analysis)


def _script(
    run: _Run, analysis: AnalysisResult, language: str, options: JobOptions, done: dict[str, ScriptPackage]
) -> ScriptPackage:
    english = iso_of(language) == "en"
    key = cache.digest(
        SCRIPT_VERSION,
        [scene.summary for scene in analysis.scenes],
        analysis.full_text,
        analysis.duration,
        options.style,
        options.brief.model_dump(),
        settings.ollama_script_model,
        llm.language_model(),
        options.script_quality,
        *([run.seen.model_dump()] if run.seen else []),
        # Left out at normal speed, so scripts written before this option are still reused.
        *([] if options.voice_speed == 1.0 else [options.voice_speed]),
        run.plan and [run.plan.shapes, run.plan.hooks],
        options.notes,
    )
    saved = load_script(run.job.id, language)
    if saved and _script_key(run.job.id, language) in {key, "edited"}:
        run.log(f"Reused the {language} script")
        return saved
    before = len(run.job.warnings)
    package = None
    if not english and has_material(analysis):
        master = next((item for code, item in done.items() if iso_of(code) == "en"), None)
        if not master:
            master = _write(run, analysis, "en-US", options)
            done["en-US"] = master
        if len(run.job.warnings) == before:
            try:
                package = localize_story(master, language=language, brief=options.brief, log=run.log)
            except JobCancelled:
                raise
            except Exception as exc:
                run.log(f"{WARNING} the {language} script could not be retold from English ({exc}); used a basic template")
                package = fallback_script(analysis, language=language, style=options.style)
                package.cues = package.cues or build_fallback_cues(analysis, package)
    if package is None:
        package = _write(run, analysis, language, options)
    if options.notes and len(run.job.warnings) == before:
        for cue in package.cues:
            cue.note = None
        add_notes(package, run.log)
    # A script written without the model should be replaced on the next retry.
    save_script(run.job.id, package, key=key if len(run.job.warnings) == before else "fallback")
    return package


def _write(run: _Run, analysis: AnalysisResult, language: str, options: JobOptions) -> ScriptPackage:
    if run.seen and story.fits_one_piece(analysis):
        try:
            return story.write(
                analysis, run.seen, language=language, style=options.style, brief=options.brief,
                speed=options.voice_speed, plan=run.plan, log=run.log,
            )
        except JobCancelled:
            raise
        except Exception as exc:
            run.log(f"The story could not be written in one piece ({exc}), so it is written in parts")
    return build_commentary(
        analysis,
        language=language,
        style=options.style,
        enable_vision=False,
        brief=options.brief,
        speed=options.voice_speed,
        plan=run.plan,
        quality=options.script_quality,
        known=story.facts(run.seen) if run.seen else "",
        log=run.log,
    )


def _subject(run: _Run, video: Path, hint: str):
    """Where the circle or arrow goes. No marker is drawn when the model is not sure."""
    if not llm.ollama_ready():
        run.log("The vision model is offline, so the opening has no marker")
        return None
    try:
        found = find_subject(video, 0.9, hint)
    except JobCancelled:
        raise
    except Exception as exc:
        run.log(f"The marker was skipped: {exc}")
        return None
    finally:
        vram_manager.release()
        unload_ollama(settings.ollama_vision_model)
    run.log(f"Marking the {found[1]} in the opening" if found else "Nothing clear enough to mark in the opening")
    return found[0] if found else None


def _produce(
    run: _Run,
    *,
    router: TTSRouter,
    source: Path,
    analysis: AnalysisResult,
    package: ScriptPackage,
    lang_dir: Path,
    export_dir: Path,
    base: float,
    share: float,
) -> dict:
    options = run.job.options
    language = package.language
    voice_id = options.voices.get(language) or default_voice_id(language)
    voice_id = with_mood(voice_id, options.voice_mood, options.style)

    from studio.edit_guard import fit_script_to_footage

    package = fit_script_to_footage(package, analysis.duration)
    save_script(run.job.id, package, key=_script_key(run.job.id, language) or "edited")
    skip = {"languages", "voices", "review_script", "brief", "make_thumbnails"}
    template, automatic = run.template, options.template == AUTO
    key = cache.digest(RENDER_VERSION, repr(template), options.replace_old_captions and (CAPTIONS_VERSION, FOOTAGE_VERSION),
                       package.model_dump(exclude=set() if template.title == "open" else {"thumbnail_texts"}), voice_id, options.model_dump(exclude=skip))
    done_file = lang_dir / "rendered.json"
    finished = _finished_render(done_file, key)
    if finished:
        run.log(f"The {language} video is already rendered")
        source = _without_old_captions(run, source)
        _thumbnails(run, source, analysis, package, export_dir, finished)
        from studio.upload_meta import load_metadata, write_metadata

        finished["upload"] = load_metadata(export_dir) or write_metadata(export_dir, package, options.output_format)
        cache.write_atomic(done_file, json.dumps({"key": key, "outputs": finished}, ensure_ascii=False))
        return finished

    if iso_of(language) != "en":
        run.log(f"{WARNING} read the {language} script before publishing; local models can still make mistakes outside English")
        if llm.language_model() == settings.ollama_script_model:
            run.log(f"{WARNING} the strong language model is missing, so the {language} script is weak. Run: ollama pull {settings.ollama_language_model}")
    run.step("voice", base, f"Stage 3 — recording {language} voice")
    raw_wav = lang_dir / "voice_raw.wav"
    progress_note = lang_dir / "voice_progress.json"
    if progress_note.exists():
        try:
            kept = json.loads(progress_note.read_text(encoding="utf-8"))
            if kept.get("done"):
                run.log(f"Keeping {kept['done']} of {kept.get('total', '?')} recorded lines from the last run")
        except (OSError, ValueError, TypeError):
            pass
    with run.timed("voice"):
        synth = record_lines(
            router,
            package.cues,
            raw_wav,
            language=language,
            voice_id=voice_id,
            allow_fallback=options.allow_fallback_tts,
            speed=options.voice_speed,
            log=run.log,
        )
        run.log(f"{language} voice engine={synth.engine} voice={synth.voice} duration={synth.duration:.2f}s")
        from studio.commentary import target_word_count
        from studio.edit_guard import MAX_FIT_SPEED, fit_speed, voice_fits

        target_words = target_word_count(analysis.duration, language, options.voice_speed)
        run.log(
            f"Footage {analysis.duration:.1f}s. Script target {target_words} words. "
            f"Raw voice {synth.duration:.1f}s."
        )
        if not voice_fits(synth.duration, analysis.duration):
            run.log("The raw voice is too long even at the fastest natural speed, so the script is shortened and recorded again")
            package = fit_script_to_footage(package, analysis.duration / MAX_FIT_SPEED)
            save_script(run.job.id, package, key=_script_key(run.job.id, language) or "edited")
            synth = record_lines(
                router,
                package.cues,
                raw_wav,
                language=language,
                voice_id=voice_id,
                allow_fallback=options.allow_fallback_tts,
                speed=options.voice_speed,
                log=run.log,
            )
            run.log(f"Raw voice after the shorter script {synth.duration:.1f}s.")
        run.log(f"Applied speed {fit_speed(synth.duration, analysis.duration):.2f}x.")
        checkpoint.mark(run.job.id, f"voice:{language}", path=str(raw_wav), lines=len(package.cues))
        vram_manager.release()

    run.step("master", base + share * 0.25, f"Mastering {language} voice to broadcast loudness")
    mastered = lang_dir / "voice_master.wav"
    with run.timed("master"):
        _, words, duration = master_voice(raw_wav, mastered, words=synth.words)
    if synth.engine != "fallback":
        with run.timed("align"):
            words = align_words(mastered, words, language=language, duration=duration, log=run.log)
            vram_manager.release()
    cache.write_atomic(
        lang_dir / "words.json", json.dumps([w.model_dump() for w in words], indent=2, ensure_ascii=False)
    )

    source = _without_old_captions(run, source)
    band = run.old_band
    run.step("render", base + share * 0.45, f"Stage 4 — rendering {language} video")
    music = Path(options.background_music) if options.background_music else None
    if music and not music.exists():
        run.log(f"{WARNING} the background music file is missing, so the video has no music")
        music = None
    with run.timed("render"):
        rendered = render_language_outputs(
            source=source,
            work_dir=lang_dir / "render",
            export_dir=export_dir,
            package=package,
            words=words,
            commentary_wav=mastered,
            ambient_wav=Path(analysis.ambient_wav) if analysis.ambient_wav and options.duck_ambient else None,
            music_path=music,
            output_format=options.output_format,
            # With the automatic choice nobody could pick captions to match, so the template brings its own.
            caption_style=template.captions_long if automatic else options.caption_style,
            caption_style_shorts=template.captions_shorts if automatic else options.caption_style_shorts,
            duck_ambient=options.duck_ambient,
            source_duration=analysis.duration,
            fps=30 if options.draft else options.fps,
            cinematic_color=options.cinematic_color,
            transition_sfx=options.transition_sfx,
            reframe=options.reframe,
            caption_color=template.color if automatic else options.caption_color,
            template=template,
            old_caption_center=band.middle if band else None,
            draft=options.draft,
            source_rights=options.source_rights,
            find_subject=lambda video: _subject(run, video, f"{package.hook} ({package.title})"),
            credit=options.credit.strip(),
            watermark=options.watermark.strip(),
            full_screen=options.layout == "Full",
            log=run.log,
        )
    _thumbnails(run, source, analysis, package, export_dir, rendered)
    meta_path = Path(rendered["metadata"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    extra = {
        "description": _description(package, options),
        "shape": package.shape,
        "check": upload_check(package, meta.get("originality") or {}, run.plan, rights=options.source_rights),
    }
    cache.write_atomic(meta_path, json.dumps({**meta, **extra}, indent=2, ensure_ascii=False))
    rendered.update(
        **extra,
        title=package.title,
        template=template.name,
        tags=package.tags,
        engine=synth.engine,
        voice=synth.voice,
        duration=duration,
    )
    from studio.upload_meta import load_metadata, write_metadata

    saved_meta = load_metadata(export_dir)
    upload = saved_meta or write_metadata(export_dir, package, options.output_format)
    rendered["upload"] = upload
    cache.write_atomic(done_file, json.dumps({"key": "" if run.repair_failed else key, "outputs": rendered}, ensure_ascii=False))
    checkpoint.mark(run.job.id, f"render:{language}", outputs=rendered)
    return rendered


def _description(package: ScriptPackage, options: JobOptions) -> str:
    parts = [package.description]
    if options.credit.strip():
        parts.append(options.credit.strip())
    if options.voice_note:
        parts.append("The narration uses a synthetic voice. The script and the edit were made for this video.")
    return "\n\n".join(parts)


def _thumbnails(
    run: _Run, source: Path, analysis: AnalysisResult, package: ScriptPackage, export_dir: Path, outputs: dict
) -> None:
    """Kept apart from the video, so new words on a thumbnail do not render the video again."""
    options = run.job.options
    if not options.make_thumbnails:
        return
    color = run.template.color if options.template == AUTO else options.caption_color
    key = cache.digest(
        THUMBNAIL_VERSION, package.thumbnail_texts, package.title, color, options.output_format, run.old_band is not None
    )
    made = outputs.get("thumbnails") or []
    if made and outputs.get("thumbnails_key") == key and all(Path(item).exists() for item in made):
        return
    with run.timed("thumbnails"):
        try:
            outputs["thumbnails"] = make_thumbnails(
                source, analysis, package, export_dir, color=color, output_format=options.output_format
            )
            outputs["thumbnails_key"] = key
        except JobCancelled:
            raise
        except Exception as exc:
            run.log(f"{WARNING} thumbnails were not made: {exc}")


def _finished_render(path: Path, key: str) -> dict | None:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    outputs = saved.get("outputs") or {}
    files = [outputs[name] for name in ("long", "shorts") if outputs.get(name)]
    if saved.get("key") != key or not files or not all(Path(item).exists() for item in files):
        return None
    return outputs


def copy_source_into_job(upload_path: Path, job_id: str) -> Path:
    dest_dir = settings.upload_dir / job_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / upload_path.name
    if upload_path.resolve() != dest.resolve():
        shutil.copy2(upload_path, dest)
    return dest
