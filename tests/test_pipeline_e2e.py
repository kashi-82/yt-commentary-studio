from pathlib import Path

from studio.pipeline import run_job
from studio.schemas import JobOptions, JobRecord


def test_full_pipeline_fallback_export(tmp_path: Path, synthetic_video: Path, monkeypatch) -> None:
    from studio.config import settings

    monkeypatch.setattr(settings, "export_dir", tmp_path / "exports")
    monkeypatch.setattr(settings, "jobs_dir", tmp_path / "jobs")
    settings.export_dir.mkdir(parents=True, exist_ok=True)
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)

    job = JobRecord(
        id="testrun01",
        source_name=synthetic_video.name,
        source_path=str(synthetic_video),
        options=JobOptions(
            output_format="both",
            languages=["en"],
            voices={"en": "kokoro:af_heart"},
            style="Explainer",
            caption_style="Bold Word-Highlight Karaoke",
            remove_vocals=True,
            duck_ambient=True,
            enable_vision=False,
            allow_fallback_tts=True,
            strip_source_template=True,
        ),
    )
    logs: list[str] = []

    def progress(stage: str, amount: float, message: str) -> None:
        logs.append(f"{stage}:{message}")

    outputs = run_job(job, progress)
    lang = outputs["languages"]["en"]
    assert Path(lang["long"]).exists()
    assert Path(lang["shorts"]).exists()
    assert Path(lang["metadata"]).exists()
    assert any("Stage 1" in item or "analyzing" in item.lower() or "analysis" in item for item in logs)
