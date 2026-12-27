# Architecture

YT Commentary Studio is a **local Windows application**: FastAPI + a browser UI on `http://localhost:8000`, plus a sequential media pipeline tuned for a **GTX 1660 SUPER (6 GB)**.

## Runtime shape

```
Browser UI  →  FastAPI  →  Job worker (one job at a time)
                              │
                              ├─ Stage 1 Analysis     Whisper / scenes / Demucs
                              ├─ Stage 2 Commentary   Ollama vision + script
                              ├─ Stage 3 Voice        Kokoro or Edge + mastering
                              └─ Stage 4 Editor       pacing, captions, NVENC/x264
```

Jobs are persisted as JSON under `data/jobs/`. Exports land in `exports/<job_id>/<lang>/`.

## Sequential VRAM manager

`studio/vram.py` holds a process-wide lock. `occupy(name, loader)`:

1. Releases whatever model is currently resident.
2. Loads the next model.
3. Yields it to the stage.
4. Unloads it in `finally`.

Unload always does:

- engine-specific close / `del model`
- `gc.collect()`
- `torch.cuda.empty_cache()` when PyTorch CUDA is available
- Ollama `POST /api/generate` with `keep_alive: 0`

That is the hard rule for 6 GB: Whisper, Demucs, Qwen VL, Qwen 7B, and Kokoro never share the card.

Ollama is asked to drop weights even when the Python process never imported the model, because the Ollama daemon owns that VRAM.

## Stage 1 — Analysis

- Extract 16 kHz mono WAV with FFmpeg.
- `faster-whisper` `large-v3-turbo` + `int8_float16` on CUDA. If CUDA or the turbo weights fail, fall back to CPU `small` / `int8`.
- Scene cuts: PySceneDetect `AdaptiveDetector`, with an FFmpeg `scene` score fallback.
- One keyframe JPEG per scene for the vision pass.
- Optional Demucs `htdemucs` two-stem split. The `no_vocals` stem becomes the ambient bed. If Demucs is missing, the original mix is kept and ducked later.

## Stage 2 — Commentary

- Vision: Ollama `qwen2.5vl:3b` captions each keyframe, then unloads.
- Script: Ollama `qwen2.5:7b` returns JSON with hook, culturally adapted narration, YouTube title/description/tags, and timestamped edit cues (zoom, pan, emphasis, chapter, lower-third).
- If Ollama is offline, a structured fallback writer still produces a hook-first script and EDL so the rest of the pipeline can run.

Prompts forbid flat literal translation. Urdu, Hindi, Arabic, and the other target languages are rewritten for spoken rhythm.

## Stage 3 — Voices

`studio/tts/router.py` is the only entry point.

| Engine | Role |
| --- | --- |
| `kokoro-onnx` | All 54 Kokoro-82M voices; default where a Kokoro language pack exists |
| `edge-tts` | Full neural catalog (100+ locales) with 🔥 / ⭐ premium badges and 1-click preview |
| `clone` | Interface reserved for XTTS-v2 / Chatterbox |
| `fallback` | Offline procedural voice so tests and air-gapped machines can still render |

Mastering chain (`studio/mastering.py`):

1. `highpass=f=80`
2. Warm low shelf + presence EQ around 3.2 kHz
3. `acompressor`
4. `silenceremove` to tighten dead air
5. Two-pass `loudnorm=I=-14:TP=-1.5:LRA=11`

Word timings from Edge `WordBoundary` events (or duration-weighted estimates for Kokoro) are scaled to the mastered duration so captions stay locked after silence tightening.

## Stage 4 — Editor

Each EDL cue becomes a clip:

- Pull the matching source window.
- Speed the picture between 0.75x and 1.35x so the beat lasts as long as the spoken line.
- Apply Ken Burns scale+crop motion; punch-in cues use a stronger zoom.
- Freeze the last frame if the source window is still short.

The concatenated picture is mixed with mastered commentary, sidechain-ducked ambience, and optional looping music. ASS captions are burned in:

- Long-form 16:9: documentary lower-thirds / clean lines, optional karaoke.
- Shorts 9:16: center crop + scale to 1080x1920 and word-highlight karaoke.

Encoder selection probes `h264_nvenc` with a real 0.2 s encode. Success uses `-cq 18 -preset p6`. Failure uses `libx264 -crf 18`. That probe is what lets Linux CI and Kashan's Windows PC share one codebase.

## Hardware defaults

| Output | Size | FPS |
| --- | --- | --- |
| Long-form | 1920x1080 | 60 |
| Shorts | 1080x1920 | 60 |

Tests override those sizes so the same graph can be verified quickly.

## Failure policy

Every heavy dependency is optional at import time. The studio reports what is missing on `/api/health` and degrades:

- no Whisper → stub transcript, scenes still drive the edit
- no Ollama → fallback commentary
- no Kokoro → Edge
- no Edge network → offline fallback voice
- no NVENC → libx264
- no Demucs → ducked original bed
