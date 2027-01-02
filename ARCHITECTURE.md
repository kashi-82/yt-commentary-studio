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

Jobs are persisted as JSON under `data/jobs/`. Each job also writes `checkpoint.json` and keeps finished stage files. A shutdown marks a running job interrupted; Resume reuses those files. Exports land in `exports/<job_id>/<lang>/`.

Before analysis, an optional source-frame pass (`studio/source_frame.py`) finds the original footage inside another channel's template, writes `source_detect.jpg`, and crops or covers overlays when the guess is confident.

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

That is the hard rule for 6 GB: Whisper, Demucs, Qwen, and Kokoro never share the card.

Ollama is asked to drop weights even when the Python process never imported the model, because the Ollama daemon owns that VRAM.

## Stage 1 — Analysis

- Extract 16 kHz mono WAV with FFmpeg.
- `faster-whisper` `large-v3-turbo` + `int8_float16` on CUDA. If CUDA or the turbo weights fail, fall back to CPU `small` / `int8`.
- Scene cuts: PySceneDetect `AdaptiveDetector`, with an FFmpeg `scene` score fallback.
- One keyframe JPEG per scene for the vision pass.
- Optional Demucs `htdemucs` two-stem split. The `no_vocals` stem becomes the ambient bed. If Demucs is missing, the original mix is kept and ducked later. Demucs is skipped when the source has no speech.
- The result is cached in `data/cache/analysis`, keyed by the video's content, so another language or a retry skips this stage.

## Stage 2 — Commentary

- `Story` (`story.py`, `llama.py`): Gemma 4 26B watches the video in groups of ten pictures. Up to 24 seconds it sees a picture every half second. In a longer video it lists quick actions without a visible result and looks at those moments again, eight pictures each. It reasons once to work out the story, writes three versions, judges them, and polishes the best. Videos over 150 seconds use the windows below, with the same facts.
- llama.cpp keeps part of the model in normal memory. One server runs at a time and ends with the studio. Old captions are repainted in their own process while the voice is recorded. Next to the large model both would take twice as long.
- `Best` and `Fast`: `qwen3.5:4b` does the vision and stays loaded between the steps that use it.
- Vision: up to 6 scenes per minute (at least 12) get a caption. Skipped scenes borrow the nearest one.
- Script: an outline with five scored hooks, then one call per 45 seconds, then a rewrite of only the lines that fail `script_lint.py`.
- The chosen hook is the first spoken line and plays over the ending footage.
- Other languages retell the finished English script line by line (`localize_story`).
- With no captions and no speech the model is not asked, because it would invent a story.
- `review_script` stops the job here until the script is approved.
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

Each line is recorded separately and cached (`voiceover.py`), which gives exact line boundaries. Edge requests are tried three times. If the voice stops partway through, the job fails and can be continued, so a placeholder tone never lands inside a real video.

After mastering, Whisper listens to the voice and its word times are matched back to the script's words (`align.py`). If fewer than half match, the engine's own times are used.

## Stage 4 — Editor

- Each spoken line shows its own source window, cut every 2.6 to 3.4 seconds and on emphasised words.
- Footage plays at its real speed. Clips are converted to the output frame rate before `zoompan`.
- Clips render in parallel, are measured in whole frames, and are joined without re-encoding. Only chapter crossfades are encoded again.
- `freezedetect` checks the finished cut and adds a warning for any still stretch over 1.5 seconds.

The concatenated picture is mixed with mastered commentary, sidechain-ducked ambience, and optional looping music. ASS captions are burned in:

- Long-form 16:9: documentary lower-thirds / clean lines, optional karaoke.
- Footage (`footage.py`): runs before the analysis. It looks for the straight edges that stay in one place in every shot, and cuts away bars, still or blurred backgrounds and headlines around the footage. Words on the picture are cut away too when at least 56% of a tall picture is left without them; otherwise `old_captions.py` repaints them. The cut file is lossless up to 4 minutes (CRF 8 above that). Names and web addresses on the footage stay.
- Frame (`frames.py`): every tall video, and a wide video with footage that is not wide, gets the studio's own frame: a drawn background, a headline, ornaments and captions below the picture. Each template has a design and colors, and the turn from `variety.py` changes tone and pattern. `layout=Full` turns it off.
- Speech recognition and vocal removal run on the processor when less than 2.3 GB of graphics memory is free.
- Shorts 9:16: one crop position per shot chosen from motion and detail (`reframe.py`), or a center crop, or the full frame on a blurred background. Captions stay in fixed groups while the highlight moves.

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
