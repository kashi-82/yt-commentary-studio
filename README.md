# YT Commentary Studio

Local-first Windows software that turns a source video into hook-first **Explainer / Documentary / Storytelling** commentary for **Long-form (16:9)** and **Shorts (9:16)**.

Everything runs on your PC: analysis, Ollama scripts, voices, mastering, and export. **No paid APIs.**

This Phase 1 MVP is built for:

| Part | Spec |
| --- | --- |
| OS | Windows 10/11 |
| CPU | AMD Ryzen 7 3700X (8C/16T) |
| GPU | NVIDIA GeForce GTX 1660 SUPER, **6 GB GDDR6**, Turing NVENC |
| RAM | 32 GB |
| Disk | ~236 GB free |

## What it does

1. Import a local video, or paste a link and the studio downloads it.
2. Transcribe speech, detect scene cuts, and optionally strip original narration with Demucs while keeping ambience.
3. Describe keyframes and write the script with Ollama. `qwen3.5:4b` (Apache 2.0) looks at the frames. `gemma4:12b-it-qat` (Apache 2.0, about 7 GB) plans and writes the script in English, checks each line against the footage, retells it in each other language, and writes the thumbnail words. It runs partly on the CPU, so allow about five minutes for the script of a Short, up to five more for each extra language, and much longer for long videos. *Script writer: Fast* uses the small model instead: quicker, with weaker facts and hooks. *Script writer: Story* watches the whole video in order, looks again where a quick result was missed, works out what really happens, writes three versions and polishes the best one. It needs a larger model, see below. Read non-English scripts before publishing.
4. Speak the script with **all 54 Kokoro-82M voices** , **8 Libra voices** (Apache 2.0, on this PC, 16 languages, 12 ways of speaking), or **every Edge neural voice** in the bundled catalog (100+ locales). The Voice dropdown lists the ultra-realistic voices and top picks first, and **Preview** auditions the selected voice.
5. Master the voice to YouTube loudness (`-14 LUFS`) and render 16:9 and/or 9:16 videos with Ken Burns motion, per-shot 9:16 framing, ducked ambience, and ASS captions timed to the recorded voice.
6. Export `exports/<job_id>/<lang>/` with `long_16x9.mp4`, `short_9x16.mp4`, `captions.ass`, `metadata.json`, `script.txt`, and three designed thumbnails for each format: `thumbnail_long_*.jpg` (1280x720) and `thumbnail_shorts_*.jpg` (1080x1920). Change their words under *Edit script*; that does not render the video again.

## Working with jobs

- **Links:** choose *Paste links* and add one link per line. YouTube, Shorts, TikTok, Facebook, Instagram, X and [many other sites](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md) work through yt-dlp, up to 1080p. Private videos and videos that need a login do not. If a site stops working, press *Update link downloader*. YouTube also needs [Node.js](https://nodejs.org) or Deno installed. Use only videos you own or have permission to use.
- **Batch:** drop several videos at once. They render one after another.
- **Review:** tick *Let me review the script* to stop before recording. Edit any line, pick a hook, then approve.
- **Edit later:** change a line in a finished job and render again. Only the changed line is recorded.
- **Project folders:** each new job gets its own folder named with the date and the video title. Choose the main folder in System, or type a folder for one video. *Open folder* opens it. Older jobs keep their old export folders.
- **Upload text:** each finished language gets a Shorts caption with hashtags and, for long-form, a title, description, hashtags and tags. They are written from the script on this PC. Copy, edit or regenerate them in the job.
- **Pause, cancel and resume:** *Pause* stops the job and keeps finished downloads, analysis, script lines, recorded voice lines and rendered clips. *Resume* continues from there. If the PC shuts down or the studio closes mid-job, the job shows as interrupted. *Resume interrupted jobs* in System is on by default, so those jobs continue by themselves after the studio starts again. Partial files are ignored until they are renamed into place.
- **Presets:** save the options, voices, channel notes, banned phrases, and example scripts of each channel.
- **Editing template:** 21 looks in four categories (Movie Explainer, Commentary, Documentary, Tutorial). Each sets the pace, zooms, transitions, color, frame, headline and captions together, with a playing sample. *Auto* picks one from the footage and the commentary style, and avoids the ones used last. Captions and highlight color can still be changed after picking a template.
- **Every video different:** on by default. The studio remembers your last videos in `data/variety.json`. Each new one gets another of ten story shapes, a hook and wording that do not repeat them, and another version of the template (captions, colors, transitions).
- **Before you upload:** every export lists how much of the video you talk over, the longest untouched stretch of source, how new the wording is, and whether you noted your rights. It is a checklist, not a guarantee. YouTube judges the whole channel, so read each script and add your own opinion.
- **Editing options:** a red circle or arrow on the subject, an opening headline, facts on screen, a channel name, a source credit, and a line about the synthetic voice.
- **When a link is refused:** the job waits and tries again by itself after 10, 30, 60, 120 and 240 minutes. *Use a file from this PC* continues the same job with a video you already have.
- **Remove the old layout and text:** on by default. The studio finds the real footage inside another editor's bars, blurred border or frame, cuts that layout away, and cuts old words when enough picture is left. Words that remain are repaired, then your own frame, headline and captions go on. *Check source frame* draws the cut on one sample picture. Logos and channel names on the footage stay. If the cut is unsure, the video is kept as it is.
- **Captions:** 18 styles, chosen separately for Shorts and long-form. The page plays a sample of each one, drawn by the same renderer as the export, in your language and highlight color. The display fonts (Impact, Arial Black, Segoe UI Black, Bahnschrift, Georgia) come with Windows, and seven open-licensed ones are in `studio/assets/fonts`; other scripts such as Urdu and Hindi use the bundled Noto fonts.
- **Voice speed:** 0.75x to 1.5x, for the export and for Preview. A new script gets more words for a faster voice so it still fills the video. You can also change the speed of a finished job under *Edit script*; that keeps the text, so the video gets shorter or longer.
- **Draft:** a 30 fps render for checking the cut.
- **Delete job:** removes the job, its uploaded copy, and working files. Exported videos stay.
- **Warnings and times:** the job panel lists every fallback that was used and how long each stage took.

Analysis, scene descriptions, and recorded lines are kept in `data/cache`. `DELETE /api/cache` empties it.
`metadata.json` has an `originality` block (longest unbroken source stretch, narrated share, cuts). It helps you judge a video against YouTube's reused-content rules. It is not a guarantee.

## Windows quickstart

1. Install [Python 3.11 or 3.12](https://www.python.org/downloads/), [FFmpeg](https://www.gyan.dev/ffmpeg/builds/) (full build on PATH), the NVIDIA driver, and [Ollama](https://ollama.com).
2. Double-click `install_app.bat`. It runs the setup when needed and adds **YT Commentary Studio** to the Desktop and the Start menu.
3. Double-click that icon. The studio opens in its own window, without a terminal. Closing the window stops the studio after any running render has finished. Messages go to `data/studio.log`.

**Updates:** the update button lights up by itself when this folder or its git remote has a newer version, and lists what changed. *Update now* installs new components, restarts the studio, and reloads the page. It waits for running renders. If this folder has its own commits or unsaved edits, the studio saves them on a backup branch, pushes that branch to GitHub when it can, and then moves to the GitHub version. Nothing local is thrown away.

`run_windows.bat` still starts it in a terminal at [http://localhost:8000](http://localhost:8000).

The setup script creates `.venv`, installs dependencies, pulls `qwen3.5:4b`, downloads Kokoro weights, and runs the test suite.

## Voice routing

The studio ships an offline Edge snapshot plus a live refresh path. `/api/catalog` and `/api/voices` list every language and voice, including `tier` (`ultra` / `recommended` / `standard`) and `badge` (`🔥` / `⭐` / empty).

| Badge | Meaning | Examples |
| --- | --- | --- |
| 🔥 Ultra-Realistic | Flagship / multilingual / highest-rated local voices | Andrew, Ava, Brian, Emma Multilingual, Steffan, Christopher, Kokoro Heart / Bella / Michael / George / Emma |
| ⭐ Top Pick | Best neural narration voice for a major language | Asad, Uzma, Madhur, Swara, Hamed, Jenny, Guy, Aria |
| *(none)* | Remaining catalog voices | Other Kokoro and Edge neural voices |

| Language | Default engine | Why |
| --- | --- | --- |
| English, Hindi, Spanish, French, Portuguese, Japanese, Chinese, Italian | Kokoro-82M when weights are installed | Fast, local, ~300 MB |
| Urdu, Arabic, German, Turkish, and other Edge-only locales | Edge neural | Best free quality for these languages |
| Libra (your choice, never the default) | Libra TTS in its own process | Expressive local voices, slower than Edge; downloaded once on first use |
| Any language if Kokoro weights are missing | Edge, then offline fallback | Pipeline still finishes |

Voice cloning (`XTTS-v2` / Chatterbox) is a reserved plug-in slot. Phase 1 keeps it disabled.

## 6 GB VRAM rule

Only **one** GPU model is loaded at a time. After each stage the studio unloads the model, runs `gc.collect()`, calls `torch.cuda.empty_cache()` when CUDA is present, and sends Ollama `keep_alive: 0`.

Typical sequential occupancy on the 1660 SUPER:

- Whisper `large-v3-turbo` `int8_float16` ≈ 1.5 GB
- `qwen3.5:4b` ≈ 3.2 GB, used for both vision and script
- Kokoro ≈ 0.3 GB
- NVENC encode uses the encoder block, not the language model

If NVENC cannot open, renders fall back to `libx264 -crf 18`.

## The Story writer

It uses Gemma 4 26B (Apache 2.0) through llama.cpp (MIT). Download both once, about 17 GB:

```powershell
python scripts\download_models.py --story
```

The files go to `.cache\yt-commentary-studio` in your user folder. Keep them on a fast SSD, or set `YTCS_BIG_MODELS_DIR` to another one. 32 GB of normal memory is recommended, with few other programs open. Once the model is there, it also retells every script in the other languages. Without it, *Story* falls back to *Best*.

## Manual developer commands

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-ml.txt
python scripts\download_models.py
python -m studio
pytest -q
```

Linux/CI uses the same pipeline with CPU Whisper fallbacks and `libx264`.

To use other Ollama models, set `YTCS_OLLAMA_VISION_MODEL`, `YTCS_OLLAMA_SCRIPT_MODEL` and `YTCS_OLLAMA_LANGUAGE_MODEL`. Check their licenses first: `qwen2.5vl:3b`, the earlier default, does not allow commercial use.

## Project layout

```
studio/                 FastAPI app, pipeline, TTS, editor
studio/static/          Local web UI
tests/                  Unit + synthetic FFmpeg end-to-end renders
setup_windows.ps1       1-click Windows setup
run_windows.bat         Launch http://localhost:8000
ARCHITECTURE.md         Stage-by-stage design for the 6 GB card
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the sequential VRAM plan, mastering chain, and render graph.
