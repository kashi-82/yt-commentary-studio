"""Line captions up with the finished voice track.

Whisper listens to the mastered narration, and its word times are matched back
to the script's own words, so captions keep the script's spelling.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

from studio.schemas import WordTiming

LogFn = Callable[[str], None]

MIN_MATCH = 0.5


def _norm(token: str) -> str:
    text = unicodedata.normalize("NFKD", token.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^\w]", "", text)


def merge_timings(script: list[WordTiming], heard: list[WordTiming], duration: float) -> list[WordTiming] | None:
    """Give script words the heard times; fill gaps between matches proportionally."""
    if not script or not heard:
        return None
    a = [_norm(w.word) for w in script]
    b = [_norm(w.word) for w in heard]
    times: list[tuple[float, float] | None] = [None] * len(script)
    matched = 0
    for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for offset in range(block.size):
            if a[block.a + offset]:
                item = heard[block.b + offset]
                times[block.a + offset] = (item.start, item.end)
                matched += 1
    if matched / len(script) < MIN_MATCH:
        return None
    out: list[WordTiming] = []
    index = 0
    while index < len(script):
        if times[index] is not None:
            start, end = times[index]
            out.append(WordTiming(word=script[index].word, start=start, end=max(end, start + 0.04)))
            index += 1
            continue
        stop = index
        while stop < len(script) and times[stop] is None:
            stop += 1
        left = out[-1].end if out else max(min(script[0].start, duration), 0.0)
        right = times[stop][0] if stop < len(script) else min(max(script[-1].end, left), duration)
        right = max(right, left)
        weights = [max(len(a[i]), 1) for i in range(index, stop)]
        cursor = left
        for i, weight in zip(range(index, stop), weights):
            span = (right - left) * weight / sum(weights)
            out.append(WordTiming(word=script[i].word, start=cursor, end=cursor + span))
            cursor += span
        index = stop
    for previous, current in zip(out, out[1:]):
        current.start = max(current.start, previous.start)
        current.end = max(current.end, current.start)
        previous.end = min(previous.end, max(current.start, previous.start))
    return out


def align_words(
    wav: Path, script: list[WordTiming], *, language: str, duration: float, log: LogFn | None = None
) -> list[WordTiming]:
    from studio.analysis import listen
    from studio.voices import iso_of

    log = log or (lambda _msg: None)
    if not script:
        return script
    try:
        heard = listen(wav, language=iso_of(language), log=log)
    except ImportError:
        return script
    merged = merge_timings(script, heard, duration)
    if merged is None:
        log("Caption timing uses the voice engine's own estimate")
        return script
    log("Captions aligned to the recorded voice")
    return merged
