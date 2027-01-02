"""Keep every edit on unique footage, in the original order, at the original speed."""

from __future__ import annotations

from studio.schemas import EditCue, ScriptPackage, WordTiming


class EditRejected(RuntimeError):
    """The edit would repeat, reverse, or overrun the source footage."""


MIN_FIT_SPEED = 0.85
MAX_FIT_SPEED = 1.25


def fit_speed(raw_duration: float, footage_duration: float) -> float:
    """Speed that would make the voice as long as the footage, kept inside natural bounds."""
    if raw_duration <= 0 or footage_duration <= 0:
        return 1.0
    needed = raw_duration / footage_duration
    return min(max(needed, MIN_FIT_SPEED), MAX_FIT_SPEED)


def voice_fits(raw_duration: float, footage_duration: float) -> bool:
    return raw_duration <= footage_duration * MAX_FIT_SPEED + 0.05


def validate_shots(shots: list[EditCue], source_duration: float) -> None:
    """Reject a cut list that reuses, reorders, or runs past the source."""
    previous_end = -0.001
    for index, shot in enumerate(shots):
        if shot.source_end <= shot.source_start:
            raise EditRejected(f"Shot {index + 1} has an empty source range.")
        if shot.source_start < -0.001 or shot.source_end > source_duration + 0.05:
            raise EditRejected(f"Shot {index + 1} runs outside the source footage.")
        if shot.source_start + 0.02 < previous_end:
            raise EditRejected(
                f"Shot {index + 1} reuses footage from {shot.source_start:.2f}s, "
                f"which was already shown before {previous_end:.2f}s."
            )
        span = shot.source_end - shot.source_start
        length = max(shot.end - shot.start, 0.0)
        if abs(span - length) > 0.12:
            raise EditRejected(f"Shot {index + 1} does not play its footage at the original speed.")
        previous_end = shot.source_end


def fit_script_to_footage(package: ScriptPackage, source_duration: float) -> ScriptPackage:
    """Drop trailing lines until the planned voice fits in the unique footage."""
    from studio.commentary import retime_package

    package = retime_package(package)
    limit = max(source_duration - 0.15, 0.4)
    while len(package.cues) > 1 and package.cues[-1].end > limit:
        package.cues.pop()
        package = retime_package(package)
    if package.cues and package.cues[-1].end > limit:
        words = package.cues[-1].narration.split()
        while len(words) > 3 and package.cues[-1].end > limit:
            words = words[:-1]
            package.cues[-1].narration = " ".join(words).rstrip(".,;:") + "."
            package = retime_package(package)
    if package.cues:
        last = package.cues[-1].narration.rstrip()
        if last and last[-1] not in ".!?…。！？":
            package.cues[-1].narration = last + "."
            package = retime_package(package)
    return package


def trim_voice_to_footage(
    cues: list[EditCue], words: list[WordTiming], source_duration: float
) -> tuple[list[EditCue], list[WordTiming], float]:
    """Keep only complete spoken lines that finish inside the footage."""
    limit = max(source_duration - 0.04, 0.3)
    sentence_end = 0.0
    word_end = 0.0
    for word in words:
        if word.end > limit:
            break
        word_end = word.end
        if word.word.rstrip()[-1:] in ".!?…":
            sentence_end = word.end
    end = sentence_end or word_end
    if end <= 0.2:
        raise EditRejected("The voiceover is longer than the footage, and no complete line fits.")
    kept = [cue for cue in cues if cue.start < end - 0.02]
    if kept:
        kept[-1] = kept[-1].model_copy(update={"end": min(kept[-1].end, end)})
    kept_words = [word for word in words if word.end <= end + 0.02]
    return kept, kept_words, end


def assign_source_windows(cues: list[EditCue], source_duration: float) -> list[EditCue]:
    """Give each line a forward, unused stretch of footage as long as the line itself."""
    cursor = 0.0
    previous = -1.0
    ordered = True
    for cue in cues:
        if cue.source_start + 0.05 < previous or cue.source_start + 0.02 < cursor:
            ordered = False
            break
        previous = cue.source_start
        cursor = max(cursor, cue.source_start)
    cursor = 0.0
    placed: list[EditCue] = []
    for cue in cues:
        need = max(cue.end - cue.start, 0.2)
        # A backward window, such as a hook taken from the ending, is put back into story order.
        start = cursor if not ordered else max(cue.source_start, cursor)
        end = start + need
        if end > source_duration + 0.05:
            raise EditRejected("The voiceover is longer than the unused footage.")
        placed.append(cue.model_copy(update={"source_start": start, "source_end": min(end, source_duration)}))
        cursor = min(end, source_duration)
    return placed
