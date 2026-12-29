"""Runs the Libra voice model in its own process.

Whisper and Torch each load their own copy of NVIDIA's cuDNN library, and one process with both can close without an
error. Requests and answers are JSON lines; everything the libraries print goes to stderr.
"""

from __future__ import annotations

import json
import sys


def main() -> None:
    answers = sys.stdout
    sys.stdout = sys.stderr
    import soundfile as sf
    import torch
    from libra_tts import LibraTTS

    # The processor version works everywhere but takes about twice as long as the speech lasts.
    model = LibraTTS(sys.argv[1], backend="cuda" if torch.cuda.is_available() else "onnx")

    def answer(**fields: object) -> None:
        print(json.dumps(fields), file=answers, flush=True)

    answer(ready=True)
    for line in sys.stdin:
        ask = json.loads(line)
        try:
            audio = model.synthesize(ask["text"], voice=ask["voice"], lang=ask["lang"], style=ask["style"] or None)
            if not len(audio):
                raise ValueError("the voice returned no sound")
            sf.write(ask["dest"], audio, model.sample_rate)
            answer(duration=len(audio) / model.sample_rate)
        except Exception as exc:
            answer(error=str(exc) or type(exc).__name__)


if __name__ == "__main__":
    main()
