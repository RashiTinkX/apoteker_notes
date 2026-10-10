# Purpose: Speech recognition: turns audio into numbered utterances with word timestamps using
# faster-whisper, keeping fillers such as 'um' and 'uh'.

from __future__ import annotations

from pathlib import Path

from .schema import Utterance, Word
from .transcript_io import renumber

FILLER_PROMPT = "Umm, let me think, uh, like, hmm... Okay, so, um, I've been, uh, feeling, you know, not great."

_MODEL_CACHE: dict[tuple, object] = {}


# Load (once) and cache a faster-whisper model.
def _model(size: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    key = (size, device, compute_type)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = WhisperModel(size, device=device, compute_type=compute_type)
    return _MODEL_CACHE[key]


# Transcribe one audio file into utterances with word timestamps, keeping fillers.
def transcribe(path: str | Path, speaker: str = "speaker", model_size: str = "small.en",
               device: str = "cpu", compute_type: str = "int8", keep_fillers: bool = True,
               language: str | None = "en") -> list[Utterance]:
    model = _model(model_size, device, compute_type)
    segments, _info = model.transcribe(
        str(path),
        language=language,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        initial_prompt=FILLER_PROMPT if keep_fillers else None,
        condition_on_previous_text=False,
    )
    utts = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        words = [Word(w.word.strip(), float(w.start), float(w.end)) for w in (seg.words or [])]
        utts.append(Utterance("", speaker, float(seg.start), float(seg.end), text, words))
    return utts


# Transcribe separate speaker channels and merge them in time order.
def transcribe_channels(channels: dict[str, str | Path], **kw) -> list[Utterance]:
    utts: list[Utterance] = []
    for speaker, path in channels.items():
        utts += transcribe(path, speaker=speaker, **kw)
    return renumber(utts)
