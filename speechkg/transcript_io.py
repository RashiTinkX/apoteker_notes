# Purpose: Reads conversations from PriMock57 TextGrids, 'Speaker: text' files and Fareez transcripts,
# and numbers the utterances U1..Un in time order.

from __future__ import annotations

import re
from pathlib import Path

from .schema import Utterance

_TAG = re.compile(r"</?UNSURE>|<UNIN/>|<INAUDIBLE_SPEECH/>|<[A-Z_]+/>")


# Remove transcription tags and extra whitespace.
def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub("", t)).strip(" ,")


# Sort utterances by time and assign U1..Un.
def renumber(utts: list[Utterance]) -> list[Utterance]:
    utts.sort(key=lambda u: (u.start, u.end))
    for i, u in enumerate(utts, 1):
        u.id = f"U{i}"
    return utts


# Utterances from a PriMock57 TextGrid file.
def load_textgrid(path: str | Path, speaker: str) -> list[Utterance]:
    text = Path(path).read_text(encoding="utf-8")
    out = []
    for xmin, xmax, t in re.findall(
        r"xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = \"(.*?)\"", text, re.S
    ):
        t = clean_text(t.replace('""', '"'))
        if t:
            out.append(Utterance("", speaker, float(xmin), float(xmax), t))
    return out


# Merge the doctor and patient TextGrids of a PriMock57 consultation.
def load_primock_case(primock_dir: str | Path, case_id: str) -> list[Utterance]:
    d = Path(primock_dir) / "transcripts"
    utts = load_textgrid(d / f"{case_id}_doctor.TextGrid", "doctor")
    utts += load_textgrid(d / f"{case_id}_patient.TextGrid", "patient")
    return renumber(utts)


# Utterances from a 'Speaker: text' transcript.
def load_text(path: str | Path) -> list[Utterance]:
    utts = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        ts = None
        m = re.match(r"^\[(\d+):(\d{2})(?::(\d{2}))?\]\s*", line)
        if m:
            a, b, c = m.groups()
            ts = int(a) * 60 + int(b) if c is None else int(a) * 3600 + int(b) * 60 + int(c)
            line = line[m.end():]
        speaker, sep, text = line.partition(":")
        if not sep or len(speaker) > 20:
            speaker, text = "speaker", line
        start = float(ts if ts is not None else len(utts) * 5)
        utts.append(Utterance("", speaker.strip().lower(), start, start + 5, clean_text(text)))
    return renumber(utts)


# Utterances from a Fareez OSCE transcript, cut before the doctor's conclusion.
def load_fareez(path: str | Path, cut: int | None = None) -> list[Utterance]:
    turns: list[list[str]] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^\s*([DP])\s*:\s*(.*)$", line)
        if m:
            turns.append([m.group(1), m.group(2).strip()])
        elif turns and line.strip():
            turns[-1][1] += " " + line.strip()
    if cut is not None:
        turns = turns[:cut]
    utts, t = [], 0.0
    for sp, text in turns:
        text = clean_text(text)
        if not text:
            continue
        dur = max(1.0, len(text.split()) / 2.5)
        utts.append(Utterance("", "doctor" if sp == "D" else "patient", t, t + dur, text))
        t += dur + 0.5
    return renumber(utts)
