# Purpose: Speech timing and disfluency markers (speaking rate, response latency, pauses, fillers),
# shown as context in the report only, never used to rank diagnoses.

from __future__ import annotations

import re
import statistics

from .schema import SpeechMarker, Utterance

FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "hmm", "mm", "ah", "eh"}

RULES = {
    "speech_rate_wpm": (lambda v: v < 110, "slowed speech / psychomotor retardation (DSM-5 MDD criterion A5)",
                        ["depression mental"], "conversational English is typically ~140-180 wpm"),
    "median_response_latency_s": (lambda v: v > 2.0, "prolonged response latency (psychomotor retardation; DSM-5 A5/A8)",
                                  ["depression mental"], "gap from end of the other speaker's turn to the start of this speaker's reply"),
    "filler_rate_per_100w": (lambda v: v > 6.0, "elevated disfluency (word-finding difficulty)",
                             ["dementia", "Alzheimer's disease"], "um/uh/er per 100 words; ASR often deletes fillers"),
    "repetition_rate_per_100w": (lambda v: v > 2.0, "elevated part-word/word repetition",
                                 ["dementia", "Alzheimer's disease"], "immediate word repeats per 100 words"),
    "long_pause_rate_per_min": (lambda v: v > 4.0, "frequent within-turn pauses >1 s",
                                ["depression mental", "dementia"], "requires word-level timestamps (ASR mode)"),
    "mean_pause_s": (lambda v: v > 0.8, "lengthened pauses (psychomotor retardation; DSM-5 A5)",
                     ["depression mental"], "mean within-turn silence >0.25 s; word timestamps required"),
}


# Lower-case word tokens of an utterance.
def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


# Timing and disfluency markers (rate, latency, fillers, pauses) for one speaker, mapped to indicators.
def compute_markers(utts: list[Utterance], speaker: str = "patient") -> list[SpeechMarker]:
    mine = [u for u in utts if u.speaker == speaker]
    if not mine:
        return []
    values: dict[str, tuple[float, str, list[str]]] = {}

    words = sum(len(_tokens(u.text)) for u in mine)
    if any(u.words for u in mine):
        speak_s = sum(sum(w.end - w.start for w in u.words) for u in mine if u.words)
    else:
        speak_s = sum(max(0.1, u.end - u.start) for u in mine)
    if speak_s > 0 and words >= 30:
        slowest = sorted(mine, key=lambda u: len(_tokens(u.text)) / max(0.5, u.end - u.start))
        values["speech_rate_wpm"] = (60 * words / speak_s, "words/min",
                                     [u.id for u in slowest if len(_tokens(u.text)) >= 5][:3])

    latencies = []
    for prev, cur in zip(utts, utts[1:]):
        if cur.speaker == speaker and prev.speaker != speaker:
            gap = cur.start - prev.end
            if 0 <= gap < 15:
                latencies.append((gap, cur.id))
    if len(latencies) >= 5:
        values["median_response_latency_s"] = (statistics.median(g for g, _ in latencies), "s",
                                               [uid for _, uid in sorted(latencies, reverse=True)[:3]])

    if words >= 30:
        per_utt = [(sum(t in FILLERS for t in _tokens(u.text)), u.id) for u in mine]
        values["filler_rate_per_100w"] = (100 * sum(c for c, _ in per_utt) / words, "per 100 words",
                                          [uid for c, uid in sorted(per_utt, reverse=True)[:3] if c])
        reps = []
        for u in mine:
            toks = [t for t in _tokens(u.text) if t not in FILLERS]
            reps.append((sum(a == b for a, b in zip(toks, toks[1:])), u.id))
        values["repetition_rate_per_100w"] = (100 * sum(c for c, _ in reps) / words, "per 100 words",
                                              [uid for c, uid in sorted(reps, reverse=True)[:3] if c])

    timed = [u for u in mine if len(u.words) > 1]
    if timed and speak_s > 0:
        pauses = [(sum(1 for a, b in zip(u.words, u.words[1:]) if b.start - a.end > 1.0), u.id) for u in timed]
        total_min = sum(u.end - u.start for u in timed) / 60
        values["long_pause_rate_per_min"] = (sum(c for c, _ in pauses) / max(total_min, 0.1), "per min",
                                             [uid for c, uid in sorted(pauses, reverse=True)[:3] if c])
        gaps = [(b.start - a.end, u.id) for u in timed for a, b in zip(u.words, u.words[1:]) if b.start - a.end > 0.25]
        if len(gaps) >= 5:
            values["mean_pause_s"] = (statistics.mean(g for g, _ in gaps), "s",
                                      list(dict.fromkeys(uid for _, uid in sorted(gaps, reverse=True)))[:3])

    markers = []
    for i, (name, (value, unit, ev)) in enumerate(values.items(), 1):
        test, indicator, diseases, note = RULES[name]
        flagged = bool(test(value))
        markers.append(SpeechMarker(
            id=f"M{i}", speaker=speaker, name=name, value=round(value, 2), unit=unit, flagged=flagged,
            indicator=indicator if flagged else None, related_diseases=diseases if flagged else [],
            evidence_utts=ev, note=note))
    return markers
