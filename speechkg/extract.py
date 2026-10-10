# Purpose: Step 1 of the pipeline: the LLM lists clinical findings, and code checks that every quote
# really appears in the utterance it cites. Unverified findings are rejected.

from __future__ import annotations

import re
from difflib import SequenceMatcher

from .llm import LLM
from .schema import Finding, RejectedItem, Span, Utterance

SYSTEM = """You are a clinical information extraction system. You read a doctor-patient \
conversation and list the patient's clinical findings. You never diagnose.

Output one JSON object: {"findings": [ ... ]}. Each finding is:
{"u": ["U12"], "q": "exact words", "c": "clinical term", "a": "present", "t": "symptom", "x": ""}
- "u": IDs of the utterance(s) the finding comes from. For a yes/no answer, include the \
doctor's question AND the patient's answer, e.g. ["U30","U31"].
- "q": a short quote (3-15 words) copied EXACTLY, character for character, from one of those \
utterances. Never paraphrase inside "q".
- "c": the standard clinical term (e.g. "dysuria", "fever", "shortness of breath", \
"diarrhea", "photophobia", "productive cough", "asthma"), not lay wording.
- "a": "present", "absent" (patient denies it), or "possible" (unsure).
- "t": one of symptom, sign, history, medication, risk, exposure.
- "x": optional qualifier such as duration, onset, severity or site; "" if none.

Rules:
1. Only clinically relevant facts about the patient: symptoms, their character, past medical \
history, medications, allergies, exposures and risk factors. Skip greetings, identity checks, \
small talk (job satisfaction, studies), the doctor's explanations and advice, and hypothetical \
"if you get X, call us" safety-netting.
2. Record important negatives (symptoms the patient denies) as "absent". Read the answer \
carefully: "yes, that's normal" about bowels means diarrhea is absent, not present.
3. One finding per concept; do not repeat the same concept.
4. The quote must come from the utterance whose ID you give. Check the ID.
5. Fix obvious speech-recognition errors in "c", but keep "q" exactly as written."""

EXAMPLE = """Example input:
U1 [doctor]: What brings you in today?
U2 [patient]: It really burns when I wee, and I keep needing to go.
U3 [doctor]: Any blood in your urine?
U4 [patient]: No, none.
Example output:
{"findings": [
{"u": ["U2"], "q": "It really burns when I wee", "c": "dysuria", "a": "present", "t": "symptom", "x": ""},
{"u": ["U2"], "q": "I keep needing to go", "c": "urinary frequency", "a": "present", "t": "symptom", "x": ""},
{"u": ["U3","U4"], "q": "Any blood in your urine?", "c": "hematuria", "a": "absent", "t": "symptom", "x": ""}
]}"""

ASSERTIONS = {"present", "absent", "possible"}
CATEGORIES = {"symptom", "sign", "history", "medication", "risk", "exposure"}
GROUNDING_THRESHOLD = 0.85


# Render utterances as 'U# [speaker]: text' lines for the LLM.
def format_transcript(utts: list[Utterance]) -> str:
    return "\n".join(f"{u.id} [{u.speaker}]: {u.text}" for u in utts)


# Normalise text for matching and keep a map back to original character positions.
def _normalise_with_map(s: str) -> tuple[str, list[int]]:
    out, idx, prev_space = [], [], True
    for i, ch in enumerate(s):
        c = ch.lower()
        if c.isalnum() or c == "'":
            out.append(c); idx.append(i); prev_space = False
        elif not prev_space:
            out.append(" "); idx.append(i); prev_space = True
    while out and out[-1] == " ":
        out.pop(); idx.pop()
    return "".join(out), idx


# Find the best (exact or fuzzy) match of a quote inside an utterance.
def locate_quote(quote: str, text: str) -> tuple[float, int, int]:
    nq, _ = _normalise_with_map(quote)
    nt, tmap = _normalise_with_map(text)
    if not nq or not nt:
        return 0.0, 0, 0
    pos = nt.find(nq)
    if pos >= 0:
        return 1.0, tmap[pos], tmap[pos + len(nq) - 1] + 1
    tw = [(m.start(), m.end()) for m in re.finditer(r"\S+", nt)]
    qn = len(nq.split())
    best = (0.0, 0, 0)
    for size in {max(1, qn - 1), qn, qn + 1}:
        for i in range(0, max(1, len(tw) - size + 1)):
            j = min(len(tw), i + size) - 1
            a, b = tw[i][0], tw[j][1]
            r = SequenceMatcher(None, nq, nt[a:b]).ratio()
            if r > best[0]:
                best = (r, tmap[a], tmap[b - 1] + 1)
    return best


RELOCATE_WINDOW = 3


# Verify that a finding's quote occurs verbatim in the cited (or neighbouring) utterance.
def ground(item: dict, utts_by_id: dict[str, Utterance]) -> tuple[Span | None, str]:
    ids = item.get("u") or []
    if isinstance(ids, str):
        ids = [ids]
    ids = [str(i).strip() for i in ids]
    missing = [i for i in ids if i not in utts_by_id]
    if not ids or missing:
        return None, f"unknown utterance id(s) {missing or ids}"
    quote = (item.get("q") or "").strip()
    if not quote:
        return None, "empty quote"

    def best_in(cands):
        best = (0.0, "", 0, 0)
        for uid in cands:
            score, a, b = locate_quote(quote, utts_by_id[uid].text)
            if score > best[0]:
                best = (score, uid, a, b)
        return best

    best, note = best_in(ids), ""
    if best[0] < GROUNDING_THRESHOLD:
        nums = [int(i[1:]) for i in ids]
        near = [f"U{n}" for n in range(min(nums) - RELOCATE_WINDOW, max(nums) + RELOCATE_WINDOW + 1)
                if f"U{n}" in utts_by_id and f"U{n}" not in ids]
        alt = best_in(near)
        if alt[0] >= GROUNDING_THRESHOLD and alt[0] > best[0]:
            best, note = alt, f"relocated {ids} -> {alt[1]}"
    if best[0] < GROUNDING_THRESHOLD:
        return None, f"quote not found in cited or neighbouring utterances (best match {best[0]:.2f})"
    uid = best[1]
    text = utts_by_id[uid].text
    return Span(uid, text[best[2]:best[3]], best[2], best[3], round(best[0], 3)), note


# Split long transcripts into overlapping chunks; whole consultation when it fits.
def _chunks(utts: list[Utterance], max_chars: int = 14000, overlap: int = 4):
    start = 0
    while start < len(utts):
        size, end = 0, start
        while end < len(utts) and size + len(utts[end].text) < max_chars:
            size += len(utts[end].text) + 20
            end += 1
        end = max(end, start + 1)
        yield utts[start:end]
        if end >= len(utts):
            break
        start = end - overlap


# LLM extracts clinical findings; each is kept only if its quote is verified.
def extract_findings(utts: list[Utterance], llm: LLM) -> tuple[list[Finding], list[RejectedItem]]:
    by_id = {u.id: u for u in utts}
    raw_items: list[dict] = []
    for chunk in _chunks(utts):
        prompt = f"{EXAMPLE}\n\nTranscript:\n{format_transcript(chunk)}\n\nList the findings as JSON."
        out = llm.json(SYSTEM, prompt, max_tokens=3000, required="findings")
        raw_items += [i for i in (out.get("findings") or []) if isinstance(i, dict)]

    findings: dict[tuple[str, str], Finding] = {}
    rejected: list[RejectedItem] = []
    relocated: list[str] = []
    for item in raw_items:
        concept = (item.get("c") or "").strip().lower()
        assertion = (item.get("a") or "present").strip().lower()
        category = (item.get("t") or "symptom").strip().lower()
        if not concept:
            rejected.append(RejectedItem("extraction", "missing concept", item)); continue
        if assertion not in ASSERTIONS:
            assertion = "possible"
        if category not in CATEGORIES:
            category = "symptom"
        span, why = ground(item, by_id)
        if span is None:
            rejected.append(RejectedItem("extraction", why, item)); continue
        if why:
            relocated.append(why)
        key = (concept, assertion)
        f = findings.get(key)
        if f is None:
            f = Finding(id="", concept=concept, assertion=assertion, category=category,
                        qualifier=(item.get("x") or "").strip())
            findings[key] = f
        if all(s.utt_id != span.utt_id or s.quote != span.quote for s in f.evidence):
            f.evidence.append(span)

    ordered = sorted(findings.values(), key=lambda f: int(f.evidence[0].utt_id[1:]))
    for i, f in enumerate(ordered, 1):
        f.id = f"F{i}"
    extract_findings.last_stats = {"raw": len(raw_items), "relocated": len(relocated)}
    return ordered, rejected
