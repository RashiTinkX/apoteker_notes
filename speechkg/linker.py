# Purpose: Step 2: maps each finding to a knowledge-base symptom (exact, synonym, fuzzy, or LLM choosing
# from a code-made shortlist).

from __future__ import annotations
from .kb import KnowledgeBase
from .llm import LLM
from .schema import Finding

LINKABLE = {"symptom", "sign"}
AUTO_ACCEPT = 0.93
SHORTLIST_MIN = 0.55

SYSTEM = """You map clinical terms to a controlled vocabulary. For each item choose the ONE \
option with the same clinical meaning, or "none" if no option means the same thing. \
A broader option is acceptable only if it clearly contains the term (e.g. "lower abdominal \
pain" -> "abdominal pain"). Output JSON: {"F1": "option text or none", ...}."""


# Link findings to KB symptoms; ambiguous ones are resolved by an LLM choosing from a shortlist.
def link_findings(findings: list[Finding], kb: KnowledgeBase, llm: LLM | None) -> None:
    pending: dict[str, list[str]] = {}
    for f in findings:
        if f.category not in LINKABLE:
            continue
        cands = kb.symptom_candidates(f.concept)
        if not cands:
            continue
        key, score, method = cands[0]
        if score >= AUTO_ACCEPT:
            _set(f, kb, key, method, score)
        elif score >= SHORTLIST_MIN:
            pending[f.id] = [c for c, s, _ in cands if s >= SHORTLIST_MIN][:6]

    if not pending or llm is None:
        return
    by_id = {f.id: f for f in findings}
    lines = []
    for fid, opts in pending.items():
        labels = [kb.label(o) for o in opts]
        lines.append(f'{fid}: term="{by_id[fid].concept}" options={labels + ["none"]}')
    out = llm.json(SYSTEM, "\n".join(lines), max_tokens=600)
    for fid, opts in pending.items():
        choice = str(out.get(fid, "none")).strip().lower()
        for o in opts:
            if choice in (o.lower(), kb.label(o).lower()):
                _set(by_id[fid], kb, o, "llm", 0.8)
                break


# Record the chosen KB symptom on a finding.
def _set(f: Finding, kb: KnowledgeBase, key: str, method: str, score: float) -> None:
    f.kb_symptom, f.kb_cui = key, kb.symptom_cui.get(key)
    f.link_method, f.link_score = method, round(score, 3)
