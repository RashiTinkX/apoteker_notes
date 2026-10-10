# Purpose: Second check on findings: the LLM re-reads each quote in context and judges whether it
# supports the finding; contradicted findings are flagged or removed.

from __future__ import annotations

from .llm import LLM
from .schema import Finding, RejectedItem, Utterance

SYSTEM = """You check clinical facts extracted from a doctor-patient conversation. For each \
item you get a short excerpt (with the doctor's question if there was one) and a claim about \
the patient. Answer "yes" if the excerpt supports the claim, "no" if the excerpt contradicts it \
(for example the patient denies a symptom the claim says is present, or confirms one the claim \
says is absent), and "unclear" if the excerpt is not enough to decide. Judge only from the excerpt.
Output JSON: {"F1": "yes", "F2": "no", ...}"""

CLAIM = {"present": "The patient has {c}.", "absent": "The patient does NOT have {c}.",
         "possible": "The patient may have {c}."}


# The utterances (and preceding question) behind a finding.
def _excerpt(f: Finding, by_id: dict[str, Utterance], order: list[str]) -> str:
    ids = []
    for s in f.evidence[:2]:
        i = order.index(s.utt_id)
        ids += order[max(0, i - 1): i + 1]
    ids = list(dict.fromkeys(ids))
    return " / ".join(f"[{by_id[u].speaker}] {by_id[u].text}" for u in ids)


# Check that each finding's quote supports it; flag or remove contradictions.
def verify_entailment(findings: list[Finding], utts: list[Utterance], llm: LLM, batch: int = 15,
                      mode: str = "flag") -> tuple[list[Finding], list[RejectedItem]]:
    by_id = {u.id: u for u in utts}
    order = [u.id for u in utts]
    verdicts: dict[str, str] = {}
    for start in range(0, len(findings), batch):
        chunk = findings[start:start + batch]
        lines = []
        for f in chunk:
            claim = CLAIM[f.assertion].format(c=f.concept + (f" ({f.qualifier})" if f.qualifier else ""))
            lines.append(f'{f.id}: excerpt: "{_excerpt(f, by_id, order)}"\n    claim: {claim}')
        out = llm.json(SYSTEM, "\n".join(lines), max_tokens=400)
        verdicts.update({k: str(v).strip().lower() for k, v in out.items()})

    kept, rejected = [], []
    for f in findings:
        v = verdicts.get(f.id, "unclear")
        f.entailment = {"yes": "yes", "no": "disputed"}.get(v, "unclear")
        if f.entailment == "disputed":
            rejected.append(RejectedItem(
                "entailment", "verifier judged the quote to contradict the finding" +
                (" (removed)" if mode == "reject" else " (kept, flagged and down-weighted)"),
                {"id": f.id, "concept": f.concept, "assertion": f.assertion, "quote": f.evidence[0].quote}))
            if mode == "reject":
                continue
        kept.append(f)
    return kept, rejected
