# Purpose: Rare-disease tier: builds a separate HPO + Orphanet knowledge base and screens each case
# against it, showing rare candidates only when specific phenotypes match.

from __future__ import annotations

import copy
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

from .kb import DATA_DIR, KnowledgeBase, load_v2, norm
from .schema import Case

ORPHA_PREV_URL = "https://www.orphadata.com/data/xml/en_product9_prev.xml"
SRC = DATA_DIR / "sources"
RARE_KB = DATA_DIR / "kb_rare.json"

PREV_CLASS = {
    ">1 / 1000": 150.0, "1-5 / 10 000": 30.0, "6-9 / 10 000": 75.0, "1-9 / 100 000": 5.0,
    "1-9 / 1 000 000": 0.5, "<1 / 1 000 000": 0.05,
}
VERY_RARE = 0.05
MIN_SUPPORT = 3
MIN_SPECIFIC = 2
SPECIFIC = 0.5
TOP_RARE = 3


# Best available Orphanet prevalence for each disorder.
def orphanet_prevalence() -> dict[str, dict]:
    path = SRC / "orpha_prev.xml"
    if not path.exists():
        SRC.mkdir(parents=True, exist_ok=True)
        path.write_bytes(requests.get(ORPHA_PREV_URL, timeout=300).content)
    out: dict[str, dict] = {}
    for d in ET.parse(path).getroot().iter("Disorder"):
        code = d.findtext("OrphaCode")
        best, best_rank = None, 99
        for p in d.iter("Prevalence"):
            ptype = p.findtext("PrevalenceType/Name") or ""
            pclass = p.findtext("PrevalenceClass/Name") or ""
            geo = p.findtext("PrevalenceGeographic/Name") or ""
            val = PREV_CLASS.get(pclass.strip())
            rank = (0 if ptype == "Point prevalence" else 1 if ptype == "Birth prevalence"
                    else 2 if ptype == "Annual incidence" else 3) * 2 + (0 if geo == "Worldwide" else 1)
            if ptype == "Cases/families":
                val, pclass = VERY_RARE, f"case reports ({p.findtext('ValMoy') or '?'} cases/families)"
            if val is not None and rank < best_rank:
                best, best_rank = {"per_100k": val, "class": pclass, "type": ptype, "geo": geo,
                                   "source": (p.findtext("Source") or "")[:120]}, rank
        if best:
            out[code] = best
    return out


# Build the rare-disease tier from HPO annotations not already in the main KB, with prevalence.
def build() -> Path:
    from . import kb as kb_mod
    from .kb_build import HPO_EVIDENCE, Lexicon, _ref_url, hpo_annotations, hpo_terms

    main = kb_mod.load()
    main_codes = set()
    for d in main.diseases.values():
        main_codes |= {f"OMIM:{c}" for c in d.codes.get("OMIM", [])}
        main_codes |= {f"ORPHA:{c}" for c in d.codes.get("Orphanet", [])}
    lex, terms, prev = Lexicon(), hpo_terms(), orphanet_prevalence()

    def symptom(hid: str) -> str | None:
        t = terms.get(hid)
        if not t:
            return None
        for name in [t.get("name", "")] + t["syn"]:
            s = lex.lookup(name)
            if s:
                return s
        n = norm(t.get("name", ""))
        return n if n and len(n.split()) <= 5 else None

    diseases = []
    for dbid, h in hpo_annotations().items():
        if dbid in main_codes or main.find_disease(h["name"]):
            continue
        edges: dict[str, dict] = {}
        excluded: dict[str, dict] = {}
        for hid, p, flabel, ev, ref, negated in h["edges"]:
            s = symptom(hid)
            if not s:
                continue
            src = {"src": "HPO", "w": round(min(p, 0.95), 3), "url": _ref_url(ref) or f"https://hpo.jax.org/browse/term/{hid}",
                   "evidence": f"{terms[hid]['name']} ({hid}) in {dbid}: {flabel}; {HPO_EVIDENCE.get(ev, ev)}; ref {ref}"}
            if negated:
                excluded.setdefault(s, src)
            elif p > 0 and (s not in edges or src["w"] > edges[s]["w"]):
                edges[s] = src
        if len(edges) < MIN_SUPPORT:
            continue
        code = dbid.split(":")[1]
        pv = prev.get(code) if dbid.startswith("ORPHA") else None
        db = "Orphanet" if dbid.startswith("ORPHA") else "OMIM"
        diseases.append({
            "key": dbid.lower(), "label": h["name"], "names": [h["name"]], "cuis": [],
            "sources": {"hpo": [dbid]}, "codes": {db: [code]}, "mesh": None,
            "prevalence": pv or {"per_100k": VERY_RARE, "class": "not stated (assumed very rare)", "type": "", "geo": "", "source": ""},
            "symptoms": sorted(({"key": k, "weight": v["w"], "sources": [v]} for k, v in edges.items()),
                               key=lambda x: -x["weight"]),
            "excluded": [{"key": k, "source": v} for k, v in excluded.items() if k not in edges],
        })
    payload = {"version": "rare", "symptom_cui": {}, "symptom_mesh": {}, "diseases": diseases,
               "sources": {"hpo": "HPO annotations", "orphanet": "Orphadata product 9 prevalence (CC BY 4.0)"}}
    RARE_KB.write_text(json.dumps(payload), encoding="utf-8")
    return RARE_KB


_RARE: KnowledgeBase | None = None


# Load the rare-disease tier (cached).
def load() -> KnowledgeBase | None:
    global _RARE
    if _RARE is None and RARE_KB.exists():
        _RARE = load_v2(RARE_KB)
        data = json.loads(RARE_KB.read_text(encoding="utf-8"))
        _RARE.prevalence = {d["key"]: d["prevalence"] for d in data["diseases"]}
    return _RARE


# Down-weight rarer diseases so they need stronger phenotype evidence.
def prevalence_factor(per_100k: float) -> float:
    return max(0.4, min(1.0, 1.0 + 0.11 * math.log10(per_100k / 5.0)))


# Screen the rare tier with the case's findings; return candidates with HPO evidence.
def rare_candidates(case: Case, main_kb: KnowledgeBase, top: int = TOP_RARE) -> list[dict]:
    from . import linker, reason

    rk = load()
    if rk is None:
        return []
    probe = copy.deepcopy(case)
    probe.paths = []
    for f in probe.findings:
        f.kb_symptom = None
    linker.link_findings(probe.findings, rk, None)
    hyps = reason.kg_rank(probe, rk, top_k=50)
    paths = {p.id: p for p in probe.paths}
    spec = reason.specificity(rk)
    out = []
    for h in hyps:
        sup = [paths[pid] for pid in h.paths if paths[pid].polarity == "supports"]
        if len({p.finding_id for p in sup}) < MIN_SUPPORT:
            continue
        if sum(1 for p in sup if spec.get(p.kb_symptom, 0) >= SPECIFIC) < MIN_SPECIFIC:
            continue
        pv = rk.prevalence.get(h.disease, {})
        score = h.kg_score * prevalence_factor(pv.get("per_100k", VERY_RARE))
        out.append({
            "key": h.disease, "label": h.label, "score": round(score, 3), "codes": rk.diseases[h.disease].codes,
            "prevalence": pv,
            "evidence": [{"finding": next((f.concept for f in probe.findings if f.id == p.finding_id), p.finding_id),
                          "finding_id": p.finding_id, "phenotype": rk.label(p.kb_symptom),
                          "hpo": p.kb_evidence, "url": p.kb_url} for p in sup],
            "against": [next((f.concept for f in probe.findings if f.id == paths[pid].finding_id), "")
                        for pid in h.paths if paths[pid].polarity == "contradicts"],
        })
    out.sort(key=lambda r: -r["score"])
    return out[:top]
