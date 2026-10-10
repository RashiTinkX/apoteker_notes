# Purpose: Literature evidence from Europe PMC (PubMed/MEDLINE): association counts, papers with a verified
# sentence naming both disease and symptom, study-design level, contrary evidence.

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time

import requests

from .kb import DATA_DIR, norm

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CACHE = DATA_DIR / "cache" / "europepmc"
UA = {"User-Agent": "SpeechKG-research-prototype/0.1"}
_lock = threading.Lock()
_last = [0.0]
MIN_INTERVAL = 0.2

DESIGN_LEVELS = [
    (1, "systematic review / meta-analysis", {"systematic review", "meta-analysis"}),
    (2, "clinical guideline", {"practice guideline", "guideline", "consensus development conference"}),
    (3, "randomised controlled trial", {"randomized controlled trial"}),
    (4, "observational study", {"observational study", "comparative study", "multicenter study",
                                "clinical trial", "evaluation study", "validation study"}),
    (5, "review", {"review", "review-article"}),
    (6, "case report", {"case reports", "case-report"}),
]
CONTRARY = re.compile(r"\b(?:not associated|no association|was not associated|were not associated|"
                      r"is not a (?:typical|common) (?:symptom|feature|sign)|rarely (?:presents?|causes?))\b", re.I)
TREATMENT = re.compile(r"\b(?:treatment|therapy|therapeutic|efficacy|placebo|dose|mg|drug|randomi[sz]ed to|"
                       r"probiotic|antibiotic|surgery|surgical|laser)\b", re.I)
CLINICAL_FEATURE = re.compile(r"\b(?:symptom|sign|present(?:s|ed|ing)? with|presentation|characteri[sz]ed|"
                              r"manifest|clinical feature|complain|typical|common(?:ly)?|hallmark|defined as|"
                              r"is an? (?:acute|chronic|common|recurrent|sudden))", re.I)
NON_HUMAN = re.compile(r"\b(?:rats?|mice|murine|mouse|porcine|swine|pigs?|piglets?|bovine|canine|dogs?|cats?|"
                       r"feline|equine|horses?|calves|poultry|chickens?|zebrafish|in vitro)\b", re.I)


# Raised when Europe PMC cannot be reached.
class LiteratureUnavailable(RuntimeError):
    pass


# Cached, rate-limited Europe PMC search request.
def _get(params: dict) -> dict:
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:32]
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    with _lock:
        wait = MIN_INTERVAL - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
    try:
        r = requests.get(API, params={**params, "format": "json"}, headers=UA, timeout=30)
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError) as e:
        raise LiteratureUnavailable(f"Europe PMC unreachable: {e}") from e
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


# Number of Europe PMC records matching a query.
def count(query: str) -> int:
    return int(_get({"query": query, "pageSize": 1, "resultType": "idlist"}).get("hitCount", 0))


# Europe PMC query clause for a MeSH heading.
def _mesh_q(heading: str) -> str:
    return f'MESH:"{heading}"'


# Europe PMC query clause for free-text terms in title or abstract.
def _text_q(terms: list[str]) -> str:
    return "(" + " OR ".join(f'TITLE:"{t}" OR ABSTRACT:"{t}"' for t in terms[:4]) + ")"


# MEDLINE co-indexing counts, lift and NPMI for a disease-symptom pair.
def association(d_heading: str, s_heading: str) -> dict:
    n_total = count("SRC:MED")
    n_a = count(f"{_mesh_q(d_heading)} AND SRC:MED")
    n_b = count(f"{_mesh_q(s_heading)} AND SRC:MED")
    n_ab = count(f"{_mesh_q(d_heading)} AND {_mesh_q(s_heading)} AND SRC:MED")
    lift = (n_ab * n_total / (n_a * n_b)) if n_a and n_b else 0.0
    if n_ab and n_a and n_b:
        p_ab, p_a, p_b = n_ab / n_total, n_a / n_total, n_b / n_total
        npmi = math.log(p_ab / (p_a * p_b)) / -math.log(p_ab)
    else:
        npmi = -1.0
    return {"n_ab": n_ab, "n_disease": n_a, "n_symptom": n_b, "n_medline": n_total,
            "lift": round(lift, 1), "npmi": round(npmi, 3),
            "query": f"{_mesh_q(d_heading)} AND {_mesh_q(s_heading)} AND SRC:MED"}


# Study-design level from publication types (systematic review > guideline > trial ...).
def design_level(pub_types: list[str]) -> tuple[int, str]:
    pts = {p.lower() for p in pub_types}
    for level, label, names in DESIGN_LEVELS:
        if pts & names:
            return level, label
    return 7, "other article"


# Split an abstract into sentences.
def _sentences(text: str) -> list[str]:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# British to American spelling for matching only.
def _spell(s: str) -> str:
    return re.sub(r"oe|ae", "e", s)


# True if a sentence mentions any of the given terms (allowing inflections).
def _mentions(sentence: str, terms: list[str]) -> bool:
    toks = _spell(norm(sentence)).split()
    text = " " + " ".join(toks) + " "
    for t in terms:
        t = _spell(norm(t))
        if not t:
            continue
        if f" {t} " in text:
            return True
        if " " not in t and len(t) >= 5 and any(w.startswith(t) and len(w) - len(t) <= 3 for w in toks):
            return True
    return False


# Best papers with a verified sentence naming both the disease and the symptom.
def papers(d_heading: str | None, s_heading: str | None, d_terms: list[str], s_terms: list[str],
           k: int = 2, pool: int = 25) -> list[dict]:
    d_part = _mesh_q(d_heading) if d_heading else _text_q(d_terms)
    base = f"{d_part} AND {_text_q(s_terms)}"
    found: dict[str, dict] = {}
    humans = ' AND MESH:"Humans" AND SRC:MED'
    tiers = (
        ' AND (PUB_TYPE:"Systematic Review" OR PUB_TYPE:"Meta-Analysis" OR PUB_TYPE:"Practice Guideline")',
        ' AND (PUB_TYPE:"Review" OR PUB_TYPE:"Randomized Controlled Trial" OR PUB_TYPE:"Observational Study"'
        ' OR PUB_TYPE:"Comparative Study" OR PUB_TYPE:"Multicenter Study")',
        "",
    )
    presentation = (' AND (ABSTRACT:"symptoms" OR ABSTRACT:"clinical features" OR ABSTRACT:"clinical presentation"'
                    ' OR ABSTRACT:"signs" OR ABSTRACT:"presented with" OR ABSTRACT:"characterized by")')
    for tier in tiers:
        query = base + tier + (presentation if tier else "") + humans
        res = _get({"query": query, "pageSize": pool, "resultType": "core"}).get("resultList", {}).get("result", [])
        for r in res:
            pmid = r.get("pmid")
            if not pmid or pmid in found:
                continue
            cands = [x for x in _sentences(r.get("title", "")) + _sentences(r.get("abstractText", ""))
                     if _mentions(x, d_terms) and _mentions(x, s_terms) and not NON_HUMAN.search(x)]
            if not cands:
                continue
            sent = max(cands, key=lambda x: 2 * bool(CLINICAL_FEATURE.search(x)) - bool(TREATMENT.search(x)))
            pts = (r.get("pubTypeList") or {}).get("pubType") or []
            level, label = design_level(pts)
            found[pmid] = {
                "pmid": pmid, "title": re.sub(r"<[^>]+>", "", r.get("title", "")),
                "journal": ((r.get("journalInfo") or {}).get("journal") or {}).get("title", ""),
                "year": int(r.get("pubYear") or 0), "design": label, "level": level,
                "cited_by": int(r.get("citedByCount") or 0), "sentence": sent[:400],
                "stance": "contrary" if CONTRARY.search(sent) else "supports",
                "clinical_feature": bool(CLINICAL_FEATURE.search(sent)) and not TREATMENT.search(sent),
                "url": f"https://europepmc.org/article/MED/{pmid}",
            }
        if len([p for p in found.values() if p["stance"] == "supports" and p["clinical_feature"]]) >= k:
            break
    this_year = time.localtime().tm_year
    ranked = sorted(found.values(), key=lambda p: (not p["clinical_feature"], p["level"],
                                                   -p["cited_by"] / (this_year - p["year"] + 2)))
    contrary = [p for p in ranked if p["stance"] == "contrary"]
    picked = [p for p in ranked if p["stance"] == "supports"][:k]
    if contrary:
        picked.append(contrary[0])
    return picked


# Association statistics and verified papers for one disease-symptom edge.
def edge_evidence(d_heading, s_heading, d_terms, s_terms, k: int = 2) -> dict:
    out = {"source": "Europe PMC (PubMed/MEDLINE)", "disease_mesh": d_heading, "symptom_mesh": s_heading}
    if d_heading and s_heading:
        out["association"] = association(d_heading, s_heading)
    out["papers"] = papers(d_heading, s_heading, d_terms, s_terms, k=k)
    return out
