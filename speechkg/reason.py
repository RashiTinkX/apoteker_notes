# Purpose: Diagnostic reasoning: knowledge-graph scoring, LLM re-ranking with code-verified citations,
# rank fusion of hypothesis lists, and next-question suggestions.

from __future__ import annotations

import copy
import math
import re
from collections import defaultdict

from .kb import KnowledgeBase, norm
from .llm import LLM
from .schema import Case, EvidencePath, Hypothesis, RejectedItem

KNOWN_CONDITION = "[known condition]"
TOP_K_CANDIDATES = 15
CONTRA_FACTOR = 0.35

PRIMARY_CARE_COMMON = [
    "upper respiratory tract infection", "common cold", "hypertension", "high blood pressure",
    "osteoarthritis", "arthritis", "diabetes", "depression", "anxiety", "pneumonia",
    "ear infections", "otitis media", "eczema", "dermatitis",
]
COMMON_PRIOR = 1.25


# KB keys of the common primary-care conditions.
def _common_keys(kb: KnowledgeBase) -> set[str]:
    if getattr(kb, "_common", None) is None:
        kb._common = {k for k in (kb.find_disease(n) for n in PRIMARY_CARE_COMMON) if k}
    return kb._common


# IDF-style specificity of each symptom across the KB.
def specificity(kb: KnowledgeBase) -> dict[str, float]:
    if getattr(kb, "_spec", None) is None:
        df: dict[str, int] = defaultdict(int)
        for d in kb.diseases.values():
            for s, _ in d.symptoms:
                df[s] += 1
        n = len(kb.diseases)
        kb._spec = {s: math.log((n + 1) / c) / math.log(n + 1) for s, c in df.items()}
    return kb._spec


# Score KB diseases by evidence paths from the case's findings.
def kg_rank(case: Case, kb: KnowledgeBase, top_k: int = TOP_K_CANDIDATES,
            include: set[str] | None = None) -> list[Hypothesis]:
    include = include or set()
    by_sym: dict[str, list] = defaultdict(list)
    for f in case.findings:
        if f.kb_symptom:
            by_sym[f.kb_symptom].append(f)
    n_present = sum(1 for f in case.findings if f.kb_symptom and f.assertion != "absent") or 1
    spec = specificity(kb)

    scored = []
    for d in kb.diseases.values():
        paths, support, contra, explained = [], 0.0, 0.0, set()
        for rank0, (sym, _cui) in enumerate(d.symptoms):
            for f in by_sym.get(sym, []):
                w = d.weight(rank0) * spec.get(sym, 0.5) * (0.5 if f.entailment == "disputed" else 1.0)
                pol = "contradicts" if f.assertion == "absent" else "supports"
                srcs = d.edge_sources(rank0)
                first = next((x for x in srcs if x["src"] == "MedlinePlus"), srcs[0])
                paths.append(EvidencePath("", f.id, sym, d.key, round(w, 3), rank0 + 1,
                                          len(d.symptoms), pol, [x["src"] for x in srcs],
                                          first.get("evidence", ""), first.get("url", "")))
                if pol == "supports":
                    support += w * (0.5 if f.assertion == "possible" else 1.0)
                    explained.add(f.id)
                else:
                    contra += w
        for ex in d.excluded:
            for f in by_sym.get(ex["key"], []):
                if f.assertion == "present":
                    src = ex.get("source") or {}
                    paths.append(EvidencePath("", f.id, ex["key"], d.key, 0.8, 0, len(d.symptoms), "contradicts",
                                              ["HPO (excluded phenotype)"], src.get("evidence", ""), src.get("url", "")))
                    contra += 0.8
        for f in case.findings:
            if f.category == "history" and f.assertion == "present" and kb.find_disease(f.concept) == d.key:
                paths.append(EvidencePath("", f.id, KNOWN_CONDITION, d.key, 0.5, 0, len(d.symptoms), "supports"))
                support += 0.5
        if support <= 0:
            continue
        coverage = len(explained) / n_present
        mass = sum(d.weight(i) * spec.get(s, 0.5) for i, (s, _) in enumerate(d.symptoms)) or 1.0
        score = (support - CONTRA_FACTOR * contra) / math.sqrt(mass) * (0.5 + 0.5 * coverage)
        if d.key in _common_keys(kb):
            score *= COMMON_PRIOR
        scored.append((score, d, paths, contra))

    scored.sort(key=lambda t: -t[0])
    kept = scored[:top_k] + [t for t in scored[top_k:] if t[1].key in include]
    hyps = []
    for i, (score, d, paths, _c) in enumerate(kept, 1):
        start = len(case.paths)
        for j, p in enumerate(paths):
            p.id = f"P{start + j + 1}"
        case.paths.extend(paths)
        hyps.append(Hypothesis(
            disease=d.key, label=d.label, in_kb=True, rank=i, confidence="kg",
            kg_score=round(score, 3),
            supporting=sorted({p.finding_id for p in paths if p.polarity == "supports"}, key=_fnum),
            contradicting=sorted({p.finding_id for p in paths if p.polarity == "contradicts"}, key=_fnum),
            paths=[p.id for p in paths],
            not_yet_elicited=not_yet_elicited(case, kb, d.key),
        ))
    return hyps


FUSION_KAPPA = 10


_MODIFIERS = {"acute", "chronic", "flare", "flare-up", "exacerbation", "of", "suspected", "possible", "probable",
              "likely", "viral", "bacterial", "infected", "mild", "severe", "early", "uncomplicated", "simple",
              "episode", "attack", "first", "recurrent", "the", "a", "an", "with", "and", "or", "disease"}


# One key per disease so name variants from different lists merge in fusion.
def _canonical(h: Hypothesis, kb: KnowledgeBase, names: dict[str, set]) -> str:
    if h.in_kb and h.disease in kb.diseases:
        key = h.disease
    else:
        key = None
        label = re.sub(r"\(.*?\)", " ", h.label)
        for part in [label] + re.split(r"/|,| or ", label):
            part = part.strip()
            key = kb.find_disease(part) or kb.find_disease(" ".join(
                t for t in norm(part).split() if t not in _MODIFIERS))
            if key:
                break
        key = key or norm(label)
    toks = {t for t in norm(kb.label(key) if key in kb.diseases else key).split() if t not in _MODIFIERS}
    toks |= {t for t in norm(re.sub(r"\(.*?\)", " ", h.label)).split() if t not in _MODIFIERS}
    for other, otoks in names.items():
        if other != key and toks and otoks and len(toks & otoks) / len(toks | otoks) >= 0.5:
            names[other] |= toks
            return other
    names.setdefault(key, set()).update(toks)
    return key


# Rank fusion over the union of verified hypothesis lists; ties broken by evidence.
def fuse(lists: list[list[Hypothesis]], weights: list[float], n: int = 5,
         kappa: int = FUSION_KAPPA, kb: KnowledgeBase | None = None, prior=None) -> list[Hypothesis]:
    score: dict[str, float] = defaultdict(float)
    best: dict[str, Hypothesis] = {}
    sup: dict[str, set] = defaultdict(set)
    con: dict[str, set] = defaultdict(set)
    names: dict[str, set] = {}
    for hyps, w in zip(lists, weights):
        seen_here = set()
        for i, h in enumerate(hyps):
            key = _canonical(h, kb, names) if kb else h.disease
            if key in seen_here:
                continue
            seen_here.add(key)
            score[key] += w / (kappa + i + 1)
            sup[key] |= set(h.supporting)
            con[key] |= set(h.contradicting)
            cur = best.get(key)
            if cur is None or (h.in_kb, len(h.paths), len(h.supporting)) > (cur.in_kb, len(cur.paths), len(cur.supporting)):
                best[key] = h
    if prior is not None:
        for key in score:
            score[key] *= prior(best[key])
    def order(k):
        return (-round(score[k], 9), -len(best[k].paths), -len(sup[k]))
    out = []
    for r, key in enumerate(sorted(best, key=order)[:n], 1):
        h = copy.copy(best[key])
        h.rank = r
        h.supporting = sorted(sup[key], key=_fnum)
        h.contradicting = sorted(con[key] - sup[key], key=_fnum)
        out.append(h)
    return out


# Undiscussed symptoms ranked by expected information gain over the hypotheses.
def next_questions(case: Case, kb: KnowledgeBase, hyps: list[Hypothesis], n: int = 5) -> list[dict]:
    cands = [h for h in hyps if h.in_kb and h.disease in kb.diseases][:6]
    if len(cands) < 2:
        return []
    prior = [1.0 / h.rank for h in cands]
    z = sum(prior)
    prior = [p / z for p in prior]
    covered = {f.kb_symptom for f in case.findings if f.kb_symptom}
    eps = 0.03

    def entropy(ps):
        return -sum(p * math.log2(p) for p in ps if p > 0)

    likes: dict[str, list[float]] = {}
    for i, h in enumerate(cands):
        d = kb.diseases[h.disease]
        for r, (sym, _) in enumerate(d.symptoms):
            if sym not in covered:
                likes.setdefault(sym, [eps] * len(cands))[i] = max(eps, min(0.97, d.weight(r)))
    h0 = entropy(prior)
    scored = []
    for sym, lk in likes.items():
        p_yes = sum(p * l for p, l in zip(prior, lk))
        if p_yes <= 0 or p_yes >= 1:
            continue
        post_yes = [p * l / p_yes for p, l in zip(prior, lk)]
        post_no = [p * (1 - l) / (1 - p_yes) for p, l in zip(prior, lk)]
        gain = h0 - (p_yes * entropy(post_yes) + (1 - p_yes) * entropy(post_no))
        favours = cands[max(range(len(cands)), key=lambda i: post_yes[i])].label
        scored.append({"symptom": sym, "label": kb.label(sym), "info_gain": round(gain, 3),
                       "p_yes": round(p_yes, 2), "if_yes_favours": favours,
                       "listed_for": [cands[i].label for i, l in enumerate(lk) if l > eps]})
    scored.sort(key=lambda q: -q["info_gain"])
    return scored[:n]


# Top KB symptoms of a disease that the conversation never covered.
def not_yet_elicited(case: Case, kb: KnowledgeBase, disease: str, n: int = 4) -> list[str]:
    covered = {f.kb_symptom for f in case.findings if f.kb_symptom}
    d = kb.diseases.get(disease)
    if not d:
        return []
    return [kb.label(s) for s, _ in d.symptoms if s not in covered][:n]


# True if a stated name refers to a given candidate.
def _same_disease(name: str, cand: Hypothesis, kb: KnowledgeBase) -> bool:
    n, lab = norm(name), norm(cand.label)
    if not n:
        return True
    if n == lab or n in lab or lab in n:
        return True
    return kb.find_disease(name) == cand.disease


# Accept a string where a list was expected.
def _as_list(v) -> list[str]:
    if not v:
        return []
    if isinstance(v, str):
        return [v]
    return [str(x) for x in v]


# Extract F#/P# identifiers from whatever the model wrote.
def _ids(v, prefix: str) -> list[str]:
    out = []
    for x in _as_list(v):
        out += re.findall(rf"\b{prefix}\d+\b", x)
    return list(dict.fromkeys(out))


# Numeric part of an ID, for sorting.
def _fnum(fid: str) -> int:
    return int(re.sub(r"\D", "", fid) or 0)


_SYSTEM_TEMPLATE = """You are a clinical reasoning assistant producing a differential diagnosis for a \
clinician to review. You reason ONLY from the numbered findings extracted from the \
consultation. Every claim must cite finding IDs (F#){path_clause}. Never cite an ID that is not listed.

Return one JSON object:
{{"hypotheses": [
 {{"d": "{d_example}", "name": "<disease name>", "conf": "<high|medium|low>", "for": ["F<number>"],
  "against": ["F<number>"], "paths": [{p_example}], "why": "one or two sentences",
  "check": ["exam or test or question to confirm"]}}
]}}
The values above are placeholders showing the format only - fill in your own.
{d_rule}
- "name": the disease name, written exactly as in the candidate list (or your NEW name).
- "for": findings that support it (present/possible findings only). Must not be empty.
- "against": findings that argue against it (e.g. denied key symptoms).
- "conf": high, medium or low.
Give 3 to 5 hypotheses, most likely first."""

SYSTEM = _SYSTEM_TEMPLATE.format(
    path_clause=" and, for knowledge-graph candidates, path IDs (P#)",
    d_example="D<number>", p_example='"P<number>"',
    d_rule='- "d": a candidate ID (D#), or "NEW: <disease name>". The candidates were retrieved from a '
           'small knowledge base by symptom overlap; they can be incomplete or implausible. Think like a '
           'GP: weigh the main complaint and its character most, and use NEW for a more fitting common '
           'diagnosis (at most 2 NEW entries). Do not pick a candidate only because it is listed first. '
           'Prefer the syndrome-level diagnosis (e.g. gastroenteritis) over a specific pathogen or '
           'subtype unless the findings identify it.\n'
           '- "paths": the candidate\'s listed paths that you rely on.')

SYSTEM_NO_KG = _SYSTEM_TEMPLATE.format(
    path_clause="", d_example="NEW: <disease name>", p_example="",
    d_rule='- "d": "NEW: <disease name>" using the standard disease name.')


# Render findings with their quotes for the LLM.
def format_findings(case: Case) -> str:
    lines = []
    for f in case.findings:
        s = f.evidence[0]
        q = s.quote if len(s.quote) < 90 else s.quote[:87] + "..."
        extra = f" ({f.qualifier})" if f.qualifier else ""
        flag = " [verifier disputed]" if f.entailment == "disputed" else ""
        lines.append(f'{f.id} [{f.assertion}] {f.concept}{extra}{flag} - "{q}" ({s.utt_id})')
    return "\n".join(lines)


# Render KG candidates and their evidence paths for the LLM.
def _format_candidates(case: Case, kg: list[Hypothesis], kb: KnowledgeBase) -> str:
    paths = {p.id: p for p in case.paths}
    blocks = []
    for i, h in enumerate(kg, 1):
        ps = []
        for pid in h.paths:
            p = paths[pid]
            f = case.finding(p.finding_id)
            rel = "known condition" if p.kb_symptom == KNOWN_CONDITION else \
                f"{kb.label(p.kb_symptom)}, edge weight {p.weight}, sources: {'+'.join(p.sources)}"
            ps.append(f"{pid} {p.polarity} via {p.finding_id} {f.concept} [{f.assertion}] ({rel})")
        blocks.append(f"D{i} {h.label} (KG score {h.kg_score})\n  " + "\n  ".join(ps))
    return "\n".join(blocks)


# Ask the LLM for a differential (with or without KG candidates) and verify it.
def llm_rerank(case: Case, kb: KnowledgeBase, llm: LLM, kg: list[Hypothesis],
               use_kg: bool = True) -> list[Hypothesis]:
    if use_kg and kg:
        user = (f"FINDINGS:\n{format_findings(case)}\n\n"
                f"CANDIDATE DISEASES FROM THE KNOWLEDGE GRAPH:\n{_format_candidates(case, kg, kb)}\n\n"
                "Return the JSON differential.")
        system = SYSTEM
    else:
        user = (f"FINDINGS:\n{format_findings(case)}\n\n"
                'Return the JSON differential. Use "NEW: <disease name>" for every "d".')
        system = SYSTEM_NO_KG
    out = llm.json(system, user, max_tokens=1800, required="hypotheses")
    return verify_hypotheses(case, kb, kg if use_kg else [], out.get("hypotheses") or [])


# Check every cited finding and path; drop hypotheses without verified support.
def verify_hypotheses(case: Case, kb: KnowledgeBase, kg: list[Hypothesis], raw: list) -> list[Hypothesis]:
    fids = {f.id: f for f in case.findings}
    paths = {p.id: p for p in case.paths}
    result: list[Hypothesis] = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        d = str(item.get("d", "")).strip()
        stated = str(item.get("name", "")).strip()
        cand = None
        m = re.match(r"D(\d+)\b", d)
        if m and 1 <= int(m.group(1)) <= len(kg):
            cand = kg[int(m.group(1)) - 1]
            if stated and not _same_disease(stated, cand, kb):
                other = next((c for c in kg if _same_disease(stated, c, kb)), None)
                case.rejected.append(RejectedItem(
                    "rerank", f"ID {d} ({cand.label}) contradicts stated name '{stated}'; "
                    + (f"used {other.label}" if other else "treated as a new disease"), item))
                cand = other
                if cand is None:
                    d = "NEW: " + stated
        if cand is not None:
            key, label, in_kb = cand.disease, cand.label, True
        else:
            name = re.sub(r"^(NEW\s*:\s*)", "", d, flags=re.I).strip()
            name = re.sub(r"^D\d+\s*[:.-]?\s*", "", name)
            if (not name or "<" in name or re.fullmatch(r"D\d+", name)) and stated:
                name = stated
            if not name or re.fullmatch(r"D\d+", name):
                case.rejected.append(RejectedItem("rerank", f"unknown candidate id {d!r}", item)); continue
            kb_key = kb.find_disease(name)
            key, label, in_kb = (kb_key, kb.label(kb_key), True) if kb_key else (norm(name), name, False)
        if key in seen:
            continue

        def check_findings(ids, want_support: bool):
            ok = []
            for fid in ids or []:
                fid = str(fid).strip()
                f = fids.get(fid)
                if f is None:
                    case.rejected.append(RejectedItem("rerank", f"cited unknown finding {fid}", {"d": d}))
                elif want_support and f.assertion == "absent":
                    case.rejected.append(RejectedItem("rerank", f"cited denied finding {fid} as support", {"d": d}))
                else:
                    ok.append(fid)
            return ok

        supporting = check_findings(_ids(item.get("for"), "F"), True)
        contradicting = check_findings(_ids(item.get("against"), "F"), False)
        own_paths = set(cand.paths) if cand else {p.id for p in case.paths if p.disease == key}
        vpaths = []
        for pid in _ids(item.get("paths"), "P"):
            pid = str(pid).strip()
            if pid in own_paths:
                vpaths.append(pid)
            else:
                case.rejected.append(RejectedItem("rerank", f"path {pid} does not belong to {label}", {"d": d}))
        for pid in own_paths:
            if paths[pid].finding_id in supporting and paths[pid].polarity == "supports" and pid not in vpaths:
                vpaths.append(pid)
        if not supporting:
            case.rejected.append(RejectedItem("rerank", "hypothesis without verified supporting finding", item))
            continue
        seen.add(key)
        conf = str(item.get("conf", "low")).lower()
        result.append(Hypothesis(
            disease=key, label=label, in_kb=in_kb, rank=len(result) + 1,
            confidence=conf if conf in ("high", "medium", "low") else "low",
            kg_score=cand.kg_score if cand else 0.0,
            supporting=sorted(set(supporting), key=_fnum),
            contradicting=sorted(set(contradicting), key=_fnum),
            paths=sorted(vpaths, key=_fnum),
            rationale=str(item.get("why", ""))[:500],
            not_yet_elicited=not_yet_elicited(case, kb, key) if in_kb else [],
            to_check=_as_list(item.get("check"))[:3],
        ))
    return result
