# Purpose: The conductor: analyse() runs every stage on one conversation in order (extract, verify, link,
# propose, retrieve, re-rank, fuse, literature, next questions, rare tier) and saves the outputs.

from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path

from . import acoustic, extract, graph, kb as kb_mod, linker, reason, report, verify
from . import literature as lit_mod
from . import mesh as mesh_mod
from . import rare as rare_mod
from .kb import norm
from .llm import LLM
from .schema import Case, EvidencePath, Utterance

RERANK_CANDIDATES = 10


# Run the full pipeline on one conversation and optionally write the report, graph and JSON.
def analyse(case_id: str, utts: list[Utterance], llm: LLM, source: str,
            out_dir: Path | None = None, kb=None, use_kg: bool = True,
            check_entailment: bool = True, entailment_mode: str = "flag", literature: bool = True,
            patient_speaker: str = "patient", log=print) -> Case:
    kb = kb or kb_mod.load()
    case = Case(case_id=case_id, source=source, utterances=utts,
                meta={"llm": llm.spec, "kb": kb.source, "entailment_check": check_entailment})
    t0 = time.time()

    log(f"[extract] reading {len(utts)} utterances for clinical findings ...")
    case.findings, rejected = extract.extract_findings(utts, llm)
    case.rejected.extend(rejected)
    stats = extract.extract_findings.last_stats
    case.meta["raw_llm_findings"] = stats["raw"]
    case.meta["relocated_quotes"] = stats["relocated"]
    case.meta["grounding_rate"] = round(100 * (stats["raw"] - len(rejected)) / max(1, stats["raw"]), 1)
    log(f"[extract] {len(case.findings)} findings with verified quotes, {len(rejected)} rejected")

    if check_entailment and case.findings:
        log("[entail] checking that each quote supports its finding ...")
        case.findings, rej = verify.verify_entailment(case.findings, utts, llm, mode=entailment_mode)
        case.rejected.extend(rej)
        case.meta["entailment_disputed"] = len(rej)
        action = "removed" if entailment_mode == "reject" else "flagged as disputed and down-weighted"
        log(f"[entail] {len(rej)} findings judged inconsistent with their quote: {action}")

    log("[link] mapping findings to knowledge-base concepts ...")
    linker.link_findings(case.findings, kb, llm)

    log("[propose] LLM differential from the findings alone ...")
    probe = copy.deepcopy(case)
    case.llm_ranking = reason.llm_rerank(probe, kb, llm, [], use_kg=False)
    proposed = {h.disease for h in case.llm_ranking if h.in_kb}

    log("[retrieve] scoring knowledge-graph evidence paths ...")
    case.kg_ranking = reason.kg_rank(case, kb, include=proposed)
    log(f"[retrieve] top KG candidates: {', '.join(h.label for h in case.kg_ranking[:5])}")

    log("[rerank] ranking hypotheses with evidence paths; verifying every citation ...")
    by_key = {h.disease: h for h in case.kg_ranking}
    order = [by_key[h.disease] for h in case.llm_ranking if h.in_kb and h.disease in by_key]
    order += [h for h in case.kg_ranking if h not in order]
    case.reranked = reason.llm_rerank(case, kb, llm, order[:RERANK_CANDIDATES], use_kg=use_kg)
    log(f"[rerank] {', '.join(h.label for h in case.reranked)}")

    case.hypotheses = reason.fuse([case.llm_ranking, case.reranked], [1.0, 1.0], kb=kb) if use_kg else case.reranked
    log(f"[fuse] {', '.join(h.label for h in case.hypotheses)}")
    for h in case.hypotheses + case.kg_ranking + case.reranked + case.llm_ranking:
        if h.in_kb and h.disease in kb.diseases:
            h.codes = kb.diseases[h.disease].codes

    if literature:
        log("[evidence] retrieving PubMed/MEDLINE evidence (Europe PMC) for the top hypotheses ...")
        n = attach_literature(case, kb)
        m = literature_paths(case, kb) if n >= 0 else -1
        case.meta["literature_edges"], case.meta["literature_paths"] = n, m
        log(f"[evidence] literature on {n} KG paths; {m} new literature paths for hypotheses without KG support"
            if n >= 0 else "[evidence] Europe PMC unreachable - continuing without literature evidence")
    paths = {p.id: p for p in case.paths}
    for h in case.hypotheses:
        kinds = {("lit" if "Europe PMC (literature path)" in paths[pid].sources else "kg")
                 for pid in h.paths if paths[pid].polarity == "supports"}
        h.support = "kg" if "kg" in kinds else "literature" if "lit" in kinds else "none"

    case.next_questions = reason.next_questions(case, kb, case.hypotheses)
    if case.next_questions:
        log(f"[ask] most informative next question: {case.next_questions[0]['label']}")

    case.rare_candidates = rare_mod.rare_candidates(case, kb)
    if case.rare_candidates:
        log(f"[rare] rare diseases to consider: {', '.join(r['label'] for r in case.rare_candidates)}")

    speakers = {u.speaker for u in utts}
    case.markers = acoustic.compute_markers(
        utts, patient_speaker if patient_speaker in speakers else next(iter(speakers)))
    case.meta["seconds"] = round(time.time() - t0, 1)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "case.json").write_text(json.dumps(case.to_dict(), indent=1), encoding="utf-8")
        g = graph.save(case, kb, out_dir)
        report.save(case, kb, graph.to_json(g), out_dir)
        log(f"[done] report written to {out_dir / 'report.html'}")
    return case


# Search terms for a KB symptom: names, lay phrases and MeSH synonyms.
def _symptom_terms(kb, sym: str) -> list[str]:
    terms = [norm(sym), norm(kb.label(sym))]
    terms += [s for s, k in kb._sym_index.items() if k == sym and len(s) > 3][:8]
    m = kb.symptom_mesh.get(sym)
    if m:
        terms += mesh_mod.get().entry_terms(m["ui"])
    return list(dict.fromkeys(t for t in terms if t))


# Search terms for a KB disease: names and MeSH synonyms.
def _disease_terms(d) -> list[str]:
    terms = [norm(n) for n in [d.label] + d.names]
    if d.mesh:
        terms += mesh_mod.get().entry_terms(d.mesh["ui"])
    return list(dict.fromkeys(t for t in terms if t and len(t) > 2))


LIT_PATH_SOURCE = "Europe PMC (literature path)"


# Split composite disease names into parts and find a MeSH heading for them.
def _name_parts_mesh(label: str, m) -> tuple[dict | None, list[str]]:
    base = re.sub(r"\(.*?\)", " ", label)
    parts = [base] + re.split(r"/|,|;| or ", base)
    cleaned = []
    for p in parts:
        n = norm(p)
        cleaned += [n, " ".join(t for t in n.split() if t not in reason._MODIFIERS)]
    cleaned = list(dict.fromkeys(c for c in cleaned if c and len(c) > 2))
    hit = next((h for c in cleaned if (h := m.lookup(c, "disease"))), None)
    return hit, cleaned


# Add Europe PMC literature paths for hypotheses that have no KG support.
def literature_paths(case: Case, kb, max_findings: int = 4) -> int:
    m = mesh_mod.get()
    paths = {p.id: p for p in case.paths}
    added = 0
    for h in case.hypotheses:
        if any(paths[pid].polarity == "supports" for pid in h.paths if pid in paths):
            continue
        d = kb.diseases.get(h.disease) if h.in_kb else None
        part_mesh, parts = _name_parts_mesh(h.label, m)
        d_mesh = (d.mesh if d else None) or part_mesh
        d_terms = (_disease_terms(d) if d else []) + parts
        if d_mesh:
            d_terms += m.entry_terms(d_mesh["ui"])
        d_terms = list(dict.fromkeys(t for t in d_terms if t and len(t) > 2))
        new_ids = []
        for fid in h.supporting[:max_findings]:
            f = case.finding(fid)
            if f is None:
                continue
            s_terms = _symptom_terms(kb, f.kb_symptom) if f.kb_symptom else [norm(f.concept)]
            s_mesh = (kb.symptom_mesh.get(f.kb_symptom) if f.kb_symptom else None) or m.lookup(f.concept, "symptom")
            if s_mesh:
                s_terms += m.entry_terms(s_mesh["ui"])
            try:
                ev = lit_mod.edge_evidence(d_mesh["heading"] if d_mesh else None, s_mesh["heading"] if s_mesh else None,
                                           d_terms, list(dict.fromkeys(s_terms)), k=1)
            except lit_mod.LiteratureUnavailable:
                return -1
            support = [p for p in ev.get("papers", []) if p["stance"] == "supports"]
            if not support:
                continue
            best = support[0]
            npmi = (ev.get("association") or {}).get("npmi", 0.0)
            p = EvidencePath(f"P{len(case.paths) + 1}", fid, f.kb_symptom or norm(f.concept), h.disease,
                             round(max(0.05, npmi), 3), 0, 0, "supports", [LIT_PATH_SOURCE],
                             best["sentence"], best["url"], ev)
            case.paths.append(p)
            new_ids.append(p.id)
        if new_ids:
            h.paths = list(h.paths) + new_ids
            added += len(new_ids)
    return added


# Attach Europe PMC evidence to the supporting KG paths of the top hypotheses.
def attach_literature(case: Case, kb, top: int = 3, max_pairs: int = 9) -> int:
    paths = {p.id: p for p in case.paths}
    pairs: dict[tuple[str, str], list] = {}
    for h in case.hypotheses[:top]:
        if not h.in_kb or h.disease not in kb.diseases:
            continue
        for pid in h.paths:
            p = paths[pid]
            if p.polarity == "supports" and p.kb_symptom != reason.KNOWN_CONDITION:
                pairs.setdefault((p.disease, p.kb_symptom), []).append(p)
    done = 0
    for (dkey, sym), plist in list(pairs.items())[:max_pairs]:
        d = kb.diseases[dkey]
        sm = kb.symptom_mesh.get(sym)
        try:
            ev = lit_mod.edge_evidence(d.mesh["heading"] if d.mesh else None, sm["heading"] if sm else None,
                                       _disease_terms(d), _symptom_terms(kb, sym))
        except lit_mod.LiteratureUnavailable:
            return -1
        for p in plist:
            p.literature = ev
        done += len(plist)
    return done
