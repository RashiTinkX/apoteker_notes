# Purpose: Runs SpeechKG on a whole dataset (PriMock57 or Fareez), scores every system against the
# clinician's diagnosis, and writes results tables. Resumable and budget-capped.

from __future__ import annotations

import csv
import json
import re
import statistics
import sys
import time
from pathlib import Path

from speechkg import asr, kb as kb_mod, transcript_io
from speechkg.kb import norm
from speechkg.llm import LLM
from speechkg.pipeline import analyse

GOLD = Path(__file__).resolve().parent / "primock57_gold.csv"
DATASETS = {
    "primock57": GOLD,
    "fareez": Path(__file__).resolve().parent / "fareez_pilot_gold.csv",
}
FAREEZ_DIR = Path(__file__).resolve().parent.parent / "data" / "fareez" / "Data" / "Clean Transcripts"


# Gold labels for a dataset.
def load_gold(dataset: str = "primock57") -> list[dict]:
    with open(DATASETS[dataset], encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# Rank at which a hypothesis list first matches the gold diagnosis.
def hit_rank(hyps, gold_keys: set[str], aliases: list[str], kb) -> int | None:
    for h in hyps:
        if h.in_kb and h.disease in gold_keys:
            return h.rank
        label = norm(h.label)
        if any(re.search(rf"\b{re.escape(a)}\b", label) for a in aliases):
            return h.rank
        if any(kb.find_disease(a) == h.disease for a in aliases if h.in_kb):
            return h.rank
    return None


# Stop Windows from sleeping while the evaluation runs.
def _keep_awake() -> None:
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


# Evaluate every case of a dataset with one model; resumable and budget-capped.
def run(args) -> None:
    _keep_awake()
    kb = kb_mod.load()
    llm = LLM(args.llm, use_cache=not args.no_cache)
    dataset = getattr(args, "dataset", "primock57")
    sub_dir = ("asr" if args.asr else "transcript") if dataset == "primock57" else dataset
    out_root = Path(args.out) / sub_dir / args.llm.replace(":", "_")
    out_root.mkdir(parents=True, exist_ok=True)

    gold = [g for g in load_gold(dataset) if g["label_source"] != "none"]
    if args.cases:
        gold = [g for g in gold if g["case"] in set(args.cases)]
    if args.limit:
        gold = gold[: args.limit]

    rows = []
    prev = out_root / "results.json"
    if prev.exists() and not args.cases:
        rows = [r for r in json.loads(prev.read_text(encoding="utf-8")) if "error" not in r]
    done = {r["case"] for r in rows}
    for gi, g in enumerate(gold, 1):
        cid = g["case"]
        if cid in done:
            continue
        if args.budget and llm.cost_usd >= args.budget:
            print(f"Budget of ${args.budget:.2f} reached (spent ${llm.cost_usd:.2f}); stopping. "
                  "Re-run the same command later to resume.")
            break
        t0 = time.time()
        cost0 = llm.cost_usd
        if args.asr:
            a = Path(args.primock) / "audio"
            ch = {"doctor": a / f"{cid}_doctor.wav", "patient": a / f"{cid}_patient.wav"}
            if any(p.stat().st_size < 1000 for p in ch.values()):
                print(f"[{gi}/{len(gold)}] {cid}: audio not downloaded, skipping"); continue
            utts = asr.transcribe_channels(ch, model_size=args.whisper)
            source = "audio (ASR)"
        else:
            utts = (transcript_io.load_fareez(FAREEZ_DIR / f"{cid}.txt", int(g["cut"])) if dataset == "fareez"
                    else transcript_io.load_primock_case(args.primock, cid))
            source = "manual transcript"
        print(f"[{gi}/{len(gold)}] {cid}  gold: {g['clinician_text']}")
        try:
            case = analyse(cid, utts, llm, source, out_root / cid, kb=kb, log=lambda m: print("   ", m))
        except Exception as e:
            print(f"    ERROR {e}")
            rows.append({"case": cid, "error": str(e)})
            continue
        row = score_case(case, g, kb)
        row["seconds"] = round(time.time() - t0, 1)
        row["cost_usd"] = round(llm.cost_usd - cost0, 4)
        print(f"    ranks { {k[5:]: v for k, v in row.items() if k.startswith('rank_')} }  "
              f"findings={row['n_findings']} grounding={row['grounding_rate']}%")
        rows.append(row)
        _write(rows, out_root)
    _write(rows, out_root)
    print((out_root / "summary.md").read_text(encoding="utf-8"))


SYSTEMS = ("kg", "llm", "rerank", "kg+llm")
SYSTEM_LABELS = {"kg": "KG paths only", "llm": "LLM only (no KG)", "rerank": "LLM re-rank of KG candidates",
                 "kg+llm": "SpeechKG (fused, evidence-backed)"}


# Gold KB keys and aliases for one case.
def gold_targets(g: dict, kb) -> tuple[set, list[str]]:
    aliases = [norm(a) for a in g["gold_aliases"].split("|") if a.strip()]
    keys = {kb.find_disease(n) for n in g["gold_kb"].split("|") if n.strip()}
    keys |= {kb.find_disease(a) for a in aliases}
    keys.discard(None)
    return keys, aliases


# Ranks for each system and evidence metrics for one case.
def score_case(case, g: dict, kb) -> dict:
    gold_keys, aliases = gold_targets(g, kb)
    rankings = {"kg": case.kg_ranking, "llm": case.llm_ranking,
                "rerank": case.reranked or case.hypotheses, "kg+llm": case.hypotheses}
    ranks = {s: hit_rank(h, gold_keys, aliases, kb) for s, h in rankings.items()}
    rej_r = sum(r.stage == "rerank" for r in case.rejected)
    cited = sum(len(h.supporting) + len(h.contradicting) + len(h.paths) for h in case.reranked or case.hypotheses)
    hyps = case.hypotheses
    support = [h.support for h in hyps]
    return {
        "case": case.case_id, "label_source": g["label_source"], "gold_in_kb": bool(gold_keys),
        "gold": g["clinician_text"],
        **{f"rank_{s}": v for s, v in ranks.items()},
        **{f"top_{s}": (h[0].label if h else "") for s, h in rankings.items()},
        "n_utts": len(case.utterances), "n_findings": len(case.findings),
        "n_linked": sum(1 for f in case.findings if f.kb_symptom),
        "grounding_rate": case.meta.get("grounding_rate", 0),
        "rejected_extraction": sum(r.stage == "extraction" for r in case.rejected), "rejected_rerank": rej_r,
        "citation_validity": round(100 * cited / max(1, cited + rej_r), 1),
        "n_hyps": len(hyps),
        "hyps_kg": support.count("kg"), "hyps_literature": support.count("literature"),
        "hyps_speech_only": support.count("none"),
        "top1_support": hyps[0].support if hyps else "",
        "mean_support": round(statistics.mean([len(h.supporting) for h in hyps]), 2) if hyps else 0,
    }


# Re-score saved cases with the current fusion and literature code.
def rescore(args) -> None:
    from speechkg import reason
    from speechkg.pipeline import attach_literature, literature_paths
    from speechkg.schema import case_from_dict

    kb = kb_mod.load()
    src = Path(args.src)
    dst = Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)
    gold = {g["case"]: g for g in load_gold() if g["label_source"] != "none"}
    rows = []
    for path in sorted(src.glob("*/case.json")):
        cid = path.parent.name
        if cid not in gold:
            continue
        case = case_from_dict(json.loads(path.read_text(encoding="utf-8")))
        if not case.reranked:
            case.reranked = case.hypotheses
        case.hypotheses = reason.fuse([case.llm_ranking, case.reranked], [1.0, 1.0], kb=kb)
        for h in case.hypotheses:
            h.paths = [p for p in h.paths]
        if not args.no_literature:
            attach_literature(case, kb)
            literature_paths(case, kb)
        pmap = {p.id: p for p in case.paths}
        for h in case.hypotheses:
            kinds = {("lit" if "Europe PMC (literature path)" in pmap[pid].sources else "kg")
                     for pid in h.paths if pid in pmap and pmap[pid].polarity == "supports"}
            h.support = "kg" if "kg" in kinds else "literature" if "lit" in kinds else "none"
        row = score_case(case, gold[cid], kb)
        rows.append(row)
        (dst / cid).mkdir(exist_ok=True)
        (dst / cid / "case.json").write_text(json.dumps(case.to_dict(), indent=1), encoding="utf-8")
        print(f"{cid}: { {k[5:]: v for k, v in row.items() if k.startswith('rank_')} }  top1 evidence={row['top1_support']}")
    _write(rows, dst)
    print((dst / "summary.md").read_text(encoding="utf-8"))


# Top-k accuracy string for a subset.
def _acc(rows, system: str, k: int) -> str:
    if not rows:
        return "-"
    hits = sum(1 for r in rows if r.get(f"rank_{system}") is not None and r[f"rank_{system}"] <= k)
    return f"{100 * hits / len(rows):.0f}% ({hits}/{len(rows)})"


# Write results.csv, results.json and summary.md.
def _write(rows: list[dict], out_root: Path) -> None:
    ok = [r for r in rows if "error" not in r]
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "case", k))
    with open(out_root / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    subsets = {
        "All evaluable cases": ok,
        "Gold diagnosis in KB": [r for r in ok if r["gold_in_kb"]],
        "Gold outside KB": [r for r in ok if not r["gold_in_kb"]],
        "Explicit impression only": [r for r in ok if r["label_source"] == "note_imp"],
    }
    title = "Fareez et al. 2022 pilot" if "fareez" in str(out_root) else "PriMock57"
    lines = [f"# {title} evaluation", "", f"Cases run: {len(ok)} (errors: {len(rows) - len(ok)})", ""]
    for name, sub in subsets.items():
        lines += [f"## {name} (n={len(sub)})", "", "| system | top-1 | top-3 | top-5 |", "|---|---|---|---|"]
        for s in SYSTEMS:
            if any(f"rank_{s}" in r for r in sub) or not sub:
                lines.append(f"| {SYSTEM_LABELS[s]} | {_acc(sub, s, 1)} | {_acc(sub, s, 3)} | {_acc(sub, s, 5)} |")
        lines.append("")

    def mean(key):
        vals = [r[key] for r in ok if isinstance(r.get(key), (int, float))]
        return f"{statistics.mean(vals):.1f}" if vals else "-"

    def total(key):
        return sum(r.get(key, 0) or 0 for r in ok)

    n_h = total("n_hyps") or 1
    n_top = len(ok) or 1
    lines += [
        "## Evidence quality (SpeechKG output)", "",
        f"- Findings per case: {mean('n_findings')} (linked to KB: {mean('n_linked')})",
        f"- Quote grounding rate (LLM findings whose quote verified in the cited utterances): {mean('grounding_rate')}%",
        f"- Citation validity in re-ranking (verified / all cited IDs): {mean('citation_validity')}%",
        f"- Hypotheses with KG evidence: {100 * total('hyps_kg') / n_h:.0f}%; with literature path only: "
        f"{100 * total('hyps_literature') / n_h:.0f}%; speech evidence only: {100 * total('hyps_speech_only') / n_h:.0f}%",
        f"- Top-1 hypothesis backed by KG or literature: "
        f"{100 * sum(1 for r in ok if r.get('top1_support') in ('kg', 'literature')) / n_top:.0f}%",
        f"- Verified supporting findings per hypothesis: {mean('mean_support')}",
        f"- Every reported hypothesis has >=1 verified speech citation by construction.",
        f"- Mean runtime per case: {mean('seconds')} s" + (f"; API cost total ${total('cost_usd'):.2f}" if total('cost_usd') else ""),
        "",
    ]
    (out_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out_root / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
