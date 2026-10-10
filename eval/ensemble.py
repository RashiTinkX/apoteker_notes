# Purpose: Combines saved runs of different models by rank fusion and reports strict and
# family-level (MeSH branch) accuracy for dev and held-out days.

from __future__ import annotations

import json
import re
from pathlib import Path

from speechkg import kb as kb_mod, mesh as mesh_mod, prevalence, reason
from speechkg.schema import case_from_dict

from .run_eval import gold_targets, hit_rank, load_gold

SPLITS = {"all": lambda d: True, "dev (days 1-2)": lambda d: d <= 2, "held-out (days 3-5)": lambda d: d >= 3}


# MeSH tree numbers for a disease name.
def _trees(name: str, kb, m) -> set[str]:
    out: set[str] = set()
    key = kb.find_disease(name)
    d = kb.diseases.get(key) if key else None
    if d and d.mesh:
        out |= set(m.desc.get(d.mesh["ui"], {}).get("t", []))
    base = re.sub(r"\(.*?\)", " ", name)
    for part in [base] + re.split(r"/|,|;| or |\?|\+/-", base):
        h = m.lookup(part.strip(), "disease")
        if h:
            out |= set(h["trees"])
    return out


# Truncate tree numbers to a branch prefix.
def _branch(trees: set[str], depth: int = 2) -> set[str]:
    return {".".join(t.split(".")[:depth]) for t in trees}


# Rank of the first hypothesis in the same MeSH branch as the gold diagnosis.
def family_rank(hyps, g: dict, kb, m, depth: int = 2) -> int | None:
    keys, aliases = gold_targets(g, kb)
    strict = hit_rank(hyps, keys, aliases, kb)
    gold_trees: set[str] = set()
    for a in [x for x in g["gold_kb"].split("|") if x] + [x for x in g["gold_aliases"].split("|") if x]:
        gold_trees |= _trees(a, kb, m)
    gb = _branch(gold_trees, depth)
    for h in hyps:
        if strict is not None and h.rank >= strict:
            return strict
        if gb and _branch(_trees(h.label, kb, m), depth) & gb:
            return h.rank
    return strict


# Fuse runs of several models and write strict and family-level scores per split.
def run(args) -> None:
    kb = kb_mod.load()
    m = mesh_mod.get()
    runs = [Path(r) for r in args.runs]
    names = args.names or [r.name for r in runs]
    gold = {g["case"]: g for g in load_gold(getattr(args, "dataset", "primock57")) if g["label_source"] != "none"}
    prior = prevalence.PriorWeights(kb, alpha=args.prior_alpha) if args.prior else None

    systems = names + ["ensemble"] + (["ensemble + prevalence prior"] if prior else [])
    rows = []
    for cid, g in gold.items():
        cases = []
        for r in runs:
            p = r / cid / "case.json"
            if p.exists():
                cases.append(case_from_dict(json.loads(p.read_text(encoding="utf-8"))))
        if len(cases) != len(runs):
            print(f"  skip {cid}: missing in {len(runs) - len(cases)} run(s)")
            continue
        lists = {n: c.hypotheses for n, c in zip(names, cases)}
        lists["ensemble"] = reason.fuse([c.hypotheses for c in cases], [1.0] * len(cases), kb=kb)
        if prior:
            lists["ensemble + prevalence prior"] = reason.fuse([c.hypotheses for c in cases], [1.0] * len(cases),
                                                               kb=kb, prior=prior)
        keys, aliases = gold_targets(g, kb)
        row = {"case": cid, "day": int(cid[3]) if cid[3].isdigit() else 0, "gold": g["clinician_text"]}
        for s, hyps in lists.items():
            row[f"strict_{s}"] = hit_rank(hyps, keys, aliases, kb)
            row[f"family_{s}"] = family_rank(hyps, g, kb, m)
            row[f"top_{s}"] = hyps[0].label if hyps else ""
        rows.append(row)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    def acc(sub, key, k):
        hits = sum(1 for r in sub if r.get(key) and r[key] <= k)
        return f"{100 * hits / max(1, len(sub)):.0f}%"

    lines = ["# SpeechKG cross-model ensemble", "",
             f"Runs: {', '.join(f'{n} = `{r}`' for n, r in zip(names, runs))}",
             "Fusion: union of each run's final ranking, equal pre-fixed weights, score = sum 1/(10 + rank)."
             + (f" Prevalence prior: primary-care literature share, strength alpha={args.prior_alpha} (fixed a priori)." if prior else ""),
             "Strict = the clinician's diagnosis (or an accepted alias). Family = same MeSH branch (2 tree levels).", ""]
    for split, keep in SPLITS.items():
        sub = [r for r in rows if keep(r["day"])]
        lines += [f"## {split} (n={len(sub)})", "",
                  "| system | strict top-1 | strict top-3 | strict top-5 | family top-1 | family top-3 |",
                  "|---|---|---|---|---|---|"]
        for s in systems:
            lines.append(f"| {s} | {acc(sub, f'strict_{s}', 1)} | {acc(sub, f'strict_{s}', 3)} | "
                         f"{acc(sub, f'strict_{s}', 5)} | {acc(sub, f'family_{s}', 1)} | {acc(sub, f'family_{s}', 3)} |")
        lines.append("")
    best = systems[-1]
    misses = [r for r in rows if r.get(f"strict_{best}") != 1]
    lines += [f"## Remaining strict top-1 misses ({best})", "", "| case | clinician | system #1 | strict rank | family rank |",
              "|---|---|---|---|---|"]
    lines += [f"| {r['case']} | {r['gold'][:50]} | {r[f'top_{best}'][:40]} | {r[f'strict_{best}']} | {r[f'family_{best}']} |"
              for r in misses]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))
