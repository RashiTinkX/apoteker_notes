# Purpose: Self-consistency experiment: repeats the reasoning steps with shuffled order and fuses
# all answers, compared with a single run.

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

from speechkg import kb as kb_mod, reason
from speechkg.llm import LLM
from speechkg.schema import case_from_dict

from .ensemble import SPLITS
from .run_eval import gold_targets, hit_rank, load_gold

RERANK_CANDIDATES = 10


# Repeat the differential and re-ranking with shuffled order k times.
def passes(case, kb, llm, k: int, seed: int = 13):
    rng = random.Random(f"{seed}-{case.case_id}")
    by_key = {h.disease: h for h in case.kg_ranking}
    base_order = [by_key[h.disease] for h in case.llm_ranking if h.in_kb and h.disease in by_key]
    base_order += [h for h in case.kg_ranking if h not in base_order]
    base_order = base_order[:RERANK_CANDIDATES]
    for _ in range(k):
        probe = copy.deepcopy(case)
        rng.shuffle(probe.findings)
        own = reason.llm_rerank(probe, kb, llm, [], use_kg=False)
        cands = base_order[:]
        rng.shuffle(cands)
        probe2 = copy.deepcopy(case)
        rr = reason.llm_rerank(probe2, kb, llm, cands, use_kg=True)
        yield own, rr


# Self-consistency experiment: fuse all passes and compare with the single run.
def run(args) -> None:
    kb = kb_mod.load()
    llm = LLM(args.llm)
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gold = {g["case"]: g for g in load_gold() if g["label_source"] != "none"}
    res_path = out / "results.json"
    rows = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else []
    done = {r["case"] for r in rows}
    order = sorted(gold, key=lambda c: (int(c[3]) < 3, c))
    for cid in order:
        if cid in done or not (src / cid / "case.json").exists():
            continue
        t0 = time.time()
        case = case_from_dict(json.loads((src / cid / "case.json").read_text(encoding="utf-8")))
        reranked = case.reranked or case.hypotheses
        lists = [case.llm_ranking, reranked]
        single = reason.fuse(lists, [1.0, 1.0], kb=kb)
        try:
            for own, rr in passes(case, kb, llm, args.k):
                lists += [own, rr]
        except Exception as e:
            print(f"{cid}: ERROR {e}")
            continue
        sc = reason.fuse(lists, [1.0] * len(lists), kb=kb)
        g = gold[cid]
        keys, aliases = gold_targets(g, kb)
        row = {"case": cid, "day": int(cid[3]), "gold": g["clinician_text"], "k": args.k,
               "strict_single": hit_rank(single, keys, aliases, kb), "strict_selfcons": hit_rank(sc, keys, aliases, kb),
               "top_single": single[0].label if single else "", "top_selfcons": sc[0].label if sc else "",
               "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        res_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"[{len(rows)}] {cid}: single={row['strict_single']} selfcons={row['strict_selfcons']} "
              f"({row['top_selfcons'][:40]}) {row['seconds']}s", flush=True)
    write_summary(rows, out)


# Write the self-consistency summary table.
def write_summary(rows, out: Path) -> None:
    def acc(sub, key, k):
        return f"{100 * sum(1 for r in sub if r.get(key) and r[key] <= k) / max(1, len(sub)):.0f}%"
    lines = ["# Self-consistency (local model)", "",
             f"K = {rows[0]['k'] if rows else '?'} extra shuffled passes; all lists fused with equal weights.", ""]
    for split, keep in SPLITS.items():
        sub = [r for r in rows if keep(r["day"])]
        lines += [f"## {split} (n={len(sub)})", "", "| system | strict top-1 | strict top-3 | strict top-5 |", "|---|---|---|---|",
                  f"| single run (baseline) | {acc(sub, 'strict_single', 1)} | {acc(sub, 'strict_single', 3)} | {acc(sub, 'strict_single', 5)} |",
                  f"| self-consistent | {acc(sub, 'strict_selfcons', 1)} | {acc(sub, 'strict_selfcons', 3)} | {acc(sub, 'strict_selfcons', 5)} |", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
