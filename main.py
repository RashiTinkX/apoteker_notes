# Purpose: Command-line entry point for SpeechKG: build the knowledge base, analyse one consultation,
# start the web app, and run, re-score or combine evaluations.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_PRIMOCK = ROOT / "data" / "primock57"


# Download the Columbia disease-symptom KB and report its size.
def cmd_fetch_kb(args):
    from speechkg import kb
    print(kb.fetch(force=True))
    k = kb.load_columbia()
    print(f"{len(k.diseases)} diseases, {len(k.symptom_cui)} symptoms")


# Build the main knowledge base (v2 or v3) and optionally the rare-disease tier.
def cmd_build_kb(args):
    from speechkg import kb, kb_build, mesh
    kb.fetch()
    mesh.get()
    path = kb_build.build(version=3 if args.v3 else 2)
    k = kb.load("v3" if args.v3 else "v2")
    print(f"{path}: {len(k.diseases)} diseases, {sum(len(d.symptoms) for d in k.diseases.values())} edges")
    if args.rare:
        from speechkg import rare
        print("rare tier:", rare.build())


# Download PriMock57 transcripts, notes and selected audio over HTTPS.
def cmd_fetch_primock(args):
    from speechkg.datasets import fetch_primock
    print(fetch_primock(Path(args.dest), args.audio or []))


# Load the conversation to analyse from PriMock57, audio files or a text transcript.
def _utterances(args):
    from speechkg import asr, transcript_io
    if args.primock:
        if args.asr:
            a = Path(args.primock) / "audio"
            ch = {"doctor": a / f"{args.case}_doctor.wav", "patient": a / f"{args.case}_patient.wav"}
            for p in ch.values():
                if not p.exists() or p.stat().st_size < 1000:
                    sys.exit(f"{p} missing. Run: python main.py fetch-primock --audio {args.case}")
            return args.case, asr.transcribe_channels(ch, model_size=args.whisper), "audio (ASR)"
        return args.case, transcript_io.load_primock_case(args.primock, args.case), "manual transcript"
    if args.audio:
        if args.audio2:
            ch = {"doctor": args.audio, "patient": args.audio2}
            utts = asr.transcribe_channels(ch, model_size=args.whisper)
        else:
            utts = transcript_io.renumber(asr.transcribe(args.audio, speaker="patient", model_size=args.whisper))
        return Path(args.audio).stem, utts, "audio (ASR)"
    if args.transcript:
        return Path(args.transcript).stem, transcript_io.load_text(args.transcript), "text transcript"
    sys.exit("Give --primock/--case, --audio, or --transcript")


# Analyse one consultation end to end and write its report, graph and JSON.
def cmd_run(args):
    from speechkg.llm import LLM
    from speechkg.pipeline import analyse
    case_id, utts, source = _utterances(args)
    out = Path(args.out) if args.out else ROOT / "outputs" / case_id
    case = analyse(case_id, utts, LLM(args.llm, use_cache=not args.no_cache), source, out,
                   use_kg=not args.no_kg)
    print("\nHypotheses:")
    for h in case.hypotheses:
        print(f"  #{h.rank} {h.label:40s} conf={h.confidence:6s} for={h.supporting} against={h.contradicting}")
    print(f"\nReport: {out / 'report.html'}")


# Start the web app.
def cmd_web(args):
    from webapp.server import main as serve
    print("SpeechKG web app on http://localhost:8000")
    serve()


# Run a full evaluation on PriMock57 or Fareez.
def cmd_eval(args):
    from eval.run_eval import run
    run(args)


# Re-score saved cases with the current fusion and literature code (no LLM calls).
def cmd_rescore(args):
    from eval.run_eval import rescore
    rescore(args)


# Fuse finished runs of several models and score them.
def cmd_ensemble(args):
    from eval.ensemble import run as run_ensemble
    run_ensemble(args)


# Run the self-consistency experiment with one local model.
def cmd_selfcons(args):
    from eval.self_consistency import run as run_sc
    run_sc(args)


# Command-line entry point: define all sub-commands and dispatch.
def main(argv=None):
    p = argparse.ArgumentParser(description="SpeechKG: speech -> knowledge graph -> evidence-backed disease hypotheses")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("fetch-kb").set_defaults(fn=cmd_fetch_kb)
    b = sub.add_parser("build-kb")
    b.add_argument("--v3", action="store_true", help="KB v3: + WONCA ICPC-2 primary-care diagnoses, MeSH synonyms")
    b.add_argument("--rare", action="store_true", help="also build the rare-disease tier (HPO + Orphanet prevalence)")
    b.set_defaults(fn=cmd_build_kb)
    sub.add_parser("web").set_defaults(fn=cmd_web)

    f = sub.add_parser("fetch-primock")
    f.add_argument("--dest", default=str(DEFAULT_PRIMOCK))
    f.add_argument("--audio", nargs="*", help="case ids whose audio to download (HTTPS)")
    f.set_defaults(fn=cmd_fetch_primock)

    for name, fn in (("run", cmd_run), ("eval", cmd_eval)):
        s = sub.add_parser(name)
        s.add_argument("--llm", default="ollama:qwen2.5:7b-instruct")
        s.add_argument("--primock", default=str(DEFAULT_PRIMOCK) if name == "eval" else None)
        s.add_argument("--asr", action="store_true", help="transcribe PriMock57 audio instead of manual transcripts")
        s.add_argument("--whisper", default="small.en", help="faster-whisper model size")
        s.add_argument("--no-cache", action="store_true")
        s.add_argument("--no-kg", action="store_true", help="ablation: LLM reasons from findings without the KG")
        s.set_defaults(fn=fn)
        if name == "run":
            s.add_argument("--case")
            s.add_argument("--audio"); s.add_argument("--audio2")
            s.add_argument("--transcript"); s.add_argument("--out")
        else:
            s.add_argument("--dataset", default="primock57", choices=["primock57", "fareez"])
            s.add_argument("--budget", type=float, help="stop (resumably) once API spend reaches this many USD")
            s.add_argument("--limit", type=int)
            s.add_argument("--cases", nargs="*")
            s.add_argument("--out", default=str(ROOT / "outputs" / "eval"))

    r = sub.add_parser("rescore", help="re-score saved cases with current fusion/literature code (no LLM calls)")
    r.add_argument("--src", required=True, help="folder with <case>/case.json from an eval run")
    r.add_argument("--out", required=True)
    r.add_argument("--no-literature", action="store_true")
    r.set_defaults(fn=cmd_rescore)

    e = sub.add_parser("ensemble", help="fuse finished runs of any models; strict + family-level scores")
    e.add_argument("--runs", nargs="+", required=True, help="run folders containing <case>/case.json")
    e.add_argument("--names", nargs="*")
    e.add_argument("--dataset", default="primock57", choices=["primock57", "fareez"])
    e.add_argument("--prior", action="store_true", help="add the primary-care prevalence prior (tested, rejected)")
    e.add_argument("--prior-alpha", type=float, default=0.3)
    e.add_argument("--out", default=str(ROOT / "outputs" / "ensemble"))
    e.set_defaults(fn=cmd_ensemble)

    sc = sub.add_parser("selfcons", help="self-consistency: repeat reasoning with shuffled order, fuse")
    sc.add_argument("--src", default=str(ROOT / "outputs" / "eval" / "transcript" / "ollama_qwen2.5_7b-instruct"))
    sc.add_argument("--llm", default="ollama:qwen2.5:7b-instruct")
    sc.add_argument("--k", type=int, default=3)
    sc.add_argument("--out", default=str(ROOT / "outputs" / "selfcons_local"))
    sc.set_defaults(fn=cmd_selfcons)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
