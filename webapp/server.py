# Purpose: Web server for the microphone demo: sessions, audio upload and transcription, typed lines,
# background analysis jobs, and conversion of results for the page.

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from speechkg import asr, graph as graph_mod, kb as kb_mod, transcript_io
from speechkg.llm import LLM
from speechkg.pipeline import analyse
from speechkg.reason import KNOWN_CONDITION
from speechkg.schema import Utterance

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
OUT = ROOT / "outputs" / "web"
PRIMOCK = ROOT / "data" / "primock57"
DEFAULT_LLM = "ollama:qwen2.5:7b-instruct"
WHISPER = "small.en"

app = FastAPI(title="SpeechKG")
logging.basicConfig(filename=str(ROOT / "outputs" / "webapp_events.log"), level=logging.INFO,
                    format="%(asctime)s %(message)s")
log = logging.getLogger("speechkg.web")


# Browser-side diagnostic message.
class ClientLog(BaseModel):
    msg: str


# Log browser-side problems such as microphone errors.
@app.post("/api/client-log")
def client_log(entry: ClientLog):
    log.info("browser: %s", entry.msg[:500])
    return {"ok": True}
OUT.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=OUT), name="reports")

SESSIONS: dict[str, dict] = {}
JOBS: dict[str, dict] = {}
ASR_LOCK = threading.Lock()
LLM_LOCK = threading.Lock()
STATE = {"whisper": "loading", "kb": None}


# Load the KB and Whisper model in the background at start-up.
def _warmup():
    try:
        STATE["kb"] = kb_mod.load()
        asr._model(WHISPER, "cpu", "int8")
        STATE["whisper"] = "ready"
    except Exception as e:
        STATE["whisper"] = f"error: {e}"


threading.Thread(target=_warmup, daemon=True).start()


# Look up a session or return 404.
def _session(sid: str) -> dict:
    if sid not in SESSIONS:
        raise HTTPException(404, "unknown session")
    return SESSIONS[sid]


# Utterances as JSON for the browser.
def _utts_json(utts: list[Utterance]) -> list[dict]:
    return [{"id": u.id, "speaker": u.speaker, "start": round(u.start, 2), "end": round(u.end, 2),
             "text": u.text} for u in utts]


# Serve the web page.
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# Readiness of Whisper, Ollama and the KB.
@app.get("/api/status")
def status():
    import requests
    try:
        tags = requests.get("http://localhost:11434/api/tags", timeout=2).json()
        models = [m["name"] for m in tags.get("models", [])]
    except Exception:
        models = []
    return {"whisper": STATE["whisper"], "ollama_models": models, "default_llm": DEFAULT_LLM,
            "kb": STATE["kb"].source if STATE["kb"] else "loading",
            "kb_diseases": len(STATE["kb"].diseases) if STATE["kb"] else 0,
            "primock": PRIMOCK.exists()}


# Start a new recording session.
@app.post("/api/session")
def new_session():
    sid = uuid.uuid4().hex[:10]
    SESSIONS[sid] = {"utts": [], "segments": [], "created": time.time()}
    return {"sid": sid}


# Transcribe one recorded segment and add it to the session.
@app.post("/api/session/{sid}/segment")
def add_segment(sid: str, audio: UploadFile = File(...), role: str = Form("patient"),
                offset: float = Form(0.0)):
    suffix = Path(audio.filename or "seg.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        shutil.copyfileobj(audio.file, fh)
        tmp = fh.name
    size = Path(tmp).stat().st_size
    log.info("segment received: session=%s role=%s file=%s bytes=%d", sid, role, audio.filename, size)
    if sid not in SESSIONS:
        log.info("  unknown session %s (server restarted?)", sid)
        Path(tmp).unlink(missing_ok=True)
        raise HTTPException(404, "unknown session")
    s = SESSIONS[sid]
    t0 = time.time()
    try:
        with ASR_LOCK:
            utts = asr.transcribe(tmp, speaker=role, model_size=WHISPER)
    except Exception as e:
        log.exception("  transcription failed")
        raise HTTPException(400, f"could not transcribe audio: {e}")
    finally:
        Path(tmp).unlink(missing_ok=True)
    log.info("  transcribed in %.1fs: %d utterance(s): %s", time.time() - t0, len(utts),
             " | ".join(u.text for u in utts)[:200] or "(no speech detected)")
    for u in utts:
        u.start += offset; u.end += offset
        for w in u.words:
            w.start += offset; w.end += offset
    s["segments"].append(len(utts))
    s["utts"] = transcript_io.renumber(s["utts"] + utts)
    return {"added": len(utts), "utterances": _utts_json(s["utts"])}


# A typed transcript line.
class TextSeg(BaseModel):
    role: str = "patient"
    text: str
    offset: float = 0.0


# Add a typed line to the session.
@app.post("/api/session/{sid}/text")
def add_text(sid: str, seg: TextSeg):
    s = _session(sid)
    t = seg.text.strip()
    if not t:
        raise HTTPException(400, "empty text")
    dur = max(1.5, len(t.split()) / 2.5)
    s["utts"] = transcript_io.renumber(s["utts"] + [Utterance("", seg.role, seg.offset, seg.offset + dur, t)])
    s["segments"].append(1)
    return {"utterances": _utts_json(s["utts"])}


# Remove the last added segment.
@app.post("/api/session/{sid}/undo")
def undo(sid: str):
    s = _session(sid)
    if s["segments"]:
        n = s["segments"].pop()
        newest = sorted(s["utts"], key=lambda u: u.end)[-n:] if n else []
        s["utts"] = transcript_io.renumber([u for u in s["utts"] if u not in newest])
    return {"utterances": _utts_json(s["utts"])}


# List PriMock57 consultations for the demo loader.
@app.get("/api/primock")
def primock_cases():
    if not PRIMOCK.exists():
        return {"cases": []}
    gold = {}
    gold_csv = ROOT / "eval" / "primock57_gold.csv"
    if gold_csv.exists():
        import csv
        with open(gold_csv, encoding="utf-8") as fh:
            gold = {r["case"]: r["clinician_text"] for r in csv.DictReader(fh)}
    cases = sorted({p.name.rsplit("_", 1)[0] for p in (PRIMOCK / "transcripts").glob("*_patient.TextGrid")})
    return {"cases": [{"id": c, "gold": gold.get(c, "")} for c in cases]}


# Load a PriMock57 transcript into the session.
@app.post("/api/session/{sid}/primock/{case}")
def load_primock(sid: str, case: str):
    s = _session(sid)
    s["utts"] = transcript_io.load_primock_case(PRIMOCK, case)
    s["segments"] = [len(s["utts"])]
    s["demo_case"] = case
    return {"utterances": _utts_json(s["utts"])}


# Options for an analysis job.
class AnalyzeReq(BaseModel):
    llm: str = DEFAULT_LLM
    entailment: bool = True
    literature: bool = True


# Start the pipeline on the session in a background job.
@app.post("/api/session/{sid}/analyze")
def start_analysis(sid: str, req: AnalyzeReq):
    s = _session(sid)
    if not s["utts"]:
        raise HTTPException(400, "nothing recorded yet")
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "sid": sid, "logs": [], "done": False, "error": None, "result": None,
           "started": time.time()}
    JOBS[jid] = job
    utts = [Utterance(**{**asdict(u), "words": list(u.words)}) for u in s["utts"]]

    def run():
        try:
            job["logs"].append("[queue] waiting for the language model ..." if LLM_LOCK.locked() else "[start]")
            with LLM_LOCK:
                kb = STATE["kb"] or kb_mod.load()
                out_dir = OUT / sid / jid
                case = analyse(s.get("demo_case") or f"live-{sid}", utts, LLM(req.llm), "browser microphone",
                               out_dir, kb=kb, check_entailment=req.entailment, literature=req.literature,
                               log=lambda m: job["logs"].append(m))
                job["result"] = summarize(case, kb, f"/reports/{sid}/{jid}/")
        except Exception as e:
            job["error"] = f"{e}"
            job["logs"].append("[error] " + traceback.format_exc(limit=3))
        finally:
            job["done"] = True

    threading.Thread(target=run, daemon=True).start()
    return {"job": jid}


# Progress log and result of an analysis job.
@app.get("/api/job/{jid}")
def job_status(jid: str, since: int = 0):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "unknown job")
    return JSONResponse({"logs": job["logs"][since:], "n_logs": len(job["logs"]), "done": job["done"],
                         "error": job["error"], "result": job["result"] if job["done"] else None,
                         "elapsed": round(time.time() - job["started"], 1)})


# Convert a finished case into the JSON the web page renders.
def summarize(case, kb, base_url: str) -> dict:
    paths = {p.id: p for p in case.paths}
    fmap = {f.id: f for f in case.findings}

    def ev(fid, hyp):
        f = fmap[fid]
        s = f.evidence[0]
        u = case.utt(s.utt_id)
        kg = None
        for pid in hyp.paths:
            p = paths[pid]
            if p.finding_id == fid:
                kg = {"symptom": "known condition" if p.kb_symptom == KNOWN_CONDITION else kb.label(p.kb_symptom),
                      "weight": p.weight, "sources": p.sources, "evidence": p.kb_evidence, "url": p.kb_url,
                      "literature": p.literature}
                break
        return {"fid": fid, "concept": f.concept, "assertion": f.assertion, "quote": s.quote,
                "utt": s.utt_id, "speaker": u.speaker if u else "", "t": round(u.start, 1) if u else 0,
                "entailment": f.entailment, "kg": kg}

    hyps = [{"rank": h.rank, "label": h.label, "in_kb": h.in_kb, "confidence": h.confidence,
             "kg_score": h.kg_score, "kg_supported": bool(h.paths),
             "for": [ev(fid, h) for fid in h.supporting], "against": [ev(fid, h) for fid in h.contradicting],
             "rationale": h.rationale, "not_yet_elicited": h.not_yet_elicited, "to_check": h.to_check,
             "codes": h.codes, "support": h.support}
            for h in case.hypotheses]
    return {
        "hypotheses": hyps,
        "findings": [{"id": f.id, "concept": f.concept, "assertion": f.assertion, "category": f.category,
                      "kb": kb.label(f.kb_symptom) if f.kb_symptom else None, "entailment": f.entailment,
                      "spans": [{"utt": s.utt_id, "start": s.char_start, "end": s.char_end} for s in f.evidence]}
                     for f in case.findings],
        "utterances": _utts_json(case.utterances),
        "markers": [asdict(m) for m in case.markers],
        "rejected": {"extraction": sum(r.stage == "extraction" for r in case.rejected),
                     "entailment": sum(r.stage == "entailment" for r in case.rejected),
                     "rerank": sum(r.stage == "rerank" for r in case.rejected)},
        "next_questions": case.next_questions,
        "rare": case.rare_candidates,
        "kg_top": [h.label for h in case.kg_ranking[:5]],
        "llm_only_top": [h.label for h in case.llm_ranking[:5]],
        "rerank_top": [h.label for h in case.reranked[:5]],
        "meta": case.meta,
        "graph": graph_mod.to_json(graph_mod.build_graph(case, kb)),
        "links": {"report": base_url + "report.html", "ttl": base_url + "graph.ttl",
                  "json": base_url + "case.json"},
    }


# Run the web server.
def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
