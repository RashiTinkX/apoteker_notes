# SpeechKG — speech → knowledge graph → evidence-backed disease hypotheses

Prototype that extends the [Sensein/MeetGraph](https://github.com/sensein/MeetGraph) idea
(audio → transcript → knowledge graph) to clinical conversations. The goal is
**evidence-based identification**: the system outputs no bare disease label. Each
hypothesis comes with the verbatim, timestamped speech that supports or contradicts
it, plus the knowledge-base path that connects that speech to the disease.

```
browser mic (Patient / Clinician push-to-talk)  or  audio files  or  PriMock57
  │  faster-whisper, word timestamps, fillers kept                speechkg/asr.py
  ▼
utterances U1..Un  (speaker role, start, end, text, words)
  │ 1 extract   LLM findings + verbatim quote; CODE checks the quote is really there
  │ 2 entail    second LLM check: does the quote support the finding?  (EviGen-style)
  │ 3 link      finding -> KB symptom (exact / synonym / lay lexicon / constrained LLM pick)
  │ 4 propose   LLM differential from findings alone (base rates; no-KG ablation)
  │ 5 retrieve  KG paths finding -> symptom -> disease; LLM proposals checked against the KB
  │ 6 rerank    LLM ranks with path IDs; every cited F#/P# verified, failures logged
  │ 7 evidence  Europe PMC (PubMed/MEDLINE): co-indexing lift + verified co-mention sentences,
  │             study-design level, PMIDs; contrary sentences flagged
  │ 8 ask       next questions ranked by expected information gain
  ▼
hypotheses (with ICD-10/ICD-11/SNOMED/MeSH codes) + supporting / contradicting speech
+ KB edge citations + literature + "ask next"
  ├─ web UI (webapp/)  ├─ report.html  ├─ graph.ttl (RDF, PROV-O)  └─ case.json

KB v2 (speechkg/kb_build.py): MedlinePlus symptom sentences + HPO annotations (frequencies,
evidence codes, PMIDs, exclusions) + Wikidata P780 + Columbia DSKB; MeSH-normalised;
international codes from Wikidata; noisy-OR edge weights; every edge stores its source.
Side channel: temporal speech markers -> clinical indicators (exploratory).  speechkg/acoustic.py
```

## What changes relative to MeetGraph

| MeetGraph | SpeechKG |
|---|---|
| Graph built from an LLM *summary* (topics, decisions); its ontology states it has "no claims, evidence, citations" | Graph built from *utterance-level* findings; every node traces to an utterance and a character span |
| Speaker labels removed before summarising (`to_content()`) | Speaker role kept (doctor question + patient answer → negated finding) |
| Plain text per VAD chunk | Word timestamps kept, so evidence is time-anchored and timing markers can be computed |
| Key terms linked to Wikipedia/Wikidata | Findings linked to UMLS-coded disease–symptom KB |
| — | Machine verification of every LLM citation, plus an audit log of rejected output |
| — | Literature evidence (Europe PMC / MEDLINE) and international disease codes (ICD-10/11, SNOMED CT, MONDO, Orphanet, OMIM) |

**Originality.** All code in `speechkg/`, `webapp/`, `eval/` and `main.py` was written for this
project. MeetGraph was read for its ideas only, and none of its code is included. External
resources are used only as *data*, downloaded over HTTPS with no git: PriMock57, MedlinePlus,
MeSH, HPO, Wikidata, the Columbia KB, and Europe PMC queries. Each keeps its own licence and attribution.

## Quick start (Windows, local, no API key)

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct              # local LLM (default backend)
.venv\Scripts\python main.py build-kb        # KB v2 -> data/kb_v2.json (MedlinePlus, MeSH, HPO, Wikidata, Columbia; ~1 min)
.venv\Scripts\python main.py fetch-primock   # PriMock57 transcripts + notes over HTTPS, no git (CC-BY 4.0)

# the web app: speak into the mic, see evidence-backed hypotheses
.venv\Scripts\python main.py web             # open http://localhost:8000

# one consultation from the manual transcript
.venv\Scripts\python main.py run --primock data/primock57 --case day1_consultation09
# same consultation from AUDIO (downloads the 2 wavs over HTTPS first)
.venv\Scripts\python main.py fetch-primock --audio day1_consultation09
.venv\Scripts\python main.py run --primock data/primock57 --case day1_consultation09 --asr
# your own recording(s)
.venv\Scripts\python main.py run --audio doctor.wav --audio2 patient.wav
.venv\Scripts\python main.py run --transcript visit.txt   # "Doctor: ..." / "Patient: ..." lines

# evaluation on PriMock57 (KG-only vs LLM-only vs KG+LLM); re-run the same command to resume
.venv\Scripts\python main.py eval

# cross-model ensemble of any finished runs (local, DeepSeek, Claude, ...), strict + family-level scores
.venv\Scripts\python main.py ensemble --runs outputs/eval_rescored/local_qwen7b outputs/eval/transcript/openrouter_deepseek/deepseek-v4-pro
# stronger cloud models via OpenRouter (key in the OPENROUTER_API_KEY environment variable), with a spending cap
.venv\Scripts\python main.py eval --llm openrouter:deepseek/deepseek-v4-pro --budget 2.00
# KB v3 adds WONCA ICPC-2 primary-care diagnoses; pin a version with SPEECHKG_KB=v2 or v3
.venv\Scripts\python main.py build-kb --v3
```

### Web app

* **Patient** / **Clinician** buttons: click to record and click again to stop. Each segment is transcribed
  right away, with the role taken from the button. A single microphone cannot separate speakers
  reliably, and swapping patient and clinician is a documented safety failure of ambient scribes.
* Typed input, file upload, and a PriMock57 demo loader are there for when no microphone is available.
* **Analyze** runs the six stages with live progress. Each hypothesis card shows: the patient's exact
  words → the finding → the KB symptom → the MedlinePlus/Wikidata sentence for that edge (with a link).
  It also shows denied symptoms as counter-evidence, and the key symptoms that were never asked about.
* `?job=<id>` reopens a finished analysis. Full report, RDF and JSON are linked under the results.
* Everything runs locally (faster-whisper on CPU plus Ollama). A browser allows the microphone on
  `localhost` without HTTPS.

Outputs go to `outputs/<case>/`: `report.html`, `case.json`, `graph.json`, `graph.ttl`.

To use Claude instead of the local model: `pip install anthropic`, set credentials, and
pass `--llm anthropic:claude-opus-5-5`. Server-side refusal fallback is enabled.

## Evaluation data

* **PriMock57** (Babylon Health, CC-BY 4.0): 57 mock GP consultations with separate
  doctor and patient audio channels, manual transcripts, and clinician notes.
* **Gold labels:** `eval/primock57_gold.csv`, curated from each clinician note.
  `note_imp` means the note has an explicit `Imp:`/`DDx:` line; `note_inferred` means
  the diagnosis was read from the plan or history; `none` cases are excluded. Some notes'
  `presenting_complaint` field does not match the consultation, so labels come from the
  note text, which was checked against the transcripts. **Please spot-check these labels
  before citing results.**
* **KB coverage:** KB v2 (425 diseases) covers most PriMock57 diagnoses, including UTI, gastroenteritis,
  migraine, Bell's palsy, eczema, malaria, meningitis, Lyme disease, and anaphylaxis. The older Columbia-only KB had
  no headache edge for migraine and no diarrhoea edge for gastroenteritis. Results are reported separately for
  in-KB and out-of-KB cases.


## Limitations (prototype)

* KB edges come from consumer-health text and are not from incidence statistics. The base-rate prior is a
  small, cited boost for the most common primary-care conditions (Finley et al. 2018), not a calibrated prevalence.
* With the local 7B model, the entailment judge sometimes produces false contradictions, so disputed findings are
  flagged and down-weighted, not deleted (`entailment_mode="reject"` is for stronger models).
* Speech-marker thresholds are uncalibrated heuristics. PriMock57 patients are actors, so the markers are not clinically meaningful on this data.
* A 7B local model is used by default. Extraction recall and re-ranking quality improve with larger models.
* This is not a medical device. The output is decision support for a clinician to review.
