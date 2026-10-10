# Purpose: Builds the knowledge base offline from MedlinePlus, HPO, Wikidata, the Columbia KB and ICPC-2,
# merging sources into weighted disease-symptom links with their provenance and codes.

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import requests

from . import kb as kb_v1
from . import mesh as mesh_mod
from .kb import DATA_DIR, DISEASE_SYNONYMS, PRETTY, SYNONYMS, _singular, norm

MPLUS_INDEX = "https://medlineplus.gov/xml.html"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "SpeechKG-research-prototype/0.1 (https://github.com/sensein/MeetGraph extension)"}
OUT = DATA_DIR / "kb_v2.json"
SRC_DIR = DATA_DIR / "sources"

W_MPLUS_SECTION, W_MPLUS_SENTENCE, W_WIKIDATA, W_COLUMBIA = 0.9, 0.75, 0.7, 0.5

LAY = {
    "pain or burning when you urinate": "dysuria", "burning when you urinate": "dysuria",
    "pain when you urinate": "dysuria", "painful urination": "dysuria", "burning sensation when urinating": "dysuria",
    "urge to urinate often": "urinary frequency", "need to urinate often": "urinary frequency",
    "urinating often": "urinary frequency", "frequent urination": "urinary frequency",
    "urinary frequency": "urinary frequency", "strong urge to urinate": "urgency of micturition",
    "sudden urge to urinate": "urgency of micturition", "urine that smells bad": "foul-smelling urine",
    "strong-smelling urine": "foul-smelling urine", "cloudy urine": "cloudy urine", "looks cloudy": "cloudy urine",
    "blood in your urine": "hematuria", "blood in the urine": "hematuria", "bloody urine": "hematuria",
    "pressure in your lower belly": "pain abdominal", "belly pain": "pain abdominal", "stomach pain": "pain abdominal",
    "stomach cramps": "abdominal cramps", "abdominal cramps": "abdominal cramps", "cramping": "abdominal cramps",
    "pain in your back or side": "side pain", "pain in the side": "side pain", "flank pain": "side pain",
    "throbbing": "throbbing sensation quality", "pulsing": "throbbing sensation quality",
    "one side of your head": "unilateral headache", "sensitive to light": "photophobia",
    "sensitivity to light": "photophobia", "sensitive to light and sound": "photophobia",
    "sensitive to sound": "phonophobia", "sensitivity to sound": "phonophobia", "aura": "aura",
    "runny nose": "nasal discharge present", "stuffy nose": "stuffy nose", "nasal congestion": "stuffy nose",
    "sneezing": "sneeze", "sore throat": "throat sore", "scratchy throat": "throat sore",
    "hoarseness": "hoarseness", "coughing": "cough", "cough that brings up mucus": "productive cough",
    "coughing up mucus": "productive cough", "mucus": "productive cough", "dry cough": "non-productive cough",
    "wheezing": "wheezing", "chest tightness": "chest tightness", "tightness in your chest": "chest tightness",
    "shortness of breath": "shortness of breath", "trouble breathing": "shortness of breath",
    "difficulty breathing": "shortness of breath", "breathing problems": "shortness of breath",
    "short of breath": "shortness of breath", "chest pain": "pain chest", "chest discomfort": "chest discomfort",
    "pain or discomfort in the chest": "pain chest", "pain in the arms": "arm pain", "pain in the jaw": "jaw pain",
    "jaw pain": "jaw pain", "cold sweat": "sweat", "sweating": "sweat", "night sweats": "night sweat",
    "fast heartbeat": "palpitation", "racing heart": "palpitation", "palpitations": "palpitation",
    "lightheadedness": "lightheadedness", "light-headed": "lightheadedness", "dizziness": "dizziness",
    "feeling dizzy": "dizziness", "vertigo": "vertigo", "spinning": "room spinning", "loss of balance": "disequilibrium",
    "fainting": "syncope", "fever": "fever", "high temperature": "fever", "chills": "chill", "shaking chills": "chill",
    "body aches": "myalgia", "muscle aches": "myalgia", "muscle pain": "myalgia", "aching muscles": "myalgia",
    "joint pain": "arthralgia", "stiff joints": "stiffness", "tiredness": "tired", "feeling tired": "tired",
    "fatigue": "fatigue", "lack of energy": "fatigue", "weakness": "asthenia", "nausea": "nausea",
    "vomiting": "vomiting", "throwing up": "vomiting", "diarrhea": "diarrhea", "loose stools": "diarrhea",
    "watery stools": "diarrhea", "constipation": "constipation", "bloating": "abdominal bloating",
    "gas": "flatulence", "heartburn": "heartburn", "acid reflux": "heartburn", "regurgitation": "regurgitates after swallowing",
    "trouble swallowing": "dysphagia", "difficulty swallowing": "dysphagia", "loss of appetite": "anorexia",
    "poor appetite": "anorexia", "weight loss": "decreased body weight", "weight gain": "weight gain",
    "blood in your stool": "hematochezia", "bloody stools": "hematochezia", "black stools": "melena",
    "itching": "pruritus", "itchy": "pruritus", "rash": "rash", "red rash": "rash", "hives": "hives", "welts": "welt",
    "redness": "redness", "red skin": "erythema", "dry skin": "dry skin", "scaly": "scaly skin", "cracked skin": "cracked skin",
    "cracking": "cracked skin", "blisters": "blisters", "oozing": "oozing skin", "crusting": "oozing skin",
    "swelling": "swelling", "swollen": "swelling", "lump": "mass of body structure", "bruising": "ecchymosis",
    "warmth": "warmth of skin", "tender": "sore to touch", "tenderness": "sore to touch",
    "headache": "headache", "headaches": "headache", "stiff neck": "neck stiffness", "neck stiffness": "neck stiffness",
    "confusion": "mental status changes", "seizures": "seizure", "numbness": "numbness", "tingling": "paresthesia",
    "pins and needles": "paresthesia", "facial drooping": "facial paresis", "drooping eyelid or corner of mouth": "facial paresis",
    "drooping": "facial paresis", "facial paralysis": "facial paresis", "paralysis": "paralyse",
    "trouble speaking": "speech difficulty", "slurred speech": "speech slurred", "trouble seeing": "vision problems",
    "blurred vision": "vision blurred", "blurry vision": "vision blurred", "double vision": "double vision",
    "vision loss": "vision problems", "drooling": "drool", "twitching": "muscle twitch", "tremor": "tremor",
    "shaking": "tremor", "trouble walking": "unsteady gait", "loss of coordination": "uncoordination",
    "impaired ability to taste": "taste disturbance", "loss of taste": "taste disturbance", "loss of smell": "anosmia",
    "dry eye": "dry eye", "excessive tearing": "watery eyes", "watery eyes": "watery eyes", "red eyes": "red eyes",
    "ear pain": "ear pain", "earache": "ear pain", "hearing loss": "hearing loss", "trouble hearing": "hearing loss",
    "muffled hearing": "hearing loss", "ringing in the ears": "tinnitus", "tinnitus": "tinnitus",
    "feeling of fullness in the ear": "ear fullness", "fullness in the ear": "ear fullness",
    "sadness": "mood depressed", "feeling sad": "mood depressed", "hopelessness": "feeling hopeless",
    "feelings of hopelessness": "feeling hopeless", "loss of interest": "anhedonia", "irritability": "irritable mood",
    "trouble sleeping": "sleeplessness", "insomnia": "sleeplessness", "sleeping too much": "hypersomnia",
    "trouble concentrating": "unable to concentrate", "difficulty concentrating": "unable to concentrate",
    "thoughts of suicide": "feeling suicidal", "suicidal thoughts": "feeling suicidal", "worry": "worry",
    "excessive worry": "worry", "restlessness": "restlessness", "feeling nervous": "nervousness", "panic": "panic",
    "memory loss": "memory loss", "forgetfulness": "memory loss", "feeling cold": "cold intolerance",
    "sensitivity to cold": "cold intolerance", "hair loss": "hair loss", "thinning hair": "hair loss",
    "puffy face": "facial swelling", "swelling of the face": "facial swelling", "swelling of the lips": "lip swelling",
    "swollen lips": "lip swelling", "swelling of the tongue": "tongue swelling", "throat tightness": "throat tightness",
    "low blood pressure": "hypotension", "back pain": "pain back", "low back pain": "low back pain",
    "pelvic pain": "pelvic pain", "vaginal discharge": "vaginal discharge", "bleeding between periods": "intermenstrual heavy bleeding",
    "pain during sex": "dyspareunia", "pain with intercourse": "dyspareunia", "joint swelling": "joint swelling",
    "limited range of motion": "stiffness", "knee pain": "knee pain", "elbow pain": "elbow pain",
    "ankle swelling": "swelling", "leg swelling": "swelling", "dehydration": "dehydration",
    "dry itchy skin": ["dry skin", "pruritus"], "itchy rash": ["rash", "pruritus"],
    "red itchy": ["redness", "pruritus"], "pain and swelling": ["swelling"],
}

GENERIC = {"pain", "ache", "difficulty", "discomfort", "feeling strange", "general discomfort", "unwell",
           "flare", "lesion", "sensitive", "spasm", "thicken", "milky", "moan", "gag", "terrify"}

SYMPTOM_CUES = re.compile(
    r"symptom|signs?\b|you may (?:have|notice|feel|also)|may notice|you might|may experience|feel like|"
    r"is characterized|can affect many|medical care right away if you have|"
    r"\b(?:it|they|this|most types|most cases|the disease|the infection|[a-z]+itis)\s+"
    r"(?:can |may |often |usually |also |can also |may also )*causes?\b", re.I)
NON_SYMPTOM_CUES = re.compile(
    r"caused by|cause of|causes of|what causes|trigger|risk|more likely|treat|prevent|diagnos|"
    r"\btests?\b|medicine|can spread|spread through", re.I)
AGGRAVATING = re.compile(r"\b(?:worse|worsened|worsens|aggravated|brought on|made worse)\b.*$", re.I)


# True if a MedlinePlus sentence describes symptoms (not causes, risks or treatment).
def _symptom_sentence(sent: str) -> bool:
    return bool(SYMPTOM_CUES.search(sent)) and not NON_SYMPTOM_CUES.search(sent)

NOT_DISEASE_TITLES = re.compile(
    r"^(headache|diarrhea|nausea and vomiting|cough|fever|back pain|abdominal pain|dizziness and vertigo|"
    r"fatigue|itching|rashes|chest pain|neck injuries and disorders|pain|chronic pain|hives|swelling|"
    r"fainting|tremor|numbness|hearing problems in children|vision impairment and blindness|"
    r"sleep disorders|stress|sweat|bleeding|bruises|dehydration|edema|hiccups|snoring|constipation|"
    r"gas|indigestion|heartburn|weight loss|obesity|hair loss|memory|balance problems)$", re.I)


NON_DISEASE_GROUPS = {"Drug Therapy", "Wellness and Lifestyle", "Social/Family Issues", "Diagnostic Tests",
                      "Safety Issues", "Disasters", "Surgery and Rehabilitation", "Health System",
                      "Personal Health Issues", "Substance Use and Disorders"}
NON_DISEASE_TITLE_RX = re.compile(
    r"health problems in|living with|how to|^botox$|blood glucose|caffeine|^iron$|^ozone$|eye care|"
    r"medicines|exposure|checkup|^vital signs$|pet health|^adenoids$|\bshots?\b|vaccin|immuniz", re.I)


# Maps lay and clinical symptom phrases to canonical symptom keys.
class Lexicon:
    def __init__(self):
        self.surface: dict[str, str] = {}
        for k in kb_v1.load_columbia().symptom_cui:
            for v in {norm(k), norm(PRETTY.get(k, k))}:
                self.surface.setdefault(v, k)
        for alias, k in SYNONYMS.items():
            self.surface.setdefault(norm(alias), k)
        for alias, k in LAY.items():
            self.surface[norm(alias)] = k
        for g in GENERIC:
            self.surface.pop(g, None)
        self._rx = re.compile(
            r"\b(" + "|".join(re.escape(s) for s in sorted(self.surface, key=len, reverse=True) if s) + r")\b")

    # All symptom keys mentioned in a piece of text.
    def find(self, text: str) -> list[str]:
        n = norm(text)
        found = []
        for variant in (n, _singular(n)):
            for m in self._rx.finditer(variant):
                v = self.surface[m.group(1)]
                found += v if isinstance(v, list) else [v]
        return list(dict.fromkeys(found))

    # Canonical symptom key for one label, if known.
    def lookup(self, label: str) -> str | None:
        n = norm(label)
        v = self.surface.get(n) or self.surface.get(_singular(n))
        return v[0] if isinstance(v, list) else v


# Plain text from an HTML fragment.
def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


# Headings, paragraphs and list items of a MedlinePlus summary in order.
def _blocks(summary: str):
    for m in re.finditer(r"<(h3|p|li)\b[^>]*>(.*?)</\1>", summary, re.S | re.I):
        yield m.group(1).lower(), _text(m.group(2))


# Disease -> symptom edges from MedlinePlus symptom sections, with the source sentence.
def medlineplus_edges(xml_path: Path, lex: Lexicon) -> dict[str, dict]:
    root = ET.parse(xml_path).getroot()
    topics = {}
    for t in root.findall("health-topic"):
        if t.get("language") != "English":
            continue
        title = t.get("title")
        summary = (t.findtext("full-summary") or "")
        names = [title] + [a.text for a in t.findall("also-called") if a.text]
        edges: dict[str, tuple[float, str]] = {}
        heading_ctx = False
        list_ctx = False

        def take(text: str, w: float):
            for s in lex.find(AGGRAVATING.sub("", text)):
                edges.setdefault(s, (w, text))

        for kind, text in _blocks(summary):
            if kind == "h3":
                heading_ctx = bool(re.search(r"symptom|signs", text, re.I))
                list_ctx = heading_ctx
                continue
            if kind == "p":
                sents = [s for s in re.split(r"(?<=[.!?:])\s+", text) if s]
                for sent in sents:
                    if (heading_ctx and not NON_SYMPTOM_CUES.search(sent)) or _symptom_sentence(sent):
                        take(sent, W_MPLUS_SECTION if heading_ctx else W_MPLUS_SENTENCE)
                last = sents[-1] if sents else ""
                list_ctx = ((heading_ctx or any(_symptom_sentence(x) for x in sents))
                            and not NON_SYMPTOM_CUES.search(last))
            elif list_ctx:
                take(text, W_MPLUS_SECTION if heading_ctx else W_MPLUS_SENTENCE)
        topics[title] = {"names": names, "url": t.get("url"), "edges": edges,
                         "groups": [g.text for g in t.findall("group")]}
    return topics


# Locate or download the latest MedlinePlus health-topics XML.
def latest_mplus_xml() -> Path:
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(SRC_DIR.glob("mplus_topics*.xml"))
    if existing:
        return existing[-1]
    page = requests.get(MPLUS_INDEX, headers=UA, timeout=60).text
    url = "https://medlineplus.gov/xml/" + re.findall(r"mplus_topics_\d{4}-\d{2}-\d{2}\.xml", page)[0]
    path = SRC_DIR / url.rsplit("/", 1)[1]
    path.write_bytes(requests.get(url, headers=UA, timeout=300).content)
    return path


# Wikidata P780 'symptoms and signs' statements for all diseases (cached).
def wikidata_edges() -> list[dict]:
    cache = SRC_DIR / "wikidata_p780.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    q = """SELECT ?d ?dLabel ?alias ?s ?sLabel WHERE {
      ?d wdt:P780 ?s .
      OPTIONAL { ?d skos:altLabel ?alias FILTER(LANG(?alias) = "en") }
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }"""
    r = requests.get(WIKIDATA_SPARQL, params={"query": q, "format": "json"}, headers=UA, timeout=300)
    r.raise_for_status()
    rows = [{"qid": b["d"]["value"].rsplit("/", 1)[1], "label": b["dLabel"]["value"],
             "alias": b.get("alias", {}).get("value"), "symptom": b["sLabel"]["value"],
             "sqid": b["s"]["value"].rsplit("/", 1)[1]} for b in r.json()["results"]["bindings"]]
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows), encoding="utf-8")
    return rows


CODE_PROPS = {"P494": "ICD-10", "P7807": "ICD-11", "P486": "MeSH", "P5270": "MONDO",
              "P1550": "Orphanet", "P492": "OMIM", "P5806": "SNOMED CT"}


# International codes (ICD-10/11, MeSH, MONDO, Orphanet, OMIM, SNOMED) from Wikidata.
def wikidata_codes(qids: list[str] = (), mesh_uis: list[str] = ()) -> dict[str, dict]:
    cache = SRC_DIR / "wikidata_codes.json"
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {"_mesh": {}}
    todo_q = [q for q in qids if q not in cached]
    todo_m = [m for m in mesh_uis if m not in cached["_mesh"]]
    props = " ".join(f"wdt:{p}" for p in CODE_PROPS)

    def run(values_clause: str):
        q = f"""SELECT ?d ?p ?v WHERE {{ {values_clause}
          VALUES ?p {{ {props} }} ?d ?p ?v . }}"""
        r = requests.get(WIKIDATA_SPARQL, params={"query": q, "format": "json"}, headers=UA, timeout=300)
        r.raise_for_status()
        return r.json()["results"]["bindings"]

    for i in range(0, len(todo_q), 150):
        chunk = todo_q[i:i + 150]
        for q in chunk:
            cached.setdefault(q, {})
        for b in run("VALUES ?d { " + " ".join(f"wd:{q}" for q in chunk) + " }"):
            qid = b["d"]["value"].rsplit("/", 1)[1]
            label = CODE_PROPS[b["p"]["value"].rsplit("/", 1)[1]]
            cached[qid].setdefault(label, [])
            if b["v"]["value"] not in cached[qid][label]:
                cached[qid][label].append(b["v"]["value"])
    for i in range(0, len(todo_m), 150):
        chunk = todo_m[i:i + 150]
        for m in chunk:
            cached["_mesh"].setdefault(m, None)
        rows = run("VALUES ?mesh { " + " ".join(f'"{m}"' for m in chunk) + " } ?d wdt:P486 ?mesh .")
        for b in rows:
            qid = b["d"]["value"].rsplit("/", 1)[1]
            label = CODE_PROPS[b["p"]["value"].rsplit("/", 1)[1]]
            cached.setdefault(qid, {}).setdefault(label, [])
            if b["v"]["value"] not in cached[qid][label]:
                cached[qid][label].append(b["v"]["value"])
            if label == "MeSH":
                cached["_mesh"][b["v"]["value"]] = qid
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(cached), encoding="utf-8")
    return cached


# Wikidata items with a WONCA ICPC-2 code, flagged as diagnosis or symptom rubrics.
def wikidata_icpc2() -> list[dict]:
    cache = SRC_DIR / "wikidata_icpc2_items.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    q = """SELECT ?d ?dLabel ?icpc (GROUP_CONCAT(DISTINCT ?alias; separator="|") AS ?aliases) WHERE {
      ?d wdt:P667 ?icpc .
      OPTIONAL { ?d skos:altLabel ?alias FILTER(LANG(?alias) = "en") }
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } } GROUP BY ?d ?dLabel ?icpc"""
    r = requests.get(WIKIDATA_SPARQL, params={"query": q, "format": "json"}, headers=UA, timeout=300)
    r.raise_for_status()
    out = []
    for b in r.json()["results"]["bindings"]:
        code = b["icpc"]["value"].strip().upper()
        m = re.match(r"^[A-Z](\d{2})", code)
        label = b["dLabel"]["value"]
        if re.fullmatch(r"Q\d+", label):
            continue
        out.append({"qid": b["d"]["value"].rsplit("/", 1)[1], "label": label,
                    "aliases": [a for a in (b.get("aliases", {}).get("value") or "").split("|") if a][:8],
                    "icpc": code, "is_diagnosis": bool(m) and int(m.group(1)) >= 70})
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


HPO_ANNOT = "http://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa"
HPO_OBO = "http://purl.obolibrary.org/obo/hp.obo"
HPO_FREQ = {"HP:0040280": 1.0, "HP:0040281": 0.895, "HP:0040282": 0.545, "HP:0040283": 0.17,
            "HP:0040284": 0.025, "HP:0040285": 0.0}
HPO_FREQ_LABEL = {"HP:0040280": "obligate", "HP:0040281": "very frequent (80-99%)",
                  "HP:0040282": "frequent (30-79%)", "HP:0040283": "occasional (5-29%)",
                  "HP:0040284": "very rare (1-4%)", "HP:0040285": "excluded"}
HPO_EVIDENCE = {"PCS": "published clinical study", "TAS": "traceable author statement",
                "IEA": "inferred from electronic annotation"}


# Download a source file once into data/sources.
def _fetch(url: str, name: str) -> Path:
    path = SRC_DIR / name
    if not path.exists():
        SRC_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(requests.get(url, headers=UA, timeout=600).content)
    return path


# HPO term names and exact synonyms from hp.obo.
def hpo_terms() -> dict[str, dict]:
    terms, cur = {}, None
    for line in _fetch(HPO_OBO, "hp.obo").read_text(encoding="utf-8").splitlines():
        if line == "[Term]":
            cur = {"syn": []}
        elif cur is not None and line.startswith("id: "):
            cur["id"] = line[4:]
            terms[cur["id"]] = cur
        elif cur is not None and line.startswith("name: "):
            cur["name"] = line[6:]
        elif cur is not None and line.startswith("synonym: ") and " EXACT" in line:
            cur["syn"].append(line.split('"')[1])
        elif line.startswith("[Typedef]"):
            cur = None
    return terms


# Turn an HPO frequency field into a probability and a readable label.
def _hpo_freq(raw: str) -> tuple[float, str]:
    if not raw:
        return 0.5, "frequency not stated"
    if raw in HPO_FREQ:
        return HPO_FREQ[raw], HPO_FREQ_LABEL[raw]
    m = re.fullmatch(r"(\d+)/(\d+)", raw)
    if m and int(m.group(2)):
        return int(m.group(1)) / int(m.group(2)), f"{raw} patients"
    m = re.fullmatch(r"([\d.]+)%", raw)
    if m:
        return float(m.group(1)) / 100, raw
    return 0.5, raw


# Link for an HPO reference (PMID, OMIM or Orphanet).
def _ref_url(ref: str) -> str:
    db, _, acc = ref.partition(":")
    return {"PMID": f"https://pubmed.ncbi.nlm.nih.gov/{acc}/", "OMIM": f"https://omim.org/entry/{acc}",
            "ORPHA": f"https://www.orpha.net/en/disease/detail/{acc}"}.get(db, "")


# Disease -> phenotype annotations from phenotype.hpoa, including exclusions.
def hpo_annotations() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in _fetch(HPO_ANNOT, "phenotype.hpoa").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("database_id"):
            continue
        f = line.split("\t")
        if len(f) < 11 or f[10] != "P":
            continue
        prob, flabel = _hpo_freq(f[7])
        rec = out.setdefault(f[0], {"name": f[1], "edges": []})
        rec["edges"].append((f[3], prob, flabel, f[5], f[4].split(";")[0], f[2] == "NOT" or prob == 0.0))
    return out


# Merge MedlinePlus, Columbia, Wikidata, ICPC-2 and HPO into one KB with codes and provenance.
def build(include_rare: bool = False, version: int = 2) -> Path:
    lex = Lexicon()
    columbia = kb_v1.load_columbia()

    diseases: dict[str, dict] = {}
    name_index: dict[str, str] = {}

    def register(key: str, names: list[str]):
        for n in names:
            for v in {norm(n), _singular(norm(n))}:
                if v:
                    name_index.setdefault(v, key)

    def resolve(names: list[str]) -> str | None:
        for n in names:
            for v in (norm(n), _singular(norm(n))):
                if v in name_index:
                    return name_index[v]
        return None

    def add_edge(rec, sym, w, src):
        e = rec["symptoms"].setdefault(sym, {"sources": []})
        e["sources"].append({**src, "w": w})

    mesh_idx = mesh_mod.get()

    mp = medlineplus_edges(latest_mplus_xml(), lex)
    for title, t in mp.items():
        if NON_DISEASE_TITLE_RX.search(title) or not t["edges"] or NON_DISEASE_GROUPS & set(t["groups"]):
            continue
        if NOT_DISEASE_TITLES.match(title) or lex.lookup(title):
            continue
        key = _singular(norm(title))
        rec = diseases.setdefault(key, {"key": key, "label": title, "names": t["names"], "cuis": [],
                                        "sources": {"medlineplus": t["url"]}, "symptoms": {}})
        register(key, t["names"])
        for sym, (w, sent) in t["edges"].items():
            add_edge(rec, sym, w, {"src": "MedlinePlus", "url": t["url"], "evidence": sent})

    for d in columbia.diseases.values():
        names = d.names + [d.label] + [a for a, k in DISEASE_SYNONYMS.items() if k == d.key]
        key = resolve(names)
        if key is None:
            key = _singular(norm(d.label))
            diseases[key] = {"key": key, "label": d.label, "names": names, "cuis": [], "sources": {}, "symptoms": {}}
        rec = diseases[key]
        register(key, names)
        rec["names"] = list(dict.fromkeys(rec["names"] + names))
        rec["cuis"] = rec["cuis"] or d.cuis
        rec["sources"]["columbia"] = d.key
        for rank0, (sym, _cui) in enumerate(d.symptoms):
            add_edge(rec, sym, round(W_COLUMBIA * d.weight(rank0), 3),
                     {"src": "Columbia DSKB", "evidence": f"rank {rank0 + 1}/{len(d.symptoms)} by EHR co-occurrence"})

    by_qid: dict[str, dict] = defaultdict(lambda: {"names": set(), "symptoms": {}})
    for row in wikidata_edges():
        q = by_qid[row["qid"]]
        q["names"].add(row["label"])
        if row["alias"]:
            q["names"].add(row["alias"])
        q["symptoms"][row["symptom"]] = row["sqid"]
    icpc_by_qid: dict[str, dict] = {}
    if version >= 3:
        for item in wikidata_icpc2():
            if item["is_diagnosis"]:
                icpc_by_qid[item["qid"]] = item
        for qid, item in icpc_by_qid.items():
            names = [item["label"]] + item["aliases"]
            key = resolve(names)
            if key is None:
                key = _singular(norm(item["label"]))
                diseases[key] = {"key": key, "label": item["label"], "names": names, "cuis": [],
                                 "sources": {"wikidata": qid}, "symptoms": {}}
            register(key, names)
            rec = diseases[key]
            rec["sources"].setdefault("wikidata", qid)
            rec["icpc2"] = sorted(set(rec.get("icpc2", [])) | {item["icpc"]})
    for qid, q in by_qid.items():
        key = resolve(sorted(q["names"]))
        if key is None:
            continue
        rec = diseases[key]
        rec["sources"]["wikidata"] = qid
        for label, sqid in q["symptoms"].items():
            sym = lex.lookup(label)
            if sym is None:
                n = norm(label)
                if not n or len(n.split()) > 4 or n in GENERIC:
                    continue
                sym = n
            add_edge(rec, sym, W_WIKIDATA, {"src": "Wikidata", "url": f"https://www.wikidata.org/wiki/{qid}",
                                            "evidence": f"P780 symptoms and signs: {label} ({sqid})"})

    for key, rec in diseases.items():
        hit = next((h for n in [rec["label"]] + rec["names"] if (h := mesh_idx.lookup(n, "disease"))), None)
        rec["mesh"] = {"ui": hit["ui"], "heading": hit["heading"]} if hit else None
        if version >= 3 and hit:
            extra = [t for t in mesh_idx.entry_terms(hit["ui"]) if len(t) > 3]
            rec["names"] = list(dict.fromkeys(rec["names"] + extra))
            register(key, extra)
    codes = wikidata_codes([r["sources"]["wikidata"] for r in diseases.values() if "wikidata" in r["sources"]],
                           [r["mesh"]["ui"] for r in diseases.values() if r["mesh"]])
    for rec in diseases.values():
        qid = (codes["_mesh"].get(rec["mesh"]["ui"]) if rec["mesh"] else None) or rec["sources"].get("wikidata")
        if qid:
            rec["sources"]["wikidata"] = qid
        rec["codes"] = {k: v for k, v in codes.get(qid, {}).items()} if qid else {}
        if rec["mesh"]:
            rec["codes"].setdefault("MeSH", [rec["mesh"]["ui"]])
        if rec.get("icpc2"):
            rec["codes"]["ICPC-2"] = rec["icpc2"]

    hterms = hpo_terms()

    def hpo_symptom(hid: str) -> str | None:
        t = hterms.get(hid)
        if not t:
            return None
        for name in [t.get("name", "")] + t["syn"]:
            sym = lex.lookup(name)
            if sym:
                return sym
        n = norm(t.get("name", ""))
        return n if n and len(n.split()) <= 4 else None

    by_code: dict[str, str] = {}
    for key, rec in diseases.items():
        for o in rec["codes"].get("OMIM", []):
            by_code[f"OMIM:{o}"] = key
        for o in rec["codes"].get("Orphanet", []):
            by_code[f"ORPHA:{o}"] = key
    for dbid, h in hpo_annotations().items():
        key = by_code.get(dbid) or resolve([h["name"]])
        if key is None:
            if not include_rare:
                continue
            key = _singular(norm(h["name"]))
            diseases.setdefault(key, {"key": key, "label": h["name"], "names": [h["name"]], "cuis": [],
                                      "sources": {}, "symptoms": {}, "codes": {}, "mesh": None})
            register(key, [h["name"]])
        rec = diseases[key]
        rec["sources"].setdefault("hpo", []).append(dbid)
        for hid, prob, flabel, ev, ref, negated in h["edges"]:
            sym = hpo_symptom(hid)
            if not sym or sym == key or norm(rec["label"]) in sym or key in sym:
                continue
            src = {"src": "HPO", "url": _ref_url(ref) or f"https://hpo.jax.org/browse/term/{hid}",
                   "evidence": f"{hterms[hid]['name']} ({hid}) in {dbid}: {flabel}; "
                               f"{HPO_EVIDENCE.get(ev, ev)}; ref {ref}"}
            if negated:
                rec.setdefault("excluded", {}).setdefault(sym, src)
            elif prob > 0:
                add_edge(rec, sym, round(min(prob, 0.95), 3), src)

    out = []
    for rec in diseases.values():
        syms = []
        for sym, e in rec["symptoms"].items():
            best: dict[str, dict] = {}
            for s in e["sources"]:
                if s["w"] > best.get(s["src"], {"w": -1})["w"]:
                    best[s["src"]] = s
            p = 1.0
            for s in best.values():
                p *= 1 - s["w"]
            syms.append({"key": sym, "weight": round(1 - p, 3), "sources": list(best.values())})
        syms.sort(key=lambda s: -s["weight"])
        if syms or rec.get("icpc2"):
            rec = {**rec, "excluded": [{"key": k, "source": v} for k, v in rec.get("excluded", {}).items()
                                       if k not in rec["symptoms"]]}
            out.append({**{k: v for k, v in rec.items() if k != "symptoms"}, "symptoms": syms})

    surfaces_by_key: dict[str, list[str]] = defaultdict(list)
    for surface, k in lex.surface.items():
        for kk in (k if isinstance(k, list) else [k]):
            surfaces_by_key[kk].append(surface)
    symptom_mesh = {}
    for sym in {s["key"] for d in out for s in d["symptoms"]}:
        for name in [sym, PRETTY.get(sym, sym)] + surfaces_by_key.get(sym, []):
            hit = mesh_idx.lookup(name, "symptom")
            if hit:
                symptom_mesh[sym] = {"ui": hit["ui"], "heading": hit["heading"]}
                break

    symptom_cui = dict(columbia.symptom_cui)
    payload = {
        "sources": {"medlineplus": "MedlinePlus.gov (NLM) health topics XML",
                    "wikidata": "Wikidata P780 + cross-references (CC0)", "columbia": kb_v1.DSKB_URL,
                    "hpo": "Human Phenotype Ontology annotations (phenotype.hpoa)",
                    "mesh": "NLM Medical Subject Headings"},
        "diseases": out, "symptom_cui": symptom_cui, "symptom_mesh": symptom_mesh,
        "lexicon": lex.surface,
    }
    payload["version"] = version
    out_path = OUT if version < 3 else DATA_DIR / f"kb_v{version}.json"
    out_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build()
    data = json.loads(p.read_text(encoding="utf-8"))
    print(p, len(data["diseases"]), "diseases",
          sum(len(d["symptoms"]) for d in data["diseases"]), "edges")
