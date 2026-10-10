# Purpose: Loads the disease-symptom knowledge base and provides lookups: find a disease by name,
# find matching symptoms, list the diseases that have a symptom.

from __future__ import annotations

import html
import json
import math
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import requests

DSKB_URL = "https://people.dbmi.columbia.edu/~friedma/Projects/DiseaseSymptomKB/index.html"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE = DATA_DIR / "dskb.json"

NON_DISEASES = {
    "confusion", "incontinence", "hemiparesis", "aphasia", "paroxysmal dyspnea",
    "affect labile", "delusion", "dependence", "adhesion", "overload fluid",
    "paranoia", "ischemia", "infection", "neoplasm", "thrombus",
}

NON_SYMPTOMS = {
    "", "nonsmoker", "no known drug allergies", "has religious belief", "transsexual",
    "gravida 0", "gravida 10", "para 1", "para 2", "previous pregnancies 2", "primigravida",
    "homelessness", "disturbed family", "asymptomatic", "consciousness clear",
    "hemodynamically stable", "sinus rhythm", "no status change", "apyrexial", "ambidexterity",
    "sedentary", "estrogen use", "monoclonal", "superimposition", "symptom aggravating factors",
    "difficulty", "rhd positive", "breech presentation", "large-for-dates fetus",
    "spontaneous rupture of membranes", "adverse effect", "adverse reaction", "patient non compliance",
    "r wave feature", "presence of q wave", "air fluid level", "cardiovascular finding",
}

PRETTY = {
    "hypertensive disease": "hypertension", "depression mental": "depression",
    "coronary arteriosclerosis": "coronary artery disease",
    "failure heart congestive": "congestive heart failure",
    "accident cerebrovascular": "stroke (cerebrovascular accident)",
    "infection urinary tract": "urinary tract infection",
    "chronic obstructive airway disease": "COPD", "insufficiency renal": "renal insufficiency",
    "degenerative polyarthritis": "osteoarthritis", "anxiety state": "anxiety",
    "malignant neoplasms": "malignant neoplasm", "embolism pulmonary": "pulmonary embolism",
    "upper respiratory infection": "upper respiratory tract infection",
    "migraine disorders": "migraine", "failure heart": "heart failure",
    "kidney failure acute": "acute kidney failure", "ulcer peptic": "peptic ulcer",
    "edema pulmonary": "pulmonary edema", "stenosis aortic valve": "aortic valve stenosis",
    "hernia hiatal": "hiatal hernia", "spasm bronchial": "bronchospasm",
    "emphysema pulmonary": "pulmonary emphysema", "failure kidney": "kidney failure",
    "hypertension pulmonary": "pulmonary hypertension", "effusion pericardial": "pericardial effusion",
    "tachycardia sinus": "sinus tachycardia", "ketoacidosis diabetic": "diabetic ketoacidosis",
    "pneumonia aspiration": "aspiration pneumonia", "chronic alcoholic intoxication": "chronic alcoholism",
    "obesity morbid": "morbid obesity", "acquired immuno-deficiency syndrome": "HIV/AIDS",
    "candidiasis": "candidiasis", "cholelithiasis": "gallstones (cholelithiasis)",
    "pain chest": "chest pain", "pain abdominal": "abdominal pain", "pain back": "back pain",
    "pain neck": "neck pain", "pain foot": "foot pain", "throat sore": "sore throat",
    "pressure chest": "chest pressure", "abdomen acute": "acute abdomen",
    "colic abdominal": "abdominal colic", "distress respiratory": "respiratory distress",
    "hallucinations auditory": "auditory hallucinations", "hallucinations visual": "visual hallucinations",
    "sputum purulent": "purulent sputum", "hemianopsia homonymous": "homonymous hemianopsia",
    "bowel sounds decreased": "decreased bowel sounds", "breath sounds decreased": "decreased breath sounds",
    "hematocrit decreased": "decreased hematocrit", "satiety early": "early satiety",
    "speech slurred": "slurred speech", "awakening early": "early awakening",
    "energy increased": "increased energy", "feels hot/feverish": "feeling hot/feverish",
    "sweating increased": "increased sweating", "tremor resting": "resting tremor",
    "rigor - temperature-associated observation": "rigors", "nasal discharge present": "nasal discharge",
    "hypothermia, natural": "hypothermia", "decreased body weight": "weight loss",
    "mood depressed": "depressed mood", "urgency of micturition": "urinary urgency",
    "history of - blackout": "history of blackout",
}

SYNONYMS = {
    "breathlessness": "shortness of breath", "dyspnoea": "dyspnea", "sob": "shortness of breath",
    "difficulty breathing": "shortness of breath", "short of breath": "shortness of breath",
    "stomach pain": "pain abdominal", "tummy pain": "pain abdominal", "belly pain": "pain abdominal",
    "lower abdominal pain": "pain abdominal", "abdominal cramps": "pain abdominal",
    "suprapubic pain": "pain abdominal", "epigastric pain": "pain abdominal",
    "runny nose": "nasal discharge present", "rhinorrhea": "nasal discharge present",
    "rhinorrhoea": "nasal discharge present", "blocked nose": "stuffy nose",
    "nasal congestion": "stuffy nose", "pharyngitis": "throat sore",
    "diarrhoea": "diarrhea", "loose stools": "diarrhea", "watery stools": "diarrhea",
    "haematuria": "hematuria", "blood in urine": "hematuria",
    "painful urination": "dysuria", "burning on urination": "dysuria", "burning urination": "dysuria",
    "pain on urination": "dysuria", "pain when urinating": "dysuria",
    "urgency": "urgency of micturition", "urinary urgency": "urgency of micturition",
    "tiredness": "tired", "weakness": "asthenia", "generalised weakness": "asthenia",
    "generalized weakness": "asthenia", "light sensitivity": "photophobia",
    "sensitivity to light": "photophobia", "sensitivity to sound": "phonophobia",
    "itching": "pruritus", "itchy skin": "pruritus", "itch": "pruritus",
    "pyrexia": "fever", "high temperature": "fever", "temperature": "fever", "fevers": "fever",
    "feeling hot": "feels hot/feverish", "chills": "chill", "shivering": "chill", "rigors": "rigor - temperature-associated observation",
    "sweating": "sweat", "sweats": "sweat", "night sweats": "night sweat",
    "vomit": "vomiting", "emesis": "vomiting", "feeling sick": "nausea",
    "loss of appetite": "anorexia", "reduced appetite": "anorexia", "decreased appetite": "anorexia",
    "poor appetite": "anorexia", "weight loss": "decreased body weight",
    "wheeze": "wheezing", "dry cough": "non-productive cough", "wet cough": "productive cough",
    "palpitations": "palpitation", "low mood": "mood depressed", "depressed mood": "mood depressed",
    "insomnia": "sleeplessness", "difficulty sleeping": "sleeplessness", "poor sleep": "sleeplessness",
    "tight chest": "chest tightness", "lower back pain": "low back pain",
    "pins and needles": "paresthesia", "tingling": "paresthesia", "paraesthesia": "paresthesia",
    "arm weakness": "paresis", "limb weakness": "paresis", "facial weakness": "facial paresis",
    "facial droop": "facial paresis", "blurred vision": "vision blurred", "blurry vision": "vision blurred",
    "bloating": "abdominal bloating", "muscle aches": "myalgia", "muscle pain": "myalgia",
    "body aches": "myalgia", "joint pain": "arthralgia", "fainting": "syncope", "faint": "syncope",
    "confusion": "mental status changes", "sneezing": "sneeze", "hoarse voice": "hoarseness",
    "coughing up blood": "haemoptysis", "hemoptysis": "haemoptysis", "blood in stool": "hematochezia",
    "rectal bleeding": "hematochezia", "reflux": "heartburn", "acid reflux": "heartburn",
    "dizzy": "dizziness", "light headedness": "lightheadedness", "light-headedness": "lightheadedness",
    "stiff neck": "neck stiffness", "anxiety": "nervousness", "anxious": "nervousness",
    "worrying": "worry", "hopelessness": "feeling hopeless", "suicidal ideation": "feeling suicidal",
    "suicidal thoughts": "feeling suicidal", "poor concentration": "unable to concentrate",
    "difficulty concentrating": "unable to concentrate", "lack of energy": "fatigue",
    "low energy": "fatigue", "exhausted": "exhaustion", "red skin": "erythema", "redness of skin": "erythema",
    "skin redness": "erythema", "frequent urination": "polyuria", "excessive thirst": "polydypsia",
    "thirst": "polydypsia", "polydipsia": "polydypsia", "swollen": "swelling", "oedema": "swelling",
    "edema": "swelling", "ankle swelling": "swelling", "leg swelling": "swelling",
    "shortness of breath on exertion": "dyspnea on exertion", "exertional dyspnoea": "dyspnea on exertion",
    "orthopnoea": "orthopnea", "spinning sensation": "room spinning",
    "difficulty swallowing": "painful swallowing", "odynophagia": "painful swallowing",
    "cold sweats": "sweat", "clammy": "clammy skin", "neck pain": "pain neck", "chest pain": "pain chest",
    "abdominal pain": "pain abdominal", "back pain": "pain back", "sore throat": "throat sore",
    "chest pressure": "pressure chest", "slurred speech": "speech slurred",
}


DISEASE_SYNONYMS = {
    "uti": "infection urinary tract", "cystitis": "infection urinary tract",
    "stroke": "accident cerebrovascular", "cva": "accident cerebrovascular",
    "mi": "myocardial infarction", "heart attack": "myocardial infarction",
    "acute coronary syndrome": "myocardial infarction",
    "pe": "embolism pulmonary", "gord": "gastroesophageal reflux disease",
    "gerd": "gastroesophageal reflux disease", "acid reflux": "gastroesophageal reflux disease",
    "urti": "upper respiratory infection", "common cold": "upper respiratory infection",
    "viral urti": "upper respiratory infection", "upper respiratory tract infection": "upper respiratory infection",
    "tia": "transient ischemic attack", "transient ischaemic attack": "transient ischemic attack",
    "flu": "influenza", "copd": "chronic obstructive airway disease",
    "chest infection": "pneumonia", "lower respiratory tract infection": "pneumonia", "lrti": "pneumonia",
    "food poisoning": "gastroenteritis", "viral gastroenteritis": "gastroenteritis",
    "depressive disorder": "depression mental", "major depressive disorder": "depression mental",
    "generalised anxiety disorder": "anxiety state", "generalized anxiety disorder": "anxiety state",
    "underactive thyroid": "hypothyroidism", "angina": "coronary arteriosclerosis",
    "dvt": "deep vein thrombosis", "asthma exacerbation": "asthma", "acute asthma": "asthma",
    "migraine": "migraine disorders", "pyelonephritis": "pyelonephritis",
}


# Normalise a term for matching (lower-case, plain punctuation).
def norm(s: str) -> str:
    s = (s or "").lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9/' -]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_NOT_PLURAL = {"diabetes", "herpes", "measles", "mumps", "rabies", "scabies", "shingles", "rickets",
               "aids", "lupus", "tetanus", "series", "species", "feces", "faeces", "stools", "lots"}


# Strip a simple plural from one word, leaving words like 'gastroenteritis' intact.
def _singular_word(w: str) -> str:
    if len(w) <= 3 or w in _NOT_PLURAL or w.endswith(("ss", "is", "us", "'s", "ys", "os")):
        return w
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    return w[:-1] if w.endswith("s") else w


# Singularise every word of a phrase.
def _singular(s: str) -> str:
    return " ".join(_singular_word(w) for w in s.split())


# One disease with its ranked symptom edges, weights, provenance and codes.
@dataclass
class KBDisease:
    key: str
    label: str
    cuis: list[str]
    names: list[str]
    count: int
    symptoms: list[tuple[str, str]] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    provenance: list[list[dict]] = field(default_factory=list)
    links: dict = field(default_factory=dict)
    codes: dict = field(default_factory=dict)
    mesh: dict | None = None
    excluded: list[dict] = field(default_factory=list)

    # Edge weight for the symptom at a given rank.
    def weight(self, rank0: int) -> float:
        if self.weights:
            return self.weights[rank0]
        return 1.0 / math.log2(rank0 + 2)

    # Source records (sentence, URL, evidence) behind one symptom edge.
    def edge_sources(self, rank0: int) -> list[dict]:
        if self.provenance:
            return self.provenance[rank0]
        return [{"src": "Columbia DSKB", "evidence": f"rank {rank0 + 1}/{len(self.symptoms)} by EHR co-occurrence"}]


# Disease-symptom knowledge base with indexes for disease and symptom lookup.
class KnowledgeBase:
    source = "Columbia Disease-Symptom KB (Wang et al. 2008)"

    def __init__(self, diseases: list[KBDisease], symptom_cui: dict[str, str],
                 symptom_keys: set[str] | None = None, lexicon: dict | None = None,
                 source: str | None = None):
        self.diseases = {d.key: d for d in diseases}
        self.symptom_cui = symptom_cui
        if source:
            self.source = source
        keys = symptom_keys if symptom_keys is not None else set(symptom_cui)
        self.symptom_keys = keys
        self.symptom_mesh: dict[str, dict] = {}
        self._sym_index: dict[str, str] = {}
        for key in keys:
            for variant in self._variants(key):
                self._sym_index.setdefault(variant, key)
        for alias, key in SYNONYMS.items():
            if key in keys:
                self._sym_index.setdefault(norm(alias), key)
        for surface, key in (lexicon or {}).items():
            key = key[0] if isinstance(key, list) else key
            if key in keys:
                self._sym_index.setdefault(norm(surface), key)
        self._dis_index: dict[str, str] = {}
        for d in diseases:
            for n in d.names + [d.label]:
                for variant in self._variants(n):
                    self._dis_index.setdefault(variant, d.key)
        for alias, key in DISEASE_SYNONYMS.items():
            if key in self.diseases:
                self._dis_index.setdefault(norm(alias), key)

    # Spelling variants of a name used for indexing.
    @staticmethod
    def _variants(name: str) -> set[str]:
        n = norm(name)
        out = {n, _singular(n), norm(PRETTY.get(name, n))}
        toks = n.split()
        if len(toks) == 2:
            out.add(f"{toks[1]} {toks[0]}")
        return out

    # Readable label for a disease or symptom key.
    def label(self, key: str) -> str:
        if key in self.diseases:
            return self.diseases[key].label
        return PRETTY.get(key, key)

    # Resolve a disease name or synonym to its KB key.
    def find_disease(self, name: str) -> str | None:
        n = norm(name)
        return self._dis_index.get(n) or self._dis_index.get(_singular(n))

    # Candidate KB symptoms for a concept: exact/synonym hits first, then fuzzy matches.
    def symptom_candidates(self, concept: str, k: int = 6) -> list[tuple[str, float, str]]:
        n = norm(concept)
        for probe in (n, _singular(n)):
            if probe in self._sym_index:
                key = self._sym_index[probe]
                method = "exact" if norm(key) == probe or norm(PRETTY.get(key, "")) == probe else "synonym"
                return [(key, 1.0, method)]
        scored: dict[str, float] = {}
        q_toks = set(n.split())
        for variant, key in self._sym_index.items():
            v_toks = set(variant.split())
            jacc = len(q_toks & v_toks) / max(1, len(q_toks | v_toks))
            seq = SequenceMatcher(None, " ".join(sorted(q_toks)), " ".join(sorted(v_toks))).ratio()
            s = max(seq, 0.5 * jacc + 0.5 * seq)
            if s > scored.get(key, 0):
                scored[key] = s
        best = sorted(scored.items(), key=lambda kv: -kv[1])[:k]
        return [(key, round(s, 3), "fuzzy") for key, s in best]

    # Diseases that list a symptom, with its rank.
    def diseases_with_symptom(self, sym: str) -> list[tuple[KBDisease, int]]:
        out = []
        for d in self.diseases.values():
            for i, (s, _) in enumerate(d.symptoms):
                if s == sym:
                    out.append((d, i))
                    break
        return out


# Strip HTML tags and entities from a table cell.
def _clean(cell: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", cell))).strip()


# Split 'UMLS:C123_name^...' cells into names and CUIs.
def _split_umls(cell: str) -> tuple[list[str], list[str]]:
    names, cuis = [], []
    for part in cell.split("^"):
        if "_" in part:
            cui, name = part.split("_", 1)
            cuis.append(cui.replace("UMLS:", ""))
            names.append(name.strip())
    return names, cuis


# Parse the Columbia Disease-Symptom KB web table.
def parse_dskb_html(text: str) -> list[dict]:
    rows = re.findall(r"<tr.*?</tr>", text, re.S | re.I)
    diseases: dict[str, dict] = {}
    current = None
    for r in rows:
        cells = [_clean(c) for c in re.findall(r"<td.*?</td>", r, re.S | re.I)]
        if len(cells) != 3 or cells[0] == "Disease":
            continue
        if cells[0]:
            names, cuis = _split_umls(cells[0])
            if not names:
                continue
            key = names[0]
            current = diseases.setdefault(key, {"key": key, "names": names, "cuis": cuis,
                                                "count": int(cells[1] or 0), "symptoms": []})
        if current is not None and cells[2]:
            s_names, s_cuis = _split_umls(cells[2])
            if s_names and s_names[0] not in {s for s, _ in current["symptoms"]}:
                current["symptoms"].append((s_names[0], s_cuis[0]))
    return list(diseases.values())


# Download and cache the Columbia KB.
def fetch(force: bool = False) -> Path:
    if CACHE.exists() and not force:
        return CACHE
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    resp = requests.get(DSKB_URL, timeout=60)
    resp.raise_for_status()
    parsed = parse_dskb_html(resp.content.decode("latin-1"))
    CACHE.write_text(json.dumps({"source": DSKB_URL, "diseases": parsed}, indent=1), encoding="utf-8")
    return CACHE


KB_V2 = DATA_DIR / "kb_v2.json"
KB_V3 = DATA_DIR / "kb_v3.json"


# Load the newest available KB (v3, v2 or Columbia); SPEECHKG_KB pins a version.
def load(kind: str = "auto") -> KnowledgeBase:
    import os
    kind = os.environ.get("SPEECHKG_KB", kind) if kind == "auto" else kind
    if kind == "v3" or (kind == "auto" and KB_V3.exists()):
        return load_v2(KB_V3)
    if kind == "v2" or (kind == "auto" and KB_V2.exists()):
        return load_v2(KB_V2)
    return load_columbia()


# Load a multi-source KB file (v2/v3/rare format).
def load_v2(path: Path = KB_V2) -> KnowledgeBase:
    data = json.loads(path.read_text(encoding="utf-8"))
    columbia_to_key = {d["sources"]["columbia"]: d["key"] for d in data["diseases"] if "columbia" in d["sources"]}
    diseases, keys = [], set()
    for d in data["diseases"]:
        names = list(d["names"]) + [a for a, k in DISEASE_SYNONYMS.items()
                                    if columbia_to_key.get(k) == d["key"]]
        syms = [(s["key"], data["symptom_cui"].get(s["key"])) for s in d["symptoms"]]
        keys |= {s for s, _ in syms}
        diseases.append(KBDisease(
            key=d["key"], label=d["label"], cuis=d.get("cuis") or [], names=names, count=0, symptoms=syms,
            weights=[s["weight"] for s in d["symptoms"]], provenance=[s["sources"] for s in d["symptoms"]],
            links=d["sources"], codes=d.get("codes") or {}, mesh=d.get("mesh"), excluded=d.get("excluded") or []))
        keys |= {e["key"] for e in d.get("excluded") or []}
    kb = KnowledgeBase(diseases, data["symptom_cui"], symptom_keys=keys, lexicon=data.get("lexicon"),
                       source=f"KB v{data.get('version', 2)}: MedlinePlus + HPO + Wikidata + Columbia DSKB; MeSH/ICD-coded")
    kb.symptom_mesh = data.get("symptom_mesh") or {}
    return kb


# Load the original Columbia KB.
def load_columbia() -> KnowledgeBase:
    data = json.loads(fetch().read_text(encoding="utf-8"))
    diseases, symptom_cui = [], {}
    for d in data["diseases"]:
        if d["key"] in NON_DISEASES:
            continue
        syms = [(s, c) for s, c in d["symptoms"] if s not in NON_SYMPTOMS]
        for s, c in syms:
            symptom_cui[s] = c
        label = PRETTY.get(d["key"], d["key"])
        diseases.append(KBDisease(d["key"], label, d["cuis"], d["names"], d["count"], syms))
    return KnowledgeBase(diseases, symptom_cui)
