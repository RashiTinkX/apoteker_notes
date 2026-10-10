# Purpose: Data records passed between stages: Utterance, Finding, EvidencePath, Hypothesis, Case.

from __future__ import annotations

from dataclasses import asdict, dataclass, field


# One recognised word with its timestamps.
@dataclass
class Word:
    text: str
    start: float
    end: float


# One speaker turn of the conversation.
@dataclass
class Utterance:
    id: str
    speaker: str
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


# A verbatim quote inside one utterance.
@dataclass
class Span:
    utt_id: str
    quote: str
    char_start: int
    char_end: int
    match_score: float


# A clinical finding with its assertion, evidence spans and KB link.
@dataclass
class Finding:
    id: str
    concept: str
    assertion: str
    category: str
    qualifier: str = ""
    evidence: list[Span] = field(default_factory=list)
    kb_symptom: str | None = None
    kb_cui: str | None = None
    link_method: str | None = None
    link_score: float = 0.0
    entailment: str = "unchecked"


# LLM output that failed a verification check, kept for auditing.
@dataclass
class RejectedItem:
    stage: str
    reason: str
    payload: dict


# Finding -> KB symptom (or literature) -> disease link with its sources.
@dataclass
class EvidencePath:
    id: str
    finding_id: str
    kb_symptom: str
    disease: str
    weight: float
    rank: int
    n_symptoms: int
    polarity: str
    sources: list[str] = field(default_factory=list)
    kb_evidence: str = ""
    kb_url: str = ""
    literature: dict | None = None


# A timing or disfluency marker computed from speech.
@dataclass
class SpeechMarker:
    id: str
    speaker: str
    name: str
    value: float
    unit: str
    flagged: bool
    indicator: str | None
    related_diseases: list[str]
    evidence_utts: list[str]
    note: str


# A ranked disease hypothesis with its verified evidence.
@dataclass
class Hypothesis:
    disease: str
    label: str
    in_kb: bool
    rank: int
    confidence: str
    kg_score: float
    supporting: list[str] = field(default_factory=list)
    contradicting: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    rationale: str = ""
    not_yet_elicited: list[str] = field(default_factory=list)
    to_check: list[str] = field(default_factory=list)
    codes: dict = field(default_factory=dict)
    support: str = "none"


# Everything produced for one consultation.
@dataclass
class Case:
    case_id: str
    source: str
    utterances: list[Utterance] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    paths: list[EvidencePath] = field(default_factory=list)
    hypotheses: list[Hypothesis] = field(default_factory=list)
    kg_ranking: list[Hypothesis] = field(default_factory=list)
    llm_ranking: list[Hypothesis] = field(default_factory=list)
    reranked: list[Hypothesis] = field(default_factory=list)
    markers: list[SpeechMarker] = field(default_factory=list)
    next_questions: list[dict] = field(default_factory=list)
    rare_candidates: list[dict] = field(default_factory=list)
    rejected: list[RejectedItem] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def utt(self, uid: str) -> Utterance | None:
        return next((u for u in self.utterances if u.id == uid), None)

    def finding(self, fid: str) -> Finding | None:
        return next((f for f in self.findings if f.id == fid), None)

    def to_dict(self) -> dict:
        return asdict(self)


# Rebuild a Case from saved JSON.
def case_from_dict(d: dict) -> Case:
    def build(cls, x):
        return cls(**x)
    utts = [Utterance(**{**u, "words": [Word(**w) for w in u.get("words", [])]}) for u in d["utterances"]]
    findings = [Finding(**{**f, "evidence": [Span(**s) for s in f["evidence"]]}) for f in d["findings"]]
    hyps = lambda key: [build(Hypothesis, h) for h in d.get(key, [])]
    return Case(
        case_id=d["case_id"], source=d["source"], utterances=utts, findings=findings,
        paths=[build(EvidencePath, p) for p in d.get("paths", [])],
        hypotheses=hyps("hypotheses"), kg_ranking=hyps("kg_ranking"), llm_ranking=hyps("llm_ranking"),
        reranked=hyps("reranked"),
        markers=[build(SpeechMarker, m) for m in d.get("markers", [])],
        next_questions=d.get("next_questions", []), rare_candidates=d.get("rare_candidates", []),
        rejected=[build(RejectedItem, r) for r in d.get("rejected", [])], meta=d.get("meta", {}))
