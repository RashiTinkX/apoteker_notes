# Purpose: Builds the patient's knowledge graph (utterances, findings, KB symptoms, papers, diseases,
# hypotheses) and exports it as JSON and as RDF/Turtle with PROV-O provenance.

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from .kb import KnowledgeBase
from .reason import KNOWN_CONDITION
from .schema import Case

SK = "https://w3id.org/speechkg/"
UMLS = "https://uts.nlm.nih.gov/uts/umls/concept/"


# Build the patient knowledge graph: utterances, findings, KB symptoms, papers, diseases, hypotheses.
def build_graph(case: Case, kb: KnowledgeBase) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    enc = f"enc:{case.case_id}"
    g.add_node(enc, type="Encounter", label=case.case_id)
    used_utts = {s.utt_id for f in case.findings for s in f.evidence}
    used_utts |= {u for m in case.markers for u in m.evidence_utts}
    for u in case.utterances:
        if u.id in used_utts:
            g.add_node(u.id, type="Utterance", label=f"{u.id} {u.speaker}", speaker=u.speaker,
                       start=u.start, end=u.end, text=u.text)
            g.add_edge(enc, u.id, rel="hasUtterance")
    for f in case.findings:
        g.add_node(f.id, type="Finding", label=f"{f.concept}" + (" (denied)" if f.assertion == "absent" else ""),
                   assertion=f.assertion, category=f.category,
                   text=f'{f.id} [{f.assertion}] "{f.evidence[0].quote}"' if f.evidence else f.concept)
        for s in f.evidence:
            g.add_edge(f.id, s.utt_id, rel="evidencedBy", quote=s.quote)
        if f.kb_symptom:
            sid = f"sym:{f.kb_symptom}"
            g.add_node(sid, type="KBSymptom", label=kb.label(f.kb_symptom), cui=f.kb_cui)
            g.add_edge(f.id, sid, rel="mapsTo", method=f.link_method)
    paths = {p.id: p for p in case.paths}
    hyp_diseases = {h.disease for h in case.hypotheses}
    for h in case.hypotheses:
        did = f"dis:{h.disease}"
        d = kb.diseases.get(h.disease) if h.in_kb else None
        g.add_node(did, type="Disease", label=h.label, in_kb=h.in_kb,
                   cui=d.cuis[0] if d and d.cuis else None,
                   medlineplus=(d.links.get("medlineplus") if d else None))
        hid = f"hyp:{h.rank}"
        g.add_node(hid, type="Hypothesis", label=f"#{h.rank} {h.label}", confidence=h.confidence)
        g.add_edge(hid, did, rel="about")
        for fid in h.supporting:
            g.add_edge(hid, fid, rel="supportedBy")
        for fid in h.contradicting:
            g.add_edge(hid, fid, rel="contradictedBy")
        for pid in h.paths:
            p = paths[pid]
            lit = p.literature or {}
            paper = next((x for x in lit.get("papers", []) if x.get("stance") == "supports"), None)
            if p.kb_symptom == KNOWN_CONDITION:
                g.add_edge(p.finding_id, did, rel="knownCondition")
                continue
            is_lit_path = any("literature path" in s for s in p.sources)
            if is_lit_path:
                src = p.finding_id
            else:
                src = f"sym:{p.kb_symptom}"
                g.add_edge(src, did, rel="associatedWith", weight=p.weight,
                           rank=p.rank, source="+".join(p.sources), evidence=p.kb_evidence)
            if paper:
                nid = f"pmid:{paper['pmid']}"
                g.add_node(nid, type="Paper", label=f"PMID {paper['pmid']}",
                           text=f"[{paper['design']}] {paper['journal']} {paper['year']}: {paper['sentence']}",
                           url=paper["url"])
                g.add_edge(src, nid, rel="literature" if is_lit_path else "citedIn")
                g.add_edge(nid, did, rel="evidenceFor")
    for m in case.markers:
        if not m.flagged:
            continue
        g.add_node(m.id, type="SpeechMarker", label=f"{m.name}={m.value}", indicator=m.indicator)
        for uid in m.evidence_utts:
            g.add_edge(m.id, uid, rel="evidencedBy")
        for dkey in m.related_diseases:
            key = kb.find_disease(dkey) or dkey
            if key in hyp_diseases:
                g.add_edge(m.id, f"dis:{key}", rel="mayIndicate")
    return g


def to_json(g: nx.MultiDiGraph) -> dict:
    return {
        "nodes": [{"id": n, **d} for n, d in g.nodes(data=True)],
        "links": [{"source": a, "target": b, **d} for a, b, d in g.edges(data=True)],
    }


# Export the case as RDF/Turtle with PROV-O provenance, codes and literature references.
def to_turtle(case: Case, kb: KnowledgeBase, path: Path) -> None:
    from rdflib import DCTERMS, RDF, RDFS, XSD, Graph, Literal, Namespace, URIRef

    sk, prov = Namespace(SK), Namespace("http://www.w3.org/ns/prov#")
    base = Namespace(f"{SK}case/{case.case_id}/")
    rdf = Graph()
    rdf.bind("sk", sk); rdf.bind("prov", prov); rdf.bind("umls", Namespace(UMLS))
    enc = base["encounter"]
    rdf.add((enc, RDF.type, sk.Encounter))
    for u in case.utterances:
        n = base[u.id]
        rdf.add((n, RDF.type, sk.Utterance)); rdf.add((enc, sk.hasUtterance, n))
        rdf.add((n, sk.speaker, Literal(u.speaker))); rdf.add((n, sk.text, Literal(u.text)))
        rdf.add((n, sk.start, Literal(u.start, datatype=XSD.decimal)))
        rdf.add((n, sk.end, Literal(u.end, datatype=XSD.decimal)))
    for f in case.findings:
        n = base[f.id]
        rdf.add((n, RDF.type, sk.Finding)); rdf.add((n, RDFS.label, Literal(f.concept)))
        rdf.add((n, sk.assertion, Literal(f.assertion))); rdf.add((n, sk.category, Literal(f.category)))
        for i, s in enumerate(f.evidence):
            sp = base[f"{f.id}_span{i}"]
            rdf.add((n, prov.wasDerivedFrom, base[s.utt_id]))
            rdf.add((n, sk.hasEvidence, sp)); rdf.add((sp, RDF.type, sk.EvidenceSpan))
            rdf.add((sp, sk.inUtterance, base[s.utt_id])); rdf.add((sp, sk.quote, Literal(s.quote)))
            rdf.add((sp, sk.charStart, Literal(s.char_start))); rdf.add((sp, sk.charEnd, Literal(s.char_end)))
        if f.kb_cui:
            rdf.add((n, sk.mapsTo, URIRef(UMLS + f.kb_cui)))
            rdf.add((URIRef(UMLS + f.kb_cui), RDFS.label, Literal(kb.label(f.kb_symptom))))
    for p in case.paths:
        n = base[p.id]
        rdf.add((n, RDF.type, sk.EvidencePath)); rdf.add((n, sk.fromFinding, base[p.finding_id]))
        rdf.add((n, sk.viaSymptom, Literal(p.kb_symptom))); rdf.add((n, sk.toDisease, Literal(p.disease)))
        rdf.add((n, sk.weight, Literal(p.weight))); rdf.add((n, sk.kbRank, Literal(p.rank)))
        rdf.add((n, sk.polarity, Literal(p.polarity)))
        for src in p.sources or [kb.source]:
            rdf.add((n, prov.hadPrimarySource, Literal(src)))
        if p.kb_evidence:
            rdf.add((n, sk.kbEvidence, Literal(p.kb_evidence)))
        if p.kb_url:
            rdf.add((n, prov.wasQuotedFrom, URIRef(p.kb_url)))
        lit = p.literature or {}
        if lit.get("association"):
            rdf.add((n, sk.medlineCoIndexed, Literal(lit["association"]["n_ab"])))
            rdf.add((n, sk.literatureNPMI, Literal(lit["association"]["npmi"])))
        for paper in lit.get("papers", []):
            ref = URIRef(paper["url"])
            rdf.add((n, DCTERMS.references, ref))
            rdf.add((ref, sk.studyDesign, Literal(paper["design"])))
            rdf.add((ref, sk.evidenceSentence, Literal(paper["sentence"])))
            rdf.add((ref, sk.stance, Literal(paper["stance"])))
    for h in case.hypotheses:
        n = base[f"hypothesis{h.rank}"]
        rdf.add((n, RDF.type, sk.DiseaseHypothesis)); rdf.add((n, RDFS.label, Literal(h.label)))
        rdf.add((n, sk.rank, Literal(h.rank))); rdf.add((n, sk.confidence, Literal(h.confidence)))
        rdf.add((n, sk.inKnowledgeBase, Literal(h.in_kb)))
        d = kb.diseases.get(h.disease) if h.in_kb else None
        if d and d.cuis:
            rdf.add((n, sk.about, URIRef(UMLS + d.cuis[0])))
        if d and d.links.get("medlineplus"):
            rdf.add((n, RDFS.seeAlso, URIRef(d.links["medlineplus"])))
        if d and d.links.get("wikidata"):
            rdf.add((n, sk.wikidata, URIRef("http://www.wikidata.org/entity/" + d.links["wikidata"])))
        for system, values in (h.codes or {}).items():
            for v in values:
                rdf.add((n, sk.code, Literal(f"{system}:{v}")))
        for fid in h.supporting:
            rdf.add((n, sk.supportedBy, base[fid])); rdf.add((n, prov.wasDerivedFrom, base[fid]))
        for fid in h.contradicting:
            rdf.add((n, sk.contradictedBy, base[fid]))
        for pid in h.paths:
            rdf.add((n, sk.usesPath, base[pid]))
        if h.rationale:
            rdf.add((n, sk.unverifiedRationale, Literal(h.rationale)))
    rdf.serialize(destination=str(path), format="turtle")


# Write graph.json and graph.ttl for a case.
def save(case: Case, kb: KnowledgeBase, out_dir: Path) -> nx.MultiDiGraph:
    g = build_graph(case, kb)
    (out_dir / "graph.json").write_text(json.dumps(to_json(g), indent=1, default=str), encoding="utf-8")
    to_turtle(case, kb, out_dir / "graph.ttl")
    return g
