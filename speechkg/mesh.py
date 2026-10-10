# Purpose: Local index of the NLM MeSH vocabulary, used for synonyms, disease families and precise
# literature searches.

from __future__ import annotations

import gzip
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

from .kb import DATA_DIR, _singular, norm

XML_DIR = "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/"
SRC_DIR = DATA_DIR / "sources"
INDEX = DATA_DIR / "mesh_index.json.gz"

DISEASE_TREES = ("C", "F03")
SYMPTOM_TREES = ("C23", "F01", "G11", "C10.597", "C26")


# Locate or download the MeSH descriptor XML.
def _download_xml() -> Path:
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(SRC_DIR.glob("desc20*.gz"))
    if existing:
        return existing[-1]
    listing = requests.get(XML_DIR, timeout=60).text
    name = sorted(re.findall(r'href="(desc\d{4}\.gz)"', listing))[-1]
    path = SRC_DIR / name
    with requests.get(XML_DIR + name, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(path, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    return path


# Build a compact entry-term -> descriptor index from the MeSH XML.
def build() -> Path:
    terms: dict[str, str] = {}
    desc: dict[str, dict] = {}
    with gzip.open(_download_xml(), "rb") as fh:
        for _, el in ET.iterparse(fh, events=("end",)):
            if el.tag != "DescriptorRecord":
                continue
            ui = el.findtext("DescriptorUI")
            heading = el.findtext("DescriptorName/String")
            trees = [t.text for t in el.findall("TreeNumberList/TreeNumber")]
            desc[ui] = {"h": heading, "t": trees}
            for s in el.iterfind("ConceptList/Concept/TermList/Term/String"):
                n = norm(s.text)
                if n and (n not in terms or norm(heading) == n):
                    terms[n] = ui
            el.clear()
    with gzip.open(INDEX, "wt", encoding="utf-8") as fh:
        json.dump({"terms": terms, "desc": desc}, fh)
    return INDEX


# Local MeSH index for normalising disease and symptom names.
class MeSH:
    def __init__(self):
        if not INDEX.exists():
            build()
        with gzip.open(INDEX, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        self.terms: dict[str, str] = data["terms"]
        self.desc: dict[str, dict] = data["desc"]

    # MeSH descriptor for a name, optionally restricted to disease or symptom trees.
    def lookup(self, name: str, kind: str | None = None) -> dict | None:
        n = norm(name)
        if not n:
            return None
        toks = n.split()
        probes = [n, _singular(n), n + "s", n.replace("'s", "")]
        if len(toks) == 2:
            probes.append(f"{toks[1]} {toks[0]}")
        for p in probes:
            ui = self.terms.get(p)
            if not ui:
                continue
            d = self.desc[ui]
            if kind == "disease" and not any(t.startswith(DISEASE_TREES) for t in d["t"]):
                continue
            if kind == "symptom" and not any(t.startswith(SYMPTOM_TREES + DISEASE_TREES) for t in d["t"]):
                continue
            return {"ui": ui, "heading": d["h"], "trees": d["t"]}
        return None

    # Synonyms (entry terms) of a MeSH descriptor.
    def entry_terms(self, ui: str, limit: int = 12) -> list[str]:
        out = [t for t, u in self.terms.items() if u == ui]
        return sorted(out, key=len)[:limit]


_INSTANCE: MeSH | None = None


# Shared MeSH index instance.
def get() -> MeSH:
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = MeSH()
    return _INSTANCE


if __name__ == "__main__":
    print(build())
    m = get()
    for name in ["painful urination", "stomach flu", "Bell's palsy", "urinary tract infection",
                 "runny nose", "loss of appetite", "migraine", "pain abdominal", "hives", "earwax"]:
        print(f"{name:25s}", m.lookup(name))
