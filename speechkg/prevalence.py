# Purpose: Experimental primary-care prevalence prior from literature counts. Tested on held-out cases
# and rejected; kept for reproducibility.

from __future__ import annotations

import re

from . import literature as lit
from . import mesh as mesh_mod
from .kb import KnowledgeBase

PRIMARY_CARE = ('(MESH:"Primary Health Care" OR MESH:"General Practice" OR MESH:"Family Practice" '
                'OR MESH:"General Practitioners")')
REF = 0.045
LOW, HIGH = 0.8, 1.25
MIN_PAPERS = 20


# Share of a disease's MEDLINE papers indexed with primary-care headings.
def primary_care_share(heading: str) -> float | None:
    try:
        n_all = lit.count(f'MESH:"{heading}" AND SRC:MED')
        if n_all < MIN_PAPERS:
            return None
        return lit.count(f'MESH:"{heading}" AND {PRIMARY_CARE} AND SRC:MED') / n_all
    except lit.LiteratureUnavailable:
        return None


# Capped base-rate multiplier per hypothesis from the primary-care share (tested, not adopted).
class PriorWeights:
    def __init__(self, kb: KnowledgeBase, alpha: float = 0.3):
        self.kb, self.alpha, self.m = kb, alpha, mesh_mod.get()
        self._cache: dict[str, float] = {}

    # MeSH heading used to look up a hypothesis.
    def heading(self, h) -> str | None:
        d = self.kb.diseases.get(h.disease) if h.in_kb else None
        if d and d.mesh:
            return d.mesh["heading"]
        base = re.sub(r"\(.*?\)", " ", h.label)
        for part in [base] + re.split(r"/|,|;| or ", base):
            hit = self.m.lookup(part.strip(), "disease")
            if hit:
                return hit["heading"]
        return None

    def __call__(self, h) -> float:
        head = self.heading(h)
        if not head:
            return 1.0
        if head not in self._cache:
            share = primary_care_share(head)
            self._cache[head] = 1.0 if share is None else \
                min(HIGH, max(LOW, (max(share, 1e-4) / REF) ** self.alpha))
        return self._cache[head]
