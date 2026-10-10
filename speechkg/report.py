# Purpose: Writes the stand-alone HTML evidence report for one consultation.

from __future__ import annotations

import json
from html import escape
from pathlib import Path

from .kb import KnowledgeBase
from .reason import KNOWN_CONDITION
from .schema import Case


# Format seconds as mm:ss.
def _ts(sec: float) -> str:
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


# HTML for the literature evidence of one KB edge.
def _lit_html(lit: dict | None) -> str:
    if not lit:
        return ""
    a = lit.get("association")
    head = (f'MEDLINE: {a["n_ab"]:,} papers co-indexed <i>{escape(lit["disease_mesh"])}</i> + '
            f'<i>{escape(lit["symptom_mesh"])}</i> (×{round(a["lift"]):,} over chance, NPMI {a["npmi"]})'
            if a else "Literature searched by text")
    papers = "".join(
        f'<div>[{escape(p["design"])}{" · possible contrary" if p["stance"] == "contrary" else ""}] '
        f'{escape(p["journal"])} {p["year"]} · <a href="{escape(p["url"])}" target="_blank" rel="noopener">'
        f'PMID {escape(p["pmid"])}</a>: “{escape(p["sentence"][:220])}”</div>' for p in lit.get("papers", []))
    return f'<div class="kbcite lit">{head}{papers}</div>'


# HTML line with a disease's international codes.
def _codes_html(codes: dict) -> str:
    if not codes:
        return ""
    return '<div class="kbcite">' + " · ".join(f"{escape(k)} {escape(', '.join(v[:2]))}" for k, v in codes.items()) + "</div>"


# Highlight evidence spans inside an utterance.
def _highlight(text: str, spans: list[tuple[int, int, str, str]]) -> str:
    out, pos = [], 0
    for a, b, fid, assertion in sorted(spans):
        if a < pos:
            continue
        out.append(escape(text[pos:a]))
        out.append(f'<mark class="{assertion}" data-f="{fid}" title="{fid}">{escape(text[a:b])}</mark>')
        pos = b
    out.append(escape(text[pos:]))
    return "".join(out)


# Render the stand-alone HTML evidence report for a case.
def render(case: Case, kb: KnowledgeBase, graph_json: dict) -> str:
    paths = {p.id: p for p in case.paths}
    spans_by_utt: dict[str, list] = {}
    for f in case.findings:
        for s in f.evidence:
            spans_by_utt.setdefault(s.utt_id, []).append((s.char_start, s.char_end, f.id, f.assertion))

    def ev_line(fid: str, polarity: str) -> str:
        f = case.finding(fid)
        s = f.evidence[0]
        u = case.utt(s.utt_id)
        kgs = [paths[pid] for pid in hyp_paths if paths[pid].finding_id == fid]
        chain = ""
        for p in kgs[:1]:
            if p.kb_symptom == KNOWN_CONDITION:
                chain = '<span class="chain">reported known condition</span>'
            else:
                src = " + ".join(p.sources) or "KB"
                cite = (f'<div class="kbcite">KB edge ({escape(src)}): “{escape(p.kb_evidence[:220])}”'
                        + (f' <a href="{escape(p.kb_url)}" target="_blank" rel="noopener">source</a>' if p.kb_url else "")
                        + '</div>') if p.kb_evidence else ""
                chain = (f'<span class="chain">→ {escape(kb.label(p.kb_symptom))} '
                         f'<small>(w={p.weight}, {escape(src)})</small></span>{cite}'
                         + (_lit_html(p.literature) if polarity == "for" else ""))
        more = f' <small class="muted">+{len(f.evidence) - 1} more</small>' if len(f.evidence) > 1 else ""
        return (f'<li class="{polarity}"><button class="jump" data-u="{s.utt_id}">{s.utt_id} · {_ts(u.start)}'
                f' · {escape(u.speaker)}</button> <b>{escape(f.concept)}</b>'
                f'{" <em>(denied)</em>" if f.assertion == "absent" else ""}{" <em>(uncertain)</em>" if f.assertion == "possible" else ""}'
                f' {chain}<div class="quote">“{escape(s.quote)}”{more}</div></li>')

    cards = []
    if case.next_questions:
        cards.append('<article class="hyp"><header><h3>Ask next</h3><span class="badge">ranked by expected '
                     'information gain</span></header><ol>' + "".join(
                         f'<li><b>{escape(q["label"])}?</b> <small>gain {q["info_gain"]} bits; if yes favours '
                         f'{escape(q["if_yes_favours"])}</small></li>' for q in case.next_questions) + "</ol></article>")
    rare_html = ""
    if case.rare_candidates:
        rare_html = ('<article class="hyp"><header><h3>Rare diseases to consider</h3><span class="badge">phenotype '
                     'screening (HPO + Orphanet), not part of the ranking</span></header>' + "".join(
            f'<p><b>{escape(x["label"])}</b> <small>prevalence {escape(x["prevalence"].get("class", "unknown"))}</small>'
            f'{_codes_html(x["codes"])}</p><ul class="ev">' + "".join(
                f'<li class="for"><b>{escape(e["finding"])}</b> → {escape(e["phenotype"])}'
                f'<div class="kbcite">{escape(e["hpo"][:160])}</div></li>' for e in x["evidence"][:5]) + "</ul>"
            for x in case.rare_candidates) + "</article>")
    for h in case.hypotheses:
        hyp_paths = h.paths
        sup = "".join(ev_line(fid, "for") for fid in h.supporting)
        con = "".join(ev_line(fid, "against") for fid in h.contradicting)
        badge = {"kg": '<span class="badge kb">KG-supported</span>',
                 "literature": '<span class="badge kb">literature-supported (Europe PMC)</span>'}.get(
                     h.support, '<span class="badge nokb">speech evidence only</span>')
        markers = [m for m in case.markers
                   if m.flagged and h.disease in {kb.find_disease(x) or x for x in m.related_diseases}]
        mk = "".join(f'<li class="marker">speech marker <b>{escape(m.name)}</b> = {m.value} {escape(m.unit)} → {escape(m.indicator or "")} <small>(exploratory)</small></li>' for m in markers)
        cards.append(f"""
<article class="hyp">
  <header><span class="rank">#{h.rank}</span><h3>{escape(h.label)}</h3>
    <span class="badge conf-{h.confidence}">{escape(h.confidence)} confidence</span>{badge}
    {f'<span class="score">KG score {h.kg_score}</span>' if h.kg_score else ''}</header>
  {_codes_html(h.codes)}
  <h4>Supporting speech evidence ({len(h.supporting)})</h4><ul class="ev">{sup}{mk}</ul>
  {f'<h4>Against ({len(h.contradicting)})</h4><ul class="ev">{con}</ul>' if con else ''}
  {f'<p class="rationale"><span class="tag">LLM rationale · unverified prose</span> {escape(h.rationale)}</p>' if h.rationale else ''}
  {f'<p class="gap"><b>Not yet elicited</b> (top KB symptoms never discussed): {escape(", ".join(h.not_yet_elicited))}</p>' if h.not_yet_elicited else ''}
  {f'<p class="gap"><b>Suggested checks:</b> {escape("; ".join(h.to_check))}</p>' if h.to_check else ''}
</article>""")

    transcript = "".join(
        f'<div class="utt {escape(u.speaker)}" id="{u.id}"><span class="meta">{u.id} · {_ts(u.start)} · {escape(u.speaker)}</span>'
        f'<span class="txt">{_highlight(u.text, spans_by_utt.get(u.id, []))}</span></div>'
        for u in case.utterances)

    marker_rows = "".join(
        f'<tr class="{"flag" if m.flagged else ""}"><td>{escape(m.name)}</td><td>{m.value} {escape(m.unit)}</td>'
        f'<td>{escape(m.indicator or "within heuristic range")}</td>'
        f'<td>{" ".join(f"<button class=jump data-u={u}>{u}</button>" for u in m.evidence_utts)}</td>'
        f'<td class="muted">{escape(m.note)}</td></tr>' for m in case.markers)

    findings_rows = "".join(
        f'<tr><td>{f.id}</td><td>{escape(f.concept)}</td><td class="{f.assertion}">{f.assertion}</td><td>{escape(f.category)}</td>'
        f'<td>{escape(kb.label(f.kb_symptom)) + f" <small>({f.link_method})</small>" if f.kb_symptom else "<span class=muted>—</span>"}</td>'
        f'<td>{" ".join(f"<button class=jump data-u={s.utt_id}>{s.utt_id}</button>" for s in f.evidence)}</td></tr>'
        for f in case.findings)

    rejected_rows = "".join(
        f'<tr><td>{escape(r.stage)}</td><td>{escape(r.reason)}</td><td class="muted">{escape(json.dumps(r.payload)[:160])}</td></tr>'
        for r in case.rejected)

    m = case.meta
    return TEMPLATE.format(
        title=escape(case.case_id), source=escape(case.source), llm=escape(m.get("llm", "")),
        n_utt=len(case.utterances), n_find=len(case.findings), n_rej=len(case.rejected),
        grounding=m.get("grounding_rate", 0), cards=("".join(cards) or "<p>No hypothesis survived verification.</p>") + rare_html,
        transcript=transcript, marker_rows=marker_rows or '<tr><td colspan="5" class="muted">not enough speech</td></tr>',
        findings_rows=findings_rows, rejected_rows=rejected_rows or '<tr><td colspan="3" class="muted">none</td></tr>',
        graph=json.dumps(graph_json, default=str).replace("</", "<\\/"), kb=escape(kb.source),
    )


# Write report.html for a case.
def save(case: Case, kb: KnowledgeBase, graph_json: dict, out_dir: Path) -> Path:
    p = out_dir / "report.html"
    p.write_text(render(case, kb, graph_json), encoding="utf-8")
    return p


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evidence Report {title}</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
:root{{--bg:#ffffff;--panel:#ffffff;--ink:#0a0a0a;--muted:#4b5563;--line:#d5dbe3;--accent:#14213d;
--for:#1e5631;--against:#0a0a0a;--possible:#14213d;--mark-p:#d8ece0;--mark-a:#e4e7eb;--mark-q:#dbe2ef}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#000000;--panel:#0a0d14;--ink:#ffffff;--muted:#aab2bf;
--line:#222a36;--accent:#8eaee0;--for:#6cc493;--against:#ffffff;--possible:#8eaee0;--mark-p:#12301f;--mark-a:#1f2630;--mark-q:#16233b}}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}}
header.top{{padding:20px 16px 8px;max-width:1400px;margin:auto}} h1{{margin:0;font-size:22px}}
.sub{{color:var(--muted);font-size:13px}} .warn{{background:var(--mark-q);padding:8px 12px;border-radius:6px;font-size:13px;margin-top:10px}}
main{{max-width:1400px;margin:auto;padding:8px 16px 40px;display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:20px}}
@media (max-width:900px){{main{{grid-template-columns:1fr}}}}
section{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:16px}}
h2{{font-size:16px;margin:0 0 10px}} h3{{margin:0;font-size:17px;display:inline}} h4{{margin:12px 0 4px;font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
.hyp{{border:1px solid var(--line);border-radius:8px;padding:12px;margin-bottom:12px}} .hyp header{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
.rank{{font-weight:700;color:var(--accent)}} .badge{{font-size:12px;padding:1px 8px;border-radius:99px;border:1px solid var(--line)}}
.conf-high{{color:var(--for)}} .conf-medium{{color:var(--possible)}} .conf-low,.conf-kg{{color:var(--muted)}} .nokb{{color:var(--against)}}
.score{{font-size:12px;color:var(--muted);margin-left:auto}}
ul.ev{{list-style:none;padding:0;margin:0}} ul.ev li{{padding:6px 0 6px 10px;border-left:3px solid var(--line);margin:4px 0}}
li.for{{border-color:var(--for)!important}} li.against{{border-color:var(--against)!important;border-left-style:dashed}} li.marker{{border-color:var(--possible)!important;font-size:13px}}
.quote{{color:var(--muted);font-style:italic;font-size:14px}} .kbcite{{font-size:12px;color:var(--muted);margin-top:2px}} .kbcite a{{color:var(--accent)}} .chain{{font-size:13px;color:var(--accent)}}
.rationale{{font-size:14px;margin:10px 0 0}} .tag{{font-size:11px;background:var(--bg);border:1px solid var(--line);padding:0 6px;border-radius:4px;color:var(--muted)}}
.gap{{font-size:13px;margin:6px 0 0;color:var(--muted)}}
button.jump{{font:12px ui-monospace,monospace;background:var(--bg);color:var(--accent);border:1px solid var(--line);border-radius:4px;padding:0 5px;cursor:pointer}}
#transcript{{max-height:80vh;overflow:auto}} .utt{{padding:4px 6px;border-radius:4px;display:grid;grid-template-columns:150px 1fr;gap:8px}}
@media (max-width:600px){{.utt{{grid-template-columns:1fr}}}}
.utt .meta{{font:12px ui-monospace,monospace;color:var(--muted)}} .utt.patient .meta{{color:var(--accent)}}
.utt.flash{{outline:2px solid var(--accent)}}
mark{{border-radius:3px;padding:0 2px;color:inherit}} mark.present{{background:var(--mark-p)}} mark.absent{{background:var(--mark-a)}} mark.possible{{background:var(--mark-q)}}
table{{width:100%;border-collapse:collapse;font-size:13px}} td,th{{text-align:left;padding:4px 6px;border-bottom:1px solid var(--line);vertical-align:top}}
td.present{{color:var(--for)}} td.absent{{color:var(--against)}} td.possible{{color:var(--possible)}} tr.flag td{{background:var(--mark-q)}}
.muted{{color:var(--muted)}} #graph{{height:520px;border:1px solid var(--line);border-radius:8px}} .wide{{grid-column:1/-1}}
.scroll{{overflow-x:auto}}
</style></head><body>
<header class="top"><h1>Evidence report · {title}</h1>
<div class="sub">source: {source} · LLM: {llm} · {n_utt} utterances · {n_find} grounded findings · {n_rej} rejected LLM outputs · quote grounding rate {grounding}% · KB: {kb}</div>
<div class="warn">Research prototype. Hypotheses are decision support for a clinician, not diagnoses. Only items with a speech citation were kept; LLM rationale text is shown but is not itself evidence.</div>
</header>
<main>
<div>
 <section><h2>Disease hypotheses &amp; supporting evidence</h2>{cards}</section>
 <section><h2>Speech markers <small class="muted">(exploratory, uncalibrated thresholds)</small></h2><div class="scroll"><table>
 <tr><th>marker</th><th>value</th><th>indicator</th><th>evidence</th><th>note</th></tr>{marker_rows}</table></div></section>
</div>
<div><section><h2>Transcript</h2><div id="transcript">{transcript}</div></section></div>
<section class="wide"><h2>Knowledge graph</h2><div id="graph"></div></section>
<section class="wide"><h2>All grounded findings</h2><div class="scroll"><table><tr><th>id</th><th>concept</th><th>assertion</th><th>category</th><th>KB symptom</th><th>evidence</th></tr>{findings_rows}</table></div></section>
<section class="wide"><h2>Verification audit · rejected LLM outputs</h2><div class="scroll"><table><tr><th>stage</th><th>reason</th><th>payload</th></tr>{rejected_rows}</table></div></section>
</main>
<script>
document.addEventListener('click',e=>{{const b=e.target.closest('button.jump');if(!b)return;const el=document.getElementById(b.dataset.u);
if(!el)return;el.scrollIntoView({{behavior:'smooth',block:'center'}});el.classList.add('flash');setTimeout(()=>el.classList.remove('flash'),1600);}});
const G={graph};
const css=getComputedStyle(document.documentElement);const ink=css.getPropertyValue('--ink').trim();
const colors={{Encounter:'#888',Utterance:'#8aa4c0',Finding:'#5aa877',KBSymptom:'#c9a227',Disease:'#c4573f',Hypothesis:'#7a5cc4',SpeechMarker:'#d08a2e'}};
const shapes={{Utterance:'box',Finding:'ellipse',KBSymptom:'diamond',Disease:'star',Hypothesis:'hexagon',SpeechMarker:'triangle',Encounter:'dot'}};
if(window.vis){{
 const nodes=new vis.DataSet(G.nodes.map(n=>({{id:n.id,label:(n.label||n.id).slice(0,40),title:(n.text||n.label||'')+'',shape:shapes[n.type]||'dot',
   color:colors[n.type]||'#999',font:{{color:ink,size:12}},group:n.type}})));
 const edges=new vis.DataSet(G.links.map(l=>({{from:l.source,to:l.target,label:l.rel,arrows:'to',font:{{size:9,color:ink,strokeWidth:0}},
   color:{{color:l.rel==='contradictedBy'?'#b3412e':'#999'}},dashes:l.rel==='contradictedBy'}})));
 new vis.Network(document.getElementById('graph'),{{nodes,edges}},{{physics:{{solver:'forceAtlas2Based',stabilization:{{iterations:200}}}},interaction:{{hover:true}}}});
}} else {{document.getElementById('graph').textContent='Graph library could not load (offline). See graph.json / graph.ttl.';}}
</script></body></html>"""
