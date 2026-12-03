"""The static HTML dashboard (O01): one self-contained file, no external resource, no script.

- The page loads nothing: a Content-Security-Policy meta (`default-src 'none'`, inline style only, no
  script, no image, no form target, no base) and no `<script>`, `<link>`, `<img>`, `url(` or remote
  `href`. The only links are anchors inside the page (`#src-...`, `#sec-...`).
- Every text that comes from a record is HTML-escaped (`html.escape`, quotes too) after `safe_text`
  has replaced anything that is not an identifier by its digest.
- A value that is not measured is shown by its state label (`model.STATE_LABELS`: not measured, not
  arrived, immature, insufficient coverage, unknown, unavailable), never as a number. Simulated rows are
  in their own tables under a SIMULATED heading and every simulated value carries the badge; estimates
  carry the "estimated" badge.
- Operational errors (5xx, inference errors, timeouts) and model quality (labels, quality on mature
  cohorts, drift) are separate sections with separate family markers (`data-family`).
- The `native` guarantee scope is shown as a banner at the top of the page.
"""

from __future__ import annotations

import html
from collections.abc import Iterable
from typing import Any

from .model import (
    FAMILY,
    HEADINGS,
    SECTIONS,
    STATE_LABELS,
    Dashboard,
    Row,
    Source,
    Value,
    safe_note,
    safe_text,
)

CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src 'none'; script-src 'none'; font-src 'none'; "
    "connect-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
STYLE = """
body{font-family:system-ui,-apple-system,"Hiragino Sans",sans-serif;margin:1.5rem;
color:#1b1b1b;background:#fff}
h1{font-size:1.4rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:2px solid #444}h3{font-size:1rem}
table{border-collapse:collapse;margin:.5rem 0 1rem;font-size:.85rem}
th,td{border:1px solid #bbb;padding:.2rem .45rem;text-align:left;vertical-align:top}
th{background:#eee}
.banner{padding:.6rem .9rem;margin:.6rem 0;border-left:6px solid #555;background:#f4f4f4}
.banner.native{border-color:#8a5a00;background:#fff6e0}
.banner.simulated{border-color:#6a1b9a;background:#f6ecfb}
.family-operational h2{border-color:#b71c1c}.family-quality h2{border-color:#1565c0}
td.v.state-measured{font-variant-numeric:tabular-nums}
td.v:not(.state-measured){color:#555;font-style:italic;background:#f7f7f7}
.badge{display:inline-block;font-size:.7rem;padding:0 .3rem;margin-left:.3rem;border-radius:3px;
font-style:normal}
.badge.sim{background:#6a1b9a;color:#fff}.badge.est{background:#8a5a00;color:#fff}
.badge.err{background:#b71c1c;color:#fff}.badge.unk{background:#555;color:#fff}.badge.qual{background:#1565c0;color:#fff}
h3.prov-simulated,h3.prov-mixed,h3.prov-unknown{color:#6a1b9a}
code{font-size:.8rem;word-break:break-all}
"""


def e(text: object) -> str:
    return html.escape("" if text is None else str(text), quote=True)


def fmt(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(safe_text(value))


def _src_links(ids: Iterable[str]) -> str:
    return " ".join(f'<a href="#{e(i)}">{e(i)}</a>' for i in ids)


def _value_cell(v: Value, row_id: str, provenance: str) -> str:
    text = fmt(v.value) if v.state == "measured" else STATE_LABELS[v.state]
    badges = ""
    if v.simulated:
        badges += '<span class="badge sim">SIMULATED</span>'
    if v.estimated:
        badges += '<span class="badge est">推定 (estimated)</span>'
    return (
        f'<td class="v state-{e(v.state)}" data-row="{e(row_id)}" data-metric="{e(v.metric)}"'
        f' data-state="{e(v.state)}"'
        f' data-src="{e(" ".join(v.sources))}" data-simulated="{e(str(v.simulated).lower())}"'
        f' data-estimated="{e(str(v.estimated).lower())}">{e(text)}{badges}</td>'
    )


def _rows_table(section: str, rows: list[Row]) -> str:
    keys: list[str] = []
    for r in rows:
        for k, _v in r.labels:
            if k not in keys:
                keys.append(k)
    head = "".join(f"<th>{e(k)}</th>" for k in keys)
    out = [
        f'<table class="rows" data-section="{e(section)}"><thead><tr>{head}'
        "<th>metric</th><th>value / state</th><th>unit</th><th>n</th><th>note</th><th>sources</th>"
        "</tr></thead><tbody>"
    ]
    for r in rows:
        labels = dict(r.labels)
        lab = "".join(f"<td><code>{e(safe_text(labels.get(k)))}</code></td>" for k in keys)
        for v in r.values:
            out.append(
                f'<tr data-row="{e(r.id)}" data-provenance="{e(r.provenance)}"'
                f' data-family="{e(FAMILY[section])}">{lab}'
                f"<td>{e(v.metric)}</td>{_value_cell(v, r.id, r.provenance)}<td>{e(v.unit)}</td>"
                f"<td>{e('' if v.n is None else v.n)}</td><td>{e(safe_note(v.note) or '')}</td>"
                f"<td>{_src_links(v.sources)}</td></tr>"
            )
    out.append("</tbody></table>")
    return "".join(out)


def _section(d: Dashboard, name: str) -> str:
    rows = d.section(name)
    family = FAMILY[name]
    badge = {
        "operational": '<span class="badge err">運用エラー系</span>',
        "quality": '<span class="badge qual">品質系</span>',
    }
    parts = [
        f'<section id="sec-{e(name)}" class="family-{e(family)}" data-family="{e(family)}"'
        f' data-section="{e(name)}">',
        f"<h2>{e(HEADINGS[name])}{badge.get(family, '')}</h2>",
    ]
    if not rows:
        parts.append("<p>表示する記録はない。</p>")
    for prov, title in (
        ("live", "live"),
        ("simulated", "SIMULATED（再生・合成・注入。liveの数値に含めない）"),
        ("mixed", "MIXED（liveとsimulatedの予測が同じcohortに混在。どの品質にも含めない）"),
    ):
        mine = [r for r in rows if r.provenance == prov]
        if not mine:
            continue
        parts.append(f'<h3 class="prov-{e(prov)}" data-provenance="{e(prov)}">{e(title)}</h3>')
        parts.append(_rows_table(name, mine))
    parts.append("</section>")
    return "".join(parts)


def _trace(t: dict[str, Any]) -> str:
    pid = t.get("prediction_id")
    parts = [f'<article class="trace" data-prediction="{e(pid)}"><h3>prediction <code>{e(pid)}</code>']
    if t.get("provenance") == "simulated":
        parts.append('<span class="badge sim">SIMULATED</span>')
    parts.append(
        "</h3><table><thead><tr><th>link</th><th>state</th><th>fields</th><th>sources</th></tr></thead><tbody>"
    )
    for name, ln in t.get("links", {}).items():
        fields = {k: v for k, v in ln.items() if k not in ("state", "sources")}
        parts.append(
            f'<tr data-link="{e(name)}" data-state="{e(ln.get("state"))}"><td>{e(name)}</td>'
            f"<td>{e(ln.get('state'))}</td><td><code>{e(_flat(fields))}</code></td>"
            f"<td>{_src_links(ln.get('sources', []))}</td></tr>"
        )
    parts.append("</tbody></table></article>")
    return "".join(parts)


def _flat(value: Any) -> str:
    if isinstance(value, dict):
        return "; ".join(f"{k}={_flat(v)}" for k, v in value.items())
    if isinstance(value, list):
        return "[" + ", ".join(_flat(v) for v in value) + "]"
    return fmt(value) if value is not None else "-"


def _sources(sources: list[Source]) -> str:
    out = [
        '<section id="sec-sources"><h2>出所（各値の元のevent・manifest・file）</h2>'
        "<table><thead><tr><th>id</th><th>kind</th><th>table / path</th><th>where</th><th>seq</th>"
        "<th>rows</th><th>digest</th><th>present</th><th>note</th></tr></thead><tbody>"
    ]
    for s in sources:
        b = s.body()
        where = "; ".join(f"{k}={'' if v is None else v}" for k, v in b["where"].items())
        seq = "" if not b["seq"] else f"{b['seq'][0]}..{b['seq'][1]}"
        out.append(
            f'<tr id="{e(s.id)}" data-kind="{e(s.kind)}" data-present="{e(str(s.present).lower())}">'
            f"<td><code>{e(s.id)}</code></td><td>{e(s.kind)}</td>"
            f"<td><code>{e(safe_text(b['table'] or b['path'] or ''))}</code></td>"
            f"<td><code>{e(where)}</code></td>"
            f"<td>{e(seq)}</td><td>{e('' if b['rows'] is None else b['rows'])}</td>"
            f"<td><code>{e(b['digest'] or '')}</code></td><td>{e('yes' if s.present else 'NO')}</td>"
            f"<td>{e(safe_note(b['note']) or '')}</td></tr>"
        )
    out.append("</tbody></table></section>")
    return "".join(out)


def render_html(d: Dashboard) -> str:
    snap = d.snapshot
    g = d.guarantees
    legend = "".join(
        f"<li><b>{e(label)}</b> <code>{e(state)}</code></li>" for state, label in STATE_LABELS.items()
    )
    parts = [
        "<!DOCTYPE html>",
        '<html lang="ja"><head><meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{e(CSP)}">',
        '<meta name="referrer" content="no-referrer"><meta name="robots" content="noindex">',
        f"<title>MLOps Factory dashboard {e(safe_text(d.project))}</title>",
        f"<style>{STYLE}</style></head><body>",
        f"<h1>MLOps Factory 可観測性 dashboard <code>{e(safe_text(d.project))}</code></h1>",
        f"<p>as_of <code>{e(d.as_of)}</code> / 生成 <code>{e(d.generated_at)}</code> / 台帳のsnapshot "
        f"<code>{e(snap.get('path'))}</code>（{e(snap.get('method'))}、読取り {e(snap.get('read_ms'))} ms、"
        f"journal {e(snap.get('journal_mode'))}、migration {e(snap.get('migrations'))}）。"
        f"資源profile <code>{e(snap.get('profile'))}</code>（{e(snap.get('profile_source'))}）、"
        f"読み込む台帳の上限 {e(snap.get('max_ledger_bytes'))} bytes。"
        f"読めなかった理由：<code>{e(snap.get('problem') or '-')}</code></p>",
        f'<div class="banner native" id="guarantees" data-profile="{e(g.get("profile"))}">'
        f"<b>保証範囲（native）</b>：{e(g.get('scope'))} 評価のisolation："
        f"<code>{e(', '.join(g.get('evaluation_isolations') or []) or '-')}</code></div>",
        f'<div class="banner simulated">{e(g.get("simulated_rule"))}。{e(g.get("estimated_rule"))}。</div>',
    ]
    if d.replay_project:
        parts.append(
            '<div class="banner simulated" id="replay-project"><b>SIMULATED</b>：このprojectは再生用の複製'
            "（replay project）であり、すべての記録はsimulatedである。</div>"
        )
    parts.append(
        '<div class="banner" id="legend"><b>表示の状態</b>（計測値以外は数値を出さない）'
        f"<ul>{legend}</ul></div>"
    )
    nav = " | ".join(f'<a href="#sec-{e(s)}">{e(HEADINGS[s])}</a>' for s in SECTIONS)
    parts.append(f'<nav>{nav} | <a href="#sec-traces">相関</a> | <a href="#sec-sources">出所</a></nav>')
    for name in SECTIONS:
        parts.append(_section(d, name))
    parts.append('<section id="sec-traces"><h2>相関（予測IDから）</h2>')
    if not d.traces:
        parts.append("<p>指定された予測IDはない（<code>--trace PREDICTION_ID</code>）。</p>")
    parts.extend(_trace(t) for t in d.traces)
    parts.append("</section>")
    if d.problems:
        items = "".join(f"<li><code>{e(safe_note(p))}</code></li>" for p in d.problems)
        parts.append(f'<section id="sec-problems"><h2>集計の問題</h2><ul>{items}</ul></section>')
    parts.append(_sources(d.sources))
    parts.append("</body></html>")
    return "\n".join(parts)
