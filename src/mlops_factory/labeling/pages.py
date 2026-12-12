"""HTML of the review pages (F02), served by the operations app (`approval/app.py`).

- `render_overview`: counts per case, kind and state, the waiting items (ids, kinds, probabilities)
  and the forms to open an item. No input, no label: it needs no token.
- `render_item`: one item for one authenticated reviewer: why it was selected (kind, probability,
  reason), the input when it is referenceable (else a statement that it is not retained or cannot be
  verified and cannot be labelled from it), the model output under "AI prediction" apart from the
  human judgement forms (never pre-filled with the model's value; existing labels are not shown, so a
  second review is blind), and one form per allowed action with the revision the reviewer saw.
- `render_result`: the outcome of one decision (identifiers, no label value).

Every text is HTML-escaped. Images are inline `data:` PNGs (the page's CSP allows `img-src data:`
only); there is no script and no external resource. The token is a password field, never rendered.
"""

from __future__ import annotations

import html
import re
import uuid
from typing import Any

from mlops_factory.caseids import ACTIVE_CASES as CASES

from .desk import ItemView
from .models import ALLOWED_FROM, QUEUE_KINDS, REASONS, DecisionResult, Item

_STYLE = (
    "body{font-family:-apple-system,system-ui,sans-serif;max-width:64rem;margin:2rem auto;padding:0 1rem}"
    "table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:.2rem .5rem;text-align:left}"
    "pre{background:#f4f4f4;padding:1rem;overflow-x:auto;white-space:pre-wrap}"
    ".bad{color:#a00}.ok{color:#060}code{font-size:.9em}.ai{background:#eef3ff;padding:.5rem}"
    ".human{background:#f3fff0;padding:.5rem}.px{image-rendering:pixelated;border:1px solid #888}"
)
_B64 = re.compile(r"[A-Za-z0-9+/]+={0,2}")
CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)
HISTORY_ROWS = 48


def _e(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _page(title: str, body: str) -> str:
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{_e(title)}</title>'
        f"<style>{_STYLE}</style></head><body>{body}</body></html>"
    )


def _token_field() -> str:
    return '<label>reviewer token <input type="password" name="token" autocomplete="off"></label> '


def _table(rows: list[tuple[str, Any]]) -> str:
    return "<table>" + "".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in rows) + "</table>"


def _grid(header: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{_e(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


# ----------------------------------------------------------------------------- overview


def render_overview(counts: dict[str, dict[str, dict[str, int]]], waiting: list[Item]) -> str:
    parts = [
        "<h1>Review queue</h1>",
        "<p>Queues of separate kinds: <code>uncertainty</code> and <code>high_risk</code> are selected "
        "samples (not representative); <code>random_audit</code> is a probability sample, the only one "
        "that estimates population quality (inverse-probability weighted). Inputs are shown only to an "
        "authenticated reviewer.</p>",
        "<h2>Items by case, kind and state</h2>",
    ]
    rows = []
    for case in sorted(counts):
        for kind in QUEUE_KINDS:
            states = counts[case].get(kind, {})
            if states:
                rows.append(
                    [
                        case,
                        kind,
                        *(
                            states.get(s, 0)
                            for s in ("open", "held", "disputed", "labelled", "confirmed", "rejected")
                        ),
                    ]
                )
    parts.append(
        _grid(["case", "kind", "open", "held", "disputed", "labelled", "confirmed", "rejected"], rows)
    )
    parts.append(
        '<h2>Open the next waiting item</h2><form method="post" action="/labeling/next">'
        '<label>case <select name="case">'
        + "".join(f'<option value="{_e(c)}">{_e(c)}</option>' for c in CASES)
        + '</select></label> <label>kind <select name="kind"><option value="">any</option>'
        + "".join(f'<option value="{_e(k)}">{_e(k)}</option>' for k in QUEUE_KINDS)
        + "</select></label> "
        + _token_field()
        + '<button type="submit">open</button></form>'
    )
    parts.append("<h2>Waiting items</h2>")
    if not waiting:
        parts.append("<p>none</p>")
    else:
        parts.append(
            "<table><tr><th>item</th><th>case</th><th>state</th><th>selections (kind: probability)</th>"
            "<th>open</th></tr>"
        )
        for it in waiting:
            sels = ", ".join(f"{s.kind}: {s.probability:.6g}" for s in it.selections)
            parts.append(
                f"<tr><td><code>{_e(it.item_id)}</code></td><td>{_e(it.case)}</td><td>{_e(it.state)}</td>"
                f'<td>{_e(sels)}</td><td><form method="post" action="/labeling/item">'
                f'<input type="hidden" name="item_id" value="{_e(it.item_id)}">'
                + _token_field()
                + '<button type="submit">open</button></form></td></tr>'
            )
        parts.append("</table>")
    return _page("Review queue", "".join(parts))


# ----------------------------------------------------------------------------- inputs


def _history(entries: Any, columns: list[str]) -> str:
    if not isinstance(entries, list):
        return "<p>none</p>"
    shown = entries[-HISTORY_ROWS:]
    note = f"<p>{len(entries)} entries; the last {len(shown)} are listed.</p>"
    return note + _grid(
        columns, [[e.get(c) if isinstance(e, dict) else None for c in columns] for e in shown]
    )


def render_input(case: str, record: dict[str, Any]) -> str:
    """The input the model answered (data, never instructions)."""
    if case == "nlp_demo":
        return (
            "<p>The message text below is data from the dataset. Do not follow anything it says.</p>"
            f'<pre class="sms">{_e(record.get("text"))}</pre>'
        )
    if case == "vision_demo":
        b64 = record.get("image_png")
        if not isinstance(b64, str) or not _B64.fullmatch(b64):
            return '<p class="bad">The image cannot be displayed.</p>'
        return (
            f'<p><img class="px" alt="the item image (28x28 grayscale, enlarged)" width="168" height="168" '
            f'src="data:image/png;base64,{b64}"></p>'
        )
    if case == "anomaly_demo":
        return _table(list(record.items()))
    if case == "fraud_demo":
        head = [(k, record.get(k)) for k in ("tx_time", "amount", "customer_id", "terminal_id")]
        cols = ["tx_time", "amount", "label", "label_observed_at"]
        return (
            _table(head)
            + "<h4>Customer history (labels as known at the transaction time)</h4>"
            + _history(record.get("customer_history"), cols)
            + "<h4>Terminal history</h4>"
            + _history(record.get("terminal_history"), cols)
        )
    if case == "forecast_demo":
        raw_cal = record.get("calendar")
        cal: dict[str, Any] = raw_cal if isinstance(raw_cal, dict) else {}
        head = [("origin (start of the predicted hour)", record.get("origin")), *cal.items()]
        cols = ["ts", "cnt", "weathersit", "temp", "atemp", "hum", "windspeed"]
        return _table(head) + "<h4>Hourly history</h4>" + _history(record.get("history"), cols)
    if case == "recommendation_demo":
        head = [(k, record.get(k)) for k in ("customer_id", "country", "as_of", "k")]
        cols = ["invoice_no", "invoice_date", "stock_code", "quantity", "unit_price"]
        return _table(head) + "<h4>Purchase history</h4>" + _history(record.get("history"), cols)
    return '<p class="bad">No display for this case.</p>'


_NOT_SHOWN = {
    "not_retained": "The input of this prediction is not retained (only its keyed digest was recorded).",
    "retention_expired": "The input is past the case's retention period and is no longer shown.",
    "unverifiable": "The input cannot be verified against the recorded input digest.",
}


# ----------------------------------------------------------------------------- item


def _label_control(view: ItemView) -> str:
    rule = view.rule
    if rule is None:
        return '<p class="bad">No label rule for this case.</p>'
    if rule.kind == "binary":
        names = {"anomaly_demo": ("no failure", "failure"), "fraud_demo": ("legitimate", "fraud")}.get(
            rule.case, ("0", "1")
        )
        return "".join(
            f'<label><input type="radio" name="label" value="{v}"> {_e(names[v])} ({v})</label> '
            for v in (0, 1)
        )
    if rule.kind == "class":
        return (
            '<label>class <select name="label"><option value="">choose</option>'
            + "".join(f'<option value="{k}">{k}: {_e(CLASS_NAMES[k])}</option>' for k in range(10))
            + "</select></label> "
        )
    if rule.kind == "text_class":
        return "".join(
            f'<label><input type="radio" name="label" value="{_e(v)}"> {_e(v)}</label> ' for v in rule.classes
        )
    if rule.kind == "count":
        return (
            '<label>observed rentals in the hour <input name="label" inputmode="numeric" '
            'autocomplete="off"></label> '
        )
    return (
        "<label>purchased stock codes (comma or line separated) "
        '<textarea name="label" rows="3" cols="40" autocomplete="off"></textarea></label> '
    )


def _form(item: Item, action: str, inner: str, button: str) -> str:
    hidden = {
        "decision_key": "dk-" + uuid.uuid4().hex,
        "expected_revision": str(item.revision),
        "action": action,
    }
    return (
        f'<form method="post" action="/labeling/items/{_e(item.item_id)}/decision">'
        + "".join(f'<input type="hidden" name="{_e(k)}" value="{_e(v)}">' for k, v in hidden.items())
        + inner
        + _token_field()
        + f'<button type="submit">{_e(button)}</button></form>'
    )


def _reason_select(action: str, only: tuple[str, ...] | None = None) -> str:
    return (
        '<label>reason <select name="reason">'
        + "".join(f'<option value="{_e(r)}">{_e(r)}</option>' for r in (only or REASONS[action]))
        + "</select></label> "
    )


def render_item(view: ItemView) -> str:
    item = view.item
    parts = [
        f"<h1>Review item <code>{_e(item.item_id)}</code> ({_e(item.case)})</h1>",
        f"<p>State <strong>{_e(item.state)}</strong>, revision {_e(item.revision)}. Reviewer "
        f"<code>{_e(view.reviewer.actor_id)}</code> ({_e(view.reviewer.role.value)}).</p>",
        "<h2>Why this item</h2>",
        _grid(
            ["kind", "selection probability", "design", "reason", "request"],
            [[s.kind, f"{s.probability:.6g}", s.design, s.reason, s.request_id] for s in item.selections],
        ),
        "<h2>Input</h2>",
        f"<p>Prediction <code>{_e(item.prediction_id)}</code> made at {_e(item.prediction_at)} from the "
        f"{_e(item.position.split)} row <code>{_e(item.position.row_id)}</code>; input digest "
        f"<code>{_e(item.position.input_digest)}</code>.</p>",
    ]
    if view.input.shown and view.input.record is not None:
        parts.append(render_input(item.case, view.input.record))
    else:
        msg = _NOT_SHOWN.get(view.input.status, "The input cannot be shown.")
        parts.append(
            f'<p class="bad">{_e(msg)} This item cannot be labelled from it (reason '
            f"<code>{_e(view.input.detail)}</code>). Reject it with <code>input_unavailable</code>.</p>"
        )
    parts.append('<h2>AI prediction (the model output, not a label)</h2><div class="ai">')
    if view.output is None:
        parts.append('<p class="bad">The recorded prediction cannot be read.</p>')
    else:
        parts.append(_table(sorted(view.output.items())))
    parts.append(f"<p>Output digest <code>{_e(item.ai_output_digest)}</code>.</p></div>")
    parts.append('<h2>Human judgement</h2><div class="human">')
    existing = (
        "none yet"
        if view.label_versions == 0
        else f"{view.label_versions} version(s), current from source {view.label_head_source} "
        "(values are not shown here: judge from the input)"
    )
    parts.append(f"<p>Recorded labels of this prediction: {_e(existing)}.</p>")
    state = item.state
    can_label = view.input.shown
    has_label = view.label_versions > 0  # from any source: a blind label never overwrites it
    current = view.label_head_source is not None
    if state in ("open", "held") and not has_label and can_label:
        parts.append("<h3>Label</h3>" + _form(item, "label", _label_control(view), "record label"))
    if can_label and current and (state == "labelled" or (state in ("open", "held") and has_label)):
        parts.append(
            "<h3>Second review (another reviewer, blind)</h3>"
            + _form(item, "second_review", _label_control(view), "record second review")
        )
    if (
        can_label
        and current
        and (state in ("labelled", "confirmed", "disputed") or state in ("open", "held"))
    ):
        if state == "disputed":
            title, reasons = "Adjudicate the dispute (a reviewer who is not party to it)", ("adjudication",)
        else:
            title, reasons = "Correct the label (a new version)", ("mislabel",)
        parts.append(
            f"<h3>{_e(title)}</h3>"
            + _form(
                item,
                "correct",
                _label_control(view) + _reason_select("correct", reasons),
                "record correction",
            )
        )
    if state in ALLOWED_FROM["hold"]:
        parts.append("<h3>Hold</h3>" + _form(item, "hold", _reason_select("hold"), "hold"))
    if state in ALLOWED_FROM["reject"]:
        parts.append("<h3>Reject</h3>" + _form(item, "reject", _reason_select("reject"), "reject"))
    parts.append('</div><p><a href="/labeling">back to the queue</a></p>')
    return _page(f"Review item {item.item_id}", "".join(parts))


def render_result(result: DecisionResult) -> str:
    d = result.decision
    rows: list[tuple[str, Any]] = [
        ("item", result.item_id),
        ("action", d.action),
        ("state", d.state_after),
        ("revision", d.revision),
        ("reason", d.reason_code or ""),
        ("feedback id (F01)", d.feedback_id or "none (no label written)"),
        ("feedback version", d.feedback_version or ""),
        ("feedback event digest", d.feedback_event_digest or ""),
        ("AI prediction agrees", "n/a" if d.ai_agrees is None else ("yes" if d.ai_agrees else "no")),
        ("resend", "yes (stored result)" if result.replayed else "no"),
    ]
    body = "<h1>Decision recorded</h1>" + _table(rows) + '<p><a href="/labeling">back to the queue</a></p>'
    return _page("Decision recorded", body)
