"""Loopback review page and permit API (G03).

Pages (read-only, no token): `GET /` lists evaluation reports and permits, `GET /review?report=`
shows one review packet: the candidate, the evaluation verdict with aggregate metrics, slice
verdicts and reasons, the explanations (E03: every valid attached explanation report, bounded and in a
deterministic order, with the most severe status, including `unfaithful`, and every shortcut warning
across them first, or a "pending (not computed)" notice (the page shows the Japanese label, see below);
invalid and unchecked reports are listed by digest, never used; shown, never a permit condition; checked
outside the desk's lock first), the rollback target, anything that blocks a permit, and the Model Card.
Each rendering is audited as `review_presented` with the packet digest, which a permit request must name.
Every text is HTML-escaped.

Operations (operator token required): `POST /permits` (issue), `POST /permits/{id}/revoke`,
`POST /settings/{case}` (the standing settings). The token comes in `Authorization: Bearer`
(JSON body) or, from the page's forms, in a `token` form field. A missing or unknown token is 401,
an authenticated agent/service or a role the policy does not allow is 403. The token is never
rendered, echoed, logged or stored; error bodies carry only reasons the desk produced.

Feedback (F01, `feedback/intake.py`): `POST /feedback` takes one label (or a declared unobserved
label) for a recorded prediction as JSON with `Authorization: Bearer` (no form, no token field). The
roles the policy allows for `append_feedback` (service, reviewer, data owner) may submit; the
answer carries identifiers and the outcome only, never the label or a body value.

Review queue (F02, `labeling/`): `GET /labeling` (counts and waiting item ids, no token, no input),
`POST /labeling/next` and `POST /labeling/item` (a reviewer token in the form's `token` field, or
`Authorization: Bearer`; also `GET /labeling/items/{id}` with a Bearer token) show one item with its
input when it is referenceable, the AI prediction apart from the human judgement forms, and the
selection; `POST /labeling/items/{id}/decision` (form or JSON) labels, holds, rejects, second-reviews
or corrects it (compare-and-set on the revision); `GET /labeling/estimates/{case}` (aggregates only,
Bearer token of a human role that reads quality).
Only the `reviewer` role sees inputs; their pages are `no-store` with a CSP that allows inline `data:`
images and nothing else. Labels are written to F01 as feedback (source `review`).

Browser misuse: the Host must be 127.0.0.1/localhost (DNS rebinding); a state-changing request
whose `Origin` is not this app, or that a browser marks as cross-site, is refused (403); there is
no CORS and no cookie, so there is no ambient credential to forge (CSRF). Pages send a strict CSP,
`no-store` and `nosniff`. The app binds 127.0.0.1 only (`serve`). Loopback is not authentication:
every operation is authenticated and re-checked by the desk and the policy.
"""

from __future__ import annotations

import contextlib
import html
import threading
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, quote

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.telemetry import TelemetryConfig
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from mlops_factory.canonical import CanonicalError, is_digest, loads_strict
from mlops_factory.contracts.manifests import MetricResult
from mlops_factory.interfaces.evaluation import ReportStoreError, load_report
from mlops_factory.lineage.model_card import MAX_LISTED_UNCHECKED, ExplanationSet

from .permits import (
    ApprovalError,
    PermitDesk,
    PermitRecord,
    PermitRequest,
    RevokeRequest,
    SettingsRequest,
)
from .review import EXPLANATION_BASIS, ReviewPacket, warm_explanations

if TYPE_CHECKING:  # the feedback ledger and the review queue are opened on first use only
    from mlops_factory.feedback.intake import FeedbackIntake
    from mlops_factory.labeling.desk import ReviewDesk

ALLOWED_HOSTS = ("127.0.0.1", "localhost")
MAX_BODY_BYTES = 64 * 1024
MAX_FORM_FIELDS = 32
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'"
    ),
}
# review pages (F02) show inline `data:` images (vision items) and nothing else from anywhere
REVIEW_CSP = (
    "default-src 'none'; img-src data:; style-src 'unsafe-inline'; form-action 'self'; "
    "frame-ancestors 'none'; base-uri 'none'"
)
REVIEW_PREFIX = "/labeling"
_NO_TELEMETRY: TelemetryConfig = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}


class BadRequest(Exception):
    def __init__(self, status: int, code: str, reasons: list[str]) -> None:
        super().__init__(code)
        self.status, self.code, self.reasons = status, code, reasons


def _error(status: int, code: str, reasons: list[str]) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return JSONResponse({"error": code, "reasons": reasons}, status_code=status, headers=headers)


def _validation(exc: ValidationError) -> BadRequest:
    # never the input values (they could be anything a client sent)
    return BadRequest(
        422,
        "invalid_request",
        [f"{'.'.join(str(x) for x in e['loc']) or 'body'}: {e['msg']}" for e in exc.errors()][:20],
    )


async def _read_body(request: Request) -> tuple[dict[str, Any], bool]:
    """(fields, came_from_a_form). JSON must be an object; forms must not repeat a field."""
    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    length = request.headers.get("content-length")
    if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
        raise BadRequest(413, "payload_too_large", [f"bodies are limited to {MAX_BODY_BYTES} bytes"])
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise BadRequest(413, "payload_too_large", [f"bodies are limited to {MAX_BODY_BYTES} bytes"])
    if ctype == "application/json":
        try:
            data = loads_strict(body.decode("utf-8")) if body else {}
        except (UnicodeDecodeError, ValueError, CanonicalError, RecursionError):
            # RecursionError: nesting deeper than the parser's limit (F01 review: was a 500 before auth)
            raise BadRequest(400, "invalid_json", ["the body is not strict JSON"]) from None
        if not isinstance(data, dict):
            raise BadRequest(422, "invalid_request", ["the body must be a JSON object"])
        return data, False
    if ctype == "application/x-www-form-urlencoded":
        try:
            pairs = parse_qsl(
                body.decode("utf-8"),
                keep_blank_values=True,
                strict_parsing=False,
                max_num_fields=MAX_FORM_FIELDS,
            )
        except (UnicodeDecodeError, ValueError):
            raise BadRequest(400, "invalid_form", ["the form cannot be parsed"]) from None
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise BadRequest(400, "invalid_form", [f"field {k[:40]!r} is repeated"])
            out[k] = v
        return out, True
    raise BadRequest(415, "unsupported_media_type", ["use application/json or a form"])


def _token(request: Request, form: Mapping[str, Any] | None) -> str | None:
    auth = request.headers.get("authorization")
    if auth is not None:
        scheme, _, value = auth.partition(" ")
        return (value.strip() or None) if scheme.lower() == "bearer" else None
    if form is not None:
        field = form.get("token")
        return (field or None) if isinstance(field, str) else None
    return None


def _blank_none(value: Any) -> Any:
    return None if value == "" else value


def _permit_request(data: dict[str, Any], is_form: bool) -> PermitRequest:
    if is_form:
        data = {
            "idempotency_key": data.get("idempotency_key"),
            "candidate": data.get("candidate"),
            "evaluation_report": data.get("evaluation_report"),
            "target": {"case": data.get("case"), "environment": data.get("environment") or "local"},
            "expected_current_release": _blank_none(data.get("expected_current_release")),
            "review": data.get("review"),
            "expiry_hours": _blank_none(data.get("expiry_hours")),
        }
    try:
        return PermitRequest.model_validate(data)
    except ValidationError as exc:
        raise _validation(exc) from None


def _without_token(data: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if k != "token"}


# ----------------------------------------------------------------------------- HTML


def _e(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _num(value: float | int | None) -> str:
    return "unknown" if value is None else repr(value)


def _metric_rows(metrics: list[MetricResult]) -> str:
    return "".join(
        f"<tr><td><code>{_e(m.name)}</code></td><td>{_e(_num(m.value))}</td><td>{_e(_num(m.ci_low))}</td>"
        f"<td>{_e(_num(m.ci_high))}</td><td>{_e(m.n)}</td></tr>"
        for m in metrics
    )


_STYLE = (
    "body{font-family:-apple-system,system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}"
    "table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:.2rem .5rem;text-align:left}"
    "pre{background:#f4f4f4;padding:1rem;overflow-x:auto;white-space:pre-wrap}"
    ".bad{color:#a00}.ok{color:#060}code{font-size:.9em}"
)


def _page(title: str, body: str) -> str:
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{_e(title)}</title>'
        f"<style>{_STYLE}</style></head><body>{body}</body></html>"
    )


def _opt(value: float | int | None) -> str:
    return "none" if value is None else repr(value)


def _report_panel(digest: str, r: Any) -> str:
    cls = "ok" if r.status == "faithful" else "bad"
    return "".join(
        [
            f'<h3>Report <code>{_e(digest)}</code>: <strong class="{cls}">{_e(r.status)}</strong></h3>',
            f"<p>Explainer <code>{_e(r.explainer)}</code>, profile <code>{_e(r.profile)}</code>, seed "
            f"{_e(r.seed)}, {_e(r.sample.split)} sample of {_e(r.sample.rows)} rows.</p>",
            "<ul>" + "".join(f"<li>{_e(x)}</li>" for x in r.reasons) + "</ul>",
            "<table><tr><th>check</th><th>status</th><th>value</th><th>threshold</th>"
            "<th>CI low</th><th>CI high</th><th>n</th></tr>",
            *(
                f"<tr><td><code>{_e(c.name)}</code></td><td>{_e(c.status)}</td><td>{_e(_opt(c.value))}</td>"
                f"<td>{_e(_opt(c.threshold))}</td><td>{_e(_opt(c.ci_low))}</td>"
                f"<td>{_e(_opt(c.ci_high))}</td><td>{_e(c.n)}</td></tr>"
                for c in r.checks
            ),
            "</table>",
            f"<p>Importance by unit: drop of <code>{_e(r.metric.name)}</code> when the unit is permuted "
            "across the sample; share of the mean absolute local contribution.</p>"
            "<table><tr><th>unit</th><th>permutation importance</th><th>CI low</th><th>CI high</th>"
            "<th>share of abs contribution</th></tr>",
            *(
                f"<tr><td><code>{_e(u.unit)}</code></td><td>{_e(_opt(u.permutation_importance.value))}</td>"
                f"<td>{_e(_opt(u.permutation_importance.ci_low))}</td>"
                f"<td>{_e(_opt(u.permutation_importance.ci_high))}</td>"
                f"<td>{_e(_opt(u.share_of_abs_contribution))}</td></tr>"
                for u in r.importance
            ),
            "</table>",
        ]
    )


def render_explanations(packet: ReviewPacket) -> str:
    """The explanation panel: every valid attached report (bounded, deterministic order), the most
    severe status and every warning across them first; invalid and unchecked reports by digest."""
    found = packet.explanations or ExplanationSet(packet.candidate)
    parts = [
        "<h2>Explanations</h2>",
        f"<p>{_e(EXPLANATION_BASIS[0].upper() + EXPLANATION_BASIS[1:])}. They do not change whether a "
        "permit can be issued.</p>",
    ]
    command = f"<code>factory explain report --candidate {_e(packet.candidate)}</code>"
    if found.problem is not None:
        parts.append(f'<p class="bad">Unknown: {_e(found.problem)}</p>')
    elif found.attached == 0:
        parts.append(
            '<p class="bad">Pending (未計算): no explanation report is attached to this candidate. '
            f"Compute one with {command}.</p>"
        )
    else:
        valid = found.valid
        worst = found.worst_status
        cls = "ok" if worst == "faithful" else "bad"
        parts.append(
            f"<p>{_e(found.attached)} attached, {_e(len(found.entries))} checked (bound {_e(found.bound)}), "
            f"{_e(len(valid))} valid. Most severe status of the valid reports: "
            + (
                f'<strong class="{cls}">{_e(worst)}</strong>'
                if worst
                else '<strong class="bad">none</strong>'
            )
            + ".</p>"
        )
        if not valid:
            parts.append(
                '<p class="bad">No valid explanation report: none of the attached reports passes the checks; '
                f"nothing is used. Compute a new one with {command}.</p>"
            )
        parts.append("<h3>Shortcut suspicion and other warnings (for people, not a verdict)</h3>")
        parts.append(
            '<ul class="bad">'
            + "".join(f"<li><code>{_e(d)}</code>: {_e(w)}</li>" for d, w in found.warnings)
            + "</ul>"
            if found.warnings
            else "<p>none in the valid reports</p>"
        )
        parts += [_report_panel(e.digest, e.report) for e in valid]
        if valid:
            limitations = valid[0].report.limitations if valid[0].report is not None else []
            parts.append(
                "<h3>Limitations</h3><ul>" + "".join(f"<li>{_e(x)}</li>" for x in limitations) + "</ul>"
            )
    if found.invalid:
        parts.append("<h3>Invalid explanation reports (not used)</h3><ul>")
        parts += [f"<li><code>{_e(e.digest)}</code>: {_e('; '.join(e.problems))}</li>" for e in found.invalid]
        parts.append("</ul>")
    if found.unchecked:
        parts.append('<h3 class="bad">Attached but not checked (over the bound; not used)</h3><ul>')
        parts += [f"<li><code>{_e(d)}</code></li>" for d in found.unchecked[:MAX_LISTED_UNCHECKED]]
        parts.append("</ul>")
    return "".join(parts)


def render_review(packet: ReviewPacket, *, needs_settings: bool, default_hours: float | None) -> str:
    r, m = packet.report, packet.manifest
    parts = [
        f"<h1>Release review: {_e(packet.case)} / <code>{_e(m.model_id if m else 'unknown')}</code></h1>",
        "<p>Aggregates from recorded evidence only. Confirm the candidate, the evaluation, the Model "
        "Card and the rollback target before approving.</p>",
        "<h2>Candidate</h2><table>",
        f"<tr><th>candidate</th><td><code>{_e(packet.candidate)}</code></td></tr>",
        f"<tr><th>model / registry version</th><td><code>{_e(m.model_id if m else None)}</code> / "
        f"{_e(m.run.mlflow_model_version if m else None)}</td></tr>",
        f"<tr><th>target</th><td><code>{_e(packet.target.case)}</code> / "
        f"<code>{_e(packet.target.environment)}</code></td></tr></table>",
        "<h2>Evaluation</h2>",
    ]
    if r is None:
        parts.append('<p class="bad">The evaluation report cannot be loaded.</p>')
    else:
        cls = "ok" if r.verdict == "pass" else "bad"
        parts += [
            f'<p>Verdict: <strong class="{cls}">{_e(r.verdict)}</strong> (report '
            f"<code>{_e(packet.evaluation_report)}</code>, isolation <code>{_e(r.isolation)}</code>)</p>",
            f"<p>Evaluation contract <code>{_e(r.evaluation_contract)}</code>; baseline "
            f"<code>{_e(r.baseline_candidate or 'none')}</code></p>",
            "<table><tr><th>metric</th><th>value</th><th>CI low</th><th>CI high</th><th>n</th></tr>",
            _metric_rows(r.metrics),
            "</table>",
        ]
        if r.slices:
            parts.append(
                "<h3>Slices</h3><table><tr><th>slice</th><th>verdict</th><th>metric</th><th>value</th>"
                "<th>CI low</th><th>CI high</th><th>n</th></tr>"
            )
            for s in r.slices:
                for row in _metric_rows(s.metrics).split("</tr>")[:-1]:
                    parts.append(
                        f"<tr><td><code>{_e(s.name)}</code></td><td>{_e(s.verdict)}</td>"
                        + row.removeprefix("<tr>")
                        + "</tr>"
                    )
            parts.append("</table>")
        weak = ", ".join(packet.weak_slices) or "none found by the slices"
        parts.append(f"<p>Known weaknesses: {_e(weak)}</p>")
        parts.append("<ul>" + "".join(f"<li>{_e(x)}</li>" for x in r.reasons) + "</ul>")
    parts.append(render_explanations(packet))
    parts.append("<h2>Rollback target</h2>")
    if packet.rollback_target is None:
        parts.append(
            f"<p>None: this would be the first release. Without a release: {_e(packet.fallback)}</p>"
        )
    else:
        parts.append(
            f"<p>Current release <code>{_e(packet.rollback_target)}</code> is kept for recovery.</p>"
        )
    if packet.problems:
        parts.append('<h2 class="bad">A permit cannot be issued</h2><ul>')
        parts += [f"<li>{_e(p)}</li>" for p in packet.problems]
        parts.append("</ul>")
    parts.append(f"<p>Review digest: <code>{_e(packet.digest)}</code></p>")
    if not packet.problems:
        if needs_settings:
            parts.append(
                "<h2>Standing settings</h2><p>Set once for this case; they are kept and not asked again."
                "</p>"
                f'<form method="post" action="/settings/{_e(packet.case)}">'
                '<label>default expiry hours <input name="default_expiry_hours" value="24"></label> '
                '<label>max expiry hours <input name="max_expiry_hours" value="72"></label> '
                '<label>operator token <input type="password" name="token" autocomplete="off"></label> '
                '<button type="submit">save settings</button></form>'
            )
        hours = "" if default_hours is None else f"standing default {default_hours:g}"
        hidden = {
            "idempotency_key": uuid.uuid4().hex,
            "candidate": packet.candidate,
            "evaluation_report": packet.evaluation_report,
            "case": packet.target.case,
            "environment": packet.target.environment,
            "expected_current_release": packet.rollback_target or "",
            "review": packet.digest,
        }
        parts.append(
            '<h2>Approve</h2><form method="post" action="/permits">'
            + "".join(f'<input type="hidden" name="{_e(k)}" value="{_e(v)}">' for k, v in hidden.items())
            + f'<label>expiry hours <input name="expiry_hours" placeholder="{_e(hours)}"></label> '
            '<label>operator token <input type="password" name="token" autocomplete="off"></label> '
            '<button type="submit">issue release permit</button></form>'
        )
    parts.append("<h2>Model Card</h2>")
    parts.append(
        f"<pre>{_e(packet.model_card)}</pre>" if packet.model_card else '<p class="bad">unavailable</p>'
    )
    return _page(f"Release review {packet.case}", "".join(parts))


def _permit_row(rec: PermitRecord) -> str:
    p = rec.permit
    state = "revoked" if rec.revoked else "issued"
    return (
        f"<tr><td><code>{_e(p.permit_id)}</code></td><td>{_e(p.target.case)}</td>"
        f"<td><code>{_e(p.candidate)}</code></td><td><code>{_e(p.expected_current_release or 'none')}</code>"
        f"</td><td>{_e(p.expires_at.isoformat())}</td><td>{_e(state)}</td><td>"
        + (
            ""
            if rec.revoked
            else f'<form method="post" action="/permits/{_e(p.permit_id)}/revoke">'
            '<input name="reason" placeholder="reason" required> '
            '<input type="password" name="token" placeholder="operator token" autocomplete="off"> '
            '<button type="submit">revoke</button></form>'
        )
        + "</td></tr>"
    )


def render_index(desk: PermitDesk) -> str:
    rows = []
    store = desk.paths.reports / "evaluation" / "reports"
    for f in sorted(store.glob("*.json")) if store.is_dir() else []:
        digest = "sha256:" + f.stem
        if not is_digest(digest):
            continue
        try:
            rep = load_report(desk.paths, digest)
        except ReportStoreError:
            rows.append(f"<tr><td><code>{_e(digest)}</code></td><td colspan=3 class=bad>unreadable</td></tr>")
            continue
        link = f"/review?report={quote(digest)}"
        rows.append(
            f'<tr><td><a href="{_e(link)}"><code>{_e(digest)}</code></a></td><td>{_e(rep.verdict)}</td>'
            f"<td><code>{_e(rep.candidate)}</code></td><td>{_e(rep.created_at.isoformat())}</td></tr>"
        )
    body = (
        "<h1>Release permits</h1><h2>Evaluation reports</h2>"
        "<table><tr><th>report</th><th>verdict</th><th>candidate</th><th>created</th></tr>"
        + "".join(rows)
        + "</table><h2>Permits</h2><table><tr><th>permit</th><th>case</th><th>candidate</th>"
        "<th>expected current release</th><th>expires</th><th>state</th><th></th></tr>"
        + "".join(_permit_row(r) for r in desk.permits())
        + "</table>"
    )
    return _page("Release permits", body)


# ----------------------------------------------------------------------------- app


def create_app(
    desk: PermitDesk, *, feedback: FeedbackIntake | None = None, review: ReviewDesk | None = None
) -> FastAPI:
    """`feedback`: the feedback intake (the caller closes it); by default one is opened on the first
    `POST /feedback` with the desk's project, tokens, policy and clock, and closed at shutdown.
    `review`: the review desk (the caller closes it); by default one is opened on the first review
    request over the same feedback intake, and closed at shutdown."""
    owned: list[FeedbackIntake] = []
    owned_review: list[ReviewDesk] = []
    owned_lock = threading.RLock()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            with owned_lock:
                for rdesk in owned_review:
                    rdesk.close()
                owned_review.clear()
                for intake in owned:
                    intake.close()
                owned.clear()

    def feedback_intake() -> FeedbackIntake:
        if feedback is not None:
            return feedback
        with owned_lock:
            if not owned:
                from mlops_factory.feedback.intake import FeedbackIntake

                owned.append(
                    FeedbackIntake(desk.paths, tokens=desk.tokens, policy=desk.policy, clock=desk.clock)
                )
            return owned[0]

    def review_desk() -> ReviewDesk:
        if review is not None:
            return review
        with owned_lock:
            if not owned_review:
                from mlops_factory.labeling.desk import ReviewDesk

                owned_review.append(
                    ReviewDesk(
                        desk.paths,
                        tokens=desk.tokens,
                        policy=desk.policy,
                        clock=desk.clock,
                        intake=feedback_intake(),
                    )
                )
            return owned_review[0]

    app = FastAPI(
        title="mlops-factory approval",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        telemetry=_NO_TELEMETRY,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def guard(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            host = request.headers.get("host", "")
            if origin is not None and origin != f"http://{host}":
                response: Response = _error(403, "cross_origin", ["cross-origin requests are refused"])
            elif request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
                response = _error(403, "cross_site", ["cross-site requests are refused"])
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers[k] = v
        if request.url.path == REVIEW_PREFIX or request.url.path.startswith(REVIEW_PREFIX + "/"):
            response.headers["Content-Security-Policy"] = REVIEW_CSP
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(ALLOWED_HOSTS))
    app.state.desk = desk

    async def run(fn: Callable[[], Response]) -> Response:
        try:
            return await run_in_threadpool(fn)
        except BadRequest as exc:
            return _error(exc.status, exc.code, exc.reasons)
        except ApprovalError as exc:
            return _error(exc.status, exc.code, list(exc.reasons))

    @app.get("/livez")
    async def livez() -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @app.get("/")
    async def index() -> Response:
        return await run(lambda: HTMLResponse(render_index(desk)))

    def _warm(candidate: str | None, report: str | None = None) -> None:
        """Check the explanation reports outside the desk's lock (the review then finds them remembered)."""
        if candidate is None and report is not None:
            try:
                candidate = load_report(desk.paths, report).candidate
            except ReportStoreError:
                return
        if candidate is not None:
            warm_explanations(desk.paths, desk.model_card, candidate)

    def _review(request: Request) -> ReviewPacket:
        report = request.query_params.get("report", "")
        candidate = request.query_params.get("candidate") or None
        if not is_digest(report) or (candidate is not None and not is_digest(candidate)):
            raise BadRequest(422, "invalid_request", ["report (and candidate) must be sha256 digests"])
        _warm(candidate, report)
        return desk.review(evaluation_report=report, candidate=candidate)

    @app.get("/review")
    async def review_page(request: Request) -> Response:
        def page() -> Response:
            packet = _review(request)
            settings = desk.settings(packet.case)
            text = render_review(
                packet,
                needs_settings=settings is None,
                default_hours=settings.default_expiry_hours if settings else None,
            )
            return HTMLResponse(text)

        return await run(page)

    @app.get("/api/review")
    async def review_json(request: Request) -> Response:
        return await run(lambda: JSONResponse(_review(request).summary()))

    @app.post("/permits")
    async def issue(request: Request) -> Response:
        try:
            data, is_form = await _read_body(request)
        except BadRequest as exc:
            return _error(exc.status, exc.code, exc.reasons)
        token = _token(request, data if is_form else None)

        def go() -> Response:
            req = _permit_request(_without_token(data), is_form)
            _warm(req.candidate)
            result = desk.issue(token, req)
            body = {"created": result.created, **result.record.as_dict()}
            return JSONResponse(body, status_code=201 if result.created else 200)

        return await run(go)

    @app.get("/permits/{permit_id}")
    async def get_permit(permit_id: str) -> Response:
        return await run(lambda: JSONResponse(desk.get(permit_id).as_dict()))

    @app.post("/permits/{permit_id}/revoke")
    async def revoke(permit_id: str, request: Request) -> Response:
        try:
            data, is_form = await _read_body(request)
        except BadRequest as exc:
            return _error(exc.status, exc.code, exc.reasons)
        token = _token(request, data if is_form else None)

        def go() -> Response:
            try:
                req = RevokeRequest.model_validate(_without_token(data))
            except ValidationError as exc:
                raise _validation(exc) from None
            result = desk.revoke(token, permit_id, reason=req.reason)
            body = {"created": result.created, "revocation": result.revocation.__dict__}
            return JSONResponse(body, status_code=201 if result.created else 200)

        return await run(go)

    @app.get("/settings/{case}")
    async def get_settings(case: str) -> Response:
        def go() -> Response:
            s = desk.settings(case)
            if s is None:
                return _error(404, "settings_required", [f"standing settings for {case} are not set yet"])
            return JSONResponse(s.model_dump(mode="json"))

        return await run(go)

    @app.post("/settings/{case}")
    async def set_settings(case: str, request: Request) -> Response:
        try:
            data, is_form = await _read_body(request)
        except BadRequest as exc:
            return _error(exc.status, exc.code, exc.reasons)
        token = _token(request, data if is_form else None)

        def go() -> Response:
            fields = _without_token(data)
            if is_form and "allowed_environments" not in fields:
                fields["allowed_environments"] = ["local"]
            try:
                req = SettingsRequest.model_validate(fields)
            except ValidationError as exc:
                raise _validation(exc) from None
            result = desk.set_settings(
                token,
                case=case,
                default_expiry_hours=req.default_expiry_hours,
                max_expiry_hours=req.max_expiry_hours,
                allowed_environments=req.allowed_environments,
            )
            body = {
                "changed": result.changed,
                "version": result.version,
                **result.settings.model_dump(mode="json"),
            }
            return JSONResponse(body, status_code=201 if result.changed else 200)

        return await run(go)

    @app.post("/feedback")
    async def append_feedback(request: Request) -> Response:
        """One label for a recorded prediction (F01): JSON and a Bearer token only."""
        from mlops_factory.feedback.models import FeedbackRefused

        try:
            data, is_form = await _read_body(request)
        except BadRequest as exc:
            return _error(exc.status, exc.code, exc.reasons)
        if is_form:
            return _error(
                415, "unsupported_media_type", ["feedback takes JSON with an Authorization: Bearer token"]
            )
        token = _token(request, None)

        def go() -> Response:
            try:
                intake = feedback_intake()
            except Exception as exc:  # noqa: BLE001 - the ledger, policy or contracts cannot be opened
                return _error(
                    503,
                    "store_unavailable",
                    [f"the feedback intake cannot be opened now ({type(exc).__name__}); retry later"],
                )
            try:
                result = intake.submit(token, data, channel="api")
            except FeedbackRefused as exc:
                return _error(exc.status, exc.code, exc.reasons)
            return JSONResponse(result.body(), status_code=result.status)

        return await run(go)

    # ------------------------------------------------------------------ review queue (F02)

    def _review_call(fn: Callable[[ReviewDesk], Response]) -> Callable[[], Response]:
        def call() -> Response:
            from mlops_factory.labeling.models import ReviewRefused

            try:
                rdesk = review_desk()
            except Exception as exc:  # noqa: BLE001 - the ledger, policy or contracts cannot be opened
                return _error(
                    503,
                    "store_unavailable",
                    [f"the review queue cannot be opened now ({type(exc).__name__}); retry later"],
                )
            try:
                return fn(rdesk)
            except ReviewRefused as exc:
                return _error(exc.status, exc.code, exc.reasons)

        return call

    @app.get(REVIEW_PREFIX)
    async def review_queue_page() -> Response:
        def go(rdesk: ReviewDesk) -> Response:
            from mlops_factory.labeling.pages import render_overview

            return HTMLResponse(render_overview(rdesk.store.counts(), rdesk.store.items(waiting=True)))

        return await run(_review_call(go))

    async def _present(
        request: Request, pick: Callable[[ReviewDesk, str | None, dict[str, Any]], Any]
    ) -> Response:
        try:
            data, is_form = await _read_body(request)
        except BadRequest as exc:
            return _error(exc.status, exc.code, exc.reasons)
        token = _token(request, data if is_form else None)

        def go(rdesk: ReviewDesk) -> Response:
            from mlops_factory.labeling.pages import render_item

            return HTMLResponse(render_item(pick(rdesk, token, _without_token(data))))

        return await run(_review_call(go))

    @app.post(REVIEW_PREFIX + "/next")
    async def review_next(request: Request) -> Response:
        def pick(rdesk: ReviewDesk, token: str | None, data: dict[str, Any]) -> Any:
            case, kind = data.get("case"), data.get("kind") or None
            if not isinstance(case, str) or (kind is not None and not isinstance(kind, str)):
                raise BadRequest(422, "invalid_request", ["case (and kind) must be strings"])
            return rdesk.present_next(token, case, kind, channel="api")

        return await _present(request, pick)

    @app.post(REVIEW_PREFIX + "/item")
    async def review_item(request: Request) -> Response:
        def pick(rdesk: ReviewDesk, token: str | None, data: dict[str, Any]) -> Any:
            item_id = data.get("item_id")
            if not isinstance(item_id, str):
                raise BadRequest(422, "invalid_request", ["item_id must be a string"])
            return rdesk.present(token, item_id, channel="api")

        return await _present(request, pick)

    @app.get(REVIEW_PREFIX + "/items/{item_id}")
    async def review_item_bearer(item_id: str, request: Request) -> Response:
        token = _token(request, None)

        def go(rdesk: ReviewDesk) -> Response:
            from mlops_factory.labeling.pages import render_item

            return HTMLResponse(render_item(rdesk.present(token, item_id, channel="api")))

        return await run(_review_call(go))

    @app.post(REVIEW_PREFIX + "/items/{item_id}/decision")
    async def review_decision(item_id: str, request: Request) -> Response:
        try:
            data, is_form = await _read_body(request)
        except BadRequest as exc:
            return _error(exc.status, exc.code, exc.reasons)
        token = _token(request, data if is_form else None)

        def go(rdesk: ReviewDesk) -> Response:
            from mlops_factory.labeling.pages import render_result

            result = rdesk.decide(token, item_id, _without_token(data), channel="api", from_form=is_form)
            if is_form:
                return HTMLResponse(render_result(result), status_code=result.status)
            return JSONResponse(result.body(), status_code=result.status)

        return await run(_review_call(go))

    @app.get(REVIEW_PREFIX + "/estimates/{case}")
    async def review_estimates(case: str, request: Request) -> Response:
        token = _token(request, None)

        def go(rdesk: ReviewDesk) -> Response:
            from mlops_factory.caseids import ACTIVE_CASES as CASES

            if case not in CASES:
                rdesk.authenticate(token, roles=ESTIMATE_ROLES)
                return _error(404, "unknown_case", ["not a known case"])
            return JSONResponse(rdesk.estimate(token, case))

        from mlops_factory.labeling.desk import ESTIMATE_ROLES

        return await run(_review_call(go))

    return app


def serve(desk: PermitDesk, *, port: int, host: str = "127.0.0.1") -> None:
    """Run the app on 127.0.0.1 only (one process, no reload, no proxy headers)."""
    if host != "127.0.0.1":
        raise ValueError("the approval app listens on 127.0.0.1 only")
    import uvicorn

    uvicorn.run(
        create_app(desk),
        host=host,
        port=port,
        reload=False,
        workers=1,
        proxy_headers=False,
        server_header=False,
        log_level="info",
    )
