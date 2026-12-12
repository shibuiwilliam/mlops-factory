"""E03: explanations as evidence on display -- the Model Card section, the permit desk and `factory explain`.

The project is G03's temporary anomaly project (`testing.kits.approval`: synthetic fixture readings,
structure checks only, never performance evidence), copied for each test. Explanation reports are
built by the real explainer (E01) through the frozen candidate's Predictor.

The fixture has no candidate that relies on one input and no honestly unfaithful explanation, so two
fault injections (monkeypatch, scoped to the code that needs them) stand in for them:

- `shortcut(candidate)`: the predictor the explainer loads for that candidate scores only `Tool wear`
  (as a model with a shortcut would), so its report carries a shortcut warning;
- `blind_control()`: the explainer's model-randomization control returns the model's own outputs
  (doubled), so the explanation does not change when the outputs are "scrambled" and the check fails:
  the report is `unfaithful` for that explainer behaviour.

A report built under an injection reproduces only while the injection is active; removing it gives an
honest "no longer reproduces" case. Labels and dev rows are never put into assertion messages.
"""

from __future__ import annotations

import dataclasses
import html
import json
import os
import re
import shutil
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mlops_factory.approval.app import create_app
from mlops_factory.approval.permits import ApprovalError, PermitDesk
from mlops_factory.approval.review import (
    ExplainCommandError,
    ReviewPacket,
    TrackedModelCards,
    explain_local_command,
    explain_report_command,
    read_explain_input,
)
from mlops_factory.canonical import digest_json, is_digest
from mlops_factory.cli.main import app as factory_cli
from mlops_factory.explain import checks as checks_mod
from mlops_factory.explain import report as report_mod
from mlops_factory.explain.contracts import (
    LIMITATIONS,
    CheckResult,
    ExplanationReport,
    LocalExplanation,
    reasons_for,
    status_of,
)
from mlops_factory.explain.report import explain_candidate, explain_local
from mlops_factory.explain.store import (
    attach_report,
    load_report,
    report_path,
    reports_dir,
    reports_for,
    save_report,
    verify_references,
)
from mlops_factory.interfaces.predictor import Predictor, PredictorInfo
from mlops_factory.lineage.freeze import load_candidate, verify_candidate
from mlops_factory.lineage.model_card import (
    MAX_CHECKED_REPORTS,
    ExplanationSet,
    ExplanationVerifier,
    collect_evidence,
    collect_explanations,
    explanation_section,
    render_model_card,
)
from mlops_factory.lineage.toy import flip_byte
from mlops_factory.paths import FactoryPaths
from mlops_factory.runtime.review import lazy_model_cards
from mlops_factory.serving.loader import load_predictor
from mlops_factory.testing.kits.approval import (
    CASE,
    TARGET,
    ApprovalWorld,
    Template,
    contract_file,
    shared_template,
    world,
    write_evaluation_contract,
)

TOOL = "Tool wear [min]"
CODE = re.compile(r"`[^`]*`")
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e-?\d+)?(?![\w.])")


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    return shared_template(tmp_path_factory)


@pytest.fixture
def w(template: Template, tmp_path: Path) -> ApprovalWorld:
    return world(template, tmp_path)


# ----------------------------------------------------------------------------- fault injections


class OneInput:
    """The candidate's predictor with `anomaly_score` replaced by a function of one input only."""

    def __init__(self, inner: Predictor, field: str) -> None:
        self.inner, self.field = inner, field

    @property
    def info(self) -> PredictorInfo:
        return self.inner.info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return list(self.inner.validate(records))

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        outs = self.inner.predict(records)
        return [
            {**o, "anomaly_score": float(r[self.field]) / 250.0} for r, o in zip(records, outs, strict=True)
        ]

    def warmup(self) -> None:
        self.inner.warmup()


@contextmanager
def shortcut(candidate: str) -> Iterator[None]:
    real = load_predictor  # what `explain.report` calls (serving.loader)

    def load(paths: FactoryPaths, digest: str, *, warmup: bool = True) -> Any:
        loaded = real(paths, digest, warmup=warmup)
        if digest != candidate:
            return loaded
        return dataclasses.replace(loaded, predictor=OneInput(loaded.predictor, TOOL))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(report_mod, "load_predictor", load)
        yield


class Doubled:
    """A "scrambled" control that is the model itself with its score fields doubled: the attribution
    magnitudes keep their ranks, so the explanation does not react to the outputs being scrambled."""

    def __init__(self, predictor: Predictor, fields: Sequence[str], **_: Any) -> None:
        self.inner, self.fields = predictor, tuple(fields)

    @property
    def info(self) -> PredictorInfo:
        return self.inner.info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return list(self.inner.validate(records))

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [{**o, **{f: 2.0 * float(o[f]) for f in self.fields}} for o in self.inner.predict(records)]

    def warmup(self) -> None:
        self.inner.warmup()


@contextmanager
def blind_control() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(checks_mod, "ScrambledPredictor", Doubled)
        yield


# ----------------------------------------------------------------------------- helpers


def card_of(
    w: ApprovalWorld,
    candidate: str,
    *,
    evaluation: bool = True,
    verifier: ExplanationVerifier | None = None,
) -> str:
    """The R02 card; a fresh verifier by default, so nothing is remembered between two cards."""
    report = load_eval(w, candidate) if evaluation else None
    ev = collect_evidence(
        w.paths, candidate, w.tracking, evaluation=report, verifier=verifier or ExplanationVerifier()
    )
    return str(render_model_card(ev))


def load_eval(w: ApprovalWorld, candidate: str) -> Any:
    from mlops_factory.interfaces.evaluation import load_report as load_evaluation

    return load_evaluation(w.paths, w.report_of(candidate))


def desk_of(
    w: ApprovalWorld, verifier: ExplanationVerifier | None = None, model_card: Any = None
) -> PermitDesk:
    """`w.desk()` with an explicit card source (a fresh verifier unless one is given)."""
    return PermitDesk(
        w.paths,
        tokens=w.hashes(),
        current_release=w.releases,
        model_card=model_card
        or TrackedModelCards(w.paths, w.tracking, verifier=verifier or ExplanationVerifier()),
        clock=w.clock,
    )


def section(card: str) -> str:
    start = card.index("\n## Explanations\n")
    return card[start : card.index("\n## ", start + 1)]


def table_numbers(text: str) -> list[float]:
    out: list[float] = []
    for line in text.splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            out += [float(x) for x in NUMBER.findall(CODE.sub("", line))]
    return out


def report_numbers(report: ExplanationReport) -> set[float]:
    found: set[float] = set()

    def walk(v: Any) -> None:
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, int | float):
            found.add(float(v))
        elif isinstance(v, Mapping):
            for x in v.values():
                walk(x)
        elif isinstance(v, list | tuple):
            for x in v:
                walk(x)

    walk(report.model_dump(mode="python"))
    return found


def set_numbers(found: ExplanationSet) -> set[float]:
    """The counts the section's summary table shows (all from the checked set)."""
    return {
        float(x)
        for x in (found.attached, found.bound, len(found.entries), len(found.valid), len(found.unchecked))
    }


def cell(value: float | int | None) -> str:
    """How the card prints a recorded number: verbatim (shortest repr); absent -> **none**."""
    return "**none**" if value is None else repr(value)


def forged_unfaithful(report: ExplanationReport, detail: str = "written by hand") -> ExplanationReport:
    """A self-consistent report whose deletion check was rewritten to fail (never computed)."""
    data = report.model_dump(mode="python")
    checks = [dict(c) for c in data["checks"]]
    d = next(c for c in checks if c["name"] == "deletion")
    d.update(status="fail", value=-0.5, threshold=0.0, ci_low=-0.9, ci_high=-0.1, detail=detail)
    models = [CheckResult.model_validate(c) for c in checks]
    data.update(checks=checks, status=status_of(models), reasons=reasons_for(models))
    return ExplanationReport.model_validate(data)


def stored_files(paths: FactoryPaths) -> list[str]:
    base = reports_dir(paths)
    return sorted(str(p.relative_to(base)) for p in base.rglob("*.json")) if base.is_dir() else []


@contextmanager
def writable(path: Path) -> Iterator[bytes]:
    """Change a read-only stored file in a test; its bytes and mode are restored afterwards."""
    mode, data = path.stat().st_mode & 0o777, path.read_bytes()
    path.chmod(0o644)
    try:
        yield data
    finally:
        if path.exists():
            path.chmod(0o644)
        path.write_bytes(data)
        path.chmod(mode)


# ----------------------------------------------------------------------------- E03-S1


def test_model_card_explanation_section_comes_from_the_report(w: ApprovalWorld) -> None:
    c, c2 = w.candidates[:2]
    paths = w.paths
    # one verifier: it remembers reproductions, while the stored copy and the references are checked
    # on every card (so tampering below is still seen); a fresh one where an injection was removed
    v = ExplanationVerifier()
    assert reports_dir(paths) == paths.reports / "explanations"

    # nothing attached: the pending (not computed) notice in Japanese, with the command, nothing filled in
    bare = card_of(w, c, verifier=v)
    sec = section(bare)
    assert "**pending (未計算): no explanation report is attached to this candidate.**" in sec
    assert f"`factory explain report --candidate {c}`" in sec
    assert "**not causal**" in sec and "**not an acceptance criterion**" in sec
    assert "**not a basis for decisions or actions about individuals**" in sec
    assert not [x for x in sec.splitlines() if x.startswith("|")]  # no table, no number
    assert not any(s in sec for s in ("faithful", "inconclusive", "### Explanation report"))
    assert "- explanation report: **pending**" in bare
    assert collect_explanations(paths, c, verifier=v).attached == 0

    # an attached report: every value of the section comes from it (or counts the checked set)
    report, att = explain_candidate(paths, c)
    assert att.created and att.lineage_doc and att.candidate == c and reports_for(paths, c) == [att.report]
    found = collect_explanations(paths, c, verifier=v)
    assert [(e.digest, e.valid) for e in found.entries] == [(att.report, True)]
    card = card_of(w, c, verifier=v)
    sec = section(card)
    assert f"### Explanation report `{att.report}`" in sec and "pending (未計算)" not in sec
    assert "| explanation reports attached (lineage) | 1 |" in sec
    assert f"| checked for this card (bound) | {MAX_CHECKED_REPORTS} |" in sec
    assert f"| most severe status of the valid reports | **{report.status}** |" in sec
    assert f"| status | **{report.status}** |" in sec
    assert f"| explainer (source digest) | `{report.explainer}` |" in sec
    assert f"| sample rows | {report.sample.rows} |" in sec and f"| seed | {report.seed} |" in sec
    for ch in report.checks:
        row = (
            f"| `{ch.name}` | **{ch.status}** | {cell(ch.value)} | {cell(ch.threshold)} | {cell(ch.ci_low)} "
            f"| {cell(ch.ci_high)} | {ch.n} |"
        )
        assert row in sec, ch.name
        assert f"- `{ch.name}`: `{' '.join(ch.detail.split())}`" in sec
    for u in report.importance:
        pi = u.permutation_importance
        assert (
            f"| `{u.unit}` | {cell(pi.value)} | {cell(pi.ci_low)} | {cell(pi.ci_high)} | {pi.level!r} "
            f"| {pi.resamples} | {u.mean_abs_contribution!r} | {u.mean_contribution!r} "
            f"| {u.share_of_abs_contribution!r} | {u.positive_share!r} | {u.negative_share!r} |"
        ) in sec, u.unit
    for ref in report.unit_references:
        assert f"| `{ref.unit}` | `{ref.rule}` |" in sec
    for reason in report.reasons:
        assert f"- `{reason}`" in sec
    assert tuple(report.limitations) == LIMITATIONS
    for text in LIMITATIONS:  # the report's fixed text: not causal, not acceptance, not individuals, dev
        assert f"- {text}" in sec
    shown = table_numbers(sec)
    assert shown and set(shown) <= report_numbers(report) | set_numbers(found)  # nothing typed
    assert f"- explanation report: `{att.report}`" in card
    # nothing else in the card changed: the explanation is next to the evaluation, not part of it
    rest = card.replace(section(card), "").replace(f"- explanation report: `{att.report}`", "")
    assert rest == bare.replace(section(bare), "").replace("- explanation report: **pending**", "")

    # only evidence counts: file times, files of other cases and stored files that are not attached
    # (no lineage document) leave the card as it is
    copy = report_path(paths, CASE, att.report)
    st = copy.stat()
    os.utime(copy, ns=(st.st_atime_ns, st.st_mtime_ns + 10**12))
    junk = reports_dir(paths) / "fraud_demo" / f"{'ab' * 32}.json"
    junk.parent.mkdir(parents=True)
    junk.write_bytes(b"\x00 partial write")
    stray = forged_unfaithful(report, "stored but never attached")
    save_report(paths, stray)  # a copy without a lineage document is not attached evidence
    assert card_of(w, c, verifier=v) == card

    # another candidate's report (with a shortcut) is shown on its own card only, with its warnings
    with shortcut(c2):
        r2, att2 = explain_candidate(paths, c2)
        assert any("possible shortcut" in x and TOOL in x for x in r2.warnings)
        v2 = ExplanationVerifier()
        card2 = card_of(w, c2, verifier=v2)
        sec2 = section(card2)
        assert f"### Explanation report `{att2.report}`" in sec2
        for warning in r2.warnings:
            assert f"- `{att2.report}`: `{warning}`" in sec2  # stated before the report details
            assert f"- `{warning}`" in sec2
        found2 = collect_explanations(paths, c2, verifier=v2)
        assert set(table_numbers(sec2)) <= report_numbers(r2) | set_numbers(found2)
        assert att2.report not in section(card_of(w, c, verifier=v))
    # without the injection that report no longer reproduces: invalid with its digest, never pending
    sec2 = section(card_of(w, c2))
    assert "Invalid explanation reports (not used):" in sec2 and f"- `{att2.report}`: " in sec2
    assert "does not reproduce" in sec2 and "**No valid explanation report**" in sec2
    assert "pending (未計算)" not in sec2 and "possible shortcut" not in sec2
    assert "### Explanation report" not in sec2

    # a self-consistent forgery passes the reference checks (so it can be attached) but does not
    # reproduce: listed as invalid, the honest report is still used
    forged = forged_unfaithful(report)
    assert forged.status == "unfaithful"
    verify_references(paths, forged)  # the validator and the references cannot tell; reproduction can
    forged_att = attach_report(paths, forged)
    assert forged_att.lineage_doc
    found = collect_explanations(paths, c, verifier=v)
    assert sorted((e.digest, e.valid) for e in found.entries) == sorted(
        [(forged_att.report, False), (att.report, True)]
    )
    assert [e.digest for e in found.entries] == sorted(e.digest for e in found.entries)  # lite, seed 0
    sec = section(card_of(w, c, verifier=v))
    assert f"- `{forged_att.report}`: `does not reproduce" in sec and "| status | **unfaithful** |" not in sec
    assert f"### Explanation report `{att.report}`" in sec and "| valid | 1 |" in sec

    # references that no longer match (a new evaluation contract version): both invalid, not pending
    evaluation = contract_file(w.root, "evaluation")
    original_contract = evaluation.read_bytes()
    write_evaluation_contract(w.root, version=9)
    sec = section(card_of(w, c, evaluation=False, verifier=v))
    assert "references do not match the candidate now" in sec and "evaluation_contract" in sec
    assert "**No valid explanation report**" in sec and "pending (未計算)" not in sec
    assert "### Explanation report" not in sec
    evaluation.write_bytes(original_contract)

    # the stored copy changed, retargeted to another candidate or deleted: the lineage document still
    # names this candidate, so the report is listed as invalid with its digest (never pending, never on
    # the other candidate's card)
    with writable(copy) as data:
        copy.write_bytes(data.replace(b'"seed":0', b'"seed":1', 1))
        sec = section(card_of(w, c, verifier=v))
        assert f"- `{att.report}`: `the stored copy differs from the attached report`" in sec
        copy.write_bytes(data.replace(c.encode(), c2.encode()))
        sec = section(card_of(w, c, verifier=v))
        assert f"- `{att.report}`: `the stored copy differs from the attached report`" in sec
        assert "pending (未計算)" not in sec and "### Explanation report" not in sec
        assert att.report not in section(card_of(w, c2, verifier=v))
        copy.unlink()
        sec = section(card_of(w, c, verifier=v))
        assert f"- `{att.report}`: `the stored copy is missing from the explanation report store`" in sec
        assert "pending (未計算)" not in sec and "- explanation report: **none valid**" in card_of(
            w, c, verifier=v
        )
    found = collect_explanations(paths, c, verifier=v)
    assert {(e.digest, e.valid) for e in found.entries} == {(forged_att.report, False), (att.report, True)}


# ----------------------------------------------------------------------------- E03-S2


Outcome = tuple[str, tuple[str, ...]]


def _attempt(desk: PermitDesk, token: str, request: Any) -> Outcome:
    try:
        rec = desk.issue(token, request).record
    except ApprovalError as exc:
        return type(exc).__name__, tuple(exc.reasons)
    p = rec.permit
    return "issued", (p.candidate, p.evaluation_report, str(p.expires_at - p.issued_at))


def decisions(w: ApprovalWorld, tag: str, desk: PermitDesk) -> tuple[list[Outcome], list[ReviewPacket]]:
    """The same permit attempts in any world: an approval and the usual refusals."""
    c1, c2 = w.candidates[:2]
    r1, r2 = w.report_of(c1), w.report_of(c2)
    operator, agent = w.tokens["operator"], w.tokens["claude"]
    out: list[Outcome] = []
    desk.set_settings(operator, case=CASE, default_expiry_hours=24, max_expiry_hours=72)
    packet = desk.review(evaluation_report=r1)
    out.append(_attempt(desk, agent, w.request(c1, r1, packet.digest, key=f"{tag}-agent")))
    out.append(
        _attempt(desk, operator, w.request(c1, r1, packet.digest, key=f"{tag}-long", expiry_hours=100))
    )
    out.append(
        _attempt(desk, operator, w.request(c1, r1, packet.digest, key=f"{tag}-release", expected="rel-x"))
    )
    out.append(_attempt(desk, operator, w.request(c1, r1, digest_json({"other": tag}), key=f"{tag}-stale")))
    other = desk.review(evaluation_report=r2, candidate=c1, target=TARGET)
    out.append(_attempt(desk, operator, w.request(c1, r2, other.digest, key=f"{tag}-other")))
    out.append(_attempt(desk, operator, w.request(c1, r1, packet.digest, key=f"{tag}-ok")))
    # the business contract as in the repository: the loss assumption is unknown
    business = contract_file(w.root, "business")
    decided = business.read_bytes()
    shutil.copyfile(w.root.parent / "business.undecided.yaml", business)
    b, rb = w.template.blocked, w.template.blocked_report
    blocked = desk.review(evaluation_report=rb)
    out.append(_attempt(desk, operator, w.request(b, rb, blocked.digest, key=f"{tag}-blocked")))
    business.write_bytes(decided)
    return out, [packet, other, blocked]


def test_permit_desk_shows_explanations_without_changing_the_decision(
    template: Template, tmp_path: Path
) -> None:
    none_w = world(template, tmp_path / "none")
    honest_w = world(template, tmp_path / "honest")
    unfaithful_w = world(template, tmp_path / "unfaithful")
    c1 = template.candidates[0]
    r1 = template.reports[0]

    honest, _ = explain_candidate(honest_w.paths, c1)
    with desk_of(none_w) as desk:
        plain_outcomes, plain_packets = decisions(none_w, "issue-e03", desk)
    with desk_of(honest_w) as desk:
        honest_outcomes, honest_packets = decisions(honest_w, "issue-e03", desk)
    # two valid reports in one world: an honest one (checked before the injections, remembered by
    # the desk's verifier) and an unfaithful one with a shortcut warning (built and checked under them)
    verifier = ExplanationVerifier()
    good, good_att = explain_candidate(unfaithful_w.paths, c1)
    assert [e.valid for e in verifier.collect(unfaithful_w.paths, c1).entries] == [True]
    with shortcut(c1), blind_control():
        bad, bad_att = explain_candidate(unfaithful_w.paths, c1, seed=1)
        assert bad.status == "unfaithful" and any("possible shortcut" in x for x in bad.warnings)
        with desk_of(unfaithful_w, verifier) as desk:
            bad_outcomes, bad_packets = decisions(unfaithful_w, "issue-e03", desk)
            # the page shows every valid report, the most severe status and every warning, escaped
            with TestClient(create_app(desk), base_url="http://127.0.0.1") as client:
                body = client.get("/review", params={"report": r1}).text
                api = client.get("/api/review", params={"report": r1}).json()["explanations"]
    assert [k for k, _ in plain_outcomes] == [
        "Forbidden",
        "PermitRefused",
        "PermitRefused",
        "PermitRefused",
        "PermitRefused",
        "issued",
        "PermitRefused",
    ]
    # identical decisions and reasons with no report, an honest report and an unfaithful one
    assert plain_outcomes == honest_outcomes == bad_outcomes
    for p0, p1, p2 in zip(plain_packets, honest_packets, bad_packets, strict=True):
        assert p0.problems == p1.problems == p2.problems
        b0, b1, b2 = p0.binding(), p1.binding(), p2.binding()
        same0 = {k: v for k, v in b0.items() if k != "model_card"}
        assert same0 == {k: v for k, v in b1.items() if k != "model_card"}
        assert same0 == {k: v for k, v in b2.items() if k != "model_card"}
        assert not any("xplanation" in p for p in p1.problems + p2.problems)
    assert plain_packets[0].explanations is not None and plain_packets[0].explanations.attached == 0
    assert [e.report for e in honest_packets[0].explanations.valid] == [honest]  # type: ignore[union-attr]
    shown = bad_packets[0].explanations
    assert shown is not None and shown.worst_status == "unfaithful"
    assert sorted(e.digest for e in shown.valid) == sorted([good_att.report, bad_att.report])
    assert [e.digest for e in shown.entries] == [good_att.report, bad_att.report]  # lite: seed 0, then 1
    # the bound Model Card was rendered from the same set
    card = bad_packets[0].model_card
    assert card is not None and section(card) == "\n" + "\n".join(explanation_section(c1, shown)) + "\n"

    assert "<h2>Explanations</h2>" in body and "2 attached, 2 checked" in body
    assert 'Most severe status of the valid reports: <strong class="bad">unfaithful</strong>' in body
    assert f'<code>{bad_att.report}</code>: <strong class="bad">unfaithful</strong>' in body
    assert (
        f'<code>{good_att.report}</code>: <strong class="{"ok" if good.status == "faithful" else "bad"}">'
        in body
    )
    assert "They do not change whether a permit can be issued" in body
    for warning in bad.warnings:
        assert f"<li><code>{bad_att.report}</code>: {html.escape(warning, quote=True)}</li>" in body
        assert warning not in body  # the quotes of the unit name are escaped everywhere
    for reason in bad.reasons:
        assert html.escape(reason, quote=True) in body
    failed = next(ch for ch in bad.checks if ch.status == "fail")
    assert f"<code>{failed.name}</code></td><td>fail</td>" in body
    for text in LIMITATIONS:
        assert html.escape(text, quote=True) in body
    assert api["pending"] is False and api["worst_status"] == "unfaithful" and api["attached"] == 2
    assert [v["report"] for v in api["valid"]] == [good_att.report, bad_att.report]
    assert api["warnings"] == [{"report": bad_att.report, "warning": x} for x in bad.warnings]
    assert [x["valid"] for x in api["reports"]] == [True, True]
    # aggregates only: no dev or acceptance rows on the page
    ids: set[str] = set()
    for f in (
        unfaithful_w.paths.data / "splits" / CASE / "dev.parquet",
        unfaithful_w.paths.operator / "acceptance" / CASE / "acceptance.parquet",
    ):
        ids |= set(pd.read_parquet(f, columns=["Product ID"])["Product ID"].astype(str))
    assert ids and not any(x in body for x in ids)

    # a fresh verifier without the injection: the unfaithful report no longer reproduces (listed as
    # invalid, never used); the honest one is still shown
    with desk_of(unfaithful_w) as desk, TestClient(create_app(desk), base_url="http://127.0.0.1") as client:
        body = client.get("/review", params={"report": r1}).text
    assert "Invalid explanation reports (not used)" in body and "Pending" not in body
    assert f"<li><code>{bad_att.report}</code>: does not reproduce" in body
    assert "unfaithful</strong>" not in body and f"<code>{good_att.report}</code>: <strong" in body
    with desk_of(none_w) as desk, TestClient(create_app(desk), base_url="http://127.0.0.1") as client:
        body = client.get("/review", params={"report": r1}).text
        api = client.get("/api/review", params={"report": r1}).json()["explanations"]
    assert "Pending (未計算)" in body and f"factory explain report --candidate {c1}" in body
    assert api["valid"] == [] and api["pending"] is True and api["reports"] == []

    # a report attached after the review changes the bound Model Card: G03's existing rule asks for a
    # new review (the explanation's content is not consulted), and the re-reviewed permit is issued
    with desk_of(none_w) as desk:
        packet = desk.review(evaluation_report=r1)
        explain_candidate(none_w.paths, c1)
        late = _attempt(
            desk, none_w.tokens["operator"], none_w.request(c1, r1, packet.digest, key="issue-e03-late")
        )
        assert late == (
            "PermitRefused",
            ("the evidence changed since it was reviewed (review digest differs); review again",),
        )
        again = desk.review(evaluation_report=r1)
        assert again.problems == () and again.explanations is not None and len(again.explanations.valid) == 1
        ok = _attempt(
            desk, none_w.tokens["operator"], none_w.request(c1, r1, again.digest, key="issue-e03-late-ok")
        )
        assert ok == plain_outcomes[5]  # issued, exactly as without the report
        # file times and other cases' files are not evidence: the review digest stays the same
        copy = next(iter(reports_dir(none_w.paths).rglob("*.json")))
        st = copy.stat()
        os.utime(copy, ns=(st.st_atime_ns, st.st_mtime_ns + 10**12))
        junk = reports_dir(none_w.paths) / "fraud_demo" / f"{'ab' * 32}.json"
        junk.parent.mkdir(parents=True, exist_ok=True)
        junk.write_bytes(b"\x00 partial write")
        assert desk.review(evaluation_report=r1, record=False).digest == again.digest


def test_explanation_checks_are_remembered_bounded_and_outside_the_desk_lock(
    w: ApprovalWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = w.candidates[0]
    r = w.report_of(c)
    paths = w.paths
    operator = w.tokens["operator"]
    with w.desk() as desk:
        desk.set_settings(operator, case=CASE, default_expiry_hours=24, max_expiry_hours=72)
        permit = w.approve(desk, c, key="issue-e03-lock").permit
    digests = [explain_candidate(paths, c, seed=s)[1].report for s in (0, 1)]
    calls: list[str] = []
    real = report_mod.reproduces

    def counted(p: FactoryPaths, report: ExplanationReport) -> bool:
        calls.append(report.content_digest())
        return bool(real(p, report))

    monkeypatch.setattr(report_mod, "reproduces", counted)

    # one reproduction per report per verifier: a review, the next review and the issue reuse them
    verifier = ExplanationVerifier()
    with desk_of(w, verifier) as desk:
        first = desk.review(evaluation_report=r)
        assert sorted(calls) == sorted(digests)
        second = desk.review(evaluation_report=r)
        assert len(calls) == 2 and second.digest == first.digest and verifier.remembered() == 2
        rec = desk.issue(operator, w.request(c, r, second.digest, key="issue-e03-remembered")).record
        assert rec.permit.candidate == c and len(calls) == 2
    # the runtime's card source (a plain function today): the panel and the card agree, and the
    # process's shared verifier reproduces each report once
    calls.clear()
    with desk_of(w, model_card=lazy_model_cards(paths, None)) as desk:
        runtime = desk.review(evaluation_report=r, record=False)
        again = desk.review(evaluation_report=r, record=False)
    assert sorted(calls) == sorted(digests) and again.digest == runtime.digest
    assert runtime.explanations is not None and runtime.model_card is not None
    for e in runtime.explanations.valid:
        assert f"### Explanation report `{e.digest}`" in runtime.model_card
    assert runtime.digest == first.digest  # the same card as the tracked source's

    # the bound: only the first report (profile, seed, digest order) is checked; the other is listed
    bounded = ExplanationVerifier(bound=1)
    found = bounded.collect(paths, c)
    assert [e.digest for e in found.entries] == [digests[0]] and found.unchecked == (digests[1],)
    sec = section(card_of(w, c, verifier=bounded))
    assert "| checked for this card (bound) | 1 |" in sec and "| not checked (over the bound) | 1 |" in sec
    assert f"- `{digests[1]}`" in sec.split("Attached but not checked")[1]
    assert f"### Explanation report `{digests[1]}`" not in sec

    # the expensive check runs outside the desk's lock: a revoke completes while a review page is
    # still reproducing a report (the reproduction waits for the revoke to finish)
    started, release = threading.Event(), threading.Event()
    waited: list[bool] = []

    def slow(p: FactoryPaths, report: ExplanationReport) -> bool:
        started.set()
        waited.append(release.wait(timeout=60))
        return bool(real(p, report))

    monkeypatch.setattr(report_mod, "reproduces", slow)
    with (
        desk_of(w, ExplanationVerifier(bound=1)) as desk,
        TestClient(create_app(desk), base_url="http://127.0.0.1") as client,
    ):
        page: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: page.update(r=client.get("/review", params={"report": r})))
        thread.start()
        assert started.wait(timeout=60)
        revoked = client.post(
            f"/permits/{permit.permit_id}/revoke",
            json={"reason": "operator decision"},
            headers={"Authorization": f"Bearer {operator}"},
        )
        assert revoked.status_code == 201 and not release.is_set()
        release.set()
        thread.join(timeout=120)
        assert page["r"].status_code == 200 and all(waited)
        assert f"<code>{digests[0]}</code>: <strong" in page["r"].text


# ----------------------------------------------------------------------------- E03-S3


def _write_records(tmp: Path, records: list[dict[str, Any]]) -> tuple[Path, Path]:
    j, p = tmp / "records.json", tmp / "records.parquet"
    j.write_text(json.dumps(records), encoding="utf-8")
    pd.DataFrame(records).to_parquet(p, index=False)
    return j, p


def _refused(fn: Any, *args: Any, **kw: Any) -> ExplainCommandError:
    with pytest.raises(ExplainCommandError) as info:
        fn(*args, **kw)
    return info.value


def test_explain_cli_reports_and_refuses_bad_candidates(
    w: ApprovalWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c, other = w.candidates[:2]
    paths = w.paths

    # report: built on the dev sample, attached, idempotent; the candidate is unchanged
    out = explain_report_command(paths, c)
    assert out["candidate"] == c and out["created"] is True and is_digest(out["report"])
    stored = load_report(paths, out["report"])
    assert stored.candidate == c and reports_for(paths, c) == [out["report"]]
    assert out["path"] == str(report_path(paths, CASE, out["report"]).relative_to(paths.root))
    assert out["explanation"]["status"] == stored.status and out["explanation"]["warnings"] == stored.warnings
    assert out["explanation"]["sample"]["split"] == "dev"
    assert verify_candidate(paths, c).ok and load_candidate(paths, c).content_digest() == c
    assert [e.valid for e in collect_explanations(paths, c, verifier=ExplanationVerifier()).entries] == [True]
    again = explain_report_command(paths, c)
    assert again["created"] is False and again["report"] == out["report"]

    # refused: not a digest, unknown digest, a digest of another document, bad profile/seed
    assert _refused(explain_report_command, paths, "latest").code == "usage"
    assert _refused(explain_report_command, paths, c, profile="huge").code == "usage"
    assert _refused(explain_report_command, paths, c, seed=-1).code == "usage"
    assert (
        _refused(explain_report_command, paths, digest_json({"no": "candidate"})).code == "candidate_refused"
    )
    assert _refused(explain_report_command, paths, w.report_of(c)).code == "candidate_refused"
    # a broken bundle: refused, nothing stored
    before = stored_files(paths)
    flip = flip_byte(w.bundle_file(other))
    err = _refused(explain_report_command, paths, other)
    assert err.code == "candidate_refused" and "refused candidate" in err.message
    assert stored_files(paths) == before and reports_for(paths, other) == []

    # local: the given records, not stored, the payload not copied
    units = [u.unit for u in stored.unit_references]
    dev = pd.read_parquet(paths.data / "splits" / CASE / "dev.parquet", columns=units)
    records = [
        {k: (str(v) if isinstance(v, str) else float(v)) for k, v in row.items()}
        for row in dev.head(2).to_dict(orient="records")
    ]
    as_json, as_parquet = _write_records(tmp_path, records)
    local = explain_local_command(paths, c, as_json)
    assert local["stored"] is False and local["candidate"] == c and len(local["explanations"]) == 2
    expected = [e.model_dump(mode="json") for e in explain_local(paths, c, records)]
    assert local["explanations"] == expected
    assert explain_local_command(paths, c, as_parquet)["explanations"] == expected
    for e in local["explanations"]:
        doc = LocalExplanation.model_validate(e)
        assert doc.candidate == c and is_digest(doc.input) and [x.unit for x in doc.contributions] == units
        total = sum(x.contribution for x in doc.contributions)
        assert abs(total - (doc.prediction - doc.reference_prediction)) < 1e-9
        assert set(e) == set(LocalExplanation.model_fields)  # digests, units and numbers; no payload field
    assert stored_files(paths) == before  # local explanations are never stored

    # local refusals: too many records, rejected records, unreadable or unsupported input, bad bundle
    many = tmp_path / "many.json"
    many.write_text(json.dumps(records * 9), encoding="utf-8")
    assert _refused(explain_local_command, paths, c, many).code == "budget_exceeded"
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps([{k: v for k, v in records[0].items() if k != TOOL}]), encoding="utf-8")
    assert _refused(explain_local_command, paths, c, missing).code == "invalid_input"
    garbage = tmp_path / "garbage.json"
    garbage.write_text("{not json", encoding="utf-8")
    assert _refused(explain_local_command, paths, c, garbage).code == "invalid_input"
    csv = tmp_path / "records.csv"
    csv.write_text("a,b\n1,2\n", encoding="utf-8")
    assert _refused(explain_local_command, paths, c, csv).code == "invalid_input"
    assert _refused(explain_local_command, paths, c, tmp_path / "absent.json").code == "invalid_input"
    assert _refused(explain_local_command, paths, other, as_json).code == "candidate_refused"
    assert _refused(explain_local_command, paths, "latest", as_json).code == "usage"
    flip.restore()
    assert verify_candidate(paths, other).ok

    # the CLI (`factory explain`, mounted in cli/main.py): the same results and refusals, JSON out
    runner = CliRunner()
    env = {"FACTORY_PROJECT_ROOT": str(w.root)}
    monkeypatch.chdir(tmp_path)  # the commands change to the project root (`_root()`); restored afterwards

    def cli(*args: str) -> tuple[int, str, str]:
        res = runner.invoke(factory_cli, ["explain", *args], env=env)
        return res.exit_code, res.stdout, res.stderr

    code, stdout, stderr = cli("report", "--candidate", c)
    assert code == 0, stderr
    assert json.loads(stdout)["report"] == out["report"] and json.loads(stdout)["created"] is False
    code, stdout, stderr = cli("report", "--candidate", c, "--seed", "1", "--profile", "lite")
    assert code == 0, stderr
    seeded = json.loads(stdout)
    assert seeded["created"] is True and seeded["report"] != out["report"]
    assert load_report(paths, seeded["report"]).seed == 1 and sorted(reports_for(paths, c)) == sorted(
        [out["report"], seeded["report"]]
    )
    code, _, stderr = cli("report", "--candidate", "latest")
    assert code == 64 and json.loads(stderr)["refused"] == "usage"
    code, _, _ = cli("report", "--candidate", c, "--profile", "huge")
    assert code == 64
    code, _, stderr = cli("report", "--candidate", w.report_of(c))
    assert code == 1 and json.loads(stderr)["refused"] == "candidate_refused"
    flip = flip_byte(w.bundle_file(other))
    before = stored_files(paths)
    code, _, stderr = cli("report", "--candidate", other)
    assert code == 1 and json.loads(stderr)["refused"] == "candidate_refused"
    code, _, stderr = cli("local", "--candidate", other, "--input", str(as_json))
    assert code == 1 and json.loads(stderr)["refused"] == "candidate_refused"
    assert stored_files(paths) == before
    flip.restore()
    # a relative --input is the caller's: each process starts in the caller's directory (in-process,
    # the previous commands moved to the project root, so go back first)
    monkeypatch.chdir(tmp_path)
    code, stdout, stderr = cli("local", "--candidate", c, "--input", as_json.name)
    assert code == 0, stderr
    local_out = json.loads(stdout)
    assert local_out["explanations"] == expected and local_out["stored"] is False
    code, stdout, _ = cli("local", "--candidate", c, "--input", str(as_parquet))
    assert code == 0 and json.loads(stdout)["explanations"] == expected
    code, _, stderr = cli("local", "--candidate", c, "--input", str(many))
    assert code == 1 and json.loads(stderr)["refused"] == "budget_exceeded"
    code, _, stderr = cli("local", "--candidate", c, "--input", str(missing))
    assert code == 1 and json.loads(stderr)["refused"] == "invalid_input"
    assert stored_files(paths) == before  # local explanations are never stored


def test_explain_local_input_is_bounded_and_never_echoed(w: ApprovalWorld, tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    c = w.candidates[0]
    paths = w.paths
    dev = pd.read_parquet(paths.data / "splits" / CASE / "dev.parquet")
    names = [x for x in dev.columns if x in {"Type", TOOL} or x.endswith(("[K]", "[rpm]", "[Nm]"))]
    record = {k: (str(v) if isinstance(v, str) else float(v)) for k, v in dev.loc[:, names].iloc[0].items()}
    assert len(record) == 6

    def refused(f: Path, code: str) -> str:
        err = _refused(explain_local_command, paths, c, f)
        assert err.code == code, (f.name, err.code)
        return str(err.message)

    # parquet: refused from its metadata (dictionary page included) before any page is read
    big = tmp_path / "declared.parquet"
    one_value = pa.array(["a" * (9 * 1024 * 1024)])
    pq.write_table(
        pa.table({"Type": pa.DictionaryArray.from_arrays(pa.array([0] * 16, pa.int32()), one_value)}),
        big,
        compression="zstd",
    )
    assert big.stat().st_size < 64 * 1024  # a small file that would decode to 144 MiB
    assert "declares more than" in refused(big, "invalid_input")
    # a value under the declared bound but over the per-value bound, repeated through the dictionary
    repeated = tmp_path / "repeated.parquet"
    pq.write_table(pa.table({"Type": pa.array(["b" * (2 * 1024 * 1024)] * 16)}), repeated, compression="zstd")
    assert "too large" in refused(repeated, "invalid_input")
    nested = tmp_path / "nested.parquet"
    pq.write_table(pa.table({"Type": pa.array([["L"]])}), nested)
    assert "use JSON" in refused(nested, "invalid_input")
    many = tmp_path / "many.parquet"
    pd.DataFrame([record] * 17).to_parquet(many, index=False)
    assert refused(many, "budget_exceeded").startswith("17 records requested")
    # JSON: deep nesting and huge strings are refused, never a traceback
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 200_000, encoding="utf-8")
    refused(deep, "invalid_input")
    huge = tmp_path / "huge.json"
    huge.write_text(json.dumps([{**record, "Type": "c" * (2 * 1024 * 1024)}]), encoding="utf-8")
    assert "too large" in refused(huge, "invalid_input")

    # symlinks and the operator area are refused, also through a symlink or a hard link
    acceptance = paths.operator / "acceptance" / CASE / "acceptance.parquet"
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps([record]), encoding="utf-8")
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.symlink_to(plain)
    assert "symlink" in refused(elsewhere, "invalid_input")
    link = tmp_path / "innocent.parquet"
    link.symlink_to(acceptance)
    assert "operator area" in refused(link, "invalid_input")
    hard = tmp_path / "hard.parquet"
    os.link(acceptance, hard)
    assert "operator area" in refused(hard, "invalid_input")
    assert "operator area" in refused(acceptance, "invalid_input")
    upper = Path(str(acceptance).replace("/.factory/operator/", "/.FACTORY/Operator/"))
    if upper.exists():  # a case-insensitive file system: the same file under another spelling
        assert "operator area" in refused(upper, "invalid_input")
    tokens = sorted(paths.operator.rglob("*.json"))
    assert tokens
    for f in tokens:
        assert "operator area" in refused(f, "invalid_input")
    with pytest.raises(ExplainCommandError):
        read_explain_input(link, max_records=16, paths=paths)

    # the candidate's InvalidInput text (which may repeat input keys or values) is never echoed
    secret = "SECRET-call-555-0100"
    for i, bad in enumerate(
        [{**record, "Type": secret}, {**record, TOOL: secret}, {**record, "secret_key_name": secret}]
    ):
        f = tmp_path / f"bad{i}.json"
        f.write_text(json.dumps([record, bad]), encoding="utf-8")
        err = _refused(explain_local_command, paths, c, f)
        assert err.code in {"invalid_input", "explanation_refused"}, err.code
        assert secret not in err.message and "secret_key_name" not in err.message
        assert "SECRET" not in json.dumps(err.as_dict())
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps([record]), encoding="utf-8")
    assert explain_local_command(paths, c, ok)["stored"] is False
