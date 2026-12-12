"""SLO verdicts read from the case's deployment contract, and the refusal to re-judge (Q03).

`contract_ref(root, case)` loads `contracts/cases/<case>/deployment.yaml` (C02 `DeploymentContract`)
and names it by its content digest. `judge(ref, load=..., rollback=...)` is a pure function of the
contract's `slo` and the recorded results; a report stores its verdicts next to the contract digest,
path and `slo` values it used. The boundaries follow the S05 checks (`release.checks.shadow`,
`release.outcome`): a value above the limit is a miss, a value equal to it is not.

- p95 latency: `missed` if p95 > `p95_latency_ms`; otherwise `inconclusive` if the load was below the
  contract's (`load_rps`, `load_seconds`) or n < 20 (the p95 is then the sample maximum); else `met`.
- server error rate: `missed` if the rate > `max_error_rate`; otherwise `inconclusive` below the
  contract's load, with n < 1/`max_error_rate` (one error would already be above the limit) or when the
  server refused inputs (4xx: not every input was normal); else `met`.
- rollback: `missed` if the rollback did not complete or `recovery_s` > `rollback_seconds`;
  `inconclusive` if it completed without router confirmation (no time is claimed); else `met`.
- `not_measured` when the report has no load result (no rollback record).

The initial limits are constants of this module (`INITIAL_SLO`): a contract looser than them is refused
(`SloLoosened`), so an edited contract cannot turn a recorded miss into a pass.

A miss stays a miss whatever the conditions (a miss at a lighter load is still a miss); only a pass
needs the contract's load and enough requests. Nothing here relaxes a limit: a different contract
version is a different digest, and `rejudge` refuses a report whose named contract is not the one
given (`SloContractMismatch`), whose recorded `slo` values differ from that contract
(`ReportInconsistent`), or whose recorded verdicts are not what that contract gives for the recorded
results (`ReportInconsistent`). A new SLO needs a new measurement and a new report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlops_factory import caseids
from mlops_factory.bench.load import BenchRefused
from mlops_factory.bench.stats import MIN_N_P95

VERDICTS = ("met", "missed", "inconclusive", "not_measured")

# The initial SLOs of docs/dev/plan/m5.md#Q03, fixed here so that a contract edited after a result was seen
# cannot pass it: tabular cases p95 300 ms, vision and NLP p95 2 s, normal-input 5xx rate below 1%,
# rollback within 30 s, measured at the standard load (tabular 5 req/s, vision/NLP 1 req/s, 120 s).
# A contract looser than this (or one that asks for a lighter load) is refused by `contract_ref`;
# a stricter one is fine. Changing these constants is a design change (ADR), not a measurement option.
INITIAL_SLO: dict[str, dict[str, float]] = {
    **{
        c: {
            "p95_latency_ms": 300.0,
            "max_error_rate": 0.01,
            "rollback_seconds": 30.0,
            "load_rps": 5.0,
            "load_seconds": 120.0,
        }
        for c in caseids.tabular_cases()
    },
    **{
        c: {
            "p95_latency_ms": 2000.0,
            "max_error_rate": 0.01,
            "rollback_seconds": 30.0,
            "load_rps": 1.0,
            "load_seconds": 120.0,
        }
        for c in caseids.neural_cases()
    },
}
UPPER_BOUNDED = ("p95_latency_ms", "max_error_rate", "rollback_seconds")  # a larger value is looser
LOWER_BOUNDED = ("load_rps", "load_seconds")  # a smaller value is a lighter test


class SloContractMismatch(BenchRefused):
    """A report is judged only under the contract version it names."""


class SloLoosened(BenchRefused):
    """A contract whose SLO is looser than the initial one (or asks for a lighter load)."""


class ReportInconsistent(BenchRefused):
    """A stored report does not agree with its own digest, contract values or results."""


@dataclass(frozen=True)
class SloRef:
    case: str
    path: str
    digest: str
    slo: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"case": self.case, "path": self.path, "digest": self.digest, "slo": dict(self.slo)}


def contract_path(root: Path, case: str) -> Path:
    return root / "contracts" / "cases" / case / "deployment.yaml"


def contract_ref(root: Path, case: str, *, path: Path | None = None) -> SloRef:
    """The deployment contract of `case` (or the version at `path`, e.g. a history file)."""
    from mlops_factory.contracts.contracts import DeploymentContract
    from mlops_factory.contracts.registry import DocumentError, load_document

    p = (path or contract_path(root, case)).resolve()
    try:
        rel = p.relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise BenchRefused(f"the deployment contract must be inside the project: {p}") from exc
    try:
        doc = load_document(p, expect=DeploymentContract)
    except (DocumentError, OSError) as exc:
        raise BenchRefused(f"{rel} is not a readable deployment contract: {exc}") from exc
    if not isinstance(doc, DeploymentContract) or doc.case != case:
        raise BenchRefused(f"{rel} is not the deployment contract of {case}")
    slo = doc.slo.model_dump(mode="json")
    loosened = loosened_fields(case, slo)
    if loosened:
        raise SloLoosened(
            f"{rel} loosens the initial SLO of {case}: {'; '.join(loosened)}. The SLO is not relaxed "
            "after a measurement; a looser limit needs a design decision (ADR) and a new measurement"
        )
    return SloRef(case=case, path=rel, digest=doc.content_digest(), slo=slo)


def loosened_fields(case: str, slo: dict[str, Any]) -> list[str]:
    """The fields of `slo` that are looser than the case's initial SLO (empty: not looser)."""
    initial = INITIAL_SLO.get(case)
    if initial is None:
        return [f"no initial SLO is defined for case {case!r}"]
    out = []
    for k in UPPER_BOUNDED:
        if float(slo[k]) > initial[k]:
            out.append(f"{k} {slo[k]:g} > {initial[k]:g}")
    for k in LOWER_BOUNDED:
        if float(slo[k]) < initial[k]:
            out.append(f"{k} {slo[k]:g} < {initial[k]:g}")
    return out


def _load_conditions(slo: dict[str, Any], load: dict[str, Any]) -> list[str]:
    spec = load["spec"]
    out = []
    if float(spec["rate_rps"]) < float(slo["load_rps"]):
        out.append(
            f"offered rate {spec['rate_rps']:g} req/s is below the contract's load_rps {slo['load_rps']:g}"
        )
    if float(spec["duration_s"]) < float(slo["load_seconds"]):
        out.append(
            f"measured {spec['duration_s']:g} s is shorter than the contract's load_seconds "
            f"{slo['load_seconds']}"
        )
    return out


def _p95(slo: dict[str, Any], load: dict[str, Any] | None) -> dict[str, Any]:
    limit = float(slo["p95_latency_ms"])
    if load is None:
        return {"verdict": "not_measured", "limit_ms": limit}
    lat = load["latency_ms"]
    n = int(lat.get("n", 0))
    out: dict[str, Any] = {"limit_ms": limit, "n": n, "value_ms": lat.get("p95_ms"), "reasons": []}
    if n == 0:
        out.update(verdict="inconclusive", reasons=["no measured request"])
        return out
    value = float(lat["p95_ms"])
    if value > limit:
        out.update(verdict="missed", reasons=[f"p95 {value:g} ms > {limit:g} ms (n={n}, nearest-rank)"])
        return out
    reasons = _load_conditions(slo, load)
    if n < MIN_N_P95:
        reasons.append(f"n={n} < {MIN_N_P95}: the p95 is the sample maximum, not a tail estimate")
    out.update(verdict="inconclusive" if reasons else "met", reasons=reasons)
    return out


def _errors(slo: dict[str, Any], load: dict[str, Any] | None) -> dict[str, Any]:
    limit = float(slo["max_error_rate"])
    if load is None:
        return {"verdict": "not_measured", "limit": limit}
    counts = load["counts"]
    n = int(counts.get("requests", 0))
    rate = load.get("server_error_rate")
    out: dict[str, Any] = {"limit": limit, "n": n, "value": rate, "reasons": []}
    if n == 0 or rate is None:
        out.update(verdict="inconclusive", reasons=["no measured request"])
        return out
    if float(rate) > limit:
        out.update(verdict="missed", reasons=[f"server error rate {float(rate):g} > {limit:g} (n={n})"])
        return out
    reasons = _load_conditions(slo, load)
    if limit > 0 and n < math.ceil(1.0 / limit):
        reasons.append(f"n={n} < {math.ceil(1.0 / limit)}: one error would already be above the limit")
    if int(counts.get("http_4xx", 0)):
        reasons.append(f"the server refused {counts['http_4xx']} inputs (4xx): not every input was normal")
    out.update(verdict="inconclusive" if reasons else "met", reasons=reasons)
    return out


def _rollback(slo: dict[str, Any], rollback: dict[str, Any] | None) -> dict[str, Any]:
    limit = float(slo["rollback_seconds"])
    if rollback is None:
        return {"verdict": "not_measured", "limit_s": limit}
    out: dict[str, Any] = {
        "limit_s": limit,
        "op_id": rollback.get("op_id"),
        "value_s": rollback.get("recovery_s"),
    }
    if rollback.get("state") != "completed":
        out.update(verdict="missed", reasons=[f"the rollback ended {rollback.get('state')}"])
    elif not rollback.get("router_confirmed") or rollback.get("recovery_s") is None:
        out.update(verdict="inconclusive", reasons=["no router confirmation: no recovery time was recorded"])
    elif float(rollback["recovery_s"]) > limit:
        out.update(verdict="missed", reasons=[f"recovery {float(rollback['recovery_s']):g} s > {limit:g} s"])
    else:
        out.update(verdict="met", reasons=[])
    return out


RULES = {
    "p95_latency": "nearest-rank p95 of every measured request (from its scheduled send time; a timeout at "
    "the time the client gave up) > p95_latency_ms is missed; met needs the contract's load and n >= 20",
    "error_rate": "(5xx + other non-2xx + timeouts + transport errors) / n > max_error_rate is missed; met "
    "needs the contract's load, n >= 1/max_error_rate and no 4xx",
    "rollback": "the controller's recovery_s (operation start to router confirmation) > rollback_seconds, "
    "or a rollback that did not complete, is missed; unconfirmed is inconclusive",
}


def judge(ref: SloRef, *, load: dict[str, Any] | None, rollback: dict[str, Any] | None) -> dict[str, Any]:
    verdicts = {
        "p95_latency": _p95(ref.slo, load),
        "error_rate": _errors(ref.slo, load),
        "rollback": _rollback(ref.slo, rollback),
    }
    return {
        "contract": ref.as_dict(),
        "rules": dict(RULES),
        "verdicts": verdicts,
        "missed": sorted(k for k, v in verdicts.items() if v["verdict"] == "missed"),
    }


def rejudge(report: dict[str, Any], root: Path, *, path: Path | None = None) -> dict[str, Any]:
    """Judge a stored report again under the contract version it names (and only that one)."""
    judged = report.get("slo")
    if not isinstance(judged, dict):
        raise ReportInconsistent("the report has no SLO verdicts")
    named = judged["contract"]
    ref = contract_ref(root, str(report["case"]), path=path)
    if ref.digest != named["digest"]:
        raise SloContractMismatch(
            f"the report was judged under {named['path']} {named['digest']}; {ref.path} is {ref.digest}. "
            "A report is never re-judged under another contract version: measure again under it"
        )
    if ref.slo != named["slo"]:
        raise ReportInconsistent("the report's recorded slo values differ from the contract it names")
    results = report.get("results", {})
    again = judge(ref, load=results.get("load"), rollback=results.get("rollback_judged"))
    if again["verdicts"] != judged["verdicts"] or again["missed"] != judged["missed"]:
        raise ReportInconsistent(
            "the recorded verdicts are not what the named contract gives for the recorded results"
        )
    return again
