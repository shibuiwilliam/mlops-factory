"""What a Green slot must pass before a route may switch to it (S05).

1. **Warm-up / readiness** (`wait_ready`): the worker's `/readyz` answers 200 *after* its warm-up
   for exactly the candidate (and case) it was started for. A worker that exits, reports a failed
   warm-up or does not become ready within the timeout is unhealthy (`GreenUnhealthy`).
2. **Compatibility** (`compatibility_problems`, the deployment contract's `compatibility_checks`):
   input and output schema digests equal to the current release's (from both frozen candidate
   manifests and from what the Green worker itself reports), and the release bundle carries its
   preprocessing (`transform/...`) and its threshold/configuration (`config/...`) artifacts, so a
   rollback restores them with the model.
3. **Shadow** (`shadow`): the same records go through the current release's and Green's verified
   Predictors (`serving.loader.load_predictor`: the bundle re-hashed, the case loader, the same
   `predict` the workers run), one model at a time, in the controller process - **never through a
   worker**, so a shadow prediction is never recorded as a client prediction (no
   `prediction_requests` / `prediction_events` row, nothing in the events export or a drift
   window). Green must answer every record with outputs of the same fields as the current release,
   within the contract's error rate and its p95 latency (here: the Predictor's own inference time
   per request-sized chunk, not the HTTP path). Differing outputs are counted and reported, not
   refused (a new model is expected to differ; its quality was decided by the acceptance
   evaluation). Only counts, latencies and exception class names are kept: never a record, an
   output value or a predictor message. The Green *worker* itself is checked by its warm-up and
   `/readyz` (step 1) and, after the switch, by `ReleaseController.guard`.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.contracts import DeploymentContract
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.contracts.registry import load_document
from mlops_factory.interfaces.predictor import Predictor
from mlops_factory.paths import FactoryPaths

from .slots import Slot


class GreenUnhealthy(RuntimeError):
    pass


class Incompatible(RuntimeError):
    pass


class ShadowFailed(RuntimeError):
    def __init__(self, message: str, report: ShadowReport) -> None:
        super().__init__(message)
        self.report = report


def client(timeout_s: float = 5.0) -> httpx.Client:
    return httpx.Client(
        trust_env=False, timeout=httpx.Timeout(timeout_s, connect=2.0), follow_redirects=False
    )


def get_json(url: str, timeout_s: float = 2.0) -> tuple[int, Any]:
    try:
        with client(timeout_s) as c:
            r = c.get(url)
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, None
    except httpx.HTTPError:
        return 0, None


def deployment_contract(paths: FactoryPaths, case: str) -> DeploymentContract:
    doc = load_document(
        paths.root / "contracts" / "cases" / case / "deployment.yaml", expect=DeploymentContract
    )
    if not isinstance(doc, DeploymentContract) or doc.case != case:
        raise ValueError(f"contracts/cases/{case}/deployment.yaml is not a {case} deployment contract")
    return doc


def wait_ready(
    slot: Slot,
    *,
    case: str,
    timeout_s: float,
    poll_s: float = 0.2,
    beat: Callable[[], object] | None = None,
) -> dict[str, Any]:
    """The worker's `/readyz` body once it is ready for its candidate, else GreenUnhealthy.
    `beat()` is called on every poll (the caller renews its lease while it waits)."""
    deadline = time.monotonic() + timeout_s
    last = "no answer"
    while True:
        if beat is not None:
            beat()
        if not slot.alive():
            code = slot.exit_code()
            raise GreenUnhealthy(
                f"the worker for {slot.candidate} on port {slot.port} exited"
                + (f" with code {code}" if code is not None else "")
                + f" before it was ready ({last})"
            )
        status, body = get_json(slot.upstream + "/readyz")
        if status == 200 and isinstance(body, dict):
            if body.get("candidate") == slot.candidate and body.get("case") == case:
                return body
            last = "it reports another candidate or case"
        elif isinstance(body, dict) and body.get("status") == "failed":
            raise GreenUnhealthy(f"the worker's warm-up failed: {str(body.get('detail', ''))[:200]}")
        elif status:
            last = f"/readyz {status}"
        if time.monotonic() > deadline:
            raise GreenUnhealthy(
                f"the worker on port {slot.port} was not ready within {timeout_s:g} s ({last})"
            )
        time.sleep(poll_s)


def _artifact(manifest: CandidateManifest, prefix: str) -> str | None:
    found = sorted(a.digest for a in manifest.artifacts if a.path.startswith(prefix))
    return found[0] if found else None


def preprocess_digest(manifest: CandidateManifest) -> str | None:
    return _artifact(manifest, "transform/")


def config_digest(manifest: CandidateManifest) -> str | None:
    return _artifact(manifest, "config/")


def compatibility_problems(
    current: CandidateManifest, green: CandidateManifest, ready: Mapping[str, Any], green_digest: str
) -> list[str]:
    problems: list[str] = []
    if ready.get("candidate") != green_digest:
        problems.append("the Green worker does not report the Green candidate")
    if green.case != current.case:
        problems.append(f"Green is a {green.case} candidate, the current release serves {current.case}")
    for name in ("input_schema", "output_schema"):
        want = getattr(current, name)
        if getattr(green, name) != want:
            problems.append(f"{name} digest {getattr(green, name)} differs from the current release's {want}")
        if ready.get(name) != getattr(green, name):
            problems.append(f"the Green worker serves {name} {ready.get(name)}, not its candidate's")
    if preprocess_digest(green) is None:
        problems.append("the release bundle has no preprocessing artifact (transform/...)")
    if config_digest(green) is None:
        problems.append("the release bundle has no threshold/configuration artifact (config/...)")
    return problems


@dataclass(frozen=True)
class ShadowPolicy:
    max_error_rate: float
    p95_latency_ms: float
    min_records: int = 1

    @classmethod
    def from_contract(cls, contract: DeploymentContract) -> ShadowPolicy:
        return cls(
            max_error_rate=float(contract.slo.max_error_rate),
            p95_latency_ms=float(contract.slo.p95_latency_ms),
        )


@dataclass(frozen=True)
class ShadowReport:
    records: int
    requests: int
    compared: int  # records answered by both
    differing: int  # of those, records whose outputs differ
    green_status: dict[str, int] = field(default_factory=dict)
    blue_status: dict[str, int] = field(default_factory=dict)
    green_p95_ms: float | None = None
    blue_p95_ms: float | None = None
    green_error_rate: float = 0.0
    problems: tuple[str, ...] = ()
    passed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def _p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)], 3)


PredictorSource = Callable[[str], Predictor]  # candidate digest -> verified, warmed Predictor


def bundle_predictors(paths: FactoryPaths) -> PredictorSource:
    """The production source: the verified bundle through the case loader, warmed up."""
    from mlops_factory.serving.loader import load_predictor

    def load(candidate: str) -> Predictor:
        return load_predictor(paths, candidate, warmup=True).predictor

    return load


def _run(predictor: Predictor, chunks: list[list[Mapping[str, Any]]]) -> list[tuple[str, Any, float]]:
    out: list[tuple[str, Any, float]] = []
    for chunk in chunks:
        t0 = time.perf_counter()
        try:
            got: Any = predictor.predict(chunk)
            status = "ok"
        except Exception as exc:  # noqa: BLE001 - the class name only: messages may quote values
            got, status = None, type(exc).__name__
        out.append((status, got, (time.perf_counter() - t0) * 1000.0))
    return out


def shadow(
    source: PredictorSource,
    current: str,
    green: str,
    records: Sequence[Mapping[str, Any]],
    *,
    max_batch: int,
    policy: ShadowPolicy,
    beat: Callable[[], object] | None = None,
) -> ShadowReport:
    """Run `records` through the current release's and Green's Predictors, one model in memory at a
    time (see the module docstring); never raises for a bad Green."""
    batch = max(1, int(max_batch))
    chunks = [list(records[i : i + batch]) for i in range(0, len(records), batch)]
    blue = _run(source(current), chunks)  # the current model is released before Green's is loaded
    if beat is not None:
        beat()
    green_runs = _run(source(green), chunks)
    if beat is not None:
        beat()
    green_status: Counter[str] = Counter(st for st, _, _ in green_runs)
    blue_status: Counter[str] = Counter(st for st, _, _ in blue)
    compared = differing = green_failed_records = 0
    problems: list[str] = []
    for chunk, (b_st, b_out, _), (g_st, g_out, _) in zip(chunks, blue, green_runs, strict=True):
        if g_st != "ok" or not isinstance(g_out, list) or len(g_out) != len(chunk):
            green_failed_records += len(chunk)
            if g_st == "ok":
                problems.append("Green returned another number of outputs than records")
            continue
        if b_st != "ok" or not isinstance(b_out, list) or len(b_out) != len(chunk):
            continue
        for b, g in zip(b_out, g_out, strict=True):
            compared += 1
            if not isinstance(g, dict) or not isinstance(b, dict) or set(g) != set(b):
                problems.append("Green's outputs have other fields than the current release's")
                differing += 1
            else:
                try:
                    same = digest_json(g) == digest_json(b)
                except (TypeError, ValueError):
                    problems.append("Green's outputs are not finite JSON values")
                    same = False
                differing += int(not same)
    n_records = len(records)
    rate = green_failed_records / n_records if n_records else 1.0
    if n_records < policy.min_records:
        problems.append(f"the shadow sample has {n_records} record(s), fewer than {policy.min_records}")
    if rate > policy.max_error_rate:
        bad = {k: v for k, v in green_status.items() if k != "ok"}
        problems.append(f"Green failed {green_failed_records} of {n_records} shadow record(s) {bad}")
    g95 = _p95([ms for _, _, ms in green_runs])
    if g95 is not None and g95 > policy.p95_latency_ms:
        problems.append(f"Green's p95 inference latency {g95:g} ms exceeds {policy.p95_latency_ms:g} ms")
    problems = list(dict.fromkeys(problems))
    return ShadowReport(
        records=n_records,
        requests=len(chunks),
        compared=compared,
        differing=differing,
        green_status=dict(green_status),
        blue_status=dict(blue_status),
        green_p95_ms=g95,
        blue_p95_ms=_p95([ms for _, _, ms in blue]),
        green_error_rate=round(rate, 6),
        problems=tuple(problems),
        passed=not problems,
    )
