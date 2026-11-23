"""Draft evaluation thresholds from **dev** baseline predictions (G01).

The numbers are a *proposal* for the evaluation_owner, who decides them and writes a new contract
version. This module never writes `contracts/`; `write_threshold_draft` writes only below the resolved
`.factory/reports/evaluation/<case>/`. Only dev data is accepted (`check_dev_source`): the split must
be `dev`; a source file is mandatory and must exist; it is refused when it lies under
`.factory/operator/` (as given or with symlinks resolved, case-folded as on APFS), when any path
component starts with `acceptance`, or when it is the same inode as a file under an operator area
(hard link). With `dev_row_ids`, every prediction row must be a dev row.

Rules (all from the dev baseline's bootstrap distribution with the contract's CI method/level/resamples;
`se` = standard deviation of the bootstrap replicates, `hw` = half the CI width):

- `absolute_floor`: CI lower bound - `floor_halfwidths` * hw for `maximize` (CI upper bound + ... for
  `minimize`), clipped to the metric's range. With equal acceptance size and no shift, an equally good
  baseline clears it with high probability, while one materially worse than on dev does not.
- `min_improvement`: `se_multiplier` * se (an improvement smaller than the metric's own sampling noise
  on this dev size is not treated as meaningful).
- `non_inferiority_margin` and each slice margin: `se_multiplier` * se of the baseline on the whole
  dev set / on the slice. Slices below `min_samples` get no proposal (None) and a warning.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import stat
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.evaluation.bootstrap import Interval, metric_interval
from mlops_factory.evaluation.gate import (
    check_metric,
    n_classes_from,
    sample_problems,
    sampler_for,
    slice_metric_for,
    truth_for,
)
from mlops_factory.evaluation.metrics import Direction
from mlops_factory.interfaces.evaluation import CASE_KIND, PREDICTION_COLUMNS, TaskKind
from mlops_factory.paths import FactoryPaths

DRAFT_SCHEMA = "factory.threshold_proposal/v1"
DEV_SPLIT = "dev"
ROUND_DIGITS = 6


class ThresholdInputRefused(ValueError):
    """The input is not dev data (acceptance split, operator area, other split)."""


class ThresholdProposalError(ValueError):
    """The dev data cannot support a proposal (metric undefined, ids missing)."""


def _views(path: Path) -> list[Path]:
    """The path as given (made absolute) and with symlinks resolved."""
    views = [path.absolute()]
    with contextlib.suppress(OSError, RuntimeError):
        views.append(path.resolve())
    return views


def _under_operator(path: Path) -> bool:
    for p in _views(path):
        parts = [x.casefold() for x in p.parts]
        if any(a == ".factory" and b == "operator" for a, b in itertools.pairwise(parts)):
            return True
    return False


def _operator_dirs(path: Path, paths: FactoryPaths | None) -> list[Path]:
    """Operator areas that could hold the same file: the project's, and any `.factory/operator`
    above or around the source (found lexically and on disk)."""
    found: list[Path] = [] if paths is None else [paths.operator]
    for p in _views(path):
        for i, part in enumerate(p.parts):
            if part.casefold() == ".factory":
                found.append(Path(*p.parts[: i + 1]) / "operator")
        found.extend(a / ".factory" / "operator" for a in p.parents if (a / ".factory" / "operator").is_dir())
    unique: dict[str, Path] = {}
    for d in found:
        with contextlib.suppress(OSError, RuntimeError):
            unique.setdefault(str(d.resolve()), d)
    return list(unique.values())


def _same_file_under(dirs: list[Path], st: os.stat_result) -> bool:
    """True when a file below `dirs` is the same inode (hard link, or symlink target) as `st`."""
    for d in dirs:
        if not d.is_dir():
            continue
        for dirpath, _dirs, files in os.walk(d, followlinks=False):
            for name in files:
                try:
                    other = os.stat(os.path.join(dirpath, name))
                except OSError:
                    continue
                if (other.st_dev, other.st_ino) == (st.st_dev, st.st_ino):
                    return True
    return False


def check_dev_source(
    split: str,
    source: str | os.PathLike[str] | None,
    *,
    acceptance_split: str = "acceptance",
    paths: FactoryPaths | None = None,
) -> Path:
    """Raise `ThresholdInputRefused` unless `split` is dev and `source` is an existing file that is not
    acceptance data. Returns the resolved source path.

    Refused: a missing source; a path under `.factory/operator/` (as given or with symlinks resolved,
    case-folded); any path component starting with the acceptance split's name (`acceptance.v2.parquet`,
    `.../acceptance/dev.parquet`); a file that is the same inode as a file under an operator area (a hard
    link or symlink to acceptance data under another name)."""
    name = split.strip().casefold()
    prefix = acceptance_split.casefold()
    if name == prefix:
        raise ThresholdInputRefused(
            f"split {split!r} is the acceptance split: thresholds are proposed from dev only"
        )
    if name != DEV_SPLIT:
        raise ThresholdInputRefused(f"thresholds are proposed from the dev split only, got {split!r}")
    if source is None:
        raise ThresholdInputRefused("a source file is required to show that the predictions are dev data")
    path = Path(source)
    if _under_operator(path):
        raise ThresholdInputRefused(
            ".factory/operator holds acceptance rows and labels: refused for threshold proposals"
        )
    for view in _views(path):
        hit = next((part for part in view.parts if part.casefold().startswith(prefix)), None)
        if hit is not None:
            raise ThresholdInputRefused(f"path component {hit!r} names the acceptance split: dev only")
    try:
        st = os.stat(path)
    except OSError:
        raise ThresholdInputRefused(
            f"source {path.name} does not exist: its origin cannot be checked"
        ) from None
    if not stat.S_ISREG(st.st_mode):
        raise ThresholdInputRefused(f"source {path.name} is not a regular file")
    if _same_file_under(_operator_dirs(path, paths), st):
        raise ThresholdInputRefused(f"{path.name} is the same file as one under .factory/operator: refused")
    return path.resolve()


def check_dev_rows(row_ids: np.ndarray | pd.Series, dev_row_ids: Collection[str]) -> None:
    """Every prediction row must be a dev row (counts only in the message, no ids)."""
    ids = pd.Index(np.asarray(row_ids).astype(str))
    if ids.has_duplicates:
        raise ThresholdProposalError("row_id is not unique")
    outside = int((~ids.isin(pd.Index([str(x) for x in dev_row_ids]))).sum())
    if outside:
        raise ThresholdInputRefused(f"{outside} of {len(ids)} prediction rows are not in the dev split")


def dev_row_ids_from_assignment(path: str | os.PathLike[str]) -> frozenset[str]:
    """Dev row ids from `.factory/data/splits/<case>/assignment.parquet` (row_id -> split)."""
    frame = pd.read_parquet(Path(path), columns=["row_id", "split"])
    return frozenset(frame.loc[frame["split"].astype(str) == DEV_SPLIT, "row_id"].astype(str))


def read_dev_predictions(
    path: str | os.PathLike[str],
    kind: TaskKind,
    *,
    dev_row_ids: Collection[str] | None = None,
    paths: FactoryPaths | None = None,
) -> pd.DataFrame:
    """Read a saved dev prediction file (`.../predictions/<model>/dev.parquet`) after the source check;
    with `dev_row_ids`, every `row_id` must be a dev row."""
    p = Path(path)
    if p.stem.casefold() != DEV_SPLIT:
        raise ThresholdInputRefused(f"expected a dev prediction file (dev.parquet), got {p.name}")
    resolved = check_dev_source(DEV_SPLIT, p, paths=paths)
    frame = pd.read_parquet(resolved)
    missing = [c for c in PREDICTION_COLUMNS[kind] if c not in frame.columns]
    if missing:
        raise ThresholdProposalError(f"{p.name}: missing prediction columns {missing}")
    if frame["row_id"].duplicated().any():
        raise ThresholdProposalError(f"{p.name}: row_id is not unique")
    if dev_row_ids is not None:
        check_dev_rows(frame["row_id"], dev_row_ids)
    return frame


RULES: dict[str, str] = {
    "absolute_floor": "dev CI bound on the worse side - floor_halfwidths * CI half-width (clipped to range)",
    "min_improvement": "se_multiplier * bootstrap SE of the dev baseline metric",
    "non_inferiority_margin": "se_multiplier * bootstrap SE of the dev baseline metric",
    "slices": "se_multiplier * bootstrap SE of the dev baseline metric on the slice; None if too small",
}


@dataclass(frozen=True)
class ThresholdProposal:
    case: str
    contract_digest: str
    contract_version: int
    metric: str
    direction: Direction
    source: str
    source_digest: str
    dev_rows_checked: bool
    baseline: Interval
    n: int
    absolute_floor: float
    min_improvement: float
    non_inferiority_margin: float
    slice_margins: dict[str, float | None]
    seed: int
    floor_halfwidths: float
    se_multiplier: float
    warnings: tuple[str, ...] = ()
    split: str = DEV_SPLIT
    rules: dict[str, str] = field(default_factory=lambda: dict(RULES))

    def to_document(self) -> dict[str, Any]:
        """JSON-safe draft with aggregates only (no rows, labels or predictions)."""
        b = self.baseline
        return {
            "schema_version": DRAFT_SCHEMA,
            "status": "draft",
            "requires_confirmation_by": "evaluation_owner",
            "note": (
                "Proposal only. The evaluation_owner decides the values and records them as a new "
                "evaluation contract version before the acceptance set is opened."
            ),
            "case": self.case,
            "evaluation_contract": self.contract_digest,
            "contract_version": self.contract_version,
            "source_split": self.split,
            "source": self.source,
            "source_digest": self.source_digest,
            "dev_rows_checked": self.dev_rows_checked,
            "metric": {"name": self.metric, "direction": self.direction},
            "baseline_dev": {
                "value": b.value,
                "ci_low": b.low,
                "ci_high": b.high,
                "se": b.se,
                "level": b.level,
                "method": b.method,
                "resamples": b.resamples,
                "undefined_resamples": b.undefined,
                "n": self.n,
                "seed": self.seed,
            },
            "proposed": {
                "absolute_floor": self.absolute_floor,
                "min_improvement": self.min_improvement,
                "non_inferiority_margin": self.non_inferiority_margin,
                "slices": dict(sorted(self.slice_margins.items())),
            },
            "parameters": {"floor_halfwidths": self.floor_halfwidths, "se_multiplier": self.se_multiplier},
            "rules": dict(self.rules),
            "warnings": list(self.warnings),
        }


def _r(x: float) -> float:
    return round(float(x), ROUND_DIGITS)


def propose_thresholds(
    contract: EvaluationContract,
    y_true: np.ndarray,
    baseline: np.ndarray,
    *,
    split: str,
    source: str | os.PathLike[str] | None,
    row_ids: np.ndarray | None = None,
    dev_row_ids: Collection[str] | None = None,
    paths: FactoryPaths | None = None,
    slices: Mapping[str, np.ndarray] | None = None,
    clusters: np.ndarray | None = None,
    blocks: np.ndarray | None = None,
    days: np.ndarray | None = None,
    metric_params: Mapping[str, Mapping[str, float]] | None = None,
    seed: int = 0,
    block_length: int | None = None,
    slice_metric: str | None = None,
    floor_halfwidths: float = 1.0,
    se_multiplier: float = 1.0,
) -> ThresholdProposal:
    """Propose thresholds from the dev predictions of the baseline model (a draft, see module doc).

    `source` (required) is the dev prediction file the arrays were read from; it is checked by
    `check_dev_source` and its digest is recorded. With `dev_row_ids` (e.g. from
    `dev_row_ids_from_assignment`), `row_ids` aligned with the arrays are required and must all be
    dev rows."""
    resolved = check_dev_source(split, source, acceptance_split=contract.acceptance_split, paths=paths)
    if floor_halfwidths < 0 or se_multiplier <= 0:
        raise ValueError("floor_halfwidths must be >= 0 and se_multiplier > 0")
    metric = check_metric(contract.primary_metric, contract.case)
    kind = CASE_KIND[contract.case]
    n = len(y_true)
    if len(baseline) != n:
        raise ThresholdProposalError("baseline predictions are not aligned with y_true")
    if dev_row_ids is not None:
        if row_ids is None:
            raise ThresholdInputRefused("row_ids are needed to check the rows against dev_row_ids")
        if len(row_ids) != n:
            raise ThresholdProposalError("row_ids are not aligned with y_true")
        check_dev_rows(row_ids, dev_row_ids)
    params = {k: dict(v) for k, v in (metric_params or {}).items()}
    p = params.get(metric.name, {})
    n_classes = n_classes_from(p)
    if kind == "multiclass" and n_classes is None:
        raise ThresholdProposalError(
            "n_classes is required for a multiclass metric (classes are not inferred)"
        )
    warnings = [
        f"dev below contract minimum ({code}): {detail}"
        for code, detail in sample_problems(
            kind, y_true, contract.min_samples, clusters=clusters, blocks=blocks, n_classes=n_classes
        )
    ]
    truth = truth_for(metric, y_true, days)
    sampler, why = sampler_for(contract.ci, n, clusters, blocks, block_length)
    if truth is None or sampler is None:
        raise ThresholdProposalError(f"cannot bootstrap the dev baseline: {why or 'day ids missing'}")
    ci = contract.ci
    iv = metric_interval(
        metric.fn,
        truth,
        baseline,
        sampler=sampler,
        resamples=ci.resamples,
        level=ci.level,
        seed=seed,
        params=p,
    )
    if not iv.ok or iv.se is None:
        raise ThresholdProposalError(f"dev baseline {metric.name} has no usable CI: {iv.reason}")
    assert iv.low is not None and iv.high is not None
    half = (iv.high - iv.low) / 2.0
    lo_bound, hi_bound = metric.bounds
    if metric.direction == "maximize":
        floor = max(lo_bound, iv.low - floor_halfwidths * half)
    else:
        floor = min(hi_bound, iv.high + floor_halfwidths * half)

    slice_margins: dict[str, float | None] = {}
    s_metric = slice_metric_for(contract, slice_metric)
    sp = params.get(s_metric.name, {})
    for spec in contract.slices:
        mask = (slices or {}).get(spec.name)
        if mask is None:
            slice_margins[spec.name] = None
            warnings.append(f"slice {spec.name!r}: mask not provided, no margin proposed")
            continue
        m = np.asarray(mask, dtype=bool)
        if m.shape != (n,):
            raise ThresholdProposalError(f"slice {spec.name!r} mask is not aligned with the rows")
        sub_c = None if clusters is None else np.asarray(clusters)[m]
        sub_b = None if blocks is None else np.asarray(blocks)[m]
        y = y_true[m]
        problems = sample_problems(
            kind, y, spec.min_samples or contract.min_samples, clusters=sub_c, blocks=sub_b, is_slice=True
        )
        s_truth = truth_for(s_metric, y, None if days is None else np.asarray(days)[m])
        s_sampler, _why = sampler_for(ci, len(y), sub_c, sub_b, block_length)
        if problems or s_truth is None or s_sampler is None:
            slice_margins[spec.name] = None
            detail = "; ".join(d for _c, d in problems) or "ids missing"
            warnings.append(f"slice {spec.name!r}: too small on dev ({detail}), no margin proposed")
            continue
        s_iv = metric_interval(
            s_metric.fn,
            s_truth,
            baseline[m],
            sampler=s_sampler,
            resamples=ci.resamples,
            level=ci.level,
            seed=seed,
            label=f"slice:{spec.name}",
            params=sp,
        )
        if not s_iv.ok or s_iv.se is None:
            slice_margins[spec.name] = None
            warnings.append(f"slice {spec.name!r}: {s_metric.name} has no usable CI ({s_iv.reason})")
            continue
        slice_margins[spec.name] = _r(se_multiplier * s_iv.se)

    return ThresholdProposal(
        case=contract.case,
        contract_digest=contract.content_digest(),
        contract_version=contract.version,
        metric=metric.name,
        direction=metric.direction,
        source=str(source),
        source_digest=digest_file(resolved),
        dev_rows_checked=dev_row_ids is not None,
        baseline=iv,
        n=n,
        absolute_floor=_r(floor),
        min_improvement=_r(se_multiplier * iv.se),
        non_inferiority_margin=_r(se_multiplier * iv.se),
        slice_margins=slice_margins,
        seed=seed,
        floor_halfwidths=floor_halfwidths,
        se_multiplier=se_multiplier,
        warnings=tuple(warnings),
    )


def write_threshold_draft(proposal: ThresholdProposal, paths: FactoryPaths) -> Path:
    """Write the draft below `.factory/reports/evaluation/<case>/`, never anywhere else.

    The destination is resolved (following any symlink in `.factory/reports/...`) and must lie under
    `<resolved .factory>/reports/evaluation` and outside `contracts/`; it is checked again after the
    directories are created, and the file is replaced atomically (a symlink at the destination is
    replaced, not followed)."""
    name = f"threshold-proposal-v{proposal.contract_version}.json"
    target = paths.reports / "evaluation" / proposal.case / name

    def checked() -> Path:
        base = paths.factory.resolve() / "reports" / "evaluation"
        dest = target.resolve()
        contracts_dir = (paths.root / "contracts").resolve()
        if not dest.is_relative_to(base) or dest == base:
            raise ThresholdInputRefused(f"threshold drafts are written only below {base}, not to {dest}")
        if dest.is_relative_to(contracts_dir):
            raise ThresholdInputRefused("threshold drafts are never written into contracts/")
        return dest

    checked()
    target.parent.mkdir(parents=True, exist_ok=True)
    dest = checked()
    fd, tmp_name = tempfile.mkstemp(prefix=".threshold-proposal-", suffix=".tmp", dir=dest.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    proposal.to_document(), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
                )
                + "\n"
            )
        os.replace(tmp_name, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return dest
