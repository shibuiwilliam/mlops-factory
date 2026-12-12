"""Spam threshold chosen on dev under a ham false-positive-rate cap (U06).

Rule: a text is labelled `spam` when `spam_score >= threshold` (`interfaces/cases.py`, N1 outputs).
The threshold is the *lowest observed dev score* at which at most `floor(cap * n_ham)` dev ham
messages are labelled spam (recall is as high as the cap allows). Tied scores are never split, so
the dev ham false-positive rate never exceeds the cap. When even the highest score would exceed the
budget (e.g. `cap * n_ham < 1` with a ham at the top), the threshold is the next float above the
highest dev score (no dev message is labelled spam).

This uses the dev labels of ham rows (dev is the exploration split; acceptance never enters). The
cap (`ham_fpr_cap` in `pipelines/nlp_demo/params.yaml`, 0.01) is a **proposal pending the business
owner**: the loss assumptions of contracts/cases/nlp_demo/business.yaml are empty.

Its **status is derived from the protected autonomy contract, never taken from params** (review fix:
params are agent-writable). `cap_status` reads `contracts/cases/nlp_demo/autonomy.yaml`: without a
`human_decisions` item `ham-fpr-cap` decided by the business owner the status is
`proposal_pending_business_owner`; a decided item must name exactly the configured value
(`value_ref: pipelines/nlp_demo/params.yaml train.ham_fpr_cap=<value>`) and gives
`approved_by_business_owner_<decided date>`. A params file that states another status, or a
decision for another value, stops training. The status is recorded with the threshold, in MLflow and
in the candidate's `inference_config`; freezing derives it again and refuses a mismatch.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mlops_factory.cases.nlp_demo import CAP_STATUS_PENDING, LABEL_RULE
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.contracts import AutonomyContract
from mlops_factory.contracts.registry import load_document

CAP_DECISION = "ham-fpr-cap"
AUTONOMY_CONTRACT = "contracts/cases/nlp_demo/autonomy.yaml"
# A decision records the path as it was when the person decided (`pipelines/nlp/...`); the autonomy contract
# copy of `nlp_demo` keeps that text (ADR-0086), so both spellings of the path name the same params file.
_VALUE_REF = re.compile(
    r"pipelines/nlp(?:_demo)?/params\.yaml train\.ham_fpr_cap=([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
)


class CapStatusError(ValueError):
    """The cap's status cannot be derived, or params / the decision disagree with the contract."""


def cap_status(root: Path, cap: float) -> str:
    """The status of `cap` from the protected autonomy contract (never from params)."""
    doc = load_document(root / AUTONOMY_CONTRACT, expect=AutonomyContract)
    assert isinstance(doc, AutonomyContract)
    items = [d for d in doc.human_decisions if d.item == CAP_DECISION]
    if not items:
        return CAP_STATUS_PENDING
    if len(items) > 1:
        raise CapStatusError(f"the autonomy contract lists {len(items)} {CAP_DECISION} decisions")
    item = items[0]
    if item.status != "decided":
        return CAP_STATUS_PENDING
    if item.owner_role != Role.business_owner or item.decided_at is None:
        raise CapStatusError(f"{CAP_DECISION} must be decided by the business_owner")
    m = _VALUE_REF.fullmatch((item.value_ref or "").strip())
    if m is None or float(m.group(1)) != float(cap):
        raise CapStatusError(f"the decided {CAP_DECISION} is not the configured train.ham_fpr_cap {cap!r}")
    return f"approved_by_business_owner_{item.decided_at:%Y-%m-%d}"


def check_claimed_status(claimed: object, derived: str) -> None:
    """Params may repeat the derived status; any other value is refused."""
    if claimed is not None and claimed != derived:
        raise CapStatusError(
            "params state a ham_fpr_cap_status the protected contract does not record "
            f"(contract: {derived}); the status is derived from {AUTONOMY_CONTRACT}"
        )


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    ham_fpr_cap: float
    ham_alerts: int
    n_ham: int
    alerts: int
    n: int

    @property
    def ham_false_positive_rate(self) -> float:
        return self.ham_alerts / self.n_ham

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "threshold": self.threshold,
            "ham_fpr_cap": self.ham_fpr_cap,
            "dev_ham_false_positive_rate": self.ham_false_positive_rate,
            "dev_ham_alerts": self.ham_alerts,
            "dev_ham_rows": self.n_ham,
            "dev_spam_labelled": self.alerts,
            "dev_rows": self.n,
            "rule": LABEL_RULE,
        }


def select_threshold(scores: np.ndarray, y_true: np.ndarray, ham_fpr_cap: float) -> ThresholdChoice:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true)
    if s.ndim != 1 or s.size == 0 or y.shape != s.shape:
        raise ValueError("need non-empty, aligned 1-d dev scores and labels")
    if not np.isfinite(s).all():
        raise ValueError("dev scores must be finite")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("dev labels must be 0 (ham) / 1 (spam)")
    cap = float(ham_fpr_cap)
    if not (math.isfinite(cap) and 0.0 < cap < 1.0):
        raise ValueError(f"ham_fpr_cap must be in (0, 1), got {ham_fpr_cap!r}")
    ham = np.sort(s[y == 0])
    n_ham = int(ham.size)
    if n_ham == 0:
        raise ValueError("dev has no ham rows: the ham false-positive rate is undefined")
    budget = math.floor(cap * n_ham)
    values = np.unique(s)
    ham_at_or_above = n_ham - np.searchsorted(ham, values, side="left")  # non-increasing in the value
    ok = ham_at_or_above <= budget
    threshold = float(values[ok][0]) if ok.any() else float(np.nextafter(values[-1], np.inf))
    ham_alerts = int((ham >= threshold).sum())
    if ham_alerts > budget:  # pragma: no cover - guaranteed by construction; a second check
        raise AssertionError("threshold selection exceeded the ham false-positive budget")
    return ThresholdChoice(
        threshold=threshold,
        ham_fpr_cap=cap,
        ham_alerts=ham_alerts,
        n_ham=n_ham,
        alerts=int((s >= threshold).sum()),
        n=int(s.size),
    )
