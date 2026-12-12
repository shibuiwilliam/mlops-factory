"""vision scenarios (O03): capture conditions and class prior, confirmed on a labelled audit sample.

Each drift scenario has two windows (the alert needs two consecutive flagged windows) and an audit
step: the last window is checked again once the labels of its audit sample (`AUDIT_SHARE` of its
images, labelled by people) are due under F01's rule (2 hours). Before that the diagnosis is `wait`
(the case confirms input drift with labels); then the concept signal on the audit labels decides.

- `vision-no-drift`: kind: control; transform of dev images (simulated): none; expected: keep monitoring
- `vision-brightness`: kind: injected; transform of dev images (simulated): +`BRIGHTNESS` gray levels
  (clipped); expected: wait, then review (no degradation)
- `vision-contrast`: kind: injected; transform of dev images (simulated): contrast x`CONTRAST` around the
  image mean; expected: wait, then review/improvement by the audit
- `vision-rotation`: kind: injected; transform of dev images (simulated): a quarter turn; expected: wait,
  then improvement case (degradation)
- `vision-class-prior`: kind: injected; transform of dev images (simulated): only classes `PRIOR_CLASSES`;
  expected: wait, then review (label prior, no degradation)
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import numpy as np
import pandas as pd

from mlops_factory.paths import FactoryPaths

from . import transforms as tf
from .frames import ROW_ID, Frame
from .summaries import vision_frame
from .world import CaseWorld, Scorer, label_rule, timeless_scenario

CASE = "vision_demo"
BRIGHTNESS = 80.0
CONTRAST = 0.3
PRIOR_CLASSES = (0, 1, 2)
AUDIT_SHARE = 0.8
SPACING = timedelta(minutes=1)
WINDOWS = 2


def _load(paths: FactoryPaths, split: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    with np.load(paths.data / "splits" / CASE / f"{split}.npz", allow_pickle=False) as z:
        return (
            [str(r) for r in z["row_ids"]],
            np.asarray(z["images"]),
            np.asarray(z["labels"], dtype=np.int64),
        )


def _frame(images: np.ndarray, labels: np.ndarray, scorer: Scorer, ids: list[str] | None) -> Frame:
    from mlops_factory.cases.vision_demo.builder import request_records

    outputs = scorer(request_records(images))
    inputs = vision_frame(images)
    if ids is not None:
        inputs.insert(0, ROW_ID, ids)
    predicted = np.asarray([int(o["label"]) for o in outputs], dtype=np.int64)
    return Frame(inputs, pd.DataFrame({"label": predicted}), labels, predicted.astype(float))


def build(paths: FactoryPaths, candidate: str, *, seed: int = 53) -> CaseWorld:
    scorer = Scorer(paths, candidate)
    tr_ids, tr_img, tr_lab = _load(paths, "train")
    dv_ids, dv_img, dv_lab = _load(paths, "dev")
    reference = _frame(tr_img, tr_lab, scorer, tr_ids)
    dev = _frame(dv_img, dv_lab, scorer, dv_ids)
    rule = label_rule(paths, CASE)
    rows = 20
    prior_pool = np.flatnonzero(np.isin(dv_lab, PRIOR_CLASSES))

    def plain(pos: np.ndarray, _k: int) -> Frame:
        return dev.take(pos)

    def images(fn: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray, int], Frame]:
        def make(pos: np.ndarray, _k: int) -> Frame:
            return _frame(fn(dv_img[pos]), dv_lab[pos], scorer, None)

        return make

    def prior(_pos: np.ndarray, k: int) -> Frame:
        pick = np.random.default_rng(seed + 500 + k).choice(prior_pool, size=rows, replace=True)
        return dev.take(pick)

    specs = [
        ("vision-no-drift", "control", "dev images replayed unchanged", plain),
        (
            "vision-brightness",
            "injected",
            "images brighter by a constant offset",
            images(lambda x: tf.brightness(x, BRIGHTNESS)),
        ),
        (
            "vision-contrast",
            "injected",
            "image contrast reduced around the mean",
            images(lambda x: tf.contrast(x, CONTRAST)),
        ),
        ("vision-rotation", "injected", "images rotated by a quarter turn", images(tf.rotate)),
        ("vision-class-prior", "injected", "only a few classes arrive (class prior shift)", prior),
    ]
    scenarios = tuple(
        timeless_scenario(
            scenario_id=sid,
            case=CASE,
            kind=kind,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            summary=summary,
            index=i,
            windows=WINDOWS,
            rows=rows,
            n_source=len(dev),
            make=make,
            rule=rule,
            spacing=SPACING,
            seed=seed + 97 * i,
            audit=AUDIT_SHARE,
        )
        for i, (sid, kind, summary, make) in enumerate(specs)
    )
    return CaseWorld(
        CASE,
        candidate,
        reference,
        dev,
        scenarios,
        rule,
        dev,
        "all dev images (only 30: not disjoint from the calibration and audit windows, out of sample for"
        " the model only)",
    )
