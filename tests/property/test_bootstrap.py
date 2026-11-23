"""G01: paired / cluster / moving-block bootstrap CIs are deterministic and contain known differences."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlops_factory.evaluation import bootstrap as bs
from mlops_factory.evaluation.metrics import accuracy, average_precision, mae

METHODS = ("paired_bootstrap", "cluster_bootstrap", "block_bootstrap")
FAST = settings(max_examples=25, deadline=None)


def _sampler(method: str, n: int, groups: int) -> bs.Sampler:
    rows = np.arange(n)
    return bs.make_sampler(
        method,  # type: ignore[arg-type]
        n,
        clusters=rows % groups,
        blocks=rows // max(1, n // groups),
    )


@st.composite
def regression_case(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, str, int]:
    n = draw(st.integers(6, 30))
    y = np.array(draw(st.lists(st.floats(0, 100), min_size=n, max_size=n)))
    cand = y + np.array(draw(st.lists(st.floats(-5, 5), min_size=n, max_size=n)))
    base = y + np.array(draw(st.lists(st.floats(-5, 5), min_size=n, max_size=n)))
    return (
        y,
        cand,
        base,
        draw(st.integers(2, 5)),
        draw(st.sampled_from(METHODS)),
        draw(st.integers(0, 2**32 - 1)),
    )


@FAST
@given(regression_case())
def test_same_seed_gives_the_same_interval(
    case: tuple[np.ndarray, np.ndarray, np.ndarray, int, str, int],
) -> None:
    y, cand, base, groups, method, seed = case
    kw = {"direction": "minimize", "resamples": 60, "level": 0.9, "seed": seed}
    first = bs.paired_interval(mae, y, cand, base, sampler=_sampler(method, len(y), groups), **kw)  # type: ignore[arg-type]
    again = bs.paired_interval(mae, y, cand, base, sampler=_sampler(method, len(y), groups), **kw)  # type: ignore[arg-type]
    assert first == again
    assert first.delta.method == method


@FAST
@given(regression_case(), st.floats(0.01, 3.0))
def test_constant_shift_is_recovered_by_every_method(
    case: tuple[np.ndarray, np.ndarray, np.ndarray, int, str, int], d: float
) -> None:
    """Every candidate error is the baseline error minus d, so the MAE difference is d on any resample."""
    y, _cand, base, groups, method, seed = case
    base_err = np.abs(base - y) + d
    baseline = y + base_err
    candidate = y + (base_err - d)
    out = bs.paired_interval(
        mae,
        y,
        candidate,
        baseline,
        direction="minimize",  # positive delta = candidate better
        sampler=_sampler(method, len(y), groups),
        resamples=40,
        level=0.95,
        seed=seed,
    )
    assert out.delta.ok
    assert out.delta.value == pytest.approx(d, abs=1e-9)
    assert out.delta.low == pytest.approx(d, abs=1e-9)
    assert out.delta.high == pytest.approx(d, abs=1e-9)


@FAST
@given(regression_case())
def test_swapping_candidate_and_baseline_negates_the_delta(
    case: tuple[np.ndarray, np.ndarray, np.ndarray, int, str, int],
) -> None:
    y, cand, base, groups, method, seed = case
    kw = {"direction": "minimize", "resamples": 50, "level": 0.9, "seed": seed}
    ab = bs.paired_interval(mae, y, cand, base, sampler=_sampler(method, len(y), groups), **kw).delta  # type: ignore[arg-type]
    ba = bs.paired_interval(mae, y, base, cand, sampler=_sampler(method, len(y), groups), **kw).delta  # type: ignore[arg-type]
    assert ab.value == pytest.approx(-ba.value, abs=1e-9)  # type: ignore[operator]
    assert ab.low == pytest.approx(-ba.high, abs=1e-9)  # type: ignore[operator]
    assert ab.high == pytest.approx(-ba.low, abs=1e-9)  # type: ignore[operator]


@FAST
@given(st.lists(st.integers(1, 4), min_size=2, max_size=8), st.integers(0, 2**32 - 1))
def test_cluster_resamples_contain_whole_clusters(sizes: list[int], seed: int) -> None:
    clusters = np.repeat(np.arange(len(sizes)) * 7 + 3, sizes)  # arbitrary ids, contiguous rows
    rows = np.random.default_rng(seed).permutation(len(clusters))
    clusters = clusters[rows]  # rows of a cluster are scattered
    sampler = bs.ClusterSampler(clusters)
    idx = sampler.draw(np.random.default_rng(seed))
    drawn = Counter(clusters[idx].tolist())
    size = Counter(clusters.tolist())
    assert all(count % size[c] == 0 for c, count in drawn.items())
    assert sum(count // size[c] for c, count in drawn.items()) == len(sizes)  # one draw per cluster


@FAST
@given(st.integers(2, 40), st.integers(1, 6), st.integers(0, 2**32 - 1))
def test_moving_blocks_are_runs_of_consecutive_units(units: int, block: int, seed: int) -> None:
    days = np.repeat(np.arange(units) * 10, 3)  # 3 rows per day, ids sorted = time order
    sampler = bs.MovingBlockSampler(days, block_length=block)
    seq = sampler.unit_sequence(np.random.default_rng(seed))
    length = min(block, units)
    assert len(seq) == units
    for start in range(0, units, length):
        run = seq[start : start + length]
        assert (np.diff(run) == 1).all()
    assert len(sampler.draw(np.random.default_rng(seed))) == 3 * units


def test_known_accuracy_difference_is_inside_every_ci() -> None:
    """Exactly 85% vs 75% correct: the true paired difference 0.10 is inside every CI and 0 is not."""
    n = 3000
    rng = np.random.default_rng(11)
    y = rng.integers(0, 10, size=n)
    cand_ok = np.zeros(n, bool)
    cand_ok[rng.choice(n, size=int(0.85 * n), replace=False)] = True
    base_ok = np.zeros(n, bool)
    base_ok[rng.choice(n, size=int(0.75 * n), replace=False)] = True
    cand = np.where(cand_ok, y, (y + 1) % 10)
    base = np.where(base_ok, y, (y + 1) % 10)
    rows = np.arange(n)
    for method in METHODS:
        sampler = bs.make_sampler(method, n, clusters=rows // 3, blocks=rows // 30)  # type: ignore[arg-type]
        out = bs.paired_interval(
            accuracy, y, cand, base, direction="maximize", sampler=sampler, resamples=400, level=0.95, seed=5
        )
        assert out.delta.value == pytest.approx(0.10)
        assert out.delta.low < 0.10 < out.delta.high, method  # type: ignore[operator]
        assert out.delta.low > 0, method  # type: ignore[operator]
        assert out.candidate.low < 0.85 < out.candidate.high  # type: ignore[operator]


def test_cluster_bootstrap_widens_the_ci_for_repeated_rows() -> None:
    """5 identical rows per customer carry the information of one row: the cluster CI must be wider."""
    rng = np.random.default_rng(2)
    k = 200
    y = np.repeat(rng.integers(0, 2, size=k), 5)
    pred = np.repeat(rng.integers(0, 2, size=k), 5)
    customers = np.repeat(np.arange(k), 5)
    kw = {"resamples": 400, "level": 0.95, "seed": 1}
    rows = bs.metric_interval(accuracy, y, pred, sampler=bs.RowSampler(len(y)), **kw)  # type: ignore[arg-type]
    clus = bs.metric_interval(accuracy, y, pred, sampler=bs.ClusterSampler(customers), **kw)  # type: ignore[arg-type]
    assert clus.width > 1.8 * rows.width  # type: ignore[operator]  # about sqrt(5) = 2.24


def test_undefined_resamples_are_counted_and_can_make_the_ci_unusable() -> None:
    y = np.zeros(40, int)
    y[[3, 17]] = 1  # 2 positives: about (38/40)^40 = 13% of resamples have none
    score = np.linspace(0, 1, 40)
    sampler = bs.RowSampler(40)
    strict = bs.metric_interval(
        average_precision,
        y,
        score,
        sampler=sampler,
        resamples=200,
        level=0.95,
        seed=4,
        max_undefined_fraction=0.0,
    )
    assert strict.undefined > 0
    assert not strict.ok and strict.low is None and strict.high is None
    assert strict.reason is not None and f"{strict.undefined} of 200" in strict.reason
    lenient = bs.metric_interval(
        average_precision,
        y,
        score,
        sampler=sampler,
        resamples=200,
        level=0.95,
        seed=4,
        max_undefined_fraction=1.0,
    )
    assert lenient.ok and lenient.undefined == strict.undefined  # still recorded, never hidden
    # a point estimate that is undefined is never turned into an interval
    none = bs.metric_interval(
        average_precision, np.zeros(40, int), score, sampler=sampler, resamples=50, level=0.9, seed=0
    )
    assert not none.ok and none.value is None and none.reason == "point estimate undefined on all rows"


def test_samplers_refuse_missing_ids() -> None:
    with pytest.raises(bs.BootstrapError):
        bs.make_sampler("cluster_bootstrap", 4)
    with pytest.raises(bs.BootstrapError):
        bs.make_sampler("block_bootstrap", 4, blocks=np.array([1, 2, 3]))
    with pytest.raises(bs.BootstrapError):
        bs.ClusterSampler(np.array([1.0, np.nan, 2.0]))
