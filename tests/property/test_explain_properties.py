"""E01-S1: Shapley axioms on synthetic predictors with known contributions; sampled Shapley determinism
and convergence. The predictors are plain functions behind the Predictor protocol (not models)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlops_factory.explain.checks import completeness_check, dummy_check
from mlops_factory.explain.scoring import (
    AxiomViolation,
    CallBudget,
    ConstantPredictor,
    Evaluator,
    field_score,
)
from mlops_factory.explain.shapley import (
    Attribution,
    Game,
    ShapleyExplainer,
    exact_shapley,
    orderings,
    sampled_shapley,
)
from mlops_factory.explain.units import FieldUnit, FieldUnits
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorInfo

FAST = settings(max_examples=40, deadline=None)
SCORE = field_score("score")


class FnPredictor:
    """Predictor protocol around a function of named float inputs; records every batch size."""

    def __init__(self, names: Sequence[str], fn: Callable[[dict[str, float]], float], max_batch: int = 7):
        self.names = tuple(names)
        self.fn = fn
        self.batches: list[int] = []
        self._info = PredictorInfo(
            case="anomaly_demo",
            candidate="sha256:" + "a" * 64,
            model_id="synthetic",
            model_version=1,
            input_schema="sha256:" + "b" * 64,
            output_schema="sha256:" + "c" * 64,
            preprocess_version="synthetic-1",
            max_batch=max_batch,
        )

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if len(records) > self._info.max_batch:
            raise InvalidInput([{"index": -1, "field": "*", "error": "too many records"}])
        out = []
        for i, r in enumerate(records):
            if set(r) != set(self.names):
                raise InvalidInput([{"index": i, "field": "*", "error": "wrong fields"}])
            out.append({n: float(r[n]) for n in self.names})
        return out

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = self.validate(records)
        self.batches.append(len(rows))
        return [{"score": float(self.fn(r))} for r in rows]

    def warmup(self) -> None:
        self.predict([dict.fromkeys(self.names, 0.0)])


def _units(names: Sequence[str], ref: Sequence[float]) -> FieldUnits:
    return FieldUnits(
        "synthetic/1", tuple(FieldUnit(n, (n,), {n: r}, "test") for n, r in zip(names, ref, strict=True))
    )


def _explain(pred: Predictor, units: FieldUnits, request: dict[str, float]) -> tuple[Attribution, Game]:
    game = Game(units, request, Evaluator(pred, SCORE, CallBudget(10**6)))
    return exact_shapley([game])[0], game


@st.composite
def pairwise_model(draw: st.DrawFn) -> dict[str, Any]:
    k = draw(st.integers(1, 6))
    num = st.floats(-10, 10, allow_nan=False, allow_infinity=False)
    w = draw(st.lists(st.floats(-5, 5), min_size=k, max_size=k))
    x = draw(st.lists(num, min_size=k, max_size=k))
    r = draw(st.lists(num, min_size=k, max_size=k))
    pairs = list(combinations(range(k), 2))
    c = dict(
        zip(pairs, draw(st.lists(st.floats(-2, 2), min_size=len(pairs), max_size=len(pairs))), strict=True)
    )
    dummies = set(draw(st.sets(st.integers(0, k - 1), max_size=max(0, k - 1))))
    symmetric = k >= 2 and 0 not in dummies and 1 not in dummies and draw(st.booleans())
    if symmetric:  # units 0 and 1 interchangeable: same weight, value, reference and interactions
        w[1], x[1], r[1] = w[0], x[0], r[0]
        for j in range(2, k):
            c[(1, j)] = c[(0, j)]
    for d in dummies:
        w[d] = 0.0
        for p in pairs:
            if d in p:
                c[p] = 0.0
    return {"k": k, "w": w, "x": x, "r": r, "c": c, "dummies": dummies, "symmetric": symmetric}


@given(pairwise_model())
@FAST
def test_exact_shapley_axioms_hold(m: dict[str, Any]) -> None:
    k, w, x, r, c = m["k"], m["w"], m["x"], m["r"], m["c"]
    names = [f"x{i}" for i in range(k)]

    def f(row: dict[str, float]) -> float:
        v = [row[n] for n in names]
        return sum(w[i] * v[i] for i in range(k)) + sum(cij * v[i] * v[j] for (i, j), cij in c.items())

    pred = FnPredictor(names, f, max_batch=7)
    units = _units(names, r)
    request = dict(zip(names, x, strict=True))
    a, game = _explain(pred, units, request)
    phi = a.values
    fx, fr = f(request), f(dict(zip(names, r, strict=True)))
    scale = 1.0 + sum(abs(t) for t in w) * 10 + sum(abs(t) for t in c.values()) * 100

    # every predictor call stayed within info.max_batch, and 2**k coalitions were evaluated once each
    assert pred.batches and max(pred.batches) <= 7 and sum(pred.batches) == 2**k
    assert a.method == "exact_shapley" and a.units == tuple(names)
    # completeness: the contributions sum to f(x) - f(reference)
    assert math.isclose(a.prediction, fx, rel_tol=1e-12, abs_tol=1e-9)
    assert math.isclose(a.reference_prediction, fr, rel_tol=1e-12, abs_tol=1e-9)
    assert abs(float(np.sum(phi)) - (fx - fr)) <= 1e-9 * scale
    # known values (linearity): phi_i = w_i (x_i - r_i) + sum_j c_ij (x_i - r_i)(x_j + r_j) / 2;
    # with every c_ij = 0 this is the additive model's w_i (x_i - r_i)
    for i in range(k):
        known = w[i] * (x[i] - r[i])
        for (p, q), cij in c.items():
            if i in (p, q):
                o = q if p == i else p
                known += 0.5 * cij * (x[i] - r[i]) * (x[o] + r[o])
        assert abs(phi[i] - known) <= 1e-9 * scale, (i, phi[i], known)
    # dummy: a unit without any effect gets exactly 0
    for d in m["dummies"]:
        assert abs(phi[d]) <= 1e-12 * scale
    # symmetry: interchangeable units get the same value
    if m["symmetric"]:
        assert abs(phi[0] - phi[1]) <= 1e-9 * scale
    # the library's own checks agree (and would raise AxiomViolation otherwise)
    assert completeness_check([a]).status == "pass"
    const = ConstantPredictor(pred, {"score": 1.5})
    c_attr = exact_shapley([Game(units, request, Evaluator(const, SCORE, CallBudget(10**6)))])
    assert np.all(c_attr[0].values == 0.0)
    assert dummy_check([a], [game], c_attr).status == "pass"
    # an attribution that breaks completeness is an implementation error, not a report
    broken = Attribution(a.units, a.values + 1.0, a.prediction, a.reference_prediction, "exact_shapley")
    with pytest.raises(AxiomViolation):
        completeness_check([broken])


NAMES8 = [f"x{i}" for i in range(8)]


def _interacting(row: dict[str, float]) -> float:
    v = [row[n] for n in NAMES8]
    return (
        3 * v[0]
        - 2 * v[1]
        + v[2]
        + 0.5 * v[0] * v[3]
        - 1.5 * v[1] * v[2] * v[4]
        + math.sin(v[5] + v[6])
        + 0.2 * v[7] ** 2
    )


def _pairwise(row: dict[str, float]) -> float:
    v = [row[n] for n in NAMES8]
    return 2 * v[0] - v[3] + 1.5 * v[0] * v[1] - 2.0 * v[2] * v[5] + 0.7 * v[4] * v[6] + v[1] * v[7]


@given(
    seed=st.integers(0, 2**31 - 1),
    x=st.lists(st.floats(-3, 3, allow_nan=False), min_size=8, max_size=8),
    permutations=st.integers(1, 12),
)
@FAST
def _sampled_is_deterministic(seed: int, x: list[float], permutations: int) -> None:
    pred = FnPredictor(NAMES8, _interacting, max_batch=50)
    units = _units(NAMES8, [0.0] * 8)
    request = dict(zip(NAMES8, x, strict=True))

    def sampled(s: int, p: int, req: dict[str, float] = request) -> Attribution:
        game = Game(units, req, Evaluator(pred, SCORE, CallBudget(10**6)))
        return sampled_shapley([game], permutations=p, seed=s)[0]

    first, again = sampled(seed, permutations), sampled(seed, permutations)
    # same request + same seed -> the same explanation (fresh caches, new predictor calls)
    assert np.array_equal(first.values, again.values)
    assert first.permutations == permutations
    # completeness holds for every sample size (each ordering telescopes)
    assert abs(first.residual) <= 1e-9 * (1.0 + abs(first.prediction) + abs(first.reference_prediction))
    # the stream depends on the request, not on what else is explained in the same call
    other = dict(zip(NAMES8, [v + 1.0 for v in x], strict=True))
    shared = Evaluator(pred, SCORE, CallBudget(10**6))
    together = sampled_shapley(
        [Game(units, other, shared), Game(units, request, shared)], permutations=permutations, seed=seed
    )
    assert np.array_equal(together[1].values, first.values)
    assert max(pred.batches) <= 50

    # antithetic pairs: an ordering and its reverse see each pairwise interaction from both sides, so a
    # model with pairwise interactions only is recovered exactly by any even number of permutations
    # (independent orderings, or a missing reverse, are not exact; see the test below)
    g = Game(units, request, Evaluator(FnPredictor(NAMES8, _pairwise), SCORE, CallBudget(10**6)))
    exact = exact_shapley([g])[0].values
    got = sampled_shapley([g], permutations=2 * permutations, seed=seed)[0].values
    assert np.allclose(got, exact, rtol=1e-9, atol=1e-9)
    # the orderings are permutations drawn from the seed and the request
    orders = orderings(g, 2 * permutations, seed)
    assert all(sorted(int(u) for u in o) == list(range(8)) for o in orders)
    assert all(np.array_equal(orders[2 * i + 1], orders[2 * i][::-1]) for i in range(permutations))


def test_sampled_shapley_is_deterministic_and_converges() -> None:
    _sampled_is_deterministic()
    # convergence (fixed seeds): the mean error over ten seeds falls with the number of permutations
    pred = FnPredictor(NAMES8, _interacting, max_batch=50)
    units = _units(NAMES8, [0.0] * 8)
    request = dict(zip(NAMES8, [1.2, -0.7, 2.0, 1.5, -1.1, 0.8, 0.3, 2.5], strict=True))
    game = Game(units, request, Evaluator(pred, SCORE, CallBudget(10**6)))
    exact = exact_shapley([game])[0].values  # 8 units: 256 coalitions, direct call
    size = float(np.max(np.abs(exact)))
    errors = {}
    for p in (4, 64, 1024):
        errs = [
            float(np.max(np.abs(sampled_shapley([game], permutations=p, seed=s)[0].values - exact))) / size
            for s in range(10)
        ]
        errors[p] = float(np.mean(errs))
    assert errors[4] > errors[64] > errors[1024]
    assert errors[1024] < 0.02
    # without the reverse of each ordering (one ordering), pairwise interactions are not recovered
    pg = Game(units, request, Evaluator(FnPredictor(NAMES8, _pairwise), SCORE, CallBudget(10**6)))
    pair_exact = exact_shapley([pg])[0].values
    assert np.allclose(sampled_shapley([pg], permutations=2, seed=0)[0].values, pair_exact, atol=1e-9)
    assert not np.allclose(sampled_shapley([pg], permutations=1, seed=0)[0].values, pair_exact, atol=1e-3)
    # different seeds draw different orderings
    assert any(
        not np.array_equal(a, b) for a, b in zip(orderings(pg, 8, 0), orderings(pg, 8, 1), strict=True)
    )
    # the explainer picks exact Shapley up to six units and sampled Shapley above
    explainer = ShapleyExplainer(seed=0, permutations=16)
    assert explainer.method_for(6) == "exact_shapley" and explainer.method_for(7) == "sampled_shapley"
    assert explainer.explain([game])[0].method == "sampled_shapley"
    six = FnPredictor(NAMES8[:6], lambda row: row["x0"] * row["x1"] + row["x5"])
    g6 = Game(
        _units(NAMES8[:6], [0.0] * 6),
        dict(zip(NAMES8[:6], [1.0] * 6, strict=True)),
        Evaluator(six, SCORE, CallBudget(64)),
    )
    assert explainer.explain([g6])[0].method == "exact_shapley"
