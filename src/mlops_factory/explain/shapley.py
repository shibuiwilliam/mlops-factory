"""Shapley values, sampled Shapley values and single-unit ablation over explanation units (E01).

The game of one request `x` with units `0..k-1` is `v(S) = score(compose(x, S))`: the predictor's
score when only the units in `S` keep their own value and the others take their reference.

- `exact_shapley`: every coalition (`2**k` evaluations), the weighted marginal contributions
  `phi_i = sum_S |S|!(k-|S|-1)!/k! (v(S+i) - v(S))`. Used when `k <= MAX_EXACT_UNITS` (6 -> 64).
- `sampled_shapley`: the mean marginal contribution over `permutations` orderings drawn with a fixed
  seed (antithetic pairs: each ordering and its reverse). The stream is derived from the seed and the
  request digest, so a request gets the same explanation whatever else is explained with it. Each
  ordering telescopes from `v(0)` to `v(full)`, so completeness holds exactly here as well.
- `ablation`: `v(full) - v(full without i)`, `k + 2` evaluations; not a Shapley value (no completeness).

Coalition values are cached per request (`Game`); `fill` evaluates the missing coalitions of many
requests in shared `predict` calls of at most `max_batch` requests.

E02: a game may have an *anchored* score (`scoring.Anchor`): its score function is fixed by the output
of its full coalition (the request itself), e.g. the probability of the class predicted for the
request. `fill` evaluates the full coalitions of unbound games first and binds them (no extra
evaluation: the full coalition is part of every plan). A game can keep the outputs of the coalitions it
evaluated (`keep_outputs`), for details that a scalar cannot carry (recommendation: the rank of each
recommended item without a basket).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from mlops_factory.evaluation.bootstrap import rng_for
from mlops_factory.explain.scoring import Anchor, Evaluator, ExplanationError, ScoreFn
from mlops_factory.explain.units import UnitSet, full, request_digest

MAX_EXACT_UNITS = 6
EXACT_HARD_LIMIT = 16  # 65,536 coalitions; beyond this exact enumeration is refused outright
DEFAULT_PERMUTATIONS = 32
SHAPLEY_VERSION = "shapley/1"
ABLATION_VERSION = "ablation/1"


class Game:
    """Coalition values of one request, evaluated lazily and cached."""

    def __init__(
        self,
        units: UnitSet,
        request: Mapping[str, Any],
        evaluator: Evaluator,
        *,
        anchor: Anchor | None = None,
        keep_outputs: bool = False,
    ) -> None:
        self.units = units
        self.request = dict(request)
        self.evaluator = evaluator
        self.names = units.units(self.request)
        self.k = len(self.names)
        if self.k < 1:
            raise ExplanationError(f"{units.name}: the request has no explanation units")
        self.full = full(self.k)
        self.cache: dict[int, float] = {}
        self._digest: str | None = None
        self.anchor = anchor
        self.score: ScoreFn | None = evaluator.score if anchor is None else None
        """The score of this game; None until an anchored game is bound."""
        self.outputs: dict[int, dict[str, Any]] | None = {} if keep_outputs else None

    def bind(self, output: Mapping[str, Any]) -> None:
        """Fix the score from the output of the full coalition (anchored games) and cache v(full)."""
        if self.anchor is not None and self.score is None:
            self.score = self.anchor(output)
        assert self.score is not None
        self.cache[self.full] = float(self.score(output))
        if self.outputs is not None:
            self.outputs[self.full] = dict(output)

    @property
    def digest(self) -> str:
        if self._digest is None:
            self._digest = request_digest(self.request)
        return self._digest

    def value(self, coalition: int) -> float:
        if coalition not in self.cache:
            fill([self], [[coalition]])
        return self.cache[coalition]

    def table(self) -> np.ndarray:
        """All `2**k` coalition values (must have been filled)."""
        return np.array([self.cache[m] for m in range(1 << self.k)], dtype=np.float64)


def _bind(games: Sequence[Game]) -> None:
    """Anchored games without a score: evaluate their full coalition and bind the score."""
    by_eval: dict[int, tuple[Evaluator, list[Game]]] = {}
    for game in games:
        if game.score is None:
            by_eval.setdefault(id(game.evaluator), (game.evaluator, []))[1].append(game)
    for evaluator, pending in by_eval.values():
        outputs = evaluator.outputs([g.units.compose(g.request, g.full) for g in pending])
        for g, o in zip(pending, outputs, strict=True):
            g.bind(o)


def fill(games: Sequence[Game], needed: Sequence[Iterable[int]]) -> None:
    """Evaluate the missing coalitions of every game; one shared evaluator call per evaluator."""
    _bind(games)
    by_eval: dict[int, tuple[Evaluator, list[tuple[Game, int]]]] = {}
    for game, masks in zip(games, needed, strict=True):
        todo = sorted({m for m in masks if m not in game.cache})
        for m in todo:
            if m < 0 or m > game.full:
                raise ExplanationError(f"coalition {m} is outside 0..{game.full}")
        if todo:
            entry = by_eval.setdefault(id(game.evaluator), (game.evaluator, []))
            entry[1].extend((game, m) for m in todo)
    for evaluator, pairs in by_eval.values():
        requests = [g.units.compose(g.request, m) for g, m in pairs]
        outputs = evaluator.outputs(requests)
        for (g, m), o in zip(pairs, outputs, strict=True):
            assert g.score is not None  # bound above
            g.cache[m] = float(g.score(o))
            if g.outputs is not None:
                g.outputs[m] = o


@dataclass(frozen=True)
class Attribution:
    units: tuple[str, ...]
    values: np.ndarray
    prediction: float
    """v(full): the score of the request itself."""
    reference_prediction: float
    """v(0): the score with every unit replaced by its reference."""
    method: str
    permutations: int | None = None
    params: dict[str, int | float | str] = field(default_factory=dict)

    @property
    def residual(self) -> float:
        return math.fsum(float(v) for v in self.values) - (self.prediction - self.reference_prediction)


class Explainer(Protocol):
    """Anything that turns games into attributions (the library's `ShapleyExplainer`, or a control)."""

    @property
    def name(self) -> str: ...

    def explain(self, games: Sequence[Game]) -> list[Attribution]: ...


def _popcounts(k: int) -> np.ndarray:
    masks = np.arange(1 << k, dtype=np.int64)
    counts = np.zeros(1 << k, dtype=np.int64)
    for i in range(k):
        counts += (masks >> i) & 1
    return counts


def shapley_from_table(table: np.ndarray, k: int) -> np.ndarray:
    """Exact Shapley values from all `2**k` coalition values."""
    if table.shape != (1 << k,):
        raise ExplanationError(f"a table of {1 << k} coalition values is needed")
    masks = np.arange(1 << k, dtype=np.int64)
    sizes = _popcounts(k)
    weights = np.array(
        [math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k) for s in range(k)],
        dtype=np.float64,
    )
    phi = np.zeros(k, dtype=np.float64)
    for i in range(k):
        bit = 1 << i
        without = masks[(masks & bit) == 0]
        terms = weights[sizes[without]] * (table[without | bit] - table[without])
        phi[i] = math.fsum(float(t) for t in terms)
    return phi


def exact_shapley(games: Sequence[Game]) -> list[Attribution]:
    for g in games:
        if g.k > EXACT_HARD_LIMIT:
            raise ExplanationError(f"exact Shapley over {g.k} units ({1 << g.k} coalitions) is refused")
    fill(games, [range(1 << g.k) for g in games])
    out = []
    for g in games:
        table = g.table()
        out.append(
            Attribution(
                units=g.names,
                values=shapley_from_table(table, g.k),
                prediction=float(table[g.full]),
                reference_prediction=float(table[0]),
                method="exact_shapley",
                params={"coalitions": 1 << g.k},
            )
        )
    return out


def orderings(game: Game, permutations: int, seed: int) -> list[np.ndarray]:
    """`permutations` orderings of the units (antithetic pairs), from the seed and the request digest."""
    if permutations < 1:
        raise ExplanationError("sampled Shapley needs at least one permutation")
    rng = rng_for(seed, f"sampled-shapley:{game.digest}")
    out: list[np.ndarray] = []
    while len(out) < permutations:
        p = rng.permutation(game.k)
        out.append(p)
        if len(out) < permutations:
            out.append(p[::-1].copy())
    return out


def _prefix_masks(order: np.ndarray) -> list[int]:
    masks = [0]
    m = 0
    for u in order:
        m |= 1 << int(u)
        masks.append(m)
    return masks


def sampled_plan(k: int, permutations: int) -> int:
    """Upper bound of the evaluations of one sampled-Shapley request."""
    return min(1 << k, 2 + permutations * max(0, k - 1))


def sampled_shapley(games: Sequence[Game], *, permutations: int, seed: int) -> list[Attribution]:
    plans = [orderings(g, permutations, seed) for g in games]
    fill(games, [{m for o in orders for m in _prefix_masks(o)} for orders in plans])
    out = []
    for g, orders in zip(games, plans, strict=True):
        sums = np.zeros(g.k, dtype=np.float64)
        for o in orders:
            masks = _prefix_masks(o)
            for pos, u in enumerate(o):
                sums[int(u)] += g.cache[masks[pos + 1]] - g.cache[masks[pos]]
        out.append(
            Attribution(
                units=g.names,
                values=sums / len(orders),
                prediction=g.cache[g.full],
                reference_prediction=g.cache[0],
                method="sampled_shapley",
                permutations=len(orders),
                params={"permutations": len(orders), "seed": seed},
            )
        )
    return out


def ablation(games: Sequence[Game]) -> list[Attribution]:
    fill(games, [[g.full, 0, *(g.full ^ (1 << i) for i in range(g.k))] for g in games])
    out = []
    for g in games:
        values = np.array([g.cache[g.full] - g.cache[g.full ^ (1 << i)] for i in range(g.k)])
        out.append(
            Attribution(
                units=g.names,
                values=values,
                prediction=g.cache[g.full],
                reference_prediction=g.cache[0],
                method="ablation",
            )
        )
    return out


@dataclass(frozen=True)
class ShapleyExplainer:
    """Exact Shapley for requests with at most `max_exact_units` units, sampled Shapley above."""

    seed: int = 0
    permutations: int = DEFAULT_PERMUTATIONS
    max_exact_units: int = MAX_EXACT_UNITS

    @property
    def name(self) -> str:
        return SHAPLEY_VERSION

    def method_for(self, k: int) -> str:
        return "exact_shapley" if k <= self.max_exact_units else "sampled_shapley"

    def plan(self, k: int) -> int:
        """Evaluations one request with `k` units needs (an upper bound for sampled Shapley)."""
        return (1 << k) if k <= self.max_exact_units else sampled_plan(k, self.permutations)

    def explain(self, games: Sequence[Game]) -> list[Attribution]:
        exact = [i for i, g in enumerate(games) if g.k <= self.max_exact_units]
        sampled = [i for i, g in enumerate(games) if g.k > self.max_exact_units]
        out: dict[int, Attribution] = {}
        if exact:
            for i, a in zip(exact, exact_shapley([games[i] for i in exact]), strict=True):
                out[i] = a
        if sampled:
            got = sampled_shapley([games[i] for i in sampled], permutations=self.permutations, seed=self.seed)
            for i, a in zip(sampled, got, strict=True):
                out[i] = a
        return [out[i] for i in range(len(games))]
