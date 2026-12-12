"""Search space of a parameter search: the case's `TUNABLES` range, optionally narrowed (N01, ADR-0069).

A space is built from three inputs and nothing else:

- `scope.TUNABLES[case]` (the machine map of the experiment loop's tunable params, with their bounds),
  restricted to the params the experiment contract's `allowed_changes` still allow and to one model;
- an optional `narrowing` a hypothesis proposes (a smaller range or a subset of choices per param). A
  narrowed bound must lie INSIDE the TUNABLES bounds; a wider range needs a new contract version;
- the contract's `seeds`: the training seed can enter the space only as a choice among them.

What can never enter the space (each refusal has a reason code; every problem is reported together):

- `human_owned`: values people decide (`alert_rate_cap`, `review_share`, the loss assumptions,
  `ham_fpr_cap`, their `*_status`, evaluation margins, budgets ...). They are not in TUNABLES, so they are
  `not_tunable` anyway; the classifier only gives the sharper code;
- `forbidden_change`: a param path or a choice value that names a column the data contract marks
  forbidden / target / label_meta / id;
- `acceptance_data`: a path or value that refers to acceptance (holdout) data;
- `not_tunable`, `wrong_model`, `not_in_contract`, `out_of_range`, `wrong_type`, `seed_not_in_contract`,
  `not_selected`, `empty_range`, `bad_narrowing`, `unknown_model`, `wrong_case`, `empty_space`.

The checks reuse `loops.experiment.scope` (`tunables`, `Tunable.problem`, `model_key`, `SEED`,
`ACCEPTANCE_WORDS`); only the scope's private string helper is wrapped here (`_names`).
This module does not import optuna: the space is a plain typed document with a digest.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field, StrictFloat, StrictInt, ValidationError

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import FactoryModel, Identifier, RecordCaseId
from mlops_factory.contracts.contracts import ExperimentContract, ExperimentContractV2
from mlops_factory.contracts.manifests import Scalar
from mlops_factory.loops.experiment import scope
from mlops_factory.loops.experiment.scope import Refusal, Tunable

LOG_RATIO = 100.0
"""A positive numeric range spanning at least this factor is sampled on a log scale (a fixed rule: the
scale is derived from the bounds, never chosen by the proposer)."""

HUMAN_OWNED_NAMES = frozenset(
    {
        "alert_rate_cap",
        "alert_rate_cap_status",
        "review_share",
        "review_cap",
        "review_cap_status",
        "missed_failure_cost",
        "missed_failure_cost_status",
        "missed_fraud_cost",
        "missed_fraud_cost_status",
        "ham_fpr_cap",
        "ham_fpr_cap_status",
        "min_improvement",
        "non_inferiority_margin",
        "loss_assumptions",
        "max_trials_per_request",
        "max_trial_minutes",
        "max_request_minutes",
        "max_cpu_hours",
        "max_llm_usd_estimated",
    }
)
HUMAN_OWNED_SUFFIXES = ("_cap", "_cost", "_status", "_share", "_margin", "_budget")
HUMAN_OWNED_WORDS = ("loss_assumption", "budget", "approval", "approved")


class SpaceRefusal(ValueError):
    """The space cannot be built; `refusals` lists every reason (code + detail, names and counts only)."""

    def __init__(self, refusals: Sequence[Refusal]) -> None:
        self.refusals: tuple[Refusal, ...] = tuple(refusals)
        super().__init__("; ".join(f"{r.code}: {r.detail}" for r in self.refusals))

    @property
    def codes(self) -> list[str]:
        return [r.code for r in self.refusals]


class Narrowing(FactoryModel):
    """A hypothesis's proposal for one param: a smaller numeric range or a subset of its choices."""

    low: StrictInt | StrictFloat | None = None
    high: StrictInt | StrictFloat | None = None
    choices: tuple[Scalar, ...] | None = None


class Dimension(FactoryModel):
    path: str
    model: str
    kind: Literal["int", "float", "choice"]
    low: int | float | None = None
    high: int | float | None = None
    choices: tuple[Scalar, ...] = ()
    log: bool = False
    allowed_change: str = ""


class SpaceRecipe(FactoryModel):
    """How a space was asked for: what `revalidate` replays through `build_space` (never trusted as is)."""

    narrowing: dict[str, Narrowing] = {}
    paths: tuple[str, ...] | None = None
    include_seed: bool = False


class SearchSpace(FactoryModel):
    schema_version: Literal["factory.tuning.space/v1"] = "factory.tuning.space/v1"
    case: RecordCaseId
    model: Identifier
    dimensions: tuple[Dimension, ...] = Field(min_length=1)
    seeds: tuple[int, ...]
    """The contract's seeds: the only values a seed dimension may take."""
    recipe: SpaceRecipe = SpaceRecipe()

    @property
    def digest(self) -> str:
        """Identity of the space itself (case, model, dimensions, seeds); the recipe is not part of it."""
        return digest_json(self.model_dump(mode="json", exclude={"recipe"}))

    @property
    def paths(self) -> list[str]:
        return [d.path for d in self.dimensions]

    def dimension(self, path: str) -> Dimension:
        for d in self.dimensions:
            if d.path == path:
                return d
        raise KeyError(path)

    def problems(self, params: Mapping[str, Any]) -> list[Refusal]:
        """Every way `params` is not a point of this space (the same params a trial may run)."""
        out: list[Refusal] = []
        for path in sorted(set(self.paths) - set(params)):
            out.append(Refusal("missing_param", f"{path} has no value"))
        for path, value in sorted(params.items()):
            try:
                d = self.dimension(path)
            except KeyError:
                out.append(Refusal(classify_path(path, ()) or "not_in_space", f"{path} is not in the space"))
                continue
            bad = _point_problem(d, value)
            if bad is not None:
                out.append(Refusal(*bad))
        return out


# ------------------------------------------------------------------ helpers


def _names(value: Any) -> list[str]:
    """Strings a param value contains (wraps the scope's private helper's rule: str or list of str)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list | tuple):
        return [v for v in value if isinstance(v, str)]
    return []


def human_owned(path: str) -> bool:
    leaf = path.rsplit(".", 1)[-1].casefold()
    low = path.casefold()
    return (
        leaf in HUMAN_OWNED_NAMES
        or leaf.endswith(HUMAN_OWNED_SUFFIXES)
        or any(w in low for w in HUMAN_OWNED_WORDS)
        or any(seg in HUMAN_OWNED_NAMES for seg in low.split("."))
    )


def classify_path(path: str, forbidden_columns: Sequence[str]) -> str | None:
    """The reason code of a param path (or a value naming something) that can never be searched, else None.

    Order follows `scope.check`: forbidden columns, acceptance data, then (here) human-owned values."""
    forbidden = {c.casefold() for c in forbidden_columns}
    segments = [s.casefold() for s in path.split(".")]
    if path.casefold() in forbidden or any(s in forbidden for s in segments):
        return "forbidden_change"
    if any(w in path.lower() for w in scope.ACCEPTANCE_WORDS):
        return "acceptance_data"
    if human_owned(path):
        return "human_owned"
    return None


def _value_code(values: Sequence[Any], forbidden_columns: Sequence[str]) -> tuple[str, str] | None:
    forbidden = {c.casefold(): c for c in forbidden_columns}
    names = [n for v in values for n in _names(v)]
    hit = sorted({forbidden[n.casefold()] for n in names if n.casefold() in forbidden})
    if hit:
        return "forbidden_change", f"a value names {len(hit)} column(s) the data contract forbids: {hit}"
    if any(w in n.lower() for n in names for w in scope.ACCEPTANCE_WORDS):
        return "acceptance_data", "a value refers to acceptance data"
    return None


def _use_log(kind: str, low: float, high: float) -> bool:
    return kind in ("int", "float") and low > 0 and high / low >= LOG_RATIO


def _point_problem(d: Dimension, value: Any) -> tuple[str, str] | None:
    """Whether `value` is a point of the dimension (same typing rules as `Tunable.problem`)."""
    if d.kind == "choice":
        return (
            None
            if any(type(value) is type(c) and value == c for c in d.choices)
            else ("out_of_range", f"{d.path} must be one of {list(d.choices)}")
        )
    if isinstance(value, bool) or not isinstance(value, int | float):
        return ("wrong_type", f"{d.path} must be a number")
    if d.kind == "int" and not isinstance(value, int):
        return ("wrong_type", f"{d.path} must be an integer")
    if not math.isfinite(float(value)):
        return ("out_of_range", f"{d.path} must be finite")
    assert d.low is not None and d.high is not None
    if not d.low <= value <= d.high:
        return ("out_of_range", f"{d.path} must be in [{d.low:g}, {d.high:g}]")
    return None


def _narrow(t: Tunable, n: Narrowing, forbidden: Sequence[str]) -> tuple[Dimension | None, list[Refusal]]:
    out: list[Refusal] = []
    if t.kind == "choice":
        if n.low is not None or n.high is not None:
            return None, [Refusal("wrong_type", f"{t.path} is a choice param: give choices, not a range")]
        if n.choices is None:
            return _full(t), []
        if not n.choices:
            return None, [Refusal("empty_range", f"{t.path}: choices is empty")]
        if len(set(map(repr, n.choices))) != len(n.choices):
            out.append(Refusal("bad_narrowing", f"{t.path}: choices has duplicates"))
        coded = _value_code(list(n.choices), forbidden)
        if coded:
            return None, [Refusal(*coded)]
        for c in n.choices:
            bad = t.problem(c)
            if bad:
                out.append(Refusal(*bad))
        if out:
            return None, out
        return _full(t, choices=tuple(n.choices)), []
    if n.choices is not None:
        return None, [Refusal("wrong_type", f"{t.path} is a {t.kind} param: give low/high, not choices")]
    assert t.low is not None and t.high is not None
    for bound in (n.low, n.high):
        if bound is not None:
            bad = t.problem(bound)  # type and TUNABLES bounds, in one place
            if bad:
                out.append(Refusal(bad[0], f"narrowed range: {bad[1]} (a wider range needs a new contract)"))
    if out:
        return None, out
    low = n.low if n.low is not None else _num(t, t.low)
    high = n.high if n.high is not None else _num(t, t.high)
    if low > high:
        return None, [Refusal("empty_range", f"{t.path}: low {low:g} is above high {high:g}")]
    return _full(t, low=low, high=high), []


def _num(t: Tunable, v: float | None) -> int | float:
    assert v is not None
    return int(v) if t.kind == "int" else float(v)


def _full(
    t: Tunable,
    *,
    low: int | float | None = None,
    high: int | float | None = None,
    choices: tuple[Any, ...] | None = None,
) -> Dimension:
    if t.kind == "choice":
        return Dimension(
            path=t.path,
            model=t.model,
            kind="choice",
            choices=choices if choices is not None else tuple(t.choices),
            allowed_change=t.allowed_change,
        )
    lo = low if low is not None else _num(t, t.low)
    hi = high if high is not None else _num(t, t.high)
    lo, hi = (int(lo), int(hi)) if t.kind == "int" else (float(lo), float(hi))
    return Dimension(
        path=t.path,
        model=t.model,
        kind=t.kind,
        low=lo,
        high=hi,
        log=_use_log(t.kind, lo, hi),
        allowed_change=t.allowed_change,
    )


def _narrowings(
    raw: Mapping[str, Narrowing | Mapping[str, Any]] | None,
) -> tuple[dict[str, Narrowing], list[Refusal]]:
    out: dict[str, Narrowing] = {}
    bad: list[Refusal] = []
    for path, n in (raw or {}).items():
        if isinstance(n, Narrowing):
            out[path] = n
            continue
        try:
            out[path] = Narrowing.model_validate(n)
        except ValidationError as exc:
            fields = sorted({".".join(str(x) for x in e["loc"]) for e in exc.errors()})
            bad.append(Refusal("bad_narrowing", f"{path}: invalid narrowing (fields: {fields})"))
    return out, bad


# ------------------------------------------------------------------ build


def build_space(
    case: str,
    model: str,
    experiment: ExperimentContract | ExperimentContractV2,
    *,
    forbidden_columns: Sequence[str] = (),
    narrowing: Mapping[str, Narrowing | Mapping[str, Any]] | None = None,
    paths: Sequence[str] | None = None,
    include_seed: bool = False,
    models: Mapping[str, str] | None = None,
) -> SearchSpace:
    """The search space of `model` in `case`. Raises `SpaceRefusal` listing every reason.

    `paths` selects params (default: every tunable of the model the contract still allows);
    `narrowing` maps a param path to a `Narrowing` inside its TUNABLES range;
    `forbidden_columns` is `DataContract.forbidden_features`; `models` (the case's MODELS: model dir ->
    contract model id) resolves a contract model id to its model directory key."""
    refusals: list[Refusal] = []
    if case != experiment.case:
        refusals.append(Refusal("wrong_case", f"the space is for {case}, the contract for {experiment.case}"))
    table = scope.tunables(case)
    if not table:
        refusals.append(Refusal("wrong_case", f"{case} has no tunable params"))
    key: str | None = model
    if models is not None:
        key = scope.model_key(models, model)
        if key is None:
            refusals.append(Refusal("unknown_model", f"{model} is not a model of {case}"))
    allowed = set(experiment.allowed_changes)
    seeds = tuple(int(s) for s in experiment.seeds)
    narrow, bad = _narrowings(narrowing)
    refusals.extend(bad)

    requested = list(paths) if paths is not None else None
    selectable = [
        p for p, t in table.items() if (key is None or t.model == key) and t.allowed_change in allowed
    ]
    if include_seed:
        selectable.append(scope.SEED)
    chosen = requested if requested is not None else selectable

    # every named path (selected or narrowed) is classified first: a name that can never be searched
    # gets its own code whatever else is wrong
    named_bad: set[str] = set()
    for path in dict.fromkeys([*chosen, *narrow]):
        code = classify_path(path, forbidden_columns)
        if code is not None:
            named_bad.add(path)
            refusals.append(Refusal(code, f"{path} can never be a search dimension ({code})"))
        elif path != scope.SEED and path not in table:
            named_bad.add(path)
            refusals.append(Refusal("not_tunable", f"{path} is not a tunable param of {case}"))
    for path in narrow:
        if path not in chosen and path not in named_bad:
            refusals.append(Refusal("not_selected", f"{path} is narrowed but not a dimension of the space"))

    dims: list[Dimension] = []
    for path in dict.fromkeys(chosen):
        if path in named_bad:
            continue
        if path == scope.SEED:
            n = narrow.get(path)
            wanted = tuple(n.choices) if n is not None and n.choices is not None else seeds
            if n is not None and (n.low is not None or n.high is not None):
                refusals.append(Refusal("wrong_type", f"{path} is a choice among the contract seeds"))
                continue
            bad_seeds = [s for s in wanted if isinstance(s, bool) or not isinstance(s, int) or s not in seeds]
            if bad_seeds or not wanted:
                refusals.append(
                    Refusal("seed_not_in_contract", f"{path} may only take the contract seeds {list(seeds)}")
                )
                continue
            dims.append(
                Dimension(path=path, model="*", kind="choice", choices=tuple(wanted), allowed_change="seed")
            )
            continue
        t = table[path]
        if t.allowed_change not in allowed:
            refusals.append(
                Refusal(
                    "not_in_contract",
                    f"{path} implements '{t.allowed_change}', which the contract does not allow",
                )
            )
            continue
        if key is not None and t.model != key:
            refusals.append(
                Refusal("wrong_model", f"{path} configures model {t.model}, the space is about {key}")
            )
            continue
        dim, why = _narrow(t, narrow[path], forbidden_columns) if path in narrow else (_full(t), [])
        refusals.extend(why)
        if dim is not None:
            dims.append(dim)
    if not refusals and not dims:
        refusals.append(Refusal("empty_space", f"no param of {model} in {case} is both tunable and allowed"))
    if refusals:
        raise SpaceRefusal(refusals)
    recipe = SpaceRecipe(
        narrowing=narrow, paths=tuple(requested) if requested is not None else None, include_seed=include_seed
    )
    return SearchSpace(case=case, model=key or model, dimensions=tuple(dims), seeds=seeds, recipe=recipe)  # ty: ignore[invalid-argument-type]


def revalidate(
    space: SearchSpace,
    experiment: ExperimentContract | ExperimentContractV2,
    forbidden_columns: Sequence[str],
) -> SearchSpace:
    """The space rebuilt from trusted inputs, if `space` is exactly that; else `SpaceRefusal`.

    A `SearchSpace` is only a typed document: one deserialized from JSON, edited, or built under another
    contract proves nothing. Its recorded recipe (narrowing, selected paths, seed) is replayed through
    `build_space` with the contract, TUNABLES and the forbidden columns, and the result must have the same
    digest (same dimensions) and the contract's seeds. The rebuilt space is what callers must use."""
    try:
        rebuilt = build_space(
            space.case,
            space.model,
            experiment,
            forbidden_columns=forbidden_columns,
            narrowing=space.recipe.narrowing,
            paths=space.recipe.paths,
            include_seed=space.recipe.include_seed,
        )
    except SpaceRefusal as exc:
        raise SpaceRefusal(
            [Refusal("forged_space", "the recorded recipe is refused"), *exc.refusals]
        ) from None
    if tuple(space.seeds) != tuple(int(s) for s in experiment.seeds):
        raise SpaceRefusal([Refusal("forged_space", "the seeds are not the contract's seeds")])
    if rebuilt.digest != space.digest:
        raise SpaceRefusal(
            [Refusal("forged_space", "the dimensions differ from what the contract and TUNABLES allow")]
        )
    return rebuilt
