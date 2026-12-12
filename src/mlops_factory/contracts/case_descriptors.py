"""The cases as descriptors (V10, M17, ADR-0079, design 19 §4 and §7).

One `CaseDescriptor` states what the shared code needs to know about a case, and `REGISTRY` holds them. The
six cases of the factory are the built-in table `BUILTIN_CASES`. Code that kept its own list now reads the
descriptors: the data fetch and split build (`mlops_factory.data`: the assets and the split parent), the case
adapter lookup (`mlops_factory.cases.case_module`, which refuses a registered plugin case with its own
reason) and the writing side of the verification trace (`mlops_factory.harness.trace.item` keeps a
`case:<id>` only for a registered case; a stored item is checked by the shape of a case id, so it reads in
any process). The replay keys of the dashboard frames are classified by that shape too, never by the
registry.

Lists that stay, each equal to the built-in table (bound by `tests/unit/test_v10_case_descriptors.py`):
`contracts.base.CaseId` and `CASES` (the closed case of contract v1, re-exported as `cases.CASES`), the
console's `CaseName` and the TypeScript lists of `console/src`, `interfaces.predictor.LOADERS` and
`interfaces.cases` (evaluator files), `data.cases.BUILDERS`, the hypothesis schema of
`loops.experiment.hypothesis`, the initial SLOs of `bench.slo` and the case lists of `testing.m3`. A new
built-in case edits them (with new contract versions); a plugin case does not appear in them.

A descriptor:

- `id`: the case id (`OpenCaseId`: 2..32 lowercase letters, digits and `_`, not a reserved name).
- `origin`: `builtin` (the adapter package `mlops_factory.cases.<id>` in this source tree, covered by the
  source snapshot) or `plugin` (code outside the source tree, behind a `kind: case` plugin).
- `task` and `primary_metric`: what the case predicts and the metric its business contract names (a test
  compares the built-ins with `contracts/cases/<id>/business.yaml`).
- `source_assets`: what `factory fetch` gets for the case, in order (a `model:` prefix names a pinned public
  model); `split_parent`: the raw asset the split manifest derives from (`{profile}` is replaced by the data
  profile).
- `plugin`: the plugin reference (`PluginRef`: id, `kind: case`, distribution digest) of a plugin case.

Rules (decision of V10, design 19 §4):

- The built-in table is fixed at import. `register` adds only `plugin` descriptors, and only when the
  plugin's id AND distribution digest are on the allow-list entries the caller passes in. The kernel cannot
  verify where those entries come from: the caller is responsible for passing the parsed human-held
  allow-list (`contracts/plugins/allow-list.yaml`, read by `mlops_factory.plugins.load_allow_list`) and for
  admitting the plugin root with `mlops_factory.plugins.PluginHost.admit` first. No production caller does
  this yet (a composition-root caller is future work); the tests pass a test allow-list.
- The source snapshot does not cover code outside the source tree, so such code is identified by its
  distribution digest and admitted by a person, never by a module name: a plugin case is never imported
  in-process (`case_module` refuses it) and has no data that the factory fetches or splits.
- A registered plugin case is known to the registry's readers above, but not to the documents of contract
  v1, whose case is the closed `CaseId` (`contracts.base.CASES`, unchanged): its business, data and
  experiment contracts, a frozen candidate and an acceptance evaluation need new versions of those
  documents, which V10 does not add. Registration is per process: a process that did not register the case
  treats the id as unknown when it writes (a trace item is digested), while what was stored is read by
  shape.

This module is the kernel layer: it imports only the contracts, never a case package or a plugin.
"""

from __future__ import annotations

import threading
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import Annotated, Literal, Protocol

from pydantic import StringConstraints, model_validator

from mlops_factory import caseids
from mlops_factory.contracts.base import FactoryModel, Identifier, OpenCaseId
from mlops_factory.contracts.manifests import PluginRef

CaseOrigin = Literal["builtin", "plugin"]
CaseTask = Literal["binary", "multiclass", "regression", "ranking"]
# a registered public asset id, or `model:<id>` of a pinned public model (`data.materialize.fetch_model`)
AssetRef = Annotated[str, StringConstraints(pattern=r"^(?:model:)?[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]
PROFILE_FIELD = "{profile}"
AssetTemplate = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}(?:\{profile\})?$")
]
CASE_PACKAGE = "mlops_factory.cases"
CONTRACTS_ROOT = "contracts/cases"


class UnknownCase(LookupError):
    """No case of that id is registered (the id is not echoed: it can come from a file or a request)."""


class CaseRefused(ValueError):
    """A descriptor that may not be registered (the reasons are closed phrases, never the input)."""


class AllowedPlugin(Protocol):
    """An entry of the human-held plugin allow-list (`mlops_factory.plugins.AllowEntry` has this shape)."""

    @property
    def id(self) -> str: ...

    @property
    def distribution_digest(self) -> str: ...


class CaseDescriptor(FactoryModel):
    """One case. See the module text for the fields and the rules."""

    id: OpenCaseId
    origin: CaseOrigin
    task: CaseTask
    primary_metric: Identifier
    source_assets: tuple[AssetRef, ...] = ()
    split_parent: AssetTemplate | None = None
    plugin: PluginRef | None = None

    @model_validator(mode="after")
    def _origin_fields(self) -> CaseDescriptor:
        if self.origin == "builtin":
            if self.plugin is not None:
                raise ValueError("a built-in case has no plugin")
            if not self.source_assets or self.split_parent is None:
                raise ValueError("a built-in case names its source assets and its split parent")
        else:
            if self.plugin is None or self.plugin.kind != "case":
                raise ValueError("a plugin case needs a plugin reference of kind 'case'")
            if self.source_assets or self.split_parent is not None:
                raise ValueError("a plugin case has no data the factory fetches or splits")
        return self

    @property
    def package(self) -> str | None:
        """The adapter package of a built-in case (None for a plugin case: never imported in-process)."""
        return f"{CASE_PACKAGE}.{self.id}" if self.origin == "builtin" else None

    @property
    def predictor_loader(self) -> str | None:
        """`module:function` of the built-in case's Predictor loader (the entry of
        `interfaces.predictor.LOADERS`, which a test compares); None for a plugin case."""
        return f"{self.package}.predictor:load" if self.package is not None else None

    @property
    def contracts_dir(self) -> str | None:
        """The directory of the built-in case's contract documents (v1); None for a plugin case."""
        return f"{CONTRACTS_ROOT}/{self.id}" if self.origin == "builtin" else None

    def split_parent_asset(self, profile: str) -> str:
        """The asset id of the raw manifest the case's split manifest derives from, for a data profile."""
        if self.split_parent is None:
            raise CaseRefused("the case has no data the factory splits")
        return self.split_parent.replace(PROFILE_FIELD, profile)


def _builtin(
    case: str,
    task: CaseTask,
    metric: str,
    assets: tuple[str, ...],
    parent: str,
) -> CaseDescriptor:
    return CaseDescriptor(
        id=case,
        origin="builtin",
        task=task,
        primary_metric=metric,
        source_assets=assets,
        split_parent=parent,
    )


# The built-in cases, in the order of the v1 enumeration (`contracts.base.CASES`). The descriptions (task,
# metric, assets, split parent) are only here; the lists that stay are named in the module text and are bound
# to this table by tests.
BUILTIN_CASES: tuple[CaseDescriptor, ...] = (
    _builtin("anomaly_demo", "binary", "average_precision", ("ai4i2020",), "ai4i2020"),
    _builtin(
        "fraud_demo",
        "binary",
        "average_precision",
        ("fraud-transactions-v1",),
        "fraud-transactions-v1-{profile}",
    ),
    _builtin("forecast_demo", "regression", "mae", ("bike-sharing",), "bike-sharing"),
    _builtin("recommendation_demo", "ranking", "recall_at_10", ("online-retail",), "online-retail"),
    _builtin(
        "vision_demo",
        "multiclass",
        "macro_f1",
        ("fashion-mnist", "model:mobilenetv3_small_100"),
        "fashion-mnist",
    ),
    _builtin("nlp_demo", "binary", "average_precision", ("sms-spam", "model:all-MiniLM-L6-v2"), "sms-spam"),
)


class CaseRegistry:
    """The descriptors by id: the built-ins (fixed at construction) and the plugin cases registered since."""

    def __init__(self, builtins: Iterable[CaseDescriptor]) -> None:
        self._lock = threading.Lock()
        self._by_id: dict[str, CaseDescriptor] = {}
        for desc in builtins:
            if desc.origin != "builtin":
                raise CaseRefused("the built-in table holds built-in cases only")
            if desc.id in self._by_id:
                raise CaseRefused("a case id appears twice in the built-in table")
            self._by_id[desc.id] = desc
        self._builtin_ids: tuple[str, ...] = tuple(self._by_id)

    def register(self, desc: CaseDescriptor, *, allowed: Iterable[AllowedPlugin]) -> None:
        """Add a plugin case whose plugin id and distribution digest are on `allowed` (the human-held
        allow-list). Refuses a built-in descriptor, an id that is registered, and a plugin that is not listed
        or is listed with another digest. `allowed` must be the parsed human-held allow-list (see the module
        text): this method cannot tell it from a list a caller made up. The descriptor is validated again (a
        `model_construct`ed or otherwise unvalidated one is refused when it breaks a rule)."""
        if not isinstance(desc, CaseDescriptor):
            raise CaseRefused("not a case descriptor")
        try:
            desc = CaseDescriptor.model_validate(desc.model_dump(mode="python"))
        except ValueError as exc:
            raise CaseRefused("the case descriptor does not validate") from exc
        if desc.origin != "plugin" or desc.plugin is None:
            raise CaseRefused("only a plugin case is registered at run time; built-in cases are the table")
        entries = [a for a in allowed if a.id == desc.plugin.id]
        if not entries:
            raise CaseRefused("the case's plugin is not on the allow-list")
        if all(a.distribution_digest != desc.plugin.distribution_digest for a in entries):
            raise CaseRefused("the case's plugin digest is not the one on the allow-list")
        with self._lock:
            if desc.id in self._by_id:
                raise CaseRefused("a case of that id is registered")
            if any(d.plugin is not None and d.plugin.id == desc.plugin.id for d in self._by_id.values()):
                raise CaseRefused("another case is registered with that plugin")
            self._by_id = {**self._by_id, desc.id: desc}

    def unregister(self, case: str) -> None:
        """Remove a plugin case (a built-in case cannot be removed). Removing an unknown id does nothing."""
        with self._lock:
            desc = self._by_id.get(case)
            if desc is None:
                return
            if desc.origin == "builtin":
                raise CaseRefused("a built-in case cannot be removed")
            self._by_id = {k: v for k, v in self._by_id.items() if k != case}

    @contextmanager
    def added(self, desc: CaseDescriptor, *, allowed: Iterable[AllowedPlugin]) -> Generator[CaseDescriptor]:
        """Register a plugin case for the duration of the block, then remove it."""
        self.register(desc, allowed=allowed)
        try:
            yield desc
        finally:
            self.unregister(desc.id)

    def find(self, case: object) -> CaseDescriptor | None:
        return self._by_id.get(case) if isinstance(case, str) else None

    def get(self, case: object) -> CaseDescriptor:
        desc = self.find(case)
        if desc is None:
            # an old id of a built-in case is a name this module knows: the hint names its new id (V16);
            # any other input is not echoed (it can come from a file or a request)
            hint = caseids.rejection_hint(case) if isinstance(case, str) else None
            raise UnknownCase("unknown case" + (f": {hint}" if hint else ""))
        return desc

    def __contains__(self, case: object) -> bool:
        return isinstance(case, str) and case in self._by_id

    def ids(self) -> tuple[str, ...]:
        """Every registered case: the built-ins in table order, then the plugin cases by id."""
        current = self._by_id
        return self._builtin_ids + tuple(sorted(k for k in current if k not in self._builtin_ids))

    def builtin_ids(self) -> tuple[str, ...]:
        return self._builtin_ids

    def builtins(self) -> tuple[CaseDescriptor, ...]:
        current = self._by_id
        return tuple(current[k] for k in self._builtin_ids)


REGISTRY = CaseRegistry(BUILTIN_CASES)


def case_ids() -> tuple[str, ...]:
    """The ids of every case registered in this process (built-ins first)."""
    return REGISTRY.ids()


def is_case(value: object) -> bool:
    """True when `value` is the id of a case registered in this process."""
    return value in REGISTRY


def get_case(case: object) -> CaseDescriptor:
    """The descriptor of a registered case; `UnknownCase` otherwise."""
    return REGISTRY.get(case)
