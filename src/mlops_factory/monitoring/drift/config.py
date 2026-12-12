"""Per-case drift monitoring configuration, versioned and protected (O02).

A `MonitoringConfig` names the monitored input and output fields, the label, the minimum window sizes,
the multiplicity method and every threshold. Thresholds, minimum counts and limits start as an explicit
`Unknown` (human-owned, resolved per case in O03): with an unknown threshold a signal still reports its
statistics, but its verdict is `inconclusive`. Values are set only by a new version:

- `calibrate.calibrate` derives the statistical thresholds from no-drift dev/replay windows and
  measures their false-alarm rate on held-out windows (status `calibrated`). Quality limits, the
  rejected-record rate, the concept margin, operational limits and the minimum mature labels are
  human-owned and never derived from windows;
- `decide` records values a human decided (status `decided`).

Each calibrated signal records `signal_basis`, the digest of every value its calibration depends on
(its fields, multiplicity, PSI bins, season column, thresholds, minimums). A version whose values no
longer match a recorded basis does not validate; `decide` drops such a signal's calibration (listed
under `not_calibrated`) and resets the thresholds it did not set explicitly to `Unknown`.

Every version names its parent's digest. `store_config` writes a version once, read-only, under
`.factory/monitoring/drift/<case>/v<NNNN>-<hex>.json`; a second, different document with the same
version is refused, so a calibrated threshold is never changed in place (a protected change is a new
version with its own checks). The default (version 1) of each case is `defaults/<case>.yaml`.

Replay values (L02, the O02 follow-up of ADR-0020): a config whose people-owned values are synthetic
replay parameters carries a structured marker, `replay` (`ReplayMarker`: `simulated: true`,
`provenance: replay`, who made the values and which). Every later version inherits it (`next_version`,
`decide` and `calibrate` copy the document). Such a config belongs to a replay store only: a
`FactoryPaths` whose root lies under a `.factory/replays/` directory (O03's `ReplayWorkspace`).
`store_config` and `load_config` refuse it in any other (live) config directory, `store_config` refuses
a version that drops the marker of its stored parent, and `check_provenance` refuses it for a window
that is not simulated (`factory drift check` and the operations loop call it). The notes prefix
`SIMULATED-REPLAY-VALUES` that O03's v3 used before the marker existed is recognized the same way. The
marker is omitted from the document while it is `None`, so the digests of live configs do not change.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from mlops_factory.canonical import digest_bytes, digest_json, loads_strict
from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    Operation,
    PosFloat,
    PosInt,
    Probability,
    RecordCaseId,
    Role,
    Unknown,
    UtcDateTime,
)
from mlops_factory.contracts.registry import load_yaml
from mlops_factory.lineage.docs import doc_bytes, write_once
from mlops_factory.paths import FactoryPaths

SCHEMA = "factory.monitoring.drift/v1"
DEFAULTS_DIR = Path(__file__).with_name("defaults")
FeatureKind = Literal["numeric", "categorical", "text", "image", "items"]
STATISTICAL_KINDS = ("numeric", "categorical")
_FILE = re.compile(r"v(\d{4})-([0-9a-f]{64})\.json")
CalibratedSignal = Literal["quality", "input", "prediction", "label_prior"]
CALIBRATED_SIGNALS: tuple[CalibratedSignal, ...] = ("quality", "input", "prediction", "label_prior")
THRESHOLD_SIGNALS = ("input", "prediction", "label_prior")


class ConfigError(ValueError):
    """A configuration cannot be stored or loaded (version conflict, digest mismatch, bad parent)."""


def feature_key(name: str) -> str:
    """The key a field has in windows and reports: the PredictionEvent `feature_summary` key rule."""
    from mlops_factory.serving.records import summary_key  # same normalization as online records

    key = summary_key(name)
    if key is None:
        raise ConfigError(f"field name {name!r} has no identifier form")
    return key


class FeatureSpec(FactoryModel):
    name: NonEmptyStr
    """The contract column (inputs), the predictor output field (outputs) or the label column."""
    kind: FeatureKind
    categories: list[NonEmptyStr] | None = None
    """A closed category set declared by the contract; None = the categories seen in the baseline."""
    max_unknown_rate: Probability | Unknown | None = None
    """Share of non-missing values outside the known categories above which the window is a quality
    failure (not drift). None = `quality.max_unknown_rate`. 0 for a closed set the predictor rejects."""
    valid_range: tuple[float, float] | None = None
    """Declared plausible range (unit errors are quality failures); None = no range check."""
    quality_monitored: bool = True
    """False only when a human declares that this field's quality is not checked: then its drift test
    does not wait for a quality decision. While True, a field whose quality cannot be decided (limits
    unknown) never gets a decided drift verdict."""

    @property
    def key(self) -> str:
        return feature_key(self.name)

    @model_validator(mode="after")
    def _shape(self) -> FeatureSpec:
        if self.categories is not None and self.kind != "categorical":
            raise ValueError(f"{self.name}: only categorical fields declare categories")
        if self.valid_range is not None and (
            self.kind != "numeric" or self.valid_range[0] > self.valid_range[1]
        ):
            raise ValueError(f"{self.name}: valid_range needs a numeric field and low <= high")
        return self


class DriftThresholds(FactoryModel):
    alpha: Probability | Unknown
    """Family-wise level: a feature can drift only if its adjusted p-value is below alpha."""
    psi: NonNegFloat | Unknown
    """Numeric effect threshold (PSI on the fixed bins); a feature drifts only at or above it."""
    js: Probability | Unknown
    """Categorical effect threshold (Jensen–Shannon distance, base 2)."""


class QualityLimits(FactoryModel):
    """Human-owned limits (never derived from windows that happened to be clean)."""

    max_missing_rate_increase: Probability | Unknown
    max_unknown_rate: Probability | Unknown
    max_out_of_range_rate: Probability | Unknown
    max_rejected_rate: Probability | Unknown
    """Online `rejected` records, and the failed rows of a batch job, per record of the window."""


class ConceptSpec(FactoryModel):
    metric: Identifier
    """A metric of `evaluation.metrics.METRICS` (the case's primary metric)."""
    params: dict[Identifier, float] = {}
    level: float = Field(default=0.95, gt=0, lt=1)
    resamples: PosInt = 400
    seed: NonNegInt = 0
    max_degradation: NonNegFloat | Unknown
    """Degradation (in metric units, oriented) tolerated before the mature cohort counts as drift."""


class OperationalLimits(FactoryModel):
    max_error_rate: Probability | Unknown
    max_p95_latency_ms: PosFloat | Unknown


class Suppression(FactoryModel):
    cooldown_hours: PosFloat
    """After an incident is raised, the same incident is not raised again for this long."""
    confirm_windows: PosInt
    """Consecutive flagged windows needed before an incident is raised (one outlier is not enough)."""


class PowerEstimate(FactoryModel):
    shift: Identifier
    signal: Literal["input", "prediction", "label_prior"]
    window_rows: PosInt
    trials: PosInt
    detected: NonNegInt
    power: Probability
    min_power: Probability
    meets_min_power: bool
    simulated: Literal[True] = True
    """Injected shifts are synthetic transformations, not observed production drift."""


class SignalCalibration(FactoryModel):
    basis: Digest
    """`signal_basis` of the values this calibration applies to; any change voids it."""
    held_out_false_alarm_rate: Probability
    """Measured on no-drift windows the thresholds were not fitted on (the rate of record)."""
    fit_false_alarm_rate: Probability
    """On the fitting windows (for information only: optimistic by construction)."""


class Calibration(FactoryModel):
    false_alarm_cap: Probability
    fit_windows: PosInt
    held_out_windows: PosInt
    window_rows: PosInt
    fit_digest: Digest
    held_out_digest: Digest
    baseline: Digest
    signals: dict[CalibratedSignal, SignalCalibration]
    not_calibrated: dict[CalibratedSignal, NonEmptyStr] = {}
    quality_observed: dict[Identifier, float] = {}
    """Largest quality rates seen on the no-drift windows: observations for the human who decides
    the quality limits, never applied as limits."""
    rule: NonEmptyStr
    calibrated_at: UtcDateTime
    calibrated_by: Identifier
    power: list[PowerEstimate] = []


class Decision(FactoryModel):
    decided_by: Identifier
    role: Role
    decided_at: UtcDateTime
    fields: list[NonEmptyStr]
    reason: NonEmptyStr

    @model_validator(mode="after")
    def _human(self) -> Decision:
        if self.role in (Role.agent, Role.service):
            raise ValueError("monitoring thresholds are decided by a human role, not an agent or service")
        return self


class ReplayMarker(FactoryModel):
    """The structured mark of a config whose people-owned values are synthetic replay parameters."""

    simulated: Literal[True] = True
    provenance: Literal["replay"] = "replay"
    source: Identifier
    """Who derived the values (e.g. `o03-scenarios`, `l02-ops-replay`)."""
    synthetic_values: list[NonEmptyStr] = []
    """Dotted paths of the values that are replay parameters, not a person's decision."""
    note: NonEmptyStr = "synthetic replay values, never for live monitoring"


class MonitoringConfig(FactoryModel):
    schema_version: Literal["factory.monitoring.drift/v1"]
    case: RecordCaseId
    version: PosInt
    parent: Digest | None = None
    status: Literal["default", "calibrated", "decided"]
    inputs: list[FeatureSpec]
    outputs: list[FeatureSpec]
    label: FeatureSpec | None = None
    season_column: NonEmptyStr | None = None
    min_window_rows: PosInt | Unknown
    min_mature_labels: PosInt | Unknown
    multiplicity: Literal["holm", "bonferroni", "benjamini_hochberg"] = "holm"
    psi_bins: int = Field(default=10, ge=2, le=50)
    input: DriftThresholds
    prediction: DriftThresholds
    label_prior: DriftThresholds
    concept: ConceptSpec | None = None
    quality: QualityLimits
    operational: OperationalLimits
    suppression: Suppression
    calibration: Calibration | None = None
    decision: Decision | None = None
    notes: list[NonEmptyStr] = []
    replay: ReplayMarker | None = Field(default=None, exclude_if=lambda v: v is None)
    """Set only for synthetic replay values (see the module docstring); omitted while None."""

    @model_validator(mode="after")
    def _consistent(self) -> MonitoringConfig:
        if self.version == 1 and self.parent is not None:
            raise ValueError("version 1 has no parent")
        if self.version > 1 and self.parent is None:
            raise ValueError("a later version must name its parent")
        if self.status == "calibrated" and self.calibration is None:
            raise ValueError("a calibrated config records its calibration")
        if self.status == "decided" and self.decision is None:
            raise ValueError("a decided config records the decision")
        for group in (self.inputs, self.outputs):
            keys = [f.key for f in group]
            if len(set(keys)) != len(keys):
                raise ValueError("field keys must be unique within inputs and within outputs")
        if self.calibration is not None:
            for signal, record in self.calibration.signals.items():
                if record.basis != signal_basis(self, signal):
                    raise ValueError(
                        f"the {signal} calibration does not apply to these values (a field it depends on"
                        " changed): drop it and recalibrate"
                    )
        return self

    def feature(self, key: str) -> FeatureSpec | None:
        return next((f for f in self.inputs if f.key == key), None)


def _spec(f: FeatureSpec | None, *, quality: bool = False) -> Any:
    if f is None:
        return None
    out: dict[str, Any] = {"name": f.name, "kind": f.kind, "categories": f.categories}
    if quality:
        out.update(
            max_unknown_rate=f.max_unknown_rate,
            valid_range=f.valid_range,
            quality_monitored=f.quality_monitored,
        )
    return out


def signal_basis(config: MonitoringConfig, signal: str) -> str:
    """Digest of every value a signal's calibration depends on (fields, method, thresholds, minimums)."""
    common = {"case": config.case, "multiplicity": config.multiplicity, "psi_bins": config.psi_bins}
    if signal == "quality":
        body: dict[str, Any] = {
            "inputs": [_spec(f, quality=True) for f in config.inputs],
            "limits": config.quality,
        }
    elif signal == "input":
        body = {
            "inputs": [_spec(f) for f in config.inputs],
            "season_column": config.season_column,
            "thresholds": config.input,
            "min_window_rows": config.min_window_rows,
        }
    elif signal == "prediction":
        body = {
            "outputs": [_spec(f) for f in config.outputs],
            "season_column": config.season_column,
            "thresholds": config.prediction,
            "min_window_rows": config.min_window_rows,
        }
    elif signal == "label_prior":
        body = {
            "label": _spec(config.label),
            "thresholds": config.label_prior,
            "min_mature_labels": config.min_mature_labels,
        }
    else:
        raise ConfigError(f"no calibration basis for signal {signal!r}")
    return digest_json({"signal": signal, **common, **body})


def is_unknown(value: object) -> bool:
    return isinstance(value, Unknown)


def known(value: object) -> float | None:
    """The number of a decided value, None while it is unknown."""
    if value is None or isinstance(value, Unknown):
        return None
    assert isinstance(value, int | float)
    return float(value)


def default_config(case: str) -> MonitoringConfig:
    """Version 1 of a case: monitored fields from the contracts, every threshold unknown."""
    path = DEFAULTS_DIR / f"{case}.yaml"
    if not path.is_file():
        raise ConfigError(f"no default monitoring config for case {case!r}")
    data = load_yaml(path.read_text(encoding="utf-8"))
    return MonitoringConfig.model_validate(data)


def next_version(config: MonitoringConfig, **changes: Any) -> MonitoringConfig:
    """A new version derived from `config` (the parent is referenced by digest, nothing is edited)."""
    data = config.model_dump(mode="python")
    data.update(changes)
    data["version"] = config.version + 1
    data["parent"] = config.content_digest()
    return MonitoringConfig.model_validate(data)


def reset_unknown(note: str) -> Unknown:
    return Unknown(
        owner=Role.evaluation_owner, resolution_task="O03", blocks=[Operation.submit_trial], note=note[:4000]
    )


def decide(
    config: MonitoringConfig,
    values: Mapping[str, Any],
    *,
    decided_by: str,
    role: Role,
    decided_at: datetime,
    reason: str,
) -> MonitoringConfig:
    """Record human-decided values (dotted paths, e.g. `concept.max_degradation`) as a new version.

    A signal whose calibration depended on a changed value (its fields, the multiplicity method, the
    PSI bins, the season column, its thresholds or minimums) loses its calibration: it is listed under
    `not_calibrated`, and every threshold of that signal the decision did not set explicitly becomes
    unknown again. The new version is uncalibrated for that signal until it is recalibrated."""
    data = config.model_dump(mode="python")
    for path, value in values.items():
        node: Any = data
        *parents, leaf = path.split(".")
        for part in parents:
            if not isinstance(node, dict) or node.get(part) is None:
                raise ConfigError(f"{path}: no such field")
            node = node[part]
        if not isinstance(node, dict) or leaf not in node:
            raise ConfigError(f"{path}: no such field")
        node[leaf] = value
    decision = Decision(
        decided_by=decided_by, role=role, decided_at=decided_at, fields=sorted(values), reason=reason
    )
    calibration = data.pop("calibration")
    data.update(
        version=config.version + 1,
        parent=config.content_digest(),
        status="decided",
        decision=decision.model_dump(mode="python"),
        calibration=None,
    )
    if calibration is not None:
        probe = MonitoringConfig.model_validate(data)
        changed = ", ".join(sorted(values))
        for signal in list(calibration["signals"]):
            if calibration["signals"][signal]["basis"] == signal_basis(probe, signal):
                continue
            del calibration["signals"][signal]
            calibration["not_calibrated"][signal] = f"calibration voided by the decision on: {changed}"
            if signal in THRESHOLD_SIGNALS:
                for name in ("alpha", "psi", "js"):
                    if f"{signal}.{name}" not in values and signal not in values:
                        data[signal][name] = reset_unknown(
                            f"reset: the {signal} calibration no longer applies after a decision on"
                            f" {changed};"
                            " recalibrate or decide"
                        ).model_dump(mode="python")
        data["calibration"] = calibration
    return MonitoringConfig.model_validate(data)


# ---------------------------------------------------------------- protected storage


LEGACY_REPLAY_NOTE = "SIMULATED-REPLAY-VALUES"
"""Notes prefix O03's v3 used before `ReplayMarker` existed (`SIMULATED-REPLAY-VALUES(O03)`)."""
REPLAY_AREA = (".factory", "replays")


def is_simulated(config: MonitoringConfig) -> bool:
    """True for a config with synthetic replay values: the structured marker, or the legacy notes prefix."""
    return config.replay is not None or any(n.startswith(LEGACY_REPLAY_NOTE) for n in config.notes)


def is_replay_store(paths: FactoryPaths) -> bool:
    """True when `paths` is a replay store: its root lies below a `.factory/replays/` directory of a
    project (O03's `ReplayWorkspace.store`). A location rule against mixing replays into live
    monitoring, not a security boundary."""
    parts = paths.root.resolve().parts
    return any(parts[i : i + 2] == REPLAY_AREA for i in range(len(parts) - 1))


def check_provenance(config: MonitoringConfig, *, window_simulated: bool) -> None:
    """Refuse a simulated config for a window that is not simulated (live records are never judged with
    synthetic replay values)."""
    if is_simulated(config) and not window_simulated:
        raise ConfigError(
            f"{config.case} monitoring config v{config.version} holds synthetic replay values; it checks"
            " only simulated (replay) windows, never live records"
        )


def config_dir(paths: FactoryPaths, case: str) -> Path:
    return paths.factory / "monitoring" / "drift" / case


def _refuse_live_replay(paths: FactoryPaths, config: MonitoringConfig, verb: str) -> None:
    if is_simulated(config) and not is_replay_store(paths):
        raise ConfigError(
            f"{config.case} monitoring config v{config.version} holds synthetic replay values: refused to"
            f" {verb} it in the live config directory (replay configs live under .factory/replays/)"
        )


def store_config(paths: FactoryPaths, config: MonitoringConfig) -> tuple[str, Path]:
    """Write a version once (read-only). Refuses a version conflict, a parent that is not stored, and a
    document that does not validate (e.g. a calibration that no longer applies to its values)."""
    try:
        config = MonitoringConfig.model_validate(config.model_dump(mode="python"))
    except ValueError as exc:
        raise ConfigError(f"the config does not validate: {exc}") from exc
    _refuse_live_replay(paths, config, "store")
    digest = config.content_digest()
    directory = config_dir(paths, config.case)
    stored = _versions(directory)
    same = stored.get(config.version)
    if same is not None and same[0] != digest:
        raise ConfigError(
            f"{config.case} monitoring config v{config.version} already exists with another digest;"
            " a changed threshold is a new version"
        )
    if config.version > 1:
        parent = stored.get(config.version - 1)
        if parent is None or parent[0] != config.parent:
            raise ConfigError(
                f"v{config.version} names a parent that is not the stored v{config.version - 1}"
            )
        if not is_simulated(config) and is_simulated(_read(parent[1], config.case, config.version - 1)):
            raise ConfigError(
                f"v{config.version} drops the replay marker of its parent: a version derived from"
                " synthetic replay values stays simulated"
            )
    path = directory / f"v{config.version:04d}-{digest.removeprefix('sha256:')}.json"
    write_once(path, doc_bytes(config))
    return digest, path


def _versions(directory: Path) -> dict[int, tuple[str, Path]]:
    out: dict[int, tuple[str, Path]] = {}
    if not directory.is_dir():
        return out
    for p in sorted(directory.iterdir()):
        m = _FILE.fullmatch(p.name)
        if m is None:
            continue
        version, digest = int(m.group(1)), "sha256:" + m.group(2)
        if version in out:
            raise ConfigError(f"two stored documents claim version {version} in {directory.name}")
        out[version] = (digest, p)
    return out


def load_config(paths: FactoryPaths, case: str, version: int | None = None) -> MonitoringConfig:
    """A stored version (default: the latest), verified against the digest in its file name."""
    stored = _versions(config_dir(paths, case))
    if not stored:
        raise ConfigError(f"no stored monitoring config for {case}")
    v = max(stored) if version is None else version
    if v not in stored:
        raise ConfigError(f"{case} monitoring config v{v} is not stored")
    config = _read(stored[v][1], case, v)
    _refuse_live_replay(paths, config, "load")
    return config


def _read(path: Path, case: str, version: int) -> MonitoringConfig:
    """A stored version verified against the digest in its file name."""
    m = _FILE.fullmatch(path.name)
    if m is None:
        raise ConfigError(f"{path.name}: not a stored config version")
    digest = "sha256:" + m.group(2)
    data = path.read_bytes()
    if digest_bytes(data) != digest:
        raise ConfigError(f"{path.name}: content does not match its digest")
    config = MonitoringConfig.model_validate(loads_strict(data.decode("utf-8")))
    if config.content_digest() != digest or config.case != case or config.version != version:
        raise ConfigError(f"{path.name}: parsed document does not match its name")
    return config
