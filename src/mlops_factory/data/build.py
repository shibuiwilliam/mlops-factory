"""Build the fixed splits of a case and record them (D02).

Outputs (all under .factory, git-ignored):
- data/splits/<case>/{train,dev}.parquet (or .npz without pickle for images),
  data/splits/<case>/assignment.parquet (row_id -> split for every row);
- operator/acceptance/<case>/acceptance.* : acceptance rows and their labels,
  kept apart from the dev pipeline (logical separation only in native profile);
- data/labels/review/<case>.parquet : an empty review-label dataset, separate
  from the original labels;
- data/manifests/<case>-split.manifest.json : a `split` DataManifest whose
  parent is the raw asset manifest;
- docs/user/cards/data/<case>.md : the data card (committed; deterministic text).
"""

from __future__ import annotations

import io
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.contracts.case_descriptors import PROFILE_FIELD, REGISTRY, get_case
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.manifests import DataManifest, Exclusion, FileEntry, SourceRef, TransformRef
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import cases as cs
from mlops_factory.data import split as sp
from mlops_factory.data import validate as va
from mlops_factory.data.fetch import manifest_path
from mlops_factory.layout import DATA_CARDS_DIR
from mlops_factory.paths import FactoryPaths

# the raw asset of each built-in case whose split derives from one fixed asset (fraud's depends on the data
# profile: `CaseDescriptor.split_parent_asset`); read from the case descriptors (V10)
RAW_ASSET: dict[str, str] = {
    d.id: d.split_parent
    for d in REGISTRY.builtins()
    if d.split_parent is not None and PROFILE_FIELD not in d.split_parent
}
SPLIT_VERSION = "split/1.0.0"
REVIEW_COLUMNS = [
    "prediction_id",
    "label",
    "reviewer",
    "reviewer_role",
    "observed_at",
    "recorded_at",
    "version",
    "corrects",
    "decision",
]


def _code_digest() -> str:
    here = Path(__file__).parent
    return digest_json(
        {n: digest_file(here / n) for n in ("cases.py", "split.py", "validate.py", "build.py")}
    )


def _write_atomic(path: Path, data: bytes, base: Path) -> FileEntry:
    """Write via a temporary file and rename; the entry path is relative to `base` (.factory)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return FileEntry(path=path.relative_to(base).as_posix(), digest=digest_bytes(data), bytes=len(data))


def _parquet(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, compression="zstd")
    return buf.getvalue()


def _npz(**arrays: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, allow_pickle=False, **arrays)  # plain arrays only; loaders also use allow_pickle=False
    return buf.getvalue()


def build_case(root: Path, case: str, *, profile: str = "lite") -> dict[str, Any]:
    paths = FactoryPaths(root).ensure()
    desc = get_case(case)  # the case descriptor (V10): its contracts and the raw asset its split derives from
    if desc.contracts_dir is None:
        raise va.SchemaError(f"{case}: a plugin case has no data the factory splits")
    contract = load_document(root / desc.contracts_dir / "data.yaml", expect=DataContract)
    assert isinstance(contract, DataContract)
    result = cs.BUILDERS[case](paths, contract, profile=profile)
    split = result.split
    table = result.table
    if "row_id" not in table.columns or table["row_id"].duplicated().any():
        raise va.SchemaError(f"{case}: row ids must exist and be unique")
    gates = run_gates(case, result, contract)

    base = paths.factory
    files: list[FileEntry] = []
    split_dir = paths.data / "splits" / case
    acc_dir = paths.operator / "acceptance" / case
    assignment = pd.DataFrame({"row_id": table["row_id"].astype(str), "split": split.astype("string")})
    for name in ("train", "dev", "acceptance"):
        mask = (split == name).fillna(False).to_numpy()
        target_dir = acc_dir if name == "acceptance" else split_dir
        if case == "vision_demo":
            data = _npz(
                images=result.arrays["images"][mask],
                labels=table.loc[mask, "label"].to_numpy(),
                row_ids=table.loc[mask, "row_id"].to_numpy(dtype=str),
            )
            files.append(_write_atomic(target_dir / f"{name}.npz", data, base))
        else:
            files.append(
                _write_atomic(
                    target_dir / f"{name}.parquet", _parquet(table.loc[mask].reset_index(drop=True)), base
                )
            )
        if case == "fraud_demo":
            ev = result.extra["label_events"]
            ids = set(table.loc[mask, "transaction_id"])
            files.append(
                _write_atomic(
                    target_dir / f"{name}_label_events.parquet",
                    _parquet(ev[ev["transaction_id"].isin(ids)].reset_index(drop=True)),
                    base,
                )
            )
    files.append(_write_atomic(split_dir / "assignment.parquet", _parquet(assignment), base))
    review = _write_atomic(
        paths.data / "labels" / "review" / f"{case}.parquet",
        _parquet(pd.DataFrame({c: pd.Series(dtype="string") for c in REVIEW_COLUMNS})),
        base,
    )

    parent_id = desc.split_parent_asset(profile)
    raw_manifest = DataManifest.model_validate_json(manifest_path(paths, parent_id).read_text())
    now = datetime.now(UTC)
    counts = sp.counts(split)
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=f"{case}-split",
        kind="split",
        case=case,  # ty: ignore[invalid-argument-type]
        source=SourceRef(
            url=f"derived://{parent_id}",
            license=raw_manifest.source.license,
            publisher="mlops-factory",
            retrieved_at=now,
        ),
        files=files,
        row_id="row_id",
        row_count=len(table),
        split_counts=counts,
        time_semantics=contract.time,
        transforms=[
            TransformRef(
                name="split",
                version=SPLIT_VERSION,
                code_digest=_code_digest(),
                params_digest=digest_json(contract.split.model_dump(mode="python")),
            )
        ],
        exclusions=[Exclusion(reason=k, count=v) for k, v in sorted(result.exclusions.items())],
        parents=[raw_manifest.content_digest()],
        created_at=now,
        notes=[
            f"facts {json.dumps(result.facts, sort_keys=True, default=str)}",
            f"gates {json.dumps(gates, sort_keys=True)}",
            "acceptance rows are stored under .factory/operator (logical separation only in native)",
        ],
    )
    mp = manifest_path(paths, f"{case}-split")
    mp.write_text(man.model_dump_json(indent=2))
    review_man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=f"{case}-labels-review",
        kind="labels_review",
        case=case,  # ty: ignore[invalid-argument-type]
        source=SourceRef(url="review://local-ui", license="project-internal", publisher="mlops-factory"),
        files=[review],
        row_count=0,
        created_at=now,
        notes=["human review labels are a separate dataset from the original labels (F01/F02 fill it)"],
    )
    manifest_path(paths, f"{case}-labels-review").write_text(review_man.model_dump_json(indent=2))
    write_data_card(root, case, contract, result, counts, gates)
    return {
        "case": case,
        "counts": counts,
        "exclusions": result.exclusions,
        "gates": gates,
        "manifest_digest": man.content_digest(),
    }


def run_gates(case: str, result: cs.CaseSplit, contract: DataContract) -> dict[str, Any]:
    """Leakage gates that apply before any feature engineering."""
    table, split = result.table, result.split
    gates: dict[str, Any] = {"forbidden_declared": sorted(contract.forbidden_features)}
    if case == "forecast_demo":
        observed = table[~table["target_missing"]]
        repro = va.detect_target_reproduction(observed, ["casual", "registered", "temp", "hum"], "cnt")
        gates["target_reproducing_columns"] = repro
        if not {"casual", "registered"} <= set(contract.forbidden_features):
            raise va.LeakageError("casual/registered reproduce cnt but are not forbidden")
    if case == "nlp_demo":
        va.check_group_crossing(table["dup_group"], split, "near-duplicate text")
        gates["group_crossing"] = 0
    if case == "recommendation_demo":
        va.check_group_crossing(table["InvoiceNo"], split, "invoice")
        gates["invoice_crossing"] = 0
    if case == "fraud_demo":
        events = result.extra["label_events"]
        joined = events.merge(table[["transaction_id", "label_available_at"]], on="transaction_id")
        first = joined[joined["version"] == 1]
        va.check_label_availability(first["observed_at"], first["label_available_at"])
        gates["label_events_respect_availability"] = True
    gates["unassigned_rows"] = int(split.isna().sum())
    return gates


def write_data_card(
    root: Path,
    case: str,
    contract: DataContract,
    result: cs.CaseSplit,
    counts: dict[str, int],
    gates: dict[str, Any],
) -> Path:
    lines = [
        f"# Data card: {case}",
        "",
        "> Generated by `uv run factory data split --case " + case + "` (D02). Do not edit by hand.",
        "",
        "| item | value |",
        "|---|---|",
        f"| assets | {', '.join(contract.assets)} |",
        f"| license (as declared by the publisher) | {contract.rights.license} |",
        f"| personal data | {contract.rights.personal_data} |",
        f"| label | `{contract.label.column}` ({contract.label.source}); "
        "unarrived labels are never negatives |",
        f"| time | {contract.time.available_at_rule}; timezone: {contract.time.source_timezone} |",
        f"| split | {contract.split.method if hasattr(contract.split, 'method') else 'unknown'} "
        f"(`{SPLIT_VERSION}`) |",
        f"| counts | {', '.join(f'{k}={v}' for k, v in sorted(counts.items()))} |",
        f"| exclusions | {', '.join(f'{k}={v}' for k, v in sorted(result.exclusions.items())) or 'none'} |",
        f"| forbidden as features | {', '.join(f'`{c}`' for c in gates['forbidden_declared'])} |",
        "",
        "## Facts from the files",
        "",
        *[f"- **{k}**: {v}" for k, v in sorted(result.facts.items())],
        "",
        "## Known limits",
        "",
        *[f"- {x}" for x in contract.known_limits],
        (
            "- The acceptance set of a public benchmark is already public: "
            "it is not an unknown future distribution."
        )
        if case != "fraud_demo"
        else "- Synthetic data from `fraud-gen/1.0.0`: it does not measure real financial fraud.",
        "- Native profile: the whole raw snapshot (including acceptance rows) is readable by the same "
        "OS user; the operator directory is a logical separation only.",
        "",
    ]
    out = root / DATA_CARDS_DIR / f"{case}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    if out.exists():  # keep the EDA section written by D03
        old = out.read_text()
        begin, end = "<!-- EDA:BEGIN -->", "<!-- EDA:END -->"
        if begin in old and end in old:
            text = text.rstrip("\n") + "\n\n" + old[old.index(begin) : old.index(end) + len(end)] + "\n"
    out.write_text(text)
    return out
