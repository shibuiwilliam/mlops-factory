"""Request inputs of a measurement: dev rows of the candidate's split through the trusted builders (Q03).

The rows come from the dev file of the split the frozen candidate names (`CandidateManifest.split_manifest`,
read and digest-checked by `explain.data.split_file`), and the requests are built by the trusted-side
case specs of the explainer (`explain.registry.spec_for(case).context(...)`), which import nothing of
the agent-side case packages and never read the acceptance holdout (`.factory/operator/...`). The
labels the context also carries are dropped here. What leaves this module about the inputs is a source
description (dev file digest, counts) and the body sizes; never a record.

Batch inputs (`batch_input`) are the same requests as a Parquet table with unique, bench-specific row
ids (`bench-<nonce>-<i>`), so the S03 job key (input digest) is new for every measurement and a batch
measurement never "completes" by finding an earlier job.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mlops_factory.bench.load import BenchRefused
from mlops_factory.paths import FactoryPaths


def dev_requests(
    paths: FactoryPaths, candidate: str, *, limit: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Up to `limit` requests (file order) built from the candidate's dev split, and their source."""
    from mlops_factory.explain.data import dev_file
    from mlops_factory.explain.registry import spec_for
    from mlops_factory.lineage.freeze import load_candidate

    if limit < 1:
        raise BenchRefused("limit must be >= 1")
    manifest = load_candidate(paths, candidate)
    context = spec_for(manifest.case).context(paths, manifest)
    available = len(context.requests)
    picked = [dict(context.requests[i]) for i in range(min(limit, available))]
    if not picked:
        raise BenchRefused(f"the dev split of {candidate} has no rows")
    source = {
        "split": "dev",
        "file": dev_file(manifest.case),
        "file_digest": context.dev_file,
        "split_manifest": manifest.split_manifest,
        "builder": f"explain.specs ({manifest.case}, trusted side)",
        "rows_available": available,
        "rows_used": len(picked),
    }
    return picked, source


def bodies(
    records: Sequence[dict[str, Any]], *, records_per_request: int = 1
) -> tuple[list[bytes], dict[str, Any]]:
    """`{"records": [...]}` bodies of `records_per_request` consecutive records each."""
    if records_per_request < 1:
        raise BenchRefused("records_per_request must be >= 1")
    out = []
    for k in range(0, len(records) - records_per_request + 1, records_per_request):
        group = list(records[k : k + records_per_request])
        out.append(
            json.dumps(
                {"records": group}, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
        )
    if not out:
        raise BenchRefused(f"fewer than {records_per_request} records")
    return out, {"records_per_request": records_per_request, "distinct_bodies": len(out)}


def batch_input(records: Sequence[dict[str, Any]], dest: Path) -> tuple[Path, int]:
    """Write the requests as a Parquet batch input with fresh row ids; (path, rows)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not records:
        raise BenchRefused("no records for the batch input")
    nonce = secrets.token_hex(6)
    rows = [{"row_id": f"bench-{nonce}-{i}", **dict(r)} for i, r in enumerate(records)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), dest)
    return dest, len(rows)
