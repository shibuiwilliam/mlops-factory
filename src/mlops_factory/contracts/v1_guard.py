"""'v1 is unchanged', as a check (C03, ADR-0067).

`v1_digests.json` (committed next to this module) lists the sha256 of every v1 contract artifact as
it was when the v2 versions were added: the JSON Schemas of `contracts/schemas/v1/`, the case
contracts `contracts/cases/*/*.yaml` and `.../history/*.yaml`, and `contracts/policy/*.yaml`.
`verify_v1(root)` re-hashes them. A listed file that is missing or changed is a problem; a file
that is not listed (a v2 contract or schema added later) is only reported as `added`.

One documented exception: `contracts/schemas/v1/task.v1.schema.json`. Its `milestone` enum was
widened in place from M0..M5 to M0..M7 under `factory.task/v1` (the M6 and M7 task definitions), so
the file no longer has the digest it had before M6, and v1 is NOT byte-identical for that one file.
The list keeps the pre-M6 digest; `verify_v1` checks the file structurally instead: the enum must be
exactly M0..M7 and, with the enum put back to M0..M5 and the file re-serialized the way
`export_schemas` writes it, the digest must equal the listed one. Any other change to that file (or
a different enum) is reported as `changed`.

Not covered on purpose: `assets/` (a ledger that fetches update), `.factory/` (runtime state, not
part of the repository) and `pipelines/` (rendered per run).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from mlops_factory.canonical import digest_bytes, digest_file
from mlops_factory.contracts.tasks import MILESTONES

DIGESTS_FILE = Path(__file__).with_name("v1_digests.json")
V1_PATTERNS: tuple[str, ...] = (
    "contracts/schemas/v1/*.schema.json",
    "contracts/cases/*/*.yaml",
    "contracts/cases/*/history/*.yaml",
    "contracts/policy/*.yaml",
)
SCHEMA_VERSION = "factory.v1-digests/1"


TASK_SCHEMA = "contracts/schemas/v1/task.v1.schema.json"
TASK_MILESTONES_NOW = MILESTONES
TASK_MILESTONES_LISTED = tuple(f"M{i}" for i in range(6))


def _task_schema_matches(path: Path, listed: str) -> bool:
    """task.v1.schema.json: its enum is exactly the task model's `MILESTONES`, and the file equals the
    listed form once the enum is M0..M5."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        enum = doc["properties"]["milestone"]["enum"]
    except (ValueError, KeyError, TypeError):
        return False
    if tuple(enum) != TASK_MILESTONES_NOW:
        return False
    doc["properties"]["milestone"]["enum"] = list(TASK_MILESTONES_LISTED)
    text = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return digest_bytes(text.encode("utf-8")) == listed


STRUCTURAL_EXCEPTIONS: dict[str, Callable[[Path, str], bool]] = {TASK_SCHEMA: _task_schema_matches}
"""Files verified structurally instead of by plain digest (documented in the module docstring)."""


@dataclass(frozen=True)
class V1Report:
    changed: tuple[str, ...]
    missing: tuple[str, ...]
    added: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not (self.changed or self.missing)


def load_v1_digests(path: Path = DIGESTS_FILE) -> dict[str, str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path.name}: unexpected schema_version {doc.get('schema_version')!r}")
    files = doc["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{path.name}: no files listed")
    return {str(k): str(v) for k, v in files.items()}


def scan_v1_files(root: Path) -> dict[str, str]:
    """Digest of every file under `root` that matches a v1 pattern (used to generate the list)."""
    out: dict[str, str] = {}
    for pattern in V1_PATTERNS:
        for f in sorted(root.glob(pattern)):
            out[f.relative_to(root).as_posix()] = digest_file(f)
    return out


def verify_v1(root: Path, expected: dict[str, str] | None = None) -> V1Report:
    want = load_v1_digests() if expected is None else expected
    changed: list[str] = []
    missing: list[str] = []
    for rel, digest in sorted(want.items()):
        f = root / rel
        if not f.is_file():
            missing.append(rel)
        elif rel in STRUCTURAL_EXCEPTIONS:
            if not STRUCTURAL_EXCEPTIONS[rel](f, digest):
                changed.append(rel)
        elif digest_file(f) != digest:
            changed.append(rel)
    added = sorted(set(scan_v1_files(root)) - set(want))
    return V1Report(changed=tuple(changed), missing=tuple(missing), added=tuple(added))
