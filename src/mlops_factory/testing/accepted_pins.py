"""Pinned files whose bytes changed by a recorded human decision (M17, ADR-0079 / design 19 §7).

Several guards pin files byte for byte to an earlier commit (I10 and I11 to 0735158, P05 to its baseline,
P07 and P08 to their start commits): the stage-cache code deps, the evaluator files, the pinned tracking
module. M17 changes some of them on purpose, as new versions, under the user's decision of 2026-12-05.

The table is data in a protected path, `contracts/pins/accepted-changes.yaml` (only the orchestrating
session edits it; an implementer's claim does not cover it), not code here: each entry is a path, the
sha256 of the accepted bytes, the task and the decision it rests on. A guard treats a pinned file as
unchanged only when its bytes have exactly that digest, so any later edit of an accepted file fails the
guards again until it is recorded too. `tests/unit/test_accepted_pins.py` checks the table itself.
"""

from __future__ import annotations

import functools
import hashlib
import re
from pathlib import Path
from typing import Any

import yaml

TABLE = Path(__file__).resolve().parents[3] / "contracts" / "pins" / "accepted-changes.yaml"
SCHEMA = "factory.accepted-pins/v1"
_SHA = re.compile(r"^[0-9a-f]{64}$")
_TASK = re.compile(r"^[A-Z][0-9]{2}$")


class TableError(ValueError):
    """The table does not parse or an entry is malformed: every guard then fails (never an empty table)."""


@functools.cache
def _load(path: Path = TABLE) -> dict[str, dict[str, Any]]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA:
        raise TableError(f"{path}: not a {SCHEMA} document")
    decisions = doc.get("decisions")
    if not isinstance(decisions, dict) or not all(isinstance(v, str) and v for v in decisions.values()):
        raise TableError(f"{path}: `decisions` must map a key to the decision's text")
    out: dict[str, dict[str, Any]] = {}
    for entry in doc.get("changes") or ():
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "task", "decision", "what"}:
            raise TableError(f"{path}: an entry needs exactly path, sha256, task, decision and what")
        if not _SHA.match(str(entry["sha256"])) or not _TASK.match(str(entry["task"])):
            raise TableError(f"{path}: {entry['path']}: a sha256 of 64 hex digits and a task id are required")
        if entry["decision"] not in decisions or not str(entry["what"]).strip():
            raise TableError(f"{path}: {entry['path']}: the decision must be listed and `what` stated")
        if entry["path"] in out:
            raise TableError(f"{path}: {entry['path']} is listed twice")
        out[entry["path"]] = dict(entry, decision_text=decisions[entry["decision"]])
    return out


def entries() -> dict[str, dict[str, Any]]:
    """path -> entry (with the decision's text) of every accepted change."""
    return _load()


def accepted(path: str, data: bytes) -> bool:
    """True when `path` is an accepted change and `data` has exactly the accepted digest."""
    entry = _load().get(path)
    return entry is not None and hashlib.sha256(data).hexdigest() == entry["sha256"]
