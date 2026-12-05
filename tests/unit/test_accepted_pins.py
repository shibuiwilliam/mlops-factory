"""The table of accepted changes to byte-pinned files (M17, `contracts/pins/accepted-changes.yaml`).

The pinning guards (I10, I11, P05, P07, P08) accept a changed pinned file only with exactly the digest
listed there. These tests keep the table honest: it lives in the protected path, every entry names its task
and the decision it rests on, every listed file has exactly that digest now (a stale entry fails, so the
table never accepts more than the current bytes), and other bytes or another path are not accepted.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from mlops_factory.testing import accepted_pins

ROOT = Path(__file__).resolve().parents[2]


def test_the_table_is_in_the_protected_contracts_path() -> None:
    assert accepted_pins.TABLE == ROOT / "contracts" / "pins" / "accepted-changes.yaml"
    assert accepted_pins.TABLE.is_file()


def test_every_entry_names_its_task_and_a_listed_decision() -> None:
    entries = accepted_pins.entries()
    assert entries, "the table lists the M17 changes"
    for path, entry in entries.items():
        assert (ROOT / "tasks" / f"{entry['task']}.yaml").is_file(), path
        assert "2026-" in entry["decision_text"] and entry["what"].strip(), path


def test_every_listed_file_has_exactly_the_accepted_digest_now() -> None:
    stale = {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        for path, entry in accepted_pins.entries().items()
        if not (ROOT / path).is_file() or not accepted_pins.accepted(path, (ROOT / path).read_bytes())
    }
    assert not stale, f"entries whose file no longer has the accepted digest (record or remove): {stale}"


def test_other_bytes_or_another_path_are_not_accepted() -> None:
    path, _entry = next(iter(accepted_pins.entries().items()))
    data = (ROOT / path).read_bytes()
    assert accepted_pins.accepted(path, data)
    assert not accepted_pins.accepted(path, data + b" ")
    assert not accepted_pins.accepted("src/mlops_factory/evaluation/metrics.py", data)


@pytest.mark.parametrize(
    "text",
    [
        "schema_version: other/v1\ndecisions: {m: 'x 2026-12-05'}\nchanges: []\n",
        "schema_version: factory.accepted-pins/v1\ndecisions: {m: 'x'}\n"
        "changes: [{path: a.py, sha256: abc, task: V08, decision: m, what: w}]\n",
        "schema_version: factory.accepted-pins/v1\ndecisions: {m: 'x'}\n"
        "changes: [{path: a.py, sha256: '" + "0" * 64 + "', task: V08, decision: other, what: w}]\n",
        "schema_version: factory.accepted-pins/v1\ndecisions: {m: 'x'}\n"
        "changes: [{path: a.py, sha256: '" + "0" * 64 + "', task: V08, decision: m, what: w, extra: 1}]\n",
    ],
)
def test_a_malformed_table_is_an_error_not_an_empty_table(tmp_path: Path, text: str) -> None:
    table = tmp_path / "accepted-changes.yaml"
    table.write_text(text, encoding="utf-8")
    with pytest.raises(accepted_pins.TableError):
        accepted_pins._load.__wrapped__(table)
