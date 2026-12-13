"""Y35-S1 and Y35-S2: `/api/data/manifests`, `/cards` and `/runs` (design 17 section 8.5).

S1: of a data manifest only the source, the license, the SHA-256 values and the counts are answered; no data file
and nothing of the operator area is opened.

S2: the Data Cards and Model Cards are listed, and the state of the recorded case runs (smoke and demo through the
offline replay) is shown; "not run", "not generated", "not recorded" and a measured 0 are four different answers,
and what cannot be read is never one of them.

The expected values do not come from the code under test:

* the manifests are written by the real producers (the synthetic fraud generator, the lineage toy project) and by
  this file, and compared with the documents as this test reads them;
* the closed vocabularies are compared with their owners (`assets/assets.yaml`, `assets/models.yaml`, the source of
  the producers, the contracts, `data.split`, `report.casedriver`);
* the cards are written by the real generators (`data.build.write_data_card`, `lineage.model_card.write_model_card`,
  `report.cards.write_case_cards`) over a frozen toy candidate, and the headings are compared with the string
  literals of the generators' source;
* the case runs are recorded by the real `CaseDriver` with a fake runner, and each state is compared with what the
  driver itself says;
* the files the code opens are recorded (`open`, `os.open`, the `pathlib` readers, `os.scandir`).
"""

# ruff: noqa: E501  (the long lines are sentences of the description and fixtures quoted as they are)

from __future__ import annotations

import ast
import builtins
import contextlib
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from mlops_factory.approval.tokens import register_actor
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import data_reports as dr
from mlops_factory.console.readmodels import data_reports_models as dm
from mlops_factory.console.readmodels import files, vocab
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.models import ScopeOnlyQuery
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.manifests import DataManifest
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.data import build, materialize
from mlops_factory.data.cases import CaseSplit
from mlops_factory.data.split import SPLITS
from mlops_factory.lineage.freeze import freeze
from mlops_factory.lineage.model_card import collect_evidence, write_model_card
from mlops_factory.lineage.toy import ToyProject, build_toy_project
from mlops_factory.paths import FactoryPaths
from mlops_factory.report import casedriver
from mlops_factory.report.cards import write_case_cards

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "mlops_factory"
PORT = 8356
BASE = f"http://127.0.0.1:{PORT}"
D = "sha256:" + "ab" * 32
NOW = "2026-11-20T01:02:03Z"


# ----------------------------------------------------------------------------- the project


def make_project(root: Path, *, ledger: bool = True) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    paths.factory.mkdir(exist_ok=True)
    if ledger:
        conn = connect(paths.control_db)
        migrate(conn)
        conn.close()
    return paths


@pytest.fixture
def paths(tmp_path: Path) -> FactoryPaths:
    return make_project(tmp_path.resolve() / "proj")


def document(**over: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": "factory.manifest.data/v1",
        "asset_id": "ai4i2020",
        "kind": "raw",
        "case": "anomaly_demo",
        "source": {
            "url": "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip",
            "license": "CC BY 4.0",
            "publisher": "UCI Machine Learning Repository",
            "retrieved_at": NOW,
        },
        "files": [{"path": "ai4i2020.zip", "digest": D, "bytes": 12}],
        "row_count": 10000,
        "created_at": NOW,
        "exclusions": [],
        "parents": [],
        "notes": [],
    }
    doc.update(over)
    return doc


def put(paths: FactoryPaths, name: str, content: object) -> Path:
    directory = paths.data / "manifests"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.manifest.json"
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


def manifests(paths: FactoryPaths, **query: Any) -> dict[str, Any]:
    return dr.manifests(ReadModels(paths), dm.ManifestsQuery(**query)).model_dump(mode="json")


def cards(paths: FactoryPaths) -> dict[str, Any]:
    return dr.cards(ReadModels(paths), ScopeOnlyQuery()).model_dump(mode="json")


def runs(paths: FactoryPaths) -> dict[str, Any]:
    return dr.runs(ReadModels(paths), ScopeOnlyQuery()).model_dump(mode="json")


def by_id(answer: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {i["file_asset_id"]: i for i in answer["items"]}


def marked(text: str) -> str:
    return "text-sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


# ----------------------------------------------------------------------------- S1: the manifests of the producers


@pytest.fixture(scope="module")
def produced(tmp_path_factory: pytest.TempPathFactory) -> ToyProject:
    """A toy lineage project (its raw and split manifests), the synthetic fraud manifest of the real generator,
    and every kind of card written by the real generators over a frozen candidate."""
    toy = build_toy_project(tmp_path_factory.mktemp("y35").resolve(), model="npz")
    root, paths = toy.root, toy.paths
    shutil.copytree(ROOT / "assets", root / "assets")
    materialize.materialize_fraud(root, "lite")
    frozen = freeze(paths, toy.inputs, toy.tracking)
    evidence = collect_evidence(paths, frozen.digest, toy.tracking)
    write_model_card(paths, evidence)
    write_case_cards(paths, evidence, root / "docs/dev/report/cards")
    contract = load_document(toy.contracts_dir / "data.yaml", expect=DataContract)
    assert isinstance(contract, DataContract)
    split = CaseSplit(
        "anomaly_demo",
        pd.DataFrame({"row_id": ["a"]}),
        pd.Series(["train"]),
        {"train_positive_not_fitted": 3},
        {"failures": 987654},
    )
    build.write_data_card(
        root, "anomaly_demo", contract, split, {"train": 1, "dev": 0}, {"forbidden_declared": ["TWF"]}
    )
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    (root / "frozen.txt").write_text(frozen.digest, encoding="utf-8")
    return toy


def test_s1_a_manifest_of_a_producer_shows_its_source_license_digests_and_counts_as_the_file_says(
    produced: ToyProject,
) -> None:
    directory = produced.paths.data / "manifests"
    answer = manifests(produced.paths)
    assert answer["store"] == "present" and answer["total"]["value"] == 3 and answer["refused"]["value"] == 0
    items = by_id(answer)
    fraud = items["fraud-transactions-v1-lite"]
    raw = json.loads((directory / "fraud-transactions-v1-lite.manifest.json").read_text(encoding="utf-8"))
    assert fraud["manifest_state"] == "read" and fraud["contract_check"] == "valid" and fraud["name_matches"]
    assert fraud["publisher"] == raw["source"]["publisher"] == "mlops-factory"
    assert fraud["license_name"] == raw["source"]["license"] and fraud["license_length"] is None
    assert fraud["source_url"] == raw["source"]["url"] and fraud["source_kind"] == "generated"
    assert (
        fraud["row_count"] == raw["row_count"]
        and fraud["kind"] == "synthetic"
        and fraud["case"] == "fraud_demo"
    )
    assert [(f["file_digest"], f["size_bytes"]) for f in fraud["files"]] == [
        (f["digest"], f["bytes"]) for f in raw["files"]
    ]
    # the recorded digest is the digest of the data file the producer wrote (the console did not read it)
    for entry in raw["files"]:
        data = (produced.paths.raw / "fraud-transactions-v1-lite" / entry["path"]).read_bytes()
        assert sha(data) == entry["digest"]
    assert fraud["file_digest"] == sha((directory / "fraud-transactions-v1-lite.manifest.json").read_bytes())
    assert fraud["manifest_digest"] == DataManifest.model_validate(raw).content_digest()
    assert fraud["split_counts"] is None and "split_counts" not in fraud["invalid_fields"]
    assert fraud["exclusion_count"] == 0 and fraud["excluded_row_count"] == 0
    assert fraud["note_count"] == len(raw["notes"]) > 0 and fraud["parent_count"] == 0

    split = items["anomaly_demo-split"]
    assert split["manifest_digest"] == produced.split.content_digest()
    assert split["row_count"] == 240
    assert [(s["split_name"], s["row_count"]) for s in split["split_counts"]] == [
        ("train", 120),
        ("dev", 60),
        ("acceptance", 60),
    ]
    assert split["exclusion_count"] == 1 and split["excluded_row_count"] == produced.split.exclusions[0].count
    assert split["parent_count"] == 1
    # the acceptance rows lie in the operator area: counted, and nothing of the entry is shown
    assert split["file_count"] == 3 and split["operator_file_count"] == 1
    assert [f["file_state"] for f in split["files"]] == ["listed", "listed", "operator_area"]
    hidden = produced.split.files[2]
    assert split["files"][2] == {"file_state": "operator_area", "file_digest": None, "size_bytes": None}
    assert hidden.digest not in json.dumps(answer) and "operator/" not in json.dumps(answer)
    # a name, a license and an address the factory does not declare are markers with their lengths
    toy = items[marked("toy-readings")]
    assert toy["file_asset_id_length"] == len("toy-readings") and toy["asset_id"] == marked("toy-readings")
    assert toy["license_name"] == marked(produced.raw.source.license)
    assert toy["license_length"] == len(produced.raw.source.license)
    assert toy["source_url"] == marked(produced.raw.source.url) and toy["source_kind"] == "generated"
    assert split["source_url"] == marked("derived://toy-readings") and split["source_kind"] == "derived"


def test_s1_a_count_that_is_zero_one_that_is_not_recorded_and_one_that_is_invalid_are_three_answers(
    paths: FactoryPaths,
) -> None:
    doc = document(row_count=0, split_counts={})
    put(paths, "ai4i2020", doc)
    bare = {
        k: v
        for k, v in document(asset_id="sms-spam").items()
        if k not in ("row_count", "exclusions", "parents", "notes", "files")
    }
    put(paths, "sms-spam", bare)
    put(
        paths,
        "bike-sharing",
        document(
            asset_id="bike-sharing",
            row_count="10",
            exclusions={"a": 1},
            parents=3,
            notes="n",
            files="f",
            split_counts=[1],
        ),
    )
    items = by_id(manifests(paths))
    zero, absent, bad = items["ai4i2020"], items["sms-spam"], items["bike-sharing"]
    assert (
        zero["row_count"] == 0
        and zero["exclusion_count"] == 0
        and zero["split_counts"] == []
        and zero["note_count"] == 0
    )
    for name in (
        "row_count",
        "exclusion_count",
        "excluded_row_count",
        "parent_count",
        "note_count",
        "file_count",
        "files",
    ):
        assert absent[name] is None, name
    assert (
        absent["invalid_fields"] == []
        and absent["contract_check"] == "invalid"
        and absent["manifest_digest"] is None
    )
    for name in (
        "row_count",
        "exclusion_count",
        "parent_count",
        "note_count",
        "file_count",
        "files",
        "split_counts",
    ):
        assert bad[name] is None, name
    assert set(bad["invalid_fields"]) == {
        "row_count",
        "exclusions",
        "parents",
        "notes",
        "files",
        "split_counts",
    }


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"row_count": 10**40}, "row_count"),
        ({"row_count": -1}, "row_count"),
        ({"row_count": 1.5}, "row_count"),
        ({"row_count": True}, "row_count"),
        ({"created_at": "2026-11-20T01:02:03"[:4]}, "created_at"),
        ({"created_at": "9999-12-31T00:00:00Z"}, "created_at"),
        ({"created_at": 5}, "created_at"),
        ({"kind": "sms"}, "kind"),
        ({"kind": ["raw"]}, "kind"),
        ({"case": "payments"}, "case"),
        ({"case": {"a": 1}}, "case"),
        ({"asset_id": 4}, "asset_id"),
        ({"source": "x"}, "source"),
        ({"split_counts": {"train": "many"}}, "split_counts"),
        ({"exclusions": [{"reason": "a", "count": 1}, {"reason": "b"}]}, "exclusions"),
        ({"files": [{"path": "a.csv", "digest": "md5:1", "bytes": 2}]}, "files"),
        ({"files": [7]}, "files"),
    ],
)
def test_s1_one_bad_value_refuses_only_its_field(
    paths: FactoryPaths, change: dict[str, Any], field: str
) -> None:
    put(paths, "ai4i2020", document(**change))
    put(paths, "sms-spam", document(asset_id="sms-spam"))
    items = by_id(manifests(paths))
    one = items["ai4i2020"]
    assert one["manifest_state"] == "read" and one["invalid_fields"] == [field]
    # what the screen says about the contract is what the contract's own model says (it accepts some values that
    # the console does not show, such as a count of 41 digits or a time given as a number)
    try:
        expected = DataManifest.model_validate_json(json.dumps(document(**change))).content_digest()
    except ValueError:
        expected = None
    assert one["manifest_digest"] == expected
    assert one["contract_check"] == ("invalid" if expected is None else "valid")
    # the rest of the same manifest and the other manifest are shown
    if field != "source":
        assert one["publisher"] == "UCI Machine Learning Repository"
    if field != "row_count":
        assert one["row_count"] == 10000
    assert items["sms-spam"]["invalid_fields"] == [] and items["sms-spam"]["contract_check"] == "valid"


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ('"row_count": NaN', "row_count"),
        ('"row_count": Infinity', "row_count"),
        ('"row_count": 1e999999', "row_count"),
        ('"row_count": ' + "9" * 5000, "row_count"),
        ('"row_count": 1, "row_count": 2', "row_count"),
    ],
)
def test_s1_a_number_that_json_cannot_hold_or_a_repeated_key_refuses_that_field(
    paths: FactoryPaths, text: str, field: str
) -> None:
    raw = json.dumps(document()).replace('"row_count": 10000', text)
    assert text in raw
    put(paths, "ai4i2020", raw)
    one = by_id(manifests(paths))["ai4i2020"]
    assert one["manifest_state"] == "read" and one["invalid_fields"] == [field] and one["row_count"] is None
    assert one["contract_check"] == "invalid" and one["manifest_digest"] is None
    assert one["license_name"] == "CC BY 4.0"


def test_s1_a_manifest_file_that_cannot_be_used_is_refused_with_why_and_the_others_are_listed(
    paths: FactoryPaths, tmp_path: Path
) -> None:
    put(paths, "ai4i2020", document())
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(document(asset_id="sms-spam")), encoding="utf-8")
    directory = paths.data / "manifests"
    (directory / "a-link.manifest.json").symlink_to(outside)
    os.mkfifo(directory / "b-pipe.manifest.json")
    (directory / "c-dir.manifest.json").mkdir()
    put(paths, "d-large", " " * (dr.MANIFEST_LIMIT + 1))
    put(paths, "e-text", "not json")
    put(paths, "f-latin", b'{"schema_version": "factory.manifest.data/v1", "asset_id": "\xff"}')
    put(paths, "g-deep", "[" * 200_000 + "]" * 200_000)
    put(paths, "h-other", {"schema_version": "factory.manifest.candidate/v1"})
    put(paths, "i-list", [1, 2])
    os.link(outside, directory / "j-hard.manifest.json")
    locked = put(paths, "k-locked", document())
    locked.chmod(0)
    try:
        answer = manifests(paths)
    finally:
        locked.chmod(0o600)
    items = by_id(answer)
    why = {
        name: items[marked(name)]["problem"]
        for name in (
            "a-link",
            "b-pipe",
            "c-dir",
            "d-large",
            "e-text",
            "f-latin",
            "g-deep",
            "h-other",
            "i-list",
            "j-hard",
            "k-locked",
        )
    }
    assert why == {
        "a-link": "symlink_in_path",
        "b-pipe": "not_a_file",
        "c-dir": "not_a_file",
        "d-large": "too_large",
        "e-text": "invalid_json",
        "f-latin": "invalid_json",
        "g-deep": "invalid_json",
        "h-other": "not_a_manifest",
        "i-list": "not_a_manifest",
        "j-hard": "linked_file",
        "k-locked": "unreadable",
    }
    assert answer["total"]["value"] == 12 and answer["refused"]["value"] == 11
    assert items["ai4i2020"]["manifest_state"] == "read"
    for name, item in items.items():
        if item["manifest_state"] == "refused":
            shown = {k: v for k, v in item.items() if v not in (None, [], 0)}
            assert set(shown) == {
                "file_asset_id",
                "file_asset_id_length",
                "manifest_state",
                "problem",
                "source_ids",
            }, name


@pytest.mark.parametrize("linked", ["manifests", "data", ".factory", "root"])
def test_s1_a_link_anywhere_down_to_the_manifests_refuses_the_whole_directory(
    tmp_path: Path, linked: str
) -> None:
    real = make_project(tmp_path.resolve() / "real")
    put(real, "ai4i2020", document())
    assert manifests(real)["total"]["value"] == 1
    if linked == "root":
        (tmp_path / "alias").symlink_to(real.root)
        paths = FactoryPaths(tmp_path.resolve() / "alias")
    else:
        target = {"manifests": real.data / "manifests", "data": real.data, ".factory": real.factory}[linked]
        moved = tmp_path / "moved"
        target.rename(moved)
        target.symlink_to(moved)
        paths = real
    answer = manifests(paths)
    assert (answer["store"], answer["problem"], answer["items"]) == ("refused", "symlink_in_path", None)
    assert answer["total"]["state"] == "not_measured" and answer["total"]["value"] is None
    assert answer["refused"]["state"] == "not_measured" and answer["not_listed"] is None


def test_s1_missing_empty_unreadable_and_not_a_directory_are_four_answers(paths: FactoryPaths) -> None:
    missing = manifests(paths)
    assert (missing["store"], missing["problem"], missing["items"]) == ("missing", None, None)
    assert missing["total"]["state"] == "not_measured"
    directory = paths.data / "manifests"
    directory.mkdir(parents=True)
    empty = manifests(paths)
    assert (empty["store"], empty["items"], empty["total"]["value"]) == ("present", [], 0)
    put(paths, "ai4i2020", document())
    directory.chmod(0)
    try:
        locked = manifests(paths)
    finally:
        directory.chmod(0o700)
    assert (locked["store"], locked["problem"], locked["items"]) == ("unreadable", "unreadable", None)
    assert locked["total"]["value"] is None
    # a directory above that cannot be searched is unreadable too, never "missing"
    paths.data.chmod(0)
    try:
        above = manifests(paths)
    finally:
        paths.data.chmod(0o700)
    assert (above["store"], above["items"]) == ("unreadable", None)
    shutil.rmtree(directory)
    directory.write_text("x", encoding="utf-8")
    plain = manifests(paths)
    assert (plain["store"], plain["problem"], plain["items"]) == ("refused", "not_a_directory", None)


def test_s1_the_number_of_operator_files_is_not_given_when_a_path_cannot_be_judged(
    paths: FactoryPaths,
) -> None:
    entries = [{"path": "operator/a.csv", "digest": D, "bytes": 1}, {"path": 7, "digest": D, "bytes": 1}]
    put(paths, "ai4i2020", document(files=entries))
    put(paths, "sms-spam", document(asset_id="sms-spam"))
    items = by_id(manifests(paths))
    assert items["ai4i2020"]["operator_file_count"] is None and items["ai4i2020"]["file_count"] == 2
    assert items["sms-spam"]["operator_file_count"] == 0
    # a digest that cannot be shown does not hide where the file lies: the number stays known
    put(paths, "ai4i2020", document(files=[{"path": "a.csv", "digest": "x", "bytes": 1}]))
    assert by_id(manifests(paths))["ai4i2020"]["operator_file_count"] == 0


def test_s1_every_bound_is_disclosed_with_exact_counts(paths: FactoryPaths) -> None:
    files = [{"path": f"f{i}.csv", "digest": D, "bytes": i} for i in range(dr.MAX_FILES + 7)]
    files.append({"path": "operator/acceptance/a.csv", "digest": D, "bytes": 1})
    splits = {f"split-{i:02d}": i for i in range(dr.MAX_SPLITS + 3)}
    put(paths, "ai4i2020", document(files=files, split_counts=splits))
    one = by_id(manifests(paths))["ai4i2020"]
    assert (
        one["file_count"] == len(files) and len(one["files"]) == dr.MAX_FILES and one["files_not_listed"] == 8
    )
    assert one["operator_file_count"] == 1  # counted also when its entry is beyond the listed ones
    assert len(one["split_counts"]) == dr.MAX_SPLITS and one["split_counts_not_listed"] == 3
    for n in range(dr.MANIFEST_WINDOW + 2):
        put(paths, f"z-{n:04d}", "x")
    first = manifests(paths, limit=2)
    assert first["total"]["value"] == dr.MANIFEST_WINDOW + 3 and first["not_listed"] == 3
    assert len(first["items"]) == 2 and not first["beyond_window"] and first["refused"]["value"] == 1
    last = manifests(paths, limit=100, offset=dr.MANIFEST_WINDOW - 1)
    assert len(last["items"]) == 1 and not last["beyond_window"]
    beyond = manifests(paths, limit=100, offset=dr.MANIFEST_WINDOW)
    assert beyond["items"] == [] and beyond["beyond_window"] and beyond["not_listed"] == 3


@pytest.mark.parametrize(
    "path",
    [
        "operator/acceptance/x.csv",
        "Operator/x.csv",
        ".factory/operator/x.csv",
        "data/../operator/x",
        "a\\operator\\b",
    ],
)
def test_s1_no_form_of_an_operator_path_shows_its_digest_or_size(paths: FactoryPaths, path: str) -> None:
    secret = "sha256:" + "cd" * 32
    put(paths, "ai4i2020", document(files=[{"path": path, "digest": secret, "bytes": 424242}]))
    answer = manifests(paths)
    assert by_id(answer)["ai4i2020"]["files"] == [
        {"file_state": "operator_area", "file_digest": None, "size_bytes": None}
    ]
    assert secret not in json.dumps(answer) and "424242" not in json.dumps(answer)


class OpenLog:
    def __init__(self) -> None:
        self.opened: list[str] = []
        self.listed: list[str] = []


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> OpenLog:
    seen = OpenLog()
    real_open, real_os_open, real_scandir = builtins.open, os.open, os.scandir
    real_path_open, real_read_bytes, real_read_text = Path.open, Path.read_bytes, Path.read_text

    def note(path: Any) -> None:
        if isinstance(path, str | bytes | os.PathLike):
            seen.opened.append(os.fsdecode(path))

    def fake_open(file: Any, *a: Any, **k: Any) -> Any:
        note(file)
        return real_open(file, *a, **k)

    def fake_os_open(path: Any, *a: Any, **k: Any) -> Any:
        note(path)
        return real_os_open(path, *a, **k)

    def fake_scandir(path: Any = ".") -> Any:
        seen.listed.append("<fd>" if isinstance(path, int) else os.fsdecode(path))
        return real_scandir(path)

    def fake_path_open(self: Path, *a: Any, **k: Any) -> Any:
        note(self)
        return real_path_open(self, *a, **k)

    def fake_read_bytes(self: Path) -> bytes:
        note(self)
        return real_read_bytes(self)

    def fake_read_text(self: Path, *a: Any, **k: Any) -> str:
        note(self)
        return real_read_text(self, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(os, "open", fake_os_open)
    monkeypatch.setattr(os, "scandir", fake_scandir)
    monkeypatch.setattr(Path, "open", fake_path_open)
    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)
    monkeypatch.setattr(Path, "read_text", fake_read_text)
    return seen


def test_s1_no_data_body_operator_file_or_run_log_is_opened_or_listed(
    produced: ToyProject, log: OpenLog
) -> None:
    paths = produced.paths
    logs = paths.reports / "case-runs" / "anomaly_demo"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "anomaly-demo-00000000.log").write_text("raw output", encoding="utf-8")
    assert (paths.operator / "acceptance" / "anomaly_demo" / "acceptance.csv").is_file()
    assert (paths.raw / "toy-readings" / "readings.csv").is_file()
    log.opened.clear()
    log.listed.clear()
    manifests(paths)
    cards(paths)
    runs(paths)
    root = str(produced.root)
    below = [p.removeprefix(root + "/") for p in (*log.opened, *log.listed) if p.startswith(root + "/")]
    assert below, "the log saw nothing"
    allowed = re.compile(
        r"\.factory/data/manifests(/[^/]+\.manifest\.json)?|"
        r"\.factory/reports/model-cards/[a-z]+(_demo)?(/[^/]+\.md)?|"
        r"\.factory/lineage/docs/[a-z0-9.\-]+(/[0-9a-f]{64}\.json)?|"
        r"docs/user/cards/data/[a-z]+(_demo)?\.md|docs/dev/report/cards/[a-z]+(_demo)?/(data|model)-card\.md|"
        r"\.factory/control\.sqlite"
    )
    assert [p for p in below if not allowed.fullmatch(p)] == []
    assert not [
        p for p in (*log.opened, *log.listed) if re.search(r"/(operator|raw|splits|case-runs|eda)(/|$)", p)
    ]


# ----------------------------------------------------------------------------- S1: the vocabularies are the owners'


def test_s1_the_dataset_ids_publishers_licenses_and_addresses_are_the_ones_the_producers_declare() -> None:
    assets = yaml.safe_load((ROOT / "assets/assets.yaml").read_text(encoding="utf-8"))
    models = yaml.safe_load((ROOT / "assets/models.yaml").read_text(encoding="utf-8"))["models"]
    materialized = (SRC / "data/materialize.py").read_text(encoding="utf-8")
    built = (SRC / "data/build.py").read_text(encoding="utf-8")
    assert tuple(assets["datasets"]) == dm.DATASET_IDS
    assert {a.rsplit("-", 1)[0] for a in dm.SYNTHETIC_IDS} == set(assets["synthetic"])
    assert 'f"fraud-transactions-v1-{profile}"' in materialized
    assert 'asset = f"model-{model_id.lower()}"' in materialized
    assert tuple(f"model-{m.lower()}" for m in models) == dm.MODEL_ASSET_IDS
    for items in materialize.CASE_ASSETS.values():
        for item in items:
            if item.startswith("model:"):
                assert f"model-{item.split(':', 1)[1].lower()}" in dm.ASSET_IDS
            elif item != "fraud-transactions-v1":
                assert item in dm.ASSET_IDS
    assert 'asset_id=f"{case}-split"' in built and 'asset_id=f"{case}-labels-review"' in built
    publishers = {a["publisher"] for a in assets["datasets"].values()} | {
        m["repo_id"].split("/")[0] for m in models.values()
    }
    assert set(dm.PUBLISHERS) == publishers | {"mlops-factory"}
    declared = {a["license"] for a in assets["datasets"].values()} | {
        a["license"] for a in assets["synthetic"].values()
    }
    declared |= {m["license"] for m in models.values()}
    code = set(re.findall(r'license="([^"]+)"', materialized + built))
    assert code == {"Apache-2.0 (generated by this project's code)", "project-internal"}
    assert set(dm.LICENSES) == declared | code
    urls = {f["url"] for a in assets["datasets"].values() for f in a["files"]}
    urls |= {f"https://huggingface.co/{m['repo_id']}/tree/{m['revision']}" for m in models.values()}
    urls |= set(re.findall(r'url="((?:generated|review)://[^"]+)"', materialized + built))
    parents = (*build.RAW_ASSET.values(), *dm.SYNTHETIC_IDS)
    assert 'url=f"derived://{parent_id}"' in built
    urls |= {f"derived://{p}" for p in parents}
    assert set(dm.SOURCE_URLS) == urls
    assert set(dm.SPLIT_NAMES) == {*SPLITS, "<NA>"}
    assert set(get_args(dm.ManifestKind)) == set(get_args(DataManifest.model_fields["kind"].annotation))


# ----------------------------------------------------------------------------- S2: the cards


def slot(answer: dict[str, Any], kind: str, place: str, case: str = "anomaly_demo") -> dict[str, Any]:
    found = [c for c in answer["slots"] if (c["card_kind"], c["place"], c["case"]) == (kind, place, case)]
    assert len(found) == 1
    return found[0]


def test_s2_the_cards_the_generators_wrote_are_listed_with_known_headings_and_their_candidate(
    produced: ToyProject,
) -> None:
    digest = (produced.root / "frozen.txt").read_text(encoding="utf-8")
    answer = cards(produced.paths)
    assert len(answer["slots"]) == 18 and len(answer["local_stores"]) == 6
    present = [
        (c["card_kind"], c["place"], c["case"]) for c in answer["slots"] if c["card_state"] == "present"
    ]
    assert present == [
        ("data_card", "split_card", "anomaly_demo"),
        ("data_card", "report_card", "anomaly_demo"),
        ("model_card", "report_card", "anomaly_demo"),
    ]
    assert {c["card_state"] for c in answer["slots"] if c["case"] != "anomaly_demo"} == {"not_generated"}
    report = slot(answer, "model_card", "report_card")
    file = produced.root / report["card_path"]
    assert report["card_path"] == "docs/dev/report/cards/anomaly_demo/model-card.md"
    assert report["file_digest"] == sha(file.read_bytes()) and report["size_bytes"] == len(file.read_bytes())
    assert report["modified_at"] is not None
    assert report["title_state"] == "as_generated" and report["model_id"] == "robust-distance"
    assert report["other_heading_count"] == 0
    assert report["section_ids"] == [
        "identity",
        "intended_use",
        "outside_scope",
        "data",
        "data_limits",
        "development_metrics",
        "acceptance_evaluation",
        "explanations",
        "thresholds",
        "monitoring",
        "recovery",
        "owners",
        "evidence",
        "decision",
        "report_limits",
    ]
    assert (report["candidate_line"], report["candidate"], report["candidate_state"]) == (
        "one",
        digest,
        "verified",
    )
    data = slot(answer, "data_card", "report_card")
    assert (
        data["title_state"] == "as_generated"
        and data["model_id"] is None
        and data["other_heading_count"] == 0
    )
    assert data["section_ids"] == [
        "identity",
        "sources_rights",
        "split",
        "forbidden_columns",
        "time_labels",
        "eda_report",
        "data_known_limits",
    ]
    assert data["candidate"] == digest
    split = slot(answer, "data_card", "split_card")
    assert split["title_state"] == "as_generated" and split["section_ids"] == ["facts", "known_limits"]
    assert (split["candidate_line"], split["candidate"]) == ("none", None)
    assert answer["local_stores"][0] == {
        "case": "anomaly_demo",
        "store": "present",
        "problem": None,
        "card_count": 1,
        "not_listed": 0,
        "unrecognised_count": 0,
    }
    (local,) = answer["local_cards"]
    assert local["name_digest_prefix"] == digest[7:23] and local["name_matches_candidate"] is True
    assert local["candidate_state"] == "verified" and local["model_id"] == "robust-distance"
    assert local["title_state"] == "as_generated" and local["other_heading_count"] == 0
    assert (
        local["card_path"] == f".factory/reports/model-cards/anomaly_demo/robust-distance-{digest[7:23]}.md"
    )
    # nothing of the text of a card leaves: not a fact of the data, a column name or a sentence
    text = json.dumps(answer)
    for word in ("987654", "TWF", "Machine failure", "robust distance on dev", "Decision supported"):
        assert word not in text


def test_s2_the_heading_vocabulary_is_the_headings_the_generators_write() -> None:
    literals: set[str] = set()
    explained = False
    for name in ("lineage/model_card.py", "report/cards.py", "data/build.py", "data/eda.py"):
        tree = ast.parse((SRC / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and re.match(r"#{2,3} \S", node.value)
            ):
                if node.value == "### Explanation report ":
                    explained = True
                else:
                    literals.add(node.value)
    assert explained and literals == set(dr.HEADINGS)
    assert sorted({*dr.HEADINGS.values(), "explanation_report"}) == sorted(get_args(dm.CardSection))
    assert dr.EXPLANATION_HEADING.fullmatch(f"### Explanation report `{D}`")


def write_card(paths: FactoryPaths, rel: str, text: str | bytes) -> Path:
    path = paths.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode() if isinstance(text, str) else text)
    return path


def model_card(
    case: str = "anomaly_demo", model: str = "iforest", candidate: str = D, extra: str = ""
) -> str:
    return f"# Model Card: {case} / `{model}`\n\n## Identity\n\n| item | value |\n|---|---|\n| candidate | `{candidate}` |\n{extra}"


def test_s2_a_card_that_is_not_what_the_generator_writes_says_so(paths: FactoryPaths) -> None:
    other = "sha256:" + "cd" * 32
    write_card(
        paths,
        "docs/dev/report/cards/anomaly_demo/model-card.md",
        "# Something else\n## Unknown one\n### Another\n## Data\n## Data\n",
    )
    write_card(
        paths,
        "docs/dev/report/cards/fraud_demo/model-card.md",
        model_card("fraud_demo", "my-own-model", extra=f"| candidate | `{other}` |\n"),
    )
    write_card(paths, "docs/dev/report/cards/vision_demo/model-card.md", model_card("nlp_demo"))
    write_card(paths, "docs/dev/report/cards/nlp_demo/model-card.md", b"\xff\xfe## Identity\n")
    write_card(paths, "docs/user/cards/data/anomaly_demo.md", "# Data card: anomaly_demo\n")
    answer = cards(paths)
    odd = slot(answer, "model_card", "report_card", "anomaly_demo")
    assert (odd["title_state"], odd["section_ids"], odd["other_heading_count"]) == ("other", ["data"], 2)
    assert (odd["candidate_line"], odd["model_id"]) == ("none", None)
    two = slot(answer, "model_card", "report_card", "fraud_demo")
    assert (two["candidate_line"], two["candidate"], two["candidate_state"]) == ("several", None, None)
    assert two["model_id"] == marked("my-own-model") and two["model_id_length"] == len("my-own-model")
    assert other not in json.dumps(answer)
    # the title of another case is not this slot's title
    assert slot(answer, "model_card", "report_card", "vision_demo")["title_state"] == "other"
    latin = slot(answer, "model_card", "report_card", "nlp_demo")
    assert latin["card_state"] == "present" and latin["title_state"] == "not_utf8"
    for name in ("section_ids", "other_heading_count", "candidate_line", "candidate", "model_id"):
        assert latin[name] is None, name
    empty = slot(answer, "data_card", "split_card")
    assert (empty["title_state"], empty["section_ids"], empty["other_heading_count"]) == (
        "as_generated",
        [],
        0,
    )


def test_s2_a_heading_is_recognised_only_when_it_is_the_generators_to_the_character(
    paths: FactoryPaths,
) -> None:
    text = (
        "# Data card: anomaly_demo\n## Identity of a person\n## Data secret\n##  Data\n## data\n### Data\n"
        f"### Explanation report `{D}` and more\n## Split\r\n"
    )
    write_card(paths, "docs/user/cards/data/anomaly_demo.md", text)
    card = slot(cards(paths), "data_card", "split_card")
    assert (card["section_ids"], card["other_heading_count"]) == (["split"], 6)


def test_s2_a_card_file_that_cannot_be_used_is_never_said_to_be_not_generated(
    paths: FactoryPaths, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text(model_card(), encoding="utf-8")
    base = paths.root / "docs/dev/report/cards"
    for case in ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo"):
        (base / case).mkdir(parents=True)
    (base / "anomaly_demo" / "model-card.md").symlink_to(outside)
    os.mkfifo(base / "fraud_demo" / "model-card.md")
    write_card(paths, "docs/dev/report/cards/forecast_demo/model-card.md", "x" * (dr.CARD_LIMIT + 1))
    os.link(outside, base / "recommendation_demo" / "model-card.md")
    locked = write_card(paths, "docs/dev/report/cards/vision_demo/model-card.md", model_card("vision_demo"))
    locked.chmod(0)
    try:
        answer = cards(paths)
    finally:
        locked.chmod(0o600)
    got = {
        c: (
            slot(answer, "model_card", "report_card", c)["card_state"],
            slot(answer, "model_card", "report_card", c)["problem"],
        )
        for c in (
            "anomaly_demo",
            "fraud_demo",
            "forecast_demo",
            "recommendation_demo",
            "vision_demo",
            "nlp_demo",
        )
    }
    assert got == {
        "anomaly_demo": ("refused", "symlink_in_path"),
        "fraud_demo": ("refused", "not_a_file"),
        "forecast_demo": ("refused", "too_large"),
        "recommendation_demo": ("refused", "linked_file"),
        "vision_demo": ("unreadable", "unreadable"),
        "nlp_demo": ("not_generated", None),
    }
    for card in answer["slots"]:
        if card["card_state"] != "present":
            assert card["file_digest"] is None and card["section_ids"] is None and card["candidate"] is None


@pytest.mark.parametrize("linked", ["docs", "docs/dev/report/cards", "docs/dev/report/cards/anomaly_demo"])
def test_s2_a_link_down_to_a_card_directory_refuses_its_cards(
    paths: FactoryPaths, tmp_path: Path, linked: str
) -> None:
    write_card(paths, "docs/dev/report/cards/anomaly_demo/model-card.md", model_card())
    target = paths.root / linked
    moved = tmp_path / "moved"
    target.rename(moved)
    target.symlink_to(moved)
    card = slot(cards(paths), "model_card", "report_card")
    assert (card["card_state"], card["problem"], card["file_digest"]) == ("refused", "symlink_in_path", None)


@pytest.mark.parametrize(
    "linked",
    [
        "root",
        ".factory",
        ".factory/reports",
        ".factory/reports/model-cards",
        ".factory/reports/model-cards/anomaly_demo",
    ],
)
def test_s2_a_link_down_to_a_local_card_directory_refuses_it(tmp_path: Path, linked: str) -> None:
    paths = make_project(tmp_path.resolve() / "real")
    write_card(paths, f".factory/reports/model-cards/anomaly_demo/iforest-{'ab' * 8}.md", model_card())
    write_card(paths, "docs/user/cards/data/anomaly_demo.md", "# Data card: anomaly_demo\n")
    job_row(paths, "final:anomaly:lite:setup#1")
    if linked == "root":
        (tmp_path / "alias").symlink_to(paths.root)
        paths = FactoryPaths(tmp_path.resolve() / "alias")
        # every card place and the ledger lie below the root
        assert {c["card_state"] for c in cards(paths)["slots"]} == {"refused"}
        answer = runs(paths)
        assert (answer["store"], answer["problem"], answer["items"]) == ("refused", "symlink_in_path", None)
    else:
        target = paths.root / linked
        moved = tmp_path / "moved"
        target.rename(moved)
        target.symlink_to(moved)
    answer = cards(paths)
    store = answer["local_stores"][0]
    assert (store["store"], store["problem"], store["card_count"]) == ("refused", "symlink_in_path", None)
    assert answer["local_cards"] == []


def test_s2_an_unreadable_card_directory_is_unreadable_never_empty_or_not_generated(
    paths: FactoryPaths,
) -> None:
    local = paths.reports / "model-cards" / "anomaly_demo"
    write_card(paths, f".factory/reports/model-cards/anomaly_demo/iforest-{'ab' * 8}.md", model_card())
    write_card(paths, "docs/user/cards/data/anomaly_demo.md", "# Data card: anomaly_demo\n")
    split = paths.root / "docs/user/cards/data"
    local.chmod(0)
    split.chmod(0)
    try:
        answer = cards(paths)
    finally:
        local.chmod(0o700)
        split.chmod(0o700)
    store = answer["local_stores"][0]
    assert (store["store"], store["card_count"], store["not_listed"], store["unrecognised_count"]) == (
        "unreadable",
        None,
        None,
        None,
    )
    assert answer["local_cards"] == []
    assert slot(answer, "data_card", "split_card")["card_state"] == "unreadable"
    # the other cases' directories do not exist: missing, with no count
    assert answer["local_stores"][1] == {
        "case": "fraud_demo",
        "store": "missing",
        "problem": None,
        "card_count": None,
        "not_listed": None,
        "unrecognised_count": None,
    }


def test_s2_the_local_cards_are_bounded_and_every_other_file_is_counted(paths: FactoryPaths) -> None:
    folder = ".factory/reports/model-cards/anomaly_demo"
    for n in range(dr.LOCAL_PER_CASE + 5):
        path = write_card(paths, f"{folder}/iforest-{n:016x}.md", model_card())
        os.utime(path, (1_700_000_000 + n, 1_700_000_000 + n))
    write_card(paths, f"{folder}/notes.txt", "x")
    write_card(paths, f"{folder}/iforest-0000.md.partial", "x")
    write_card(
        paths, f"{folder}/secret_name_of_a_person-{'f' * 16}.md", model_card(model="secret_name_of_a_person")
    )
    os.utime(paths.root / folder / f"secret_name_of_a_person-{'f' * 16}.md", (1_800_000_000, 1_800_000_000))
    answer = cards(paths)
    store = answer["local_stores"][0]
    assert (store["card_count"], store["not_listed"], store["unrecognised_count"]) == (
        dr.LOCAL_PER_CASE + 6,
        6,
        2,
    )
    listed = answer["local_cards"]
    assert len(listed) == dr.LOCAL_PER_CASE
    odd = listed[0]
    assert odd["model_id"] == marked("secret_name_of_a_person") and odd["card_path"] is None
    assert "secret_name_of_a_person" not in json.dumps(answer)
    assert [c["name_digest_prefix"] for c in listed[1:3]] == [
        f"{dr.LOCAL_PER_CASE + 4:016x}",
        f"{dr.LOCAL_PER_CASE + 3:016x}",
    ]
    assert listed[1]["name_matches_candidate"] is False  # the card names another candidate than its file


@pytest.mark.parametrize("mtime", [-5_000_000, 5_000_000_000])
def test_s2_a_card_file_with_an_implausible_change_time_is_listed_without_it(
    paths: FactoryPaths, mtime: int
) -> None:
    path = write_card(paths, "docs/dev/report/cards/anomaly_demo/model-card.md", model_card())
    os.utime(path, (mtime, mtime))
    card = slot(cards(paths), "model_card", "report_card")
    assert card["card_state"] == "present" and card["modified_at"] is None and card["file_digest"] is not None


def test_s2_a_local_card_whose_title_names_another_model_than_its_file_is_not_as_generated(
    paths: FactoryPaths,
) -> None:
    write_card(
        paths,
        f".factory/reports/model-cards/anomaly_demo/iforest-{'ab' * 8}.md",
        model_card(model="robust-distance"),
    )
    (local,) = cards(paths)["local_cards"]
    assert (
        local["model_id"] == "iforest"
        and local["title_state"] == "other"
        and local["name_matches_candidate"] is True
    )


def test_s2_a_candidate_whose_document_cannot_be_read_is_not_said_to_be_absent(
    produced: ToyProject, tmp_path: Path
) -> None:
    root = tmp_path.resolve() / "copy"
    shutil.copytree(produced.root, root, symlinks=True)
    paths = FactoryPaths(root)
    digest = (root / "frozen.txt").read_text(encoding="utf-8")
    docs = paths.lineage / "docs" / "candidate-v1"
    docs.chmod(0)
    try:
        locked = slot(cards(paths), "model_card", "report_card")
    finally:
        docs.chmod(0o700)
    assert (locked["candidate"], locked["candidate_state"]) == (digest, "unreadable")
    (docs / f"{digest[7:]}.json").chmod(0o600)
    (docs / f"{digest[7:]}.json").write_bytes(b"{}")
    assert slot(cards(paths), "model_card", "report_card")["candidate_state"] == "digest_mismatch"
    (docs / f"{digest[7:]}.json").unlink()
    assert slot(cards(paths), "model_card", "report_card")["candidate_state"] == "not_found"


# ----------------------------------------------------------------------------- S2: the case runs


class Runner:
    """A fake step runner: what each (case, step) does."""

    def __init__(self, script: dict[str, Any]) -> None:
        self.script = script

    def __call__(self, case: str, step: str) -> casedriver.StepResult:
        what = self.script.get(step, 0)
        if what == "interrupt":
            raise KeyboardInterrupt
        if what == "wait":
            return casedriver.StepResult(75, 1.5, 10.0, D, waiting_human="CANARY-wait reason")
        return casedriver.StepResult(int(what), 2.25, 100.5, D)


def ledger_of(paths: FactoryPaths) -> Ledger:
    return Ledger(paths.control_db)


def run_of(answer: dict[str, Any], kind: str, case: str, profile: str | None = "lite") -> dict[str, Any]:
    found = [r for r in answer["items"] if (r["run_kind"], r["case"], r["profile"]) == (kind, case, profile)]
    assert len(found) == 1, (
        kind,
        case,
        profile,
        [(r["run_kind"], r["case"], r["profile"]) for r in answer["items"]],
    )
    return found[0]


def states(run: dict[str, Any]) -> dict[str, str]:
    return {s["step"]: s["step_state"] for s in run["steps"]}


# what the screen says for what the driver itself says of a step
OWNER = {
    "done": "done",
    "failed": "failed",
    "waiting_human": "waiting_human",
    "interrupted": "interrupted",
    "running": "unfinished",
}


def test_s2_the_step_states_are_the_ones_the_case_driver_records(paths: FactoryPaths) -> None:
    with ledger_of(paths) as led:
        drivers = {}
        for case, script in (
            ("anomaly_demo", {"fetch": 3}),
            ("fraud_demo", {"doctor": "wait"}),
            ("forecast_demo", {"fetch": "interrupt"}),
            ("vision_demo", {}),
        ):
            driver = casedriver.CaseDriver(led, Runner(script), profile="lite")
            drivers[case] = driver
            if "interrupt" in script.values():
                with pytest.raises(KeyboardInterrupt):
                    driver.run(case)
            else:
                driver.run(case)
        approved = casedriver.CaseDriver(led, Runner({"setup": "wait"}), profile="standard")
        approved.run("nlp_demo")
        approved.approve("nlp_demo", "setup", actor_id="alice", role="reviewer", note="CANARY-note")
        # a step that another running process holds: recorded as running with a pid that is not this one
        job, _ = led.submit_job(
            casedriver.OPERATION, "final:recommendation:lite:setup#1", {"n": 1}, actor="x"
        )
        job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="x")
        led.transition(
            job.job_id,
            "running",
            expected_version=job.version,
            actor="x",
            pid=1,
            pid_create_time=0.0,
            job_token="t",
        )
        owner = {case: {v.step: v.state for v in d.status(case).steps} for case, d in drivers.items()}
        owner_nlp = {v.step: (v.state, v.reason) for v in approved.status("nlp_demo").steps}
    answer = runs(paths)
    assert answer["store"] == "present" and not answer["truncated"]
    assert answer["unattributed"]["value"] == 0 and answer["unlisted"]["value"] == 0
    for case, expected in owner.items():
        got = states(run_of(answer, "case_run", case))
        assert got == {step: OWNER.get(state, "not_run") for step, state in expected.items()}, case
    assert states(run_of(answer, "case_run", "anomaly_demo")) == {
        "setup": "done",
        "doctor": "done",
        "fetch": "failed",
        "check": "not_run",
        "demo": "not_run",
        "acceptance": "not_run",
    }
    assert states(run_of(answer, "case_run", "fraud_demo"))["doctor"] == "waiting_human"
    assert states(run_of(answer, "case_run", "forecast_demo"))["fetch"] == "interrupted"
    assert owner_nlp["setup"] == ("pending", "approved")  # the driver's word for it
    assert states(run_of(answer, "case_run", "nlp_demo", "standard"))["setup"] == "approved_not_rerun"
    assert states(run_of(answer, "case_run", "recommendation_demo"))["setup"] == "unfinished"
    complete = run_of(answer, "case_run", "vision_demo")
    assert (complete["run_state"], complete["done_count"], complete["step_total"]) == ("all_done", 6, 6)
    anomaly = run_of(answer, "case_run", "anomaly_demo")
    assert (anomaly["run_state"], anomaly["done_count"]) == ("partial", 2)
    setup, fetch, check = anomaly["steps"][0], anomaly["steps"][2], anomaly["steps"][3]
    assert (
        setup["attempt_count"],
        setup["exit_code"],
        setup["duration_seconds"],
        setup["peak_rss_mib"],
        setup["output_digest"],
    ) == (1, 0, 2.25, 100.5, D)
    assert setup["updated_at"] is not None
    assert (fetch["attempt_count"], fetch["exit_code"]) == (1, 3)
    assert check == {
        "step": "check",
        "step_state": "not_run",
        "attempt_count": 0,
        "exit_code": None,
        "duration_seconds": None,
        "peak_rss_mib": None,
        "output_digest": None,
        "updated_at": None,
        "invalid_fields": [],
    }
    # a case with no record is one row: not run, 0 of the steps, and no profile
    replay = run_of(answer, "offline_replay", "anomaly_demo", None)
    assert (replay["run_state"], replay["done_count"], states(replay)) == (
        "not_run",
        0,
        {"smoke": "not_run", "demo": "not_run"},
    )
    assert len(answer["items"]) == 12
    text = json.dumps(answer)
    assert "CANARY" not in text and "alice" not in text and "reviewer" not in text


def test_s2_smoke_and_demo_of_the_offline_replay_are_recorded_under_their_own_kind(
    paths: FactoryPaths,
) -> None:
    with ledger_of(paths) as led:
        casedriver.CaseDriver(led, Runner({}), profile="lite", steps=("smoke",), label="replay").run(
            "anomaly_demo"
        )
        total = len(
            led.conn.execute("SELECT 1 FROM jobs WHERE operation=?", (casedriver.OPERATION,)).fetchall()
        )
    answer = runs(paths)
    replay = run_of(answer, "offline_replay", "anomaly_demo")
    assert (states(replay), replay["run_state"], replay["done_count"]) == (
        {"smoke": "done", "demo": "not_run"},
        "partial",
        1,
    )
    assert run_of(answer, "case_run", "anomaly_demo", None)["run_state"] == "not_run"
    assert total == 1 and answer["record_count"]["value"] == 1


def test_s2_the_job_states_and_the_profiles_are_their_owners() -> None:
    from mlops_factory.control.ledger import JOB_STATES
    from mlops_factory.profiles import PROFILES

    assert tuple(dr.JOB_STATES) == JOB_STATES
    assert tuple(PROFILES) == dr.PROFILES


def test_s2_the_names_of_the_records_are_the_case_drivers() -> None:
    assert dr.OPERATION == casedriver.OPERATION and dr.ENTITY == casedriver.ENTITY
    assert dr.RUN_STEPS["case_run"] == casedriver.STEPS
    assert dr.RUN_STEPS["offline_replay"] == tuple(casedriver.replay_commands("lite"))
    source = (SRC / "report/casedriver.py").read_text(encoding="utf-8")
    assert 'label: str = "final"' in source and 'label="replay"' in source
    assert tuple(dr.RUN_LABELS) == ("final", "replay")
    assert set(get_args(dm.StepName)) == {s for steps in dr.RUN_STEPS.values() for s in steps}
    assert "return f\"{self.label}:{_ident(case, 'case')}:{self.profile}:{step}\"" in source
    assert 'key = f"{self._entity(case, step)}#{n}"' in source


def raw(paths: FactoryPaths, sql: str, *args: Any) -> None:
    conn = sqlite3.connect(paths.control_db)
    try:
        conn.execute("PRAGMA ignore_check_constraints=1")
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def job_row(
    paths: FactoryPaths,
    key: Any,
    state: Any = "succeeded",
    *,
    failure: Any = None,
    exit_code: Any = 0,
    result: Any = None,
    updated: Any = NOW,
) -> None:
    # (closed here: a connection left open would checkpoint the WAL into the main file at some later moment)
    with contextlib.closing(sqlite3.connect(paths.control_db)) as conn:
        n = conn.execute("SELECT count(*) FROM jobs").fetchone()[0]
    raw(
        paths,
        "INSERT INTO jobs(job_id, operation, state, idempotency_key, payload_json, payload_digest, failure_class,"
        " exit_code, result_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        f"job-{n:016x}",
        casedriver.OPERATION,
        state,
        key,
        "{}",
        D,
        failure,
        exit_code,
        result,
        NOW,
        updated,
    )


def event_row(paths: FactoryPaths, entity_id: Any, kind: Any) -> None:
    raw(
        paths,
        "INSERT INTO events(ts, entity, entity_id, kind, actor, detail_json, prev_hash, hash) VALUES (?,?,?,?,?,?,?,?)",
        NOW,
        casedriver.ENTITY,
        entity_id,
        kind,
        "x",
        "{}",
        "",
        "",
    )


@pytest.mark.parametrize(
    "key",
    [
        "final:anomaly:lite:setup",
        "x" * 400,
        b"\xff\xfe",
        17,
        "final:anomaly:lite:setup#0",
        "final:anomaly:lite#1",
    ],
    ids=["no-attempt", "too-long", "blob", "number", "attempt-0", "three-parts"],
)
def test_s2_one_record_that_cannot_be_assigned_makes_no_step_not_run(paths: FactoryPaths, key: Any) -> None:
    job_row(paths, "final:anomaly:lite:setup#1")
    job_row(paths, "final:fraud:lite:setup#1", "failed")
    job_row(paths, key, "failed")
    answer = runs(paths)
    anomaly = run_of(answer, "case_run", "anomaly_demo")
    # a success stands; everything else may be changed by the record that cannot be read
    assert states(anomaly) == {"setup": "done", **dict.fromkeys(casedriver.STEPS[1:], "unknown")}
    assert (anomaly["run_state"], anomaly["done_count"]) == ("unknown", None)
    assert anomaly["steps"][0]["attempt_count"] is None
    assert states(run_of(answer, "case_run", "fraud_demo"))["setup"] == "unknown"
    for row in rows_of(answer, "offline_replay", "nlp_demo").values():
        assert states(row) == {"smoke": "unknown", "demo": "unknown"}
    assert "not_run" not in {s for r in answer["items"] for s in states(r).values()}
    assert answer["unattributed"]["value"] == 1 and answer["record_count"]["value"] == 3
    assert answer["items"] is not None


@pytest.mark.parametrize(
    ("entity", "kind"),
    [("nonsense", "approved"), ("final:anomaly:lite:setup", b"\xff"), (b"\xff", "approved")],
)
def test_s2_an_event_that_cannot_be_assigned_makes_steps_that_rest_on_events_unknown(
    paths: FactoryPaths, entity: Any, kind: Any
) -> None:
    job_row(paths, "final:anomaly:lite:setup#1", "failed", exit_code=2)
    job_row(paths, "final:anomaly:lite:doctor#1", "cancelled", failure="waiting_human")
    event_row(paths, entity, kind)
    answer = runs(paths)
    got = states(run_of(answer, "case_run", "anomaly_demo"))
    assert got["setup"] == "failed"  # rests on the job alone
    assert got["doctor"] == "unknown" and got["fetch"] == "unknown"
    assert answer["unattributed"]["value"] == 1


@pytest.mark.parametrize(
    ("event", "state"),
    [(None, "waiting_human"), ("waiting_human", "waiting_human"), ("approved", "approved_not_rerun")],
)
def test_s2_a_step_stopped_for_a_person_waits_until_an_approval_is_recorded(
    paths: FactoryPaths, event: str | None, state: str
) -> None:
    job_row(paths, "final:anomaly:lite:setup#1", "cancelled", failure="waiting_human", exit_code=75)
    if event is not None:
        event_row(paths, "final:anomaly:lite:setup", event)
    step = run_of(runs(paths), "case_run", "anomaly_demo")["steps"][0]
    assert (step["step_state"], step["attempt_count"], step["exit_code"]) == (state, 1, 75)


def test_s2_a_state_or_failure_class_outside_the_ledgers_words_is_unknown_for_that_step_only(
    paths: FactoryPaths,
) -> None:
    job_row(paths, "final:anomaly:lite:setup#1", "paused")
    job_row(paths, "final:anomaly:lite:doctor#1", "cancelled", failure=b"\xff")
    job_row(paths, "final:anomaly:lite:fetch#1", "cancelled", failure="stopped")
    job_row(paths, "final:anomaly:lite:check#1", "planned")
    job_row(paths, "final:anomaly:lite:demo#1", "failed")
    job_row(paths, "final:anomaly:lite:demo#2", "lost")
    run = run_of(runs(paths), "case_run", "anomaly_demo")
    assert states(run) == {
        "setup": "unknown",
        "doctor": "unknown",
        "fetch": "failed",
        "check": "unfinished",
        "demo": "interrupted",
        "acceptance": "not_run",
    }
    assert run["steps"][4]["attempt_count"] == 2 and run["steps"][0]["attempt_count"] is None
    assert run["steps"][0]["exit_code"] is None and run["steps"][0]["updated_at"] is None


@pytest.mark.parametrize(
    ("column", "value", "fields"),
    [
        ("exit_code", "zero", ["exit_code"]),
        ("exit_code", 10**15, ["exit_code"]),
        ("exit_code", b"\x00", ["exit_code"]),
        ("updated_at", "yesterday", ["updated_at"]),
        ("result_json", "not json", ["duration_seconds", "peak_rss_mib", "output_digest"]),
        ("result_json", "[" * 5000, ["duration_seconds", "peak_rss_mib", "output_digest"]),
        ("result_json", " " * 9000, ["duration_seconds", "peak_rss_mib", "output_digest"]),
        ("result_json", '{"duration_seconds": NaN, "peak_rss_mib": 1}', ["duration_seconds"]),
        (
            "result_json",
            '{"duration_seconds": -1, "peak_rss_mib": ' + "9" * 5000 + "}",
            ["duration_seconds", "peak_rss_mib"],
        ),
        ("result_json", '{"output_digest": "CANARY output text"}', ["output_digest"]),
    ],
)
def test_s2_a_value_of_an_attempt_that_cannot_be_shown_is_named_and_the_step_stays(
    paths: FactoryPaths, column: str, value: Any, fields: list[str]
) -> None:
    job_row(paths, "final:anomaly:lite:setup#1")
    raw(paths, f"UPDATE jobs SET {column} = ?", value)
    answer = runs(paths)
    step = run_of(answer, "case_run", "anomaly_demo")["steps"][0]
    assert step["step_state"] == "done" and step["invalid_fields"] == fields
    for name in fields:
        assert step[name] is None
    assert "CANARY" not in json.dumps(answer)


def test_s2_records_of_other_labels_profiles_and_steps_are_counted_and_make_an_empty_row_unknown(
    paths: FactoryPaths,
) -> None:
    job_row(paths, "mine:anomaly:lite:setup#1")
    job_row(paths, "final:fraud:big:setup#1")
    job_row(paths, "final:forecast:lite:train#1")
    event_row(paths, "replay:vision:huge:smoke", "waiting_human")
    job_row(paths, "final:nlp:other:setup#1")
    job_row(paths, "final:nlp:lite:setup#1")
    answer = runs(paths)
    assert answer["unlisted"]["value"] == 5 and answer["unattributed"]["value"] == 0
    for kind, case in (
        ("case_run", "fraud_demo"),
        ("case_run", "forecast_demo"),
        ("offline_replay", "vision_demo"),
    ):
        row = run_of(answer, kind, case, None)
        assert set(states(row).values()) == {"unknown"} and row["done_count"] is None, (kind, case)
    assert (
        run_of(answer, "case_run", "anomaly_demo", None)["run_state"] == "not_run"
    )  # another label is not this run
    assert (
        states(run_of(answer, "case_run", "nlp_demo"))["doctor"] == "not_run"
    )  # the listed profile stands for itself


@pytest.mark.parametrize("which", ["jobs", "events"])
def test_s2_a_cut_read_says_so_with_the_exact_total_and_claims_no_step_not_run(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    job_row(paths, "final:anomaly:lite:setup#1")
    job_row(paths, "final:anomaly:lite:doctor#1", "cancelled", failure="waiting_human")
    for n in range(3):
        event_row(paths, f"final:fraud:lite:step{n}", "approved")
        job_row(paths, f"final:fraud:lite:setup#{n + 1}", "failed")
    monkeypatch.setattr(dr, "MAX_JOBS" if which == "jobs" else "MAX_EVENTS", 2)
    answer = runs(paths)
    assert answer["truncated"] and answer["record_count"]["value"] == 8
    for name in ("unattributed", "unlisted"):
        assert answer[name]["state"] == "not_measured" and answer[name]["value"] is None
    for row in rows_of(answer, "case_run", "nlp_demo").values():
        assert set(states(row).values()) == {"unknown"}
    assert run_of(answer, "case_run", "anomaly_demo")["steps"][2]["step_state"] == "unknown"


def within(seconds: float, call: Any) -> Any:
    """The answer of `call`, or a failure when it does not come: a reader that opens a pipe never returns."""
    box: list[Any] = []
    thread = threading.Thread(target=lambda: box.append(call()), daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "the reader did not return: it is blocked on a file it may not open"
    (answer,) = box
    return answer


def broken_ledger(paths: FactoryPaths, how: str, tmp_path: Path) -> None:
    db = paths.control_db
    if how == "symlink":
        moved = tmp_path / "real.sqlite"
        db.rename(moved)
        db.symlink_to(moved)
    elif how == "pipe":
        db.unlink()
        os.mkfifo(db)
    elif how == "directory":
        db.unlink()
        db.mkdir()
    elif how.startswith("sidecar"):
        side = db.with_name(db.name + how.removeprefix("sidecar"))
        side.unlink(missing_ok=True)
        os.mkfifo(side)
    elif how == "linked-sidecar":
        side = db.with_name(db.name + "-journal")
        side.symlink_to(tmp_path / "nowhere")
    elif how == "hard-link":
        os.link(db, tmp_path / "second-name.sqlite")
    elif how == "factory-link":
        moved = tmp_path / "factory"
        paths.factory.rename(moved)
        paths.factory.symlink_to(moved)
    elif how == "garbage":
        for side in dr.SIDECARS:
            db.with_name(db.name + side).unlink(missing_ok=True)
        db.write_bytes(b"not a database" * 100)
    elif how == "no-table":
        raw(paths, "ALTER TABLE jobs RENAME TO other_jobs")
    elif how == "no-column":
        raw(paths, "ALTER TABLE jobs RENAME COLUMN failure_class TO other")
    elif how == "locked":
        db.chmod(0)


@pytest.mark.parametrize(
    ("how", "store", "problem"),
    [
        ("symlink", "refused", "symlink_in_path"),
        ("pipe", "refused", "not_a_file"),
        ("directory", "refused", "not_a_file"),
        ("sidecar-journal", "refused", "not_a_file"),
        ("sidecar-wal", "refused", "not_a_file"),
        ("sidecar-shm", "refused", "not_a_file"),
        ("linked-sidecar", "refused", "symlink_in_path"),
        ("factory-link", "refused", "symlink_in_path"),
        ("hard-link", "refused", "linked_file"),
        ("garbage", "unreadable", "unreadable"),
        ("no-table", "unreadable", "unreadable"),
        ("no-column", "unreadable", "unreadable"),
        ("locked", "unreadable", "unreadable"),
    ],
)
def test_s2_a_ledger_that_cannot_be_read_is_never_not_run_or_zero(
    paths: FactoryPaths, tmp_path: Path, how: str, store: str, problem: str
) -> None:
    job_row(paths, "final:anomaly:lite:setup#1")
    broken_ledger(paths, how, tmp_path)
    try:
        answer = within(30, lambda: runs(paths))
    finally:
        if how == "locked":
            paths.control_db.chmod(0o600)
    assert (answer["store"], answer["problem"], answer["items"]) == (store, problem, None)
    for name in ("record_count", "unattributed", "unlisted"):
        assert answer[name]["state"] == "not_measured" and answer[name]["value"] is None, name


def test_s2_a_missing_ledger_is_missing_and_not_unreadable(tmp_path: Path) -> None:
    paths = make_project(tmp_path.resolve() / "p", ledger=False)
    answer = runs(paths)
    assert (answer["store"], answer["problem"], answer["items"]) == ("missing", None, None)
    assert answer["record_count"]["state"] == "not_measured"
    assert not paths.control_db.exists()  # reading made no ledger
    empty = make_project(tmp_path.resolve() / "q")
    there = runs(empty)
    assert there["store"] == "present" and there["record_count"]["value"] == 0
    assert {r["run_state"] for r in there["items"]} == {"not_run"}


def test_s2_the_ledger_is_opened_read_only_and_only_the_listed_columns_can_be_read(
    paths: FactoryPaths,
) -> None:
    job_row(paths, "final:anomaly:lite:setup#1")
    raw(paths, "PRAGMA wal_checkpoint(TRUNCATE)")  # everything is in the main file before it is compared
    before = paths.control_db.read_bytes()
    assert b"final:anomaly:lite:setup#1" in before
    with dr.open_ledger(paths) as conn:
        assert conn.execute("SELECT idempotency_key FROM jobs").fetchone()
        for sql in (
            "SELECT payload_json FROM jobs",
            "SELECT job_token FROM jobs",
            "SELECT detail_json FROM events",
            "SELECT actor FROM events",
            "SELECT name FROM sqlite_master",
            "DELETE FROM jobs",
            "UPDATE jobs SET state='failed'",
            "CREATE TABLE x (a)",
            "ATTACH DATABASE ':memory:' AS other",
        ):
            with pytest.raises(sqlite3.Error):
                conn.execute(sql).fetchall()
    runs(paths)
    assert paths.control_db.read_bytes() == before


# ----------------------------------------------------------------------------- the routes


@pytest.fixture
def client(paths: FactoryPaths) -> Iterator[TestClient]:
    register_actor(paths, "alice", Role.reviewer)
    app = create_app(paths.root, port=PORT, default_static=False)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c
    app.state.console.close()


ROUTES = ("/api/data/manifests", "/api/data/cards", "/api/data/runs")


def test_s2_the_three_routes_are_global_get_only_and_answer_with_the_selection_echoed(
    client: TestClient, paths: FactoryPaths
) -> None:
    put(paths, "ai4i2020", document())
    for route in ROUTES:
        assert ROUTE_CLASSES[route] == "global"
        answer = client.get(route, params={"project": "fraud_demo", "model": "xgboost"})
        assert answer.status_code == 200, answer.text
        assert answer.json()["scope"] == {
            "project": "fraud_demo",
            "model": "xgboost",
            "applied": "global",
            "unfiltered_sections": [],
        }
        assert client.get(route, params={"path": "x"}).status_code == 422
        assert client.get(route, params={"limit": "101"}).status_code == 422
        for method in ("post", "put", "delete", "patch"):
            assert getattr(client, method)(route).status_code in (403, 405)
    paths_of = {p for p in client.app.openapi()["paths"] if p.startswith("/api/data")}  # type: ignore[attr-defined]
    assert paths_of == set(ROUTES)
    # the anomaly manifest is listed also under another Project: the list is about the whole factory
    assert client.get("/api/data/manifests", params={"project": "fraud_demo"}).json()["total"]["value"] == 1


def test_s2_an_unexpected_failure_is_503_with_a_fixed_code_and_no_cause(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("CANARY /Users/someone/secret")

    for name in ("manifests", "cards", "runs"):
        monkeypatch.setattr(dr, name, boom)
    for route in ROUTES:
        answer = client.get(route)
        assert answer.status_code == 503 and answer.json()["error"] == "data_unavailable"
        assert "CANARY" not in answer.text


def test_s2_the_reader_imports_no_mlflow_and_nothing_that_writes() -> None:
    for name in ("data_reports.py", "data_reports_models.py"):
        text = (SRC / "console/readmodels" / name).read_text(encoding="utf-8")
        tree = ast.parse(text)
        imported = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not [
            m for m in imported if re.search(r"mlflow|casedriver|data\.fetch|data\.build|report\.cards", m)
        ], name
        assert not re.search(
            r"\.(write_text|write_bytes|unlink|mkdir|rename|replace)\(\s*[^\"')]",
            text.replace('path.replace("\\\\", "/")', ""),
        )


def test_s2_the_japanese_explanations_of_the_screen_hold_no_english_sentence() -> None:
    """The rule of the ja screen (`console/src/i18n/mixed.ts`): an opened chip shows these texts, and three
    English words in a row are an English sentence."""
    mixed = (ROOT / "console/src/i18n/mixed.ts").read_text(encoding="utf-8")
    assert "const ENGLISH_SENTENCE = /[A-Za-z][A-Za-z'’-]*(?:\\s+[A-Za-z][A-Za-z'’-]*){2,}/;" in mixed
    sentence = re.compile(r"[A-Za-z][A-Za-z'’-]*(?:\s+[A-Za-z][A-Za-z'’-]*){2,}")
    entries: dict[str, dict[str, Any]] = {}
    for path in sorted((ROOT / "console/src/glossary/entries").glob("*.json")):
        entries.update(json.loads(path.read_text(encoding="utf-8")))
    view = (ROOT / "console/src/views/DataReports.tsx").read_text(encoding="utf-8")
    own = {
        key
        for key in re.findall(r'term="([a-z_]+\.[a-z0-9_]+)"', view)
        if key.startswith(("screen.", "concept.", "field.", "metric."))
        and entries[key]["source"]["heading"].startswith("8.5")
    }
    assert len(own) >= 25 and "concept.case_run_records" in own
    found = [
        (key, part, hit.group(0))
        for key in sorted(own)
        for part in ("meaning", "reading", "caution")
        if (hit := sentence.search(entries[key][part])) is not None
    ]
    assert found == []


def test_s2_the_fixed_places_of_the_cards_are_the_layouts_and_the_generators() -> None:
    from mlops_factory.layout import DATA_CARDS_DIR, REPORT_CARDS_DIR

    assert (DATA_CARDS_DIR, REPORT_CARDS_DIR) == ("docs/user/cards/data", "docs/dev/report/cards")
    assert 'files = {"model-card.md": model, "data-card.md": data}' in (SRC / "report/cards.py").read_text(
        encoding="utf-8"
    )
    assert 'out = root / DATA_CARDS_DIR / f"{case}.md"' in (SRC / "data/build.py").read_text(encoding="utf-8")
    assert 'return paths.reports / "model-cards" / man.case / f"{man.model_id}-{hexd}.md"' in (
        SRC / "lineage/model_card.py"
    ).read_text(encoding="utf-8")
    assert 'return paths.data / "manifests" / f"{asset_id}.manifest.json"' in (
        SRC / "data/fetch.py"
    ).read_text(encoding="utf-8")
    assert set(vocab.CASE_MODELS) == {
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
        "vision_demo",
        "nlp_demo",
    }
    assert datetime.now(UTC).tzinfo is UTC


# ----------------------------------------------------------------------------- review: absence is claimed only when read


def rows_of(answer: dict[str, Any], kind: str, case: str) -> dict[str | None, dict[str, Any]]:
    return {r["profile"]: r for r in answer["items"] if (r["run_kind"], r["case"]) == (kind, case)}


def test_review1_an_unassigned_record_leaves_no_row_that_says_there_is_none(paths: FactoryPaths) -> None:
    job_row(paths, "final:nlp:lite:setup#01")  # a key the driver never writes: it may be lite's
    answer = runs(paths)
    assert answer["complete"] is False and answer["truncated"] is False
    for item in answer["items"]:
        assert item["profile"] is not None, item["case"]  # no row that stands for "no record"
        assert item["profile_basis"] == "not_established"
        assert set(states(item).values()) == {"unknown"} and item["done_count"] is None
    assert sorted(rows_of(answer, "case_run", "nlp_demo")) == ["extended", "lite", "standard"]
    # a count is not claimed either: the unassigned record may be one of another label
    assert answer["unattributed"]["value"] == 1
    assert answer["unlisted"]["state"] == "not_measured" and answer["unlisted"]["value"] is None


def test_review1_a_cut_read_drops_no_listed_profile(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_row(paths, "final:nlp:lite:setup#1")  # the oldest: not read below
    job_row(paths, "final:anomaly:standard:setup#1")  # older than the one read
    job_row(paths, "final:anomaly:lite:setup#1", "failed")
    raw(
        paths,
        "UPDATE jobs SET created_at = '2026-11-21T00:00:00Z' WHERE idempotency_key = 'final:anomaly:lite:setup#1'",
    )
    monkeypatch.setattr(dr, "MAX_JOBS", 1)
    answer = runs(paths)
    assert answer["truncated"] is True and answer["complete"] is False
    anomaly = rows_of(answer, "case_run", "anomaly_demo")
    assert sorted(anomaly) == ["extended", "lite", "standard"]
    assert (
        anomaly["lite"]["profile_basis"] == "recorded"
        and anomaly["standard"]["profile_basis"] == "not_established"
    )
    assert set(states(anomaly["standard"]).values()) == {"unknown"}
    assert rows_of(answer, "case_run", "nlp_demo")["lite"]["profile_basis"] == "not_established"
    assert None not in {r["profile"] for r in answer["items"]}


def test_review1_only_a_complete_read_says_there_is_no_record(paths: FactoryPaths) -> None:
    job_row(paths, "final:forecast:lite:train#1")  # a record of lite, of a step that is not listed
    job_row(paths, "final:fraud:lite:setup#1")
    answer = runs(paths)
    assert answer["complete"] is True
    assert rows_of(answer, "case_run", "anomaly_demo")[None]["profile_basis"] == "none"
    assert rows_of(answer, "case_run", "forecast_demo")[None]["profile_basis"] == "only_unlisted"
    assert list(rows_of(answer, "case_run", "fraud_demo")) == ["lite"]
    assert answer["unlisted"]["value"] == 1
    missing = make_project(paths.root.parent / "none", ledger=False)
    assert runs(missing)["complete"] is False


# ----------------------------------------------------------------------------- review: the candidate lookup


@pytest.fixture
def candidate_copy(produced: ToyProject, tmp_path: Path) -> tuple[FactoryPaths, str, Path]:
    """A copy of the toy project: its paths, the digest of its candidate and the candidate's local Model Card."""
    root = tmp_path.resolve() / "copy"
    shutil.copytree(produced.root, root, symlinks=True)
    paths = FactoryPaths(root)
    digest = (root / "frozen.txt").read_text(encoding="utf-8")
    card = paths.reports / "model-cards" / "anomaly_demo" / f"robust-distance-{digest[7:23]}.md"
    assert card.is_file()
    return paths, digest, card


def model_card_measure(paths: FactoryPaths, digest: str) -> dict[str, Any]:
    from mlops_factory.console.readmodels import api

    found = api.candidate(ReadModels(paths), digest)
    assert found is not None
    return found.item.model_card.model_dump(mode="json")


def spoil(path: Path, how: str, tmp_path: Path, limit: int) -> None:
    if how == "hard link":
        os.link(path, tmp_path / "second-name")
    elif how == "too large":
        path.chmod(0o600)
        with path.open("ab") as fh:
            fh.truncate(limit + 1)
    elif how == "symlink":
        moved = tmp_path / "moved"
        path.rename(moved)
        path.symlink_to(moved)
    elif how == "pipe":
        path.unlink()
        os.mkfifo(path)
    elif how == "linked directory":
        moved = tmp_path / "moved-dir"
        path.parent.rename(moved)
        path.parent.symlink_to(moved)
    elif how == "no access":
        path.chmod(0)
    elif how == "unlistable directory":
        path.parent.chmod(0)


@pytest.mark.parametrize("how", ["hard link", "too large", "symlink", "pipe", "linked directory"])
def test_review2_a_refused_model_card_is_not_read_and_is_not_said_to_be_missing(
    candidate_copy: tuple[FactoryPaths, str, Path], tmp_path: Path, log: OpenLog, how: str
) -> None:
    paths, digest, card = candidate_copy
    assert model_card_measure(paths, digest)["state"] == "measured"
    spoil(card, how, tmp_path, dr.CARD_LIMIT)
    log.opened.clear()
    measure = model_card_measure(paths, digest)
    assert (measure["state"], measure["reason"], measure["value"]) == ("refused", "unreadable", None), measure
    answer = cards(paths)
    local = [c for c in answer["local_cards"] if c["card_state"] == "present"]
    assert local == []
    # the file is opened by nobody: neither by this screen nor by the candidate lookup behind it
    assert [p for p in log.opened if card.name in p or "moved" in p] == []


def test_review2_a_model_card_that_is_not_there_stays_pending(
    candidate_copy: tuple[FactoryPaths, str, Path],
) -> None:
    paths, digest, card = candidate_copy
    card.unlink()
    measure = model_card_measure(paths, digest)
    assert (measure["state"], measure["reason"]) == ("not_measured", "not_measured")
    assert measure["note"] == "pending: no Model Card was generated"


@pytest.mark.parametrize(
    "how", ["hard link", "too large", "symlink", "pipe", "linked directory", "no access"]
)
def test_review2_a_refused_candidate_document_is_unreadable_and_not_read(
    candidate_copy: tuple[FactoryPaths, str, Path], tmp_path: Path, log: OpenLog, how: str
) -> None:
    from mlops_factory.console.readmodels import api, candidates
    from mlops_factory.console.readmodels.evaluations import Candidates

    paths, digest, _card_file = candidate_copy
    document = paths.lineage / "docs" / "candidate-v1" / f"{digest[7:]}.json"
    assert slot(cards(paths), "model_card", "report_card")["candidate_state"] == "verified"
    spoil(document, how, tmp_path, 16 * 1024 * 1024)
    log.opened.clear()
    # never "no such candidate": the screen of the candidate says it cannot read it
    found = api.candidate(ReadModels(paths), digest)
    assert found is not None and found.item.integrity == "unreadable"
    # the list of candidates names it as unreadable (a link or a pipe in a document's place is not listed)
    listed = [r.integrity for r in candidates.scan(paths).records if r.digest == digest]
    assert listed == ([] if how in ("symlink", "pipe") else ["unreadable"])
    state = slot(cards(paths), "model_card", "report_card")["candidate_state"]
    assert state in ("unreadable", "not_read"), state
    assert Candidates(ReadModels(paths)).get(digest)[1] in ("unreadable", "not_read")
    if how != "no access":  # (there the refusal is the system's, at the open: nothing is read)
        assert [p for p in log.opened if document.name in p or "moved" in p] == []


def test_review2_a_candidate_that_no_readable_directory_holds_is_still_not_found(
    candidate_copy: tuple[FactoryPaths, str, Path],
) -> None:
    from mlops_factory.console.readmodels import candidates

    paths, digest, _card_file = candidate_copy
    assert candidates.find(paths, D) is None
    assert candidates.find(paths, digest) is not None


@pytest.mark.parametrize(
    "how",
    ["hard link", "too large", "symlink", "pipe", "linked directory", "no access", "unlistable directory"],
)
def test_review2_a_refused_explanation_report_is_not_said_to_be_none_attached(
    candidate_copy: tuple[FactoryPaths, str, Path], tmp_path: Path, how: str
) -> None:
    from mlops_factory.console.readmodels import api

    paths, digest, _card_file = candidate_copy
    report = json.dumps({"candidate": digest, "status": "unfaithful"}).encode()
    target = paths.lineage / "docs" / "explanation.report-v1" / f"{sha(report)[7:]}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(report)
    found = api.candidate(ReadModels(paths), digest)
    assert found is not None and found.item.explanation.value == "unfaithful"
    spoil(target, how, tmp_path, 16 * 1024 * 1024)
    try:
        found = api.candidate(ReadModels(paths), digest)
    finally:
        target.parent.chmod(0o700)
    assert found is not None
    for measure in (found.item.explanation, found.item.explanation_reports):
        assert (measure.state, measure.reason, measure.value) == ("refused", "unreadable", None), measure


# ----------------------------------------------------------------------------- review: times, sources, wording


@pytest.mark.parametrize("stamp", ["2026-11-20T01:02:03", "2026-11-20", "2026-11-20 01:02:03"])
def test_review3_a_time_without_a_time_zone_is_invalid_here(paths: FactoryPaths, stamp: str) -> None:
    source = {**document()["source"], "retrieved_at": stamp}
    put(paths, "ai4i2020", document(created_at=stamp, source=source))
    one = by_id(manifests(paths))["ai4i2020"]
    assert one["created_at"] is None and one["retrieved_at"] is None
    assert sorted(one["invalid_fields"]) == ["created_at", "retrieved_at"]
    assert one["contract_check"] == "invalid"


def test_review3_a_ledger_time_without_a_time_zone_is_invalid(paths: FactoryPaths) -> None:
    job_row(paths, "final:anomaly:lite:setup#1", updated="2026-11-20T01:02:03")
    step = run_of(runs(paths), "case_run", "anomaly_demo")["steps"][0]
    assert step["updated_at"] is None and step["invalid_fields"] == ["updated_at"]


@pytest.mark.parametrize("how", ["missing", "pipe", "garbage"])
def test_review4_no_source_says_a_ledger_table_is_there_when_it_was_not_read(
    tmp_path: Path, how: str
) -> None:
    paths = make_project(tmp_path.resolve() / "p", ledger=how != "missing")
    if how != "missing":
        broken_ledger(paths, how, tmp_path)
    answer = runs(paths)
    assert answer["items"] is None
    tables = {s["table"]: s for s in answer["sources"]}
    assert set(tables) == {"jobs", "events"} and not any(s["present"] for s in tables.values())
    assert {s["note"] for s in tables.values()} == (
        {"case run records of the control ledger (read only)"}
        if how == "missing"
        else {"refused or unreadable: not read"}
    )


def test_review4_a_directory_that_was_not_read_is_not_said_to_be_there(
    paths: FactoryPaths, tmp_path: Path
) -> None:
    put(paths, "ai4i2020", document())
    (tmp_path / "real").mkdir()
    shutil.rmtree(paths.data / "manifests")
    (paths.data / "manifests").symlink_to(tmp_path / "real")
    [source] = manifests(paths)["sources"]
    assert source["present"] is False and source["note"] == "refused or unreadable: not read"
    (paths.root / "docs/user/cards").mkdir(parents=True)
    (paths.root / "docs/user/cards/data").symlink_to(tmp_path / "real")
    sources = {s["path"]: s for s in cards(paths)["sources"]}
    assert sources["docs/user/cards/data"]["present"] is False
    assert sources["docs/user/cards/data"]["note"] == "refused or unreadable: not read"


def test_review5_the_fixed_card_directories_are_named_and_no_other_path_of_docs_is(
    paths: FactoryPaths,
) -> None:
    from mlops_factory.layout import DATA_CARDS_DIR, REPORT_CARDS_DIR

    expected = {DATA_CARDS_DIR, *(f"{REPORT_CARDS_DIR}/{c}" for c in vocab.CASE_MODELS)}
    expected |= {f".factory/reports/model-cards/{c}" for c in vocab.CASE_MODELS}
    assert {s["path"] for s in cards(paths)["sources"]} == expected
    for path in expected:
        assert vocab.path_ok(path), path
    for path in (
        "docs",
        "docs/user",
        "docs/dev",
        "docs/dev/report",
        REPORT_CARDS_DIR,
        f"{DATA_CARDS_DIR}/anomaly.md",
        f"{DATA_CARDS_DIR}/x",
        f"{REPORT_CARDS_DIR}/other",
        f"{REPORT_CARDS_DIR}/anomaly/model-card.md",
        "docs/design/17.md",
    ):
        assert not vocab.path_ok(path), path


def test_review6_no_text_says_a_direct_demo_leaves_no_record() -> None:
    """`factory demo` leaves records of the running services; what it leaves none of is a step record."""
    files = [
        "console/src/i18n/messages/en/views/DataReports.ts",
        "console/src/i18n/messages/ja/views/DataReports.ts",
        "console/src/glossary/entries/concepts.json",
        "console/src/glossary/entries/en/concepts.json",
        "docs/user/guides/console.md",
        "docs/design/17-management-console.md",
        "src/mlops_factory/console/readmodels/data_reports.py",
        "src/mlops_factory/console/readmodels/data_reports_models.py",
    ]
    for rel in files:
        lines = [
            x
            for x in (ROOT / rel).read_text(encoding="utf-8").splitlines()
            if "factory demo" in x or "factory smoke" in x
        ]
        text = " ".join(lines)
        assert not re.search(
            r"leaves? no record|直接実行しても記録|直接実行した記録は無い|分は記録が残らない", text
        ), rel
    en = (ROOT / files[0]).read_text(encoding="utf-8")
    assert "leave no step record" in en
    assert "手順の記録は残らない" in (ROOT / files[1]).read_text(encoding="utf-8")
    guide = (ROOT / "docs/user/guides/console.md").read_text(encoding="utf-8")
    assert "手順の記録は残らない" in guide


def test_review7_the_frontend_knows_exactly_the_ids_the_backend_can_send() -> None:
    text = (ROOT / "console/src/api/validate.ts").read_text(encoding="utf-8")

    def listed(name: str) -> list[str]:
        found = re.search(rf"export const {name} = \[(.*?)\] as const;", text, re.S)
        assert found, name
        return re.findall(r'"([a-z_0-9]+)"', found.group(1))

    assert sorted(listed("CARD_SECTIONS")) == sorted(get_args(dm.CardSection))
    assert sorted(listed("MANIFEST_FIELDS")) == sorted(get_args(dm.ManifestField))


# ----------------------------------------------------------------------------- review: guards that need their own test


def test_review8_a_ledger_value_longer_than_its_bound_is_never_read(paths: FactoryPaths) -> None:
    job_row(paths, "final:anomaly:lite:setup#1", "failed")
    long = "x" * (dr.MAX_FIELD_BYTES + 1)
    big = json.dumps({"duration_seconds": 1, "pad": "x" * dr.MAX_RESULT_BYTES})
    raw(
        paths,
        "UPDATE jobs SET idempotency_key=?, state=?, failure_class=?, exit_code=?, result_json=?, updated_at=?",
        long,
        long,
        long,
        long,
        big,
        long,
    )
    event_row(paths, long, long)
    records = dr.read_records(paths)
    assert list(records.jobs[0]) == [b"\x00"] * 6
    assert list(records.events[0])[1:] == [b"\x00"] * 2


def test_review8_the_ledger_cannot_be_written_because_of_how_it_is_opened(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_row(paths, "final:anomaly:lite:setup#1")
    # without the column list and without query_only, the open mode alone refuses a write
    monkeypatch.setattr(dr, "_authorize", lambda *_a: sqlite3.SQLITE_OK)
    with dr.open_ledger(paths) as conn:
        conn.execute("ROLLBACK")
        conn.execute("PRAGMA query_only=0")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM jobs")


def test_review8_the_connection_is_query_only_so_not_even_a_temporary_table_is_made(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dr, "_authorize", lambda *_a: sqlite3.SQLITE_OK)
    with dr.open_ledger(paths) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        conn.execute("ROLLBACK")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("CREATE TEMP TABLE scratch (a)")


@pytest.mark.parametrize(
    ("swap", "problem"), [("pipe", "not_a_file"), ("hard link", "linked_file"), ("longer", "too_large")]
)
def test_review8_a_file_swapped_between_the_check_and_the_open_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, swap: str, problem: str
) -> None:
    target, other = tmp_path / "file", tmp_path / "other"
    target.write_bytes(b"abc")
    real = os.open
    swapped: list[str] = []

    def swapping(path: Any, *args: Any, **kwargs: Any) -> int:
        if os.fspath(path) == str(target) and not swapped:  # after the check, before the open: no race
            swapped.append(swap)
            target.unlink()
            if swap == "pipe":
                os.mkfifo(target)
            elif swap == "hard link":
                other.write_bytes(b"secret")
                os.link(other, target)
            else:
                target.write_bytes(b"x" * 11)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", swapping)
    read = files.read_file(target, 10)
    assert swapped == [swap]
    assert (read.data, read.problem) == (None, problem)


def test_review8_a_local_card_that_vanishes_after_the_listing_is_unreadable(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_card(paths, f".factory/reports/model-cards/anomaly_demo/iforest-{'ab' * 8}.md", model_card())
    real = dr._local_names

    def listing(directory: Path) -> Any:
        found = real(directory)
        path.unlink(missing_ok=True)
        return found

    monkeypatch.setattr(dr, "_local_names", listing)
    (local,) = cards(paths)["local_cards"]
    assert (local["card_state"], local["problem"]) == ("unreadable", "unreadable")


def test_review8_a_manifest_that_vanishes_after_the_listing_is_unreadable(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = put(paths, "ai4i2020", document())
    real = dr._manifest_names

    def listing(directory: Path) -> Any:
        found = real(directory)
        path.unlink(missing_ok=True)
        return found

    monkeypatch.setattr(dr, "_manifest_names", listing)
    answer = manifests(paths)
    one = by_id(answer)["ai4i2020"]
    assert (one["manifest_state"], one["problem"]) == ("refused", "unreadable")
    assert answer["total"]["value"] == 1 and answer["refused"]["value"] == 1


@pytest.mark.parametrize("failing", ["__init__", "get"])
def test_review8_a_candidate_lookup_that_fails_says_unreadable_not_not_found(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    write_card(paths, "docs/dev/report/cards/anomaly_demo/model-card.md", model_card())
    assert slot(cards(paths), "model_card", "report_card")["candidate_state"] == "not_found"

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("the lookup failed")

    monkeypatch.setattr(dr.Candidates, failing, boom)
    card = slot(cards(paths), "model_card", "report_card")
    assert (card["card_state"], card["candidate"], card["candidate_state"]) == ("present", D, "unreadable")


# ----------------------------------------------------------------------------- re-check: unreadable candidates

NOTE_DOCUMENTS = "the candidate documents cannot be read"
# how one candidate document (or the way to it) becomes unreadable; the first five leave it in a listing
UNREADABLE_DOCUMENT = [
    "hard link",
    "too large",
    "no access",
    "linked directory",
    "linked lineage",
    "symlink",
    "pipe",
    "unlistable directory",
    "unlistable docs",
    "unsearchable lineage",
    "lineage not a directory",
]
LEFT_IN_THE_LISTING = {"hard link", "too large", "no access", "linked directory", "linked lineage"}
NEEDS_MODES = {"no access", "unlistable directory", "unlistable docs", "unsearchable lineage"}


def candidate_doc_file(
    paths: FactoryPaths, case: str = "anomaly_demo", model: str = "iforest", n: int = 1, **over: Any
) -> tuple[str, Path]:
    """A candidate document as the lineage store keeps it: the bytes hash to the name."""
    doc: dict[str, Any] = {
        "schema_version": "factory.candidate/v1",
        "case": case,
        "model_id": model,
        "created_at": f"2026-11-{n:02d}T01:02:03Z",
        "run": {},
    }
    doc.update(over)
    return lineage_file(paths, "candidate-v1", doc)


def lineage_file(paths: FactoryPaths, kind: str, doc: Any) -> tuple[str, Path]:
    data = json.dumps(doc, sort_keys=True).encode()
    path = paths.lineage / "docs" / kind / f"{sha(data)[7:]}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha(data), path


@contextlib.contextmanager
def spoiled_document(paths: FactoryPaths, path: Path, how: str, tmp_path: Path) -> Iterator[None]:
    """`how` applied to a candidate document or to a directory on the way to it, and undone afterwards."""
    if how in NEEDS_MODES and os.geteuid() == 0:
        pytest.skip("the superuser reads whatever the mode says")
    away = tmp_path / f"away-{how.replace(' ', '-')}"
    locked = {
        "no access": path,
        "unlistable directory": path.parent,
        "unlistable docs": path.parent.parent,
        "unsearchable lineage": paths.lineage,
    }.get(how)
    linked = {"linked directory": path.parent, "linked lineage": paths.lineage, "symlink": path}.get(how)
    mode = None
    if locked is not None:
        mode = locked.stat().st_mode
        locked.chmod(0)
    elif linked is not None:
        linked.rename(away)
        linked.symlink_to(away)
    elif how == "hard link":
        os.link(path, away)
    elif how == "too large":
        size = path.stat().st_size
        with path.open("ab") as fh:
            fh.truncate(16 * 1024 * 1024 + 1)
    elif how == "pipe":
        path.rename(away)
        os.mkfifo(path)
    elif how == "lineage not a directory":
        paths.lineage.rename(away)
        paths.lineage.write_text("x", encoding="utf-8")
    try:
        yield
    finally:
        if locked is not None and mode is not None:
            locked.chmod(mode)
        elif linked is not None:
            linked.unlink()
            away.rename(linked)
        elif how == "hard link":
            away.unlink()
        elif how == "too large":
            os.truncate(path, size)
        elif how == "pipe":
            path.unlink()
            away.rename(path)
        elif how == "lineage not a directory":
            paths.lineage.unlink()
            away.rename(paths.lineage)


def screen_of_cases(paths: FactoryPaths, **query: Any) -> dict[str, Any]:
    from mlops_factory.console.readmodels import api
    from mlops_factory.console.readmodels.models import ScopeQuery

    return api.cases(ReadModels(paths), ScopeQuery(**query) if query else None).model_dump(mode="json")


def screen_of_candidates(paths: FactoryPaths, **query: Any) -> dict[str, Any]:
    from mlops_factory.console.readmodels import api
    from mlops_factory.console.readmodels.models import CaseFilterQuery

    return api.candidates(ReadModels(paths), CaseFilterQuery(**query)).model_dump(mode="json")


def state_of(measure: dict[str, Any]) -> tuple[str, str | None, Any]:
    return measure["state"], measure["reason"], measure["value"]


MODEL = {"project": "anomaly_demo", "model": "iforest"}


@pytest.mark.parametrize("how", UNREADABLE_DOCUMENT)
def test_recheck1_the_cases_never_count_without_a_candidate_document_they_cannot_read(
    paths: FactoryPaths, tmp_path: Path, how: str
) -> None:
    _digest, document_path = candidate_doc_file(paths)
    refused = ("refused", "unreadable", None)

    def healthy() -> None:
        for query in ({}, {"project": "anomaly_demo"}, MODEL):
            answer = screen_of_cases(paths, **query)
            anomaly = next(i for i in answer["items"] if i["case"] == "anomaly_demo")
            assert state_of(anomaly["candidate_count"]) == ("measured", None, 1), query
            assert anomaly["newest_candidate"]["state"] == "measured"
            assert state_of(answer["scanned"]) == ("measured", None, 1)
            assert "candidate_scan" not in answer["scope"]["unfiltered_sections"]

    healthy()
    with spoiled_document(paths, document_path, how, tmp_path):
        for query in ({}, {"project": "anomaly_demo"}, MODEL, {"project": "fraud_demo"}):
            answer = screen_of_cases(paths, **query)
            # which case the document belongs to is not known: no case's count or newest rests on it
            for item in answer["items"]:
                for name in ("candidate_count", "newest_candidate"):
                    assert state_of(item[name]) == refused, (query, item["case"], name, item[name])
                    assert item[name]["note"] == NOTE_DOCUMENTS
            if query:
                assert answer["scope"]["applied"] == "partial", answer["scope"]
                assert "candidate_scan" in answer["scope"]["unfiltered_sections"], answer["scope"]
                assert answer["scanned"]["state"] == "not_measured", answer["scanned"]
            else:
                assert answer["scanned"]["value"] != 0, answer["scanned"]
    healthy()


@pytest.mark.parametrize("how", UNREADABLE_DOCUMENT)
def test_recheck1_the_candidate_list_never_gives_a_total_that_leaves_a_document_out(
    paths: FactoryPaths, tmp_path: Path, how: str
) -> None:
    from mlops_factory.console.readmodels import details

    digest, document_path = candidate_doc_file(paths)
    with spoiled_document(paths, document_path, how, tmp_path):
        for query in ({}, {"case": "anomaly_demo"}, MODEL):
            answer = screen_of_candidates(paths, **query)
            listed = [(i["candidate"], i["integrity"]) for i in answer["items"]]
            assert answer["total"]["value"] != 0 and answer["scanned"]["value"] != 0, (query, answer["total"])
            if answer["total"]["state"] == "measured":  # exact: the document is listed, as unreadable
                assert how in LEFT_IN_THE_LISTING and listed == [(digest, "unreadable")], (query, listed)
                assert answer["total"]["value"] == 1
            else:
                assert answer["total"]["note"] == NOTE_DOCUMENTS
                if "model" in query or "case" in query:
                    assert "candidate_scan" in answer["scope"]["unfiltered_sections"], answer["scope"]
            if how not in LEFT_IN_THE_LISTING:
                assert answer["total"]["state"] == "not_measured", (query, answer["total"])
        # the case's page neither fails nor says the case has no candidate
        page = details.case_detail(ReadModels(paths), "anomaly_demo")
        assert page is not None and page.candidates != []
        assert page.item.candidate_count.state == "refused"
    assert state_of(screen_of_candidates(paths)["total"]) == ("measured", None, 1)


def test_recheck1_a_case_page_keeps_the_candidates_it_can_read(paths: FactoryPaths, tmp_path: Path) -> None:
    from mlops_factory.console.readmodels import details

    readable, _ = candidate_doc_file(paths, n=2)
    _digest, other = candidate_doc_file(paths, model="robust-distance", n=1)
    with spoiled_document(paths, other, "symlink", tmp_path):
        page = details.case_detail(ReadModels(paths), "anomaly_demo")
        assert page is not None and page.candidates is not None
        assert [c.candidate for c in page.candidates] == [readable]


def scoped_reads(paths: FactoryPaths) -> dict[str, dict[str, Any]]:
    """Every read that selects a model's candidates, under anomaly / iforest."""
    from mlops_factory.console.readmodels import api, asyncjobs, evaluations
    from mlops_factory.console.readmodels import evaluations_models as em
    from mlops_factory.console.readmodels import models as m
    from mlops_factory.console.readmodels import wf_models as wf

    rm = ReadModels(paths)
    page = m.PageQuery(**MODEL)
    answers: dict[str, Any] = {
        "inference": api.inference(rm, page),
        "drift": api.drift(rm, page),
        "feedback": api.feedback(rm, page),
        "review": api.review_queue(rm, page),
        "releases": api.releases(rm, page),
        "operations": api.operations(rm, page),
        "permits": api.permits(rm, page),
        "async": asyncjobs.async_jobs(rm, wf.AsyncJobQuery(**MODEL)),
        "batch": asyncjobs.batch_jobs(rm, wf.BatchJobQuery(**MODEL)),
        "intakes": evaluations.intakes(rm, em.EvaluationsQuery(**MODEL)),
    }
    return {name: a.model_dump(mode="json") for name, a in answers.items()}


def derived_measures(name: str, answer: dict[str, Any]) -> list[dict[str, Any]]:
    out = [answer["total"]]
    if name == "releases":
        out.append(answer["operations_active_total"])
    if name == "async":
        out += [c["count"] for c in answer["status_counts"]]
    return out


@pytest.fixture
def operated(paths: FactoryPaths) -> tuple[FactoryPaths, Path]:
    """One candidate of anomaly / iforest, a release operation that names it, and an empty job store."""
    from mlops_factory.serving.jobs import JobLimits, JobStore

    digest, document_path = candidate_doc_file(paths)
    with contextlib.closing(sqlite3.connect(paths.control_db)) as conn:
        conn.execute("PRAGMA ignore_check_constraints=1")
        conn.execute(
            "INSERT INTO release_operations(op_id, case_id, kind, state, to_release, candidate, owner_pid,"
            " owner_create_time, owner_token, lease_s, lease_expires_epoch, created_at, updated_at,"
            " started_epoch, ended_epoch) VALUES ('op-1', 'anomaly_demo', 'deploy', 'completed', 'rel-1', ?, 1, 1.0,"
            " 't', 1.0, 1.0, ?, ?, 1.0, 2.0)",
            (digest, NOW, NOW),
        )
        conn.commit()
    JobStore.open(paths, limits=JobLimits(max_active_jobs=2, max_active_per_owner=2))
    return paths, document_path


@pytest.mark.parametrize("how", UNREADABLE_DOCUMENT)
def test_recheck2_no_scoped_count_is_measured_without_a_candidate_document_it_cannot_read(
    operated: tuple[FactoryPaths, Path], tmp_path: Path, how: str
) -> None:
    paths, document_path = operated
    before = scoped_reads(paths)
    assert before["operations"]["total"]["value"] == 1 and before["batch"]["total"]["value"] == 0
    assert (
        before["async"]["total"]["value"] == 0 and before["releases"]["operations_active_total"]["value"] == 0
    )
    assert all("candidate_scan" not in a["scope"]["unfiltered_sections"] for a in before.values())
    with spoiled_document(paths, document_path, how, tmp_path):
        for name, answer in scoped_reads(paths).items():
            assert answer["scope"]["applied"] == "partial", (name, answer["scope"])
            assert "candidate_scan" in answer["scope"]["unfiltered_sections"], (name, answer["scope"])
            for measure in derived_measures(name, answer):
                assert (measure["state"], measure["value"]) == ("not_measured", None), (name, measure)
                assert measure["note"] == NOTE_DOCUMENTS, (name, measure)
    assert scoped_reads(paths)["operations"]["total"]["value"] == 1


def test_recheck2_one_refused_directory_hides_no_row_of_a_candidate_that_is_read(
    operated: tuple[FactoryPaths, Path], tmp_path: Path, log: OpenLog
) -> None:
    from mlops_factory.console.readmodels import api
    from mlops_factory.console.readmodels.models import PageQuery

    paths, document_path = operated  # (the operation names this candidate-v1 document)
    outside = tmp_path / "outside"
    outside.mkdir()
    data = b"{}"
    (outside / f"{sha(data)[7:]}.json").write_bytes(data)
    (document_path.parent.parent / "candidate-v2").symlink_to(outside)
    log.opened.clear()
    answer = api.operations(ReadModels(paths), PageQuery(**MODEL)).model_dump(mode="json")
    assert [r["dimensions"]["candidate"] for r in answer["items"]] == ["sha256:" + document_path.stem]
    assert (answer["total"]["state"], answer["total"]["note"]) == ("not_measured", NOTE_DOCUMENTS)
    assert "candidate_scan" in answer["scope"]["unfiltered_sections"]
    # nothing behind the link is opened
    assert [p for p in log.opened if "outside" in p or "candidate-v2/" in p] == []


def test_recheck2_a_cut_scan_keeps_its_own_note(operated: tuple[FactoryPaths, Path]) -> None:
    from mlops_factory.console.readmodels import api
    from mlops_factory.console.readmodels.models import PageQuery

    paths, _document = operated
    candidate_doc_file(paths, n=2)
    answer = api.operations(ReadModels(paths, scan_limit=1), PageQuery(**MODEL)).model_dump(mode="json")
    assert (
        answer["total"]["note"]
        == "the list is longer than what was read: only the newest documents were read"
    )


def test_recheck2_a_read_that_does_not_rest_on_the_documents_stays_measured(
    operated: tuple[FactoryPaths, Path], tmp_path: Path
) -> None:
    from mlops_factory.console.readmodels import api, pipelines, search
    from mlops_factory.console.readmodels import models as m
    from mlops_factory.console.readmodels import wf_models as wf

    paths, document_path = operated
    with spoiled_document(paths, document_path, "hard link", tmp_path):
        rm = ReadModels(paths)
        answers: list[Any] = [
            pipelines.pipelines(rm, wf.PipelineQuery(**MODEL)),
            search.loops(rm, wf.LoopQuery(**MODEL)),
            search.searches(rm, wf.SearchQuery(**MODEL)),
            api.jobs(rm, m.JobQuery(**MODEL)),
            api.experiments(rm, m.PageQuery(**MODEL)),
        ]
        for answer in answers:
            assert answer.total.state == "measured", answer
            assert "candidate_scan" not in answer.scope.unfiltered_sections
        # without a model the ledger's rows are counted as they are
        assert api.operations(rm, m.PageQuery(project="anomaly_demo")).total.value == 1


@pytest.mark.parametrize("there", ["nothing", ".factory/lineage", ".factory/lineage/docs"])
def test_recheck6_a_fresh_project_has_no_candidate_and_nothing_unread(
    paths: FactoryPaths, there: str
) -> None:
    from mlops_factory.console.readmodels import details
    from mlops_factory.console.readmodels.evaluations import Candidates

    if there != "nothing":
        (paths.root / there).mkdir(parents=True)
    for query in ({}, {"case": "anomaly_demo"}, MODEL):
        answer = screen_of_candidates(paths, **query)
        assert answer["items"] == [] and "candidate_scan" not in answer["scope"]["unfiltered_sections"]
        total = answer["total"]
        if there == ".factory/lineage/docs":  # the store is there and empty: a measured 0
            assert state_of(total) == ("measured", None, 0), (query, total)
        else:  # no store: nothing was recorded, which is not "cannot be read"
            assert state_of(total) == ("not_measured", "not_recorded", None), (query, total)
            assert total["note"] == "no candidate store"
    for query in ({}, {"project": "anomaly_demo"}, MODEL):
        answer = screen_of_cases(paths, **query)
        assert "candidate_scan" not in answer["scope"]["unfiltered_sections"]
        for item in answer["items"]:
            assert item["candidate_count"]["state"] != "refused", item
            assert item["candidate_count"]["note"] != NOTE_DOCUMENTS
            assert state_of(item["newest_candidate"]) == ("not_measured", "not_measured", None)
            assert item["newest_candidate"]["note"] == "no candidate frozen"
        assert answer["scanned"]["note"] != NOTE_DOCUMENTS
    # the case's page says there is none, not that the list cannot be read
    page = details.case_detail(ReadModels(paths), "anomaly_demo")
    assert page is not None and page.candidates == []
    # the reads that rest on the documents are measured, and nothing is "incomplete"
    for name, answer in scoped_reads(paths).items():
        assert "candidate_scan" not in answer["scope"]["unfiltered_sections"], (name, answer["scope"])
        for measure in (
            derived_measures(name, answer) if answer.get("status_counts") is not None else [answer["total"]]
        ):
            assert measure["note"] != NOTE_DOCUMENTS, (name, measure)
    for name in ("operations", "permits", "batch", "intakes"):
        assert state_of(scoped_reads(paths)[name]["total"]) == ("measured", None, 0), name
    # a card or a report that names a candidate: it is not found, which is known
    assert Candidates(ReadModels(paths)).get(D) == (None, "not_found")


# ----------------------------------------------------------------------------- re-check: explanation reports


def explanations_of(paths: FactoryPaths) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    answer = screen_of_candidates(paths, limit=100)
    return {i["candidate"]: (i["explanation"], i["explanation_reports"]) for i in answer["items"]}


def report_of(paths: FactoryPaths, candidate: object, status: object, seed: int = 0) -> Path:
    return lineage_file(
        paths, "explanation.report-v1", {"candidate": candidate, "status": status, "seed": seed}
    )[1]


def test_recheck3_a_refused_report_hides_no_known_worst_status_and_blanks_only_what_rests_on_it(
    paths: FactoryPaths, tmp_path: Path
) -> None:
    bad, _ = candidate_doc_file(paths, n=1)
    unsure, _ = candidate_doc_file(paths, n=2)
    good, _ = candidate_doc_file(paths, n=3)
    none, _ = candidate_doc_file(paths, n=4)
    report_of(paths, bad, "unfaithful")
    report_of(paths, bad, "faithful", 1)
    report_of(paths, unsure, "inconclusive")
    report_of(paths, good, "faithful")
    other = report_of(paths, "sha256:" + "0" * 64, "faithful")
    before = explanations_of(paths)
    assert [before[d][0]["value"] for d in (bad, unsure, good)] == ["unfaithful", "inconclusive", "faithful"]
    os.link(other, tmp_path / "second-name")
    after = explanations_of(paths)
    # nothing can be worse than unfaithful: it stays, and that a report is not read is said
    status, count = after[bad]
    assert state_of(status) == ("measured", None, "unfaithful") and status["n"] is None, status
    assert "cannot be read" in status["note"]
    assert state_of(count) == ("refused", "unreadable", None), count
    # the refused report could change the others: no status is claimed, and what was read is still said
    for digest, word in ((unsure, "inconclusive"), (good, "faithful")):
        status, count = after[digest]
        assert state_of(status) == ("refused", "unreadable", None), status
        assert f"says {word}" in status["note"] and "cannot be read" in status["note"], status
        assert state_of(count) == ("refused", "unreadable", None), count
    status, count = after[none]
    assert state_of(status) == ("refused", "unreadable", None), status
    assert (
        status["note"] == "an explanation report cannot be read: which candidate it belongs to is not known"
    )
    (tmp_path / "second-name").unlink()
    healed = explanations_of(paths)
    for digest, (status, count) in before.items():
        assert state_of(healed[digest][0]) == state_of(status), digest
        assert state_of(healed[digest][1]) == state_of(count), digest


# ----------------------------------------------------------------------------- re-check: transient errors


@pytest.mark.parametrize(
    "what", ["document", "card", "report", "card directory", "report directory", "document listing"]
)
def test_recheck4_a_read_error_that_clears_is_not_remembered(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    import errno

    from mlops_factory.console.readmodels import candidates

    digest, document_path = candidate_doc_file(paths)
    card = paths.reports / "model-cards" / "anomaly_demo" / f"iforest-{digest[7:23]}.md"
    card.parent.mkdir(parents=True)
    card.write_text("# Model Card\n", encoding="utf-8")
    report = report_of(paths, digest, "faithful")
    target = {
        "document": document_path,
        "card": card,
        "report": report,
        "card directory": card.parent,
        "report directory": report.parent,
        "document listing": document_path.parent,
    }[what]
    failing = [True]

    def flaky(real: Any) -> Any:
        def call(path: Any, *args: Any, **kwargs: Any) -> Any:
            if failing[0] and isinstance(path, str | os.PathLike) and os.fspath(path) == str(target):
                raise OSError(errno.EMFILE, "too many open files")
            return real(path, *args, **kwargs)

        return call

    if what == "card directory":
        monkeypatch.setattr(Path, "lstat", flaky(Path.lstat))
    elif what in ("report directory", "document listing"):
        monkeypatch.setattr(candidates.os, "scandir", flaky(os.scandir))
    else:
        monkeypatch.setattr(files.os, "open", flaky(os.open))

    def read() -> tuple[Any, ...]:
        answer = screen_of_candidates(paths)
        return tuple(
            (i["integrity"], i["model_card"]["state"], i["explanation"]["state"]) for i in answer["items"]
        ), answer["total"]["state"]

    healthy = ((("verified", "measured", "measured"),), "measured")
    during = read()
    assert during != healthy, during
    failing[0] = False  # nothing on disk changes: only the error is over
    assert read() == healthy


@pytest.mark.parametrize(
    ("kind", "call"), [("candidate-v1", 2), ("explanation.report-v1", 1)], ids=["documents", "reports"]
)
def test_recheck4_a_listing_that_fails_inside_the_scan_is_not_a_count_of_zero(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch, kind: str, call: int
) -> None:
    """The directory is listed more than once for one answer: the one listing that fails is the scan's own (the
    second of the documents, whose first only looks at what is there; the first of the reports)."""
    import errno

    from mlops_factory.console.readmodels import candidates

    digest, _ = candidate_doc_file(paths)
    report_of(paths, digest, "faithful")
    target = paths.lineage / "docs" / kind
    real = os.scandir
    seen: list[None] = []

    def once(path: Any) -> Any:
        if os.fspath(path) == str(target):
            seen.append(None)
            if len(seen) == call:
                raise OSError(errno.EMFILE, "too many open files")
        return real(path)

    monkeypatch.setattr(candidates.os, "scandir", once)
    answer = screen_of_candidates(paths)
    assert len(seen) >= call
    if kind == "candidate-v1":
        assert (answer["total"]["state"], answer["total"]["value"]) == ("not_measured", None), answer["total"]
        assert answer["total"]["note"] == NOTE_DOCUMENTS
        assert answer["scanned"]["state"] == "not_measured"
    else:
        (item,) = answer["items"]
        assert state_of(item["explanation"]) == ("refused", "unreadable", None), item["explanation"]
        assert state_of(item["explanation_reports"]) == ("refused", "unreadable", None)
    seen.clear()
    monkeypatch.setattr(candidates.os, "scandir", real)
    healed = screen_of_candidates(paths)
    assert healed["total"]["value"] == 1 and healed["items"][0]["explanation"]["value"] == "faithful"


@pytest.mark.parametrize("read", ["cases", "operations", "lookup"])
def test_recheck4_a_failed_listing_makes_the_counts_that_rest_on_it_not_known(
    operated: tuple[FactoryPaths, Path], monkeypatch: pytest.MonkeyPatch, read: str
) -> None:
    import errno

    from mlops_factory.console.readmodels import candidates

    paths, document_path = operated
    real = os.scandir
    seen: list[None] = []

    def flaky(path: Any) -> Any:
        if os.fspath(path) == str(document_path.parent):
            seen.append(None)
            if len(seen) % 2 == 0:  # every second listing: the scan's, after the look at what is there
                raise OSError(errno.EMFILE, "too many open files")
        return real(path)

    monkeypatch.setattr(candidates.os, "scandir", flaky)
    if read == "cases":
        answer = screen_of_cases(paths)
        anomaly = next(i for i in answer["items"] if i["case"] == "anomaly_demo")
        assert state_of(anomaly["candidate_count"]) == ("refused", "unreadable", None), anomaly
        assert answer["scanned"]["state"] == "not_measured"
    elif read == "operations":
        total = scoped_reads(paths)["operations"]["total"]
        assert (total["state"], total["note"]) == ("not_measured", NOTE_DOCUMENTS), total
    else:  # the lookup of the cards and of the evaluations: never "no such candidate"
        from mlops_factory.console.readmodels.evaluations import Candidates

        assert Candidates(ReadModels(paths)).get("sha256:" + document_path.stem) == (None, "unreadable")


# ----------------------------------------------------------------------------- re-check: fields of the wrong type


@pytest.mark.parametrize("status", [["x"], {"a": 1}, 5, True, "great", None])
def test_recheck5_a_report_with_a_status_that_is_no_status_refuses_only_its_candidate(
    paths: FactoryPaths, status: object
) -> None:
    mine, _ = candidate_doc_file(paths, n=1)
    other, _ = candidate_doc_file(paths, n=2)
    report_of(paths, mine, status)
    report_of(paths, other, "faithful")
    seen = explanations_of(paths)
    explanation, count = seen[mine]
    assert state_of(explanation) == ("refused", "unreadable", None), explanation
    assert explanation["note"] == "a stored value outside what the console shows"
    assert state_of(count) == ("measured", None, 1)  # one report is attached: never "none attached"
    assert state_of(seen[other][0]) == ("measured", None, "faithful")
    # beside a report that says unfaithful nothing is hidden; beside a lesser one no worst status is claimed
    report_of(paths, mine, "unfaithful", 1)
    explanation, count = explanations_of(paths)[mine]
    assert state_of(explanation) == ("measured", None, "unfaithful") and count["value"] == 2
    assert "cannot be read or used" in explanation["note"]
    report_of(paths, other, status, 2)
    explanation, count = explanations_of(paths)[other]
    assert state_of(explanation) == ("refused", "unreadable", None) and count["value"] == 2
    assert "says faithful" in explanation["note"]


@pytest.mark.parametrize("candidate", [["x"], {"a": 1}, 5, None])
def test_recheck5_a_report_that_names_no_candidate_changes_no_candidate(
    paths: FactoryPaths, candidate: object
) -> None:
    mine, _ = candidate_doc_file(paths)
    report_of(paths, mine, "faithful")
    report_of(paths, candidate, ["x"], 1)
    explanation, count = explanations_of(paths)[mine]
    assert state_of(explanation) == ("measured", None, "faithful") and count["value"] == 1


@pytest.mark.parametrize(
    ("field", "value", "refused"),
    [
        ("run.mlflow_model_name", 5, {"registry_model"}),
        ("run.mlflow_model_name", ["x"], {"registry_model"}),
        ("run.mlflow_model_version", "3", {"registry_version"}),
        ("run.mlflow_model_version", True, {"registry_version"}),
        ("run.mlflow_model_version", 10**400, {"registry_version"}),
        ("run.mlflow_model_version", -1, {"registry_version"}),
        ("run", "x", {"registry_model", "registry_version"}),
        ("inference_backend", 5, {"inference_backend", "backend_format"}),
        ("inference_backend.kind", ["x"], {"inference_backend"}),
        ("inference_backend.format", {"a": 1}, {"backend_format"}),
    ],
)
def test_recheck5_a_candidate_field_of_the_wrong_type_refuses_only_that_value(
    paths: FactoryPaths, field: str, value: object, refused: set[str]
) -> None:
    run = {"mlflow_model_name": "m", "mlflow_model_version": 3}
    backend = {"kind": "xgboost", "format": "ubjson"}
    over: dict[str, Any] = {
        "schema_version": "factory.candidate/v2",
        "run": run,
        "inference_backend": backend,
    }
    head, _, key = field.partition(".")
    if key:
        over[head] = {**over[head], key: value}
    else:
        over[head] = value
    digest, _ = candidate_doc_file(paths, **over)
    (item,) = screen_of_candidates(paths)["items"]
    assert item["candidate"] == digest and item["integrity"] == "verified" and item["case"] == "anomaly_demo"
    for name in ("registry_model", "registry_version", "inference_backend", "backend_format"):
        measure = item[name]
        if name in refused:
            assert state_of(measure) == ("refused", "unreadable", None), (name, measure)
            assert measure["note"] == "a stored value outside what the console shows"
        else:
            assert measure["state"] == "measured", (name, measure)


@pytest.mark.parametrize("backend", [{}, None])
def test_recheck5_a_v2_candidate_without_a_backend_is_not_said_to_be_legacy(
    paths: FactoryPaths, backend: object
) -> None:
    candidate_doc_file(paths, schema_version="factory.candidate/v2", inference_backend=backend)
    (item,) = screen_of_candidates(paths)["items"]
    for name in ("inference_backend", "backend_format"):
        assert state_of(item[name]) == ("not_measured", "not_recorded", None), item[name]


@pytest.mark.parametrize("run_id", [5, ["x"], {"a": 1}])
def test_recheck5_a_tracking_run_id_of_the_wrong_type_is_unusable_not_unrecorded(
    paths: FactoryPaths, run_id: object
) -> None:
    from mlops_factory.console.readmodels import evaluations

    digest, _ = candidate_doc_file(paths, run={"mlflow_run_id": run_id})
    answer = evaluations.candidate_dev_metrics(ReadModels(paths), digest)
    assert answer is not None and answer.dev_state == "run_id_unusable"
