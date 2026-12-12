"""U04-S8: batch (S03) stores list-typed outputs (`list[str]`, `list[float]`) without conversion.

The output schema is the recommendation schema of `interfaces/cases.py` (`items: list[str]`,
`scores: list[float]`, `fallback: str`). The predictor is a small test double (no model) whose
outputs a test sets per run; it reaches `run_batch` through a patched `run.load_predictor`, the
same way the S03 tests use `BatchToy`.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mlops_factory.batch import run as run_mod
from mlops_factory.batch.run import published_dir, run_batch
from mlops_factory.canonical import digest_file
from mlops_factory.interfaces.batch import BatchRequest, BatchResult
from mlops_factory.interfaces.cases import output_schema
from mlops_factory.interfaces.predictor import InvalidInput, PredictorInfo
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.loader import LoadedCandidate

REPO = Path(__file__).resolve().parents[2]
CASE = "recommendation_demo"
CAND = "sha256:" + "c3" * 32
BUNDLE = "sha256:" + "d4" * 32
ROW_ID = "row_id"


class ListToy:
    """Input {"x": float}; the output of each record is `outputs(x)` (set by the test)."""

    def __init__(self) -> None:
        self.outputs: Callable[[float], dict[str, Any]] = lambda x: {
            "items": [f"i{int(x)}"],
            "scores": [x],
            "fallback": "none",
        }
        self._info = PredictorInfo(
            case=CASE,
            candidate=CAND,
            model_id="list-toy",
            model_version=1,
            input_schema="sha256:" + "1" * 64,
            output_schema="sha256:" + "2" * 64,
            preprocess_version="list-toy-1",
            max_batch=16,
        )

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        errors = [
            {"index": i, "field": "x", "error": "must be a finite number"}
            for i, r in enumerate(records)
            if not isinstance(r.get("x"), float) or not math.isfinite(r["x"])
        ]
        if errors:
            raise InvalidInput(errors)
        return [{"x": float(r["x"])} for r in records]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [self.outputs(r["x"]) for r in self.validate(records)]

    def warmup(self) -> None:
        self.predict([{"x": 0.0}])


@dataclass
class Toy:
    root: Path
    paths: FactoryPaths
    predictor: ListToy

    def input(self, n: int, name: str) -> Path:
        table = pa.table({ROW_ID: [f"r{i:03d}" for i in range(n)], "x": [float(i) for i in range(n)]})
        path = self.root / "inputs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        return path

    def run(self, inp: Path, chunk_rows: int = 4) -> BatchResult:
        return run_batch(
            self.paths, BatchRequest(case=CASE, candidate=CAND, input_path=inp, chunk_rows=chunk_rows)
        )

    def last_error(self, key: str) -> str:
        import sqlite3

        with sqlite3.connect(self.paths.control_db) as conn:
            (err,) = conn.execute("SELECT last_error FROM batch_jobs WHERE job_key=?", (key,)).fetchone()
        return str(err)


@pytest.fixture()
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Toy]:
    root = tmp_path / "toy"
    shutil.copytree(REPO / "contracts" / "cases" / CASE, root / "contracts" / "cases" / CASE)
    bundle = root / "bundle"
    (bundle / "schema").mkdir(parents=True)
    (bundle / "schema" / "input.json").write_text(json.dumps({"fields": [{"name": "x", "dtype": "float"}]}))
    # exactly the recommendation output schema of interfaces/cases.py (list[str], list[float], str)
    (bundle / "schema" / "output.json").write_text(json.dumps(output_schema(CASE)))
    predictor = ListToy()

    def fake_load(paths: FactoryPaths, candidate: str, **kw: Any) -> LoadedCandidate:
        return LoadedCandidate(
            candidate=candidate,
            object_digest=BUNDLE,
            bundle_dir=bundle,
            manifest=None,  # type: ignore[arg-type]
            predictor=predictor,  # type: ignore[arg-type]
            warmed=True,
        )

    monkeypatch.setattr(run_mod, "load_predictor", fake_load)
    yield Toy(root, FactoryPaths(root), predictor)


def _bits(values: Sequence[float] | None) -> list[str] | None:
    return None if values is None else [struct.pack("<d", v).hex() for v in values]


def test_list_outputs_are_stored_without_conversion(toy: Toy) -> None:
    # every kind of list the contract allows: empty, long, unicode text, extreme but finite floats
    # (signed zero, subnormal, the largest double), numpy scalars (as the online app renders them),
    # and a null list (kept as null, like a null scalar; never turned into [])
    expected: dict[int, dict[str, Any]] = {
        0: {"items": [], "scores": [], "fallback": "no_usable_history"},
        1: {"items": ["85123A", "22423", "POST"], "scores": [3.5, 3.5, -0.0], "fallback": "none"},
        2: {"items": ["é☃", "a b", ""], "scores": [5e-324, -1.7976931348623157e308, 0.1], "fallback": "none"},
        3: {
            "items": [f"s{j}" for j in range(50)],
            "scores": [1.0 / (j + 1) for j in range(50)],
            "fallback": "none",
        },
        4: {"items": None, "scores": None, "fallback": "unknown_customer"},
    }

    def outputs(x: float) -> dict[str, Any]:
        i = int(x) % 6
        if i == 5:  # numpy element scalars are unwrapped, not converted
            return {
                "items": [np.str_("x1"), np.str_("x2")],
                "scores": [np.float64(0.75), np.float64(0.25)],
                "fallback": np.str_("none"),
            }
        return {k: (list(v) if isinstance(v, list) else v) for k, v in expected[i].items()}

    toy.predictor.outputs = outputs
    res = toy.run(toy.input(12, "lists.parquet"), chunk_rows=5)
    assert res.state == "completed" and res.failed_rows == 0 and res.output_manifest is not None
    table = pq.read_table(res.output_manifest.parent / "output.parquet")
    assert table.schema.field("items").type == pa.list_(pa.string())
    assert table.schema.field("scores").type == pa.list_(pa.float64())
    assert table.schema.field("fallback").type == pa.string()
    rows = table.to_pylist()
    assert [r[ROW_ID] for r in rows] == [f"r{i:03d}" for i in range(12)]
    for i, row in enumerate(rows):
        want: dict[str, Any] = (
            {"items": ["x1", "x2"], "scores": [0.75, 0.25], "fallback": "none"}
            if i % 6 == 5
            else expected[i % 6]
        )
        assert row["items"] == want["items"] and row["fallback"] == want["fallback"], i
        # floats bit for bit (-0.0 stays -0.0, the subnormal stays subnormal)
        assert _bits(row["scores"]) == _bits(want["scores"]), i
    assert rows[0]["items"] == [] and rows[4]["items"] is None  # empty and null stay distinct
    manifest = json.loads(res.output_manifest.read_text())
    assert (manifest["rows"], manifest["scored_rows"]) == (12, 12)
    assert manifest["output_columns"] == [ROW_ID, "items", "scores", "fallback"]
    assert manifest["output_digest"] == digest_file(res.output_manifest.parent / "output.parquet")


def test_wrong_list_elements_fail_the_chunk(toy: Toy) -> None:
    good: dict[str, Any] = {"items": ["a", "b"], "scores": [0.5, 0.25], "fallback": "none"}
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("tuple-not-list", {"items": ("a", "b")}, "invalid_prediction:items"),
        ("string-not-list", {"items": "ab"}, "invalid_prediction:items"),
        ("array-not-list", {"scores": np.array([0.5, 0.25])}, "invalid_prediction:scores"),
        ("int-in-str-list", {"items": ["a", 7]}, "invalid_prediction:items"),
        ("none-in-str-list", {"items": ["a", None]}, "invalid_prediction:items"),
        ("nested-list", {"items": [["a"], "b"]}, "invalid_prediction:items"),
        ("int-in-float-list", {"scores": [0.5, 1]}, "invalid_prediction:scores"),
        ("bool-in-float-list", {"scores": [0.5, True]}, "invalid_prediction:scores"),
        ("str-in-float-list", {"scores": [0.5, "0.25"]}, "invalid_prediction:scores"),
        ("nan-in-float-list", {"scores": [0.5, float("nan")]}, "invalid_prediction:scores"),
        ("inf-in-float-list", {"scores": [float("inf"), 0.5]}, "invalid_prediction:scores"),
        ("none-in-float-list", {"scores": [None, 0.5]}, "invalid_prediction:scores"),
        ("scalar-for-list", {"scores": 0.5}, "invalid_prediction:scores"),
        ("list-for-scalar", {"fallback": ["none"]}, "invalid_prediction:fallback"),
    ]
    bad_row = 6  # only one record of the second chunk is wrong: the job still fails
    for i, (name, change, code) in enumerate(cases):

        def outputs(x: float, c: dict[str, Any] = change) -> dict[str, Any]:
            return {**good, **c} if int(x) == bad_row else dict(good)

        toy.predictor.outputs = outputs
        inp = toy.input(8 + i, f"{name}.parquet")  # another input per case: another job
        res = toy.run(inp, chunk_rows=4)
        assert res.state == "failed" and res.output_manifest is None, name
        assert toy.last_error(res.job_key) == code, name
        assert not published_dir(toy.paths, res.job_key).exists(), name
    assert not [p for p in toy.paths.reports.rglob("*.parquet") if ".staging" not in str(p)]

    # control: the same outputs without the wrong element are stored as they are
    toy.predictor.outputs = lambda x: dict(good)
    ok = toy.run(toy.input(8, "control.parquet"))
    assert ok.state == "completed" and ok.output_manifest is not None
    out = pq.read_table(ok.output_manifest.parent / "output.parquet").drop_columns([ROW_ID]).to_pylist()
    assert out == [good] * 8


def test_list_values_must_be_plain_lists(toy: Toy) -> None:
    """Review 2: arrays are never unwrapped at the list level (also a 0-d object array wrapping a
    list), and a null list follows the S03 scalar rule exactly: None is stored as null."""
    good: dict[str, Any] = {"items": ["a", "b"], "scores": [0.5, 0.25], "fallback": "none"}
    wrapped_list = np.empty((), dtype=object)
    wrapped_list[()] = [0.5, 0.25]
    wrapped_items = np.empty((), dtype=object)
    wrapped_items[()] = ["a", "b"]
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("0d-array-wrapping-float-list", {"scores": wrapped_list}, "invalid_prediction:scores"),
        ("0d-array-wrapping-str-list", {"items": wrapped_items}, "invalid_prediction:items"),
        ("0d-array-wrapping-none", {"items": np.array(None, dtype=object)}, "invalid_prediction:items"),
        ("element-wrapping-list", {"scores": [wrapped_list]}, "invalid_prediction:scores"),
        ("element-0d-none", {"items": ["a", np.array(None, dtype=object)]}, "invalid_prediction:items"),
    ]
    for i, (name, change, code) in enumerate(cases):

        def outputs(x: float, c: dict[str, Any] = change) -> dict[str, Any]:
            return {**good, **c}

        toy.predictor.outputs = outputs
        res = toy.run(toy.input(4 + i, f"{name}.parquet"))
        assert res.state == "failed" and res.output_manifest is None, name
        assert toy.last_error(res.job_key) == code, name

    # null lists and a null scalar in one output: all stored as null (the S03 rule), never []
    toy.predictor.outputs = lambda x: {"items": None, "scores": None, "fallback": None}
    ok = toy.run(toy.input(3, "nulls.parquet"))
    assert ok.state == "completed" and ok.output_manifest is not None
    rows = pq.read_table(ok.output_manifest.parent / "output.parquet").drop_columns([ROW_ID]).to_pylist()
    assert rows == [{"items": None, "scores": None, "fallback": None}] * 3
    # numpy element scalars are unwrapped like numpy scalars are (S03), arrays as values are not
    toy.predictor.outputs = lambda x: {
        "items": [np.str_("a"), "b"],
        "scores": [np.float64(0.5), np.array(0.25)],
        "fallback": np.str_("none"),
    }
    unwrapped = toy.run(toy.input(2, "scalars.parquet"))
    assert unwrapped.state == "completed" and unwrapped.output_manifest is not None
    rows = (
        pq.read_table(unwrapped.output_manifest.parent / "output.parquet").drop_columns([ROW_ID]).to_pylist()
    )
    assert rows == [{"items": ["a", "b"], "scores": [0.5, 0.25], "fallback": "none"}] * 2
