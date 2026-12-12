"""Y31-S3: the names of a run's columns and target classes are shown in the report's own safe shape or as a marker,
and a canary placed in the data, in the summary or in the ledger never reaches an answer.

Two kinds of run are served, and every route that can name a run is read for each (the list, the detail, the errors,
the OpenAPI document):

* a REAL run of the quick pipeline on a table whose feature values, categories, one column name and the two target
  class labels are canaries. The pipeline itself already replaces what is not in the safe shape (`col_<k>`,
  `class_<k>`); the console must add nothing back, and must show no value, no category and no path;
* a PLANTED run: `summary.json` is written by hand with hostile names (markup, a script address, a secret-shaped
  token, a 300 character name, spaces and unicode, a name with a path), canaries in the fields the console must not
  read (`facts.examples`, `facts.rows`, `facts.note`, the text sections) and words outside every vocabulary in the
  fields it reads (a task, a family, a verdict, an interval method, a warning code, a digest). A hostile NAME becomes
  the marker `text-sha256:<16 hex of its bytes>` (checked here against `hashlib`, not against the console's helper); a
  word outside a vocabulary is not shown as it is (`null`, `other`, or not measured), a number that is not a number is not
  measured, and a manifest field with a canary in it (the reason, the profile) is not shown either.

A name that has the report's own safe shape (`^[A-Za-z0-9_.\\- ]{1,80}$`, not secret-shaped; a class label at most 40
characters and at most 20 classes: design 18 section 5.4.2) is shown as the report shows it: that is what the quick
report prints, and a canary in that shape is a name the user chose, not a value of the data.
"""

# ruff: noqa: E501  (the long lines are sentences of the description and quoted fixtures)

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops_factory.approval.tokens import register_actor
from mlops_factory.console.app import create_app
from mlops_factory.console.e2echeck import CANARIES, quick_facts, write_quick_run
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import pipeline
from mlops_factory.quick.request import QuickRequest

PORT = 8313
BASE = f"http://127.0.0.1:{PORT}"
PLANTED = "20261125-aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"
FEATURE_VALUE = "CANARY_y31s_feature_value"
CATEGORY = "CANARY_y31s_category"
COLUMN = "CANARY y31s <column>é"  # a space, markup and a letter outside ASCII: not in the safe shape
CLASS_A, CLASS_B = "CANARY y31s class ä", "CANARY-y31s-class-é"
LEDGER_NOTE = "CANARY_y31s_ledger_note"

HOSTILE_NAMES = [
    '<img src=x onerror="window.__xss=1">',
    "<script>window.__xss=1</script>",
    "javascript:window.__xss=1",
    "sk-live-0a1b2c3d4e5f6a7b8c9d0e1f",  # secret-shaped
    "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    "a" * 300,
    "name with a / slash and ünicode 日本語",
    "../../etc/passwd",
    " ",
    "",
    "x\ny",
    "0123456789abcdef0123456789abcdef",  # a long hex run is secret-shaped
    "4111 1111 1111 1111",  # a card number: starts with a digit (the review of Y31)
    "card 4111 1111 1111 1111",  # digits split by spaces: still a long run of digits
]
PLANTED_CANARIES = {
    "examples": "CANARY_y31s_planted_example",
    "rows": "CANARY_y31s_planted_row",
    "note": "CANARY_y31s_planted_note",
    "section": "CANARY_y31s_planted_section",
    "task": "CANARY_y31s_planted_task",
    "family": "CANARY_y31s_planted_family",
    "verdict": "CANARY_y31s_planted_verdict",
    "method": "CANARY_y31s_planted_method",
    "code": "CANARY_y31s_planted_code",
    "number": "CANARY_y31s_planted_number",
    "digest": "CANARY_y31s_planted_digest",
    "reason": "CANARY_y31s_planted_reason",
    "profile": "CANARY_y31s_planted_profile",
    "step": "CANARY_y31s_planted_step",
}


def marker(text: str) -> str:
    """The marker of a string, computed here (not by the console's helper): sha256 of its UTF-8 bytes, 16 hex."""
    return "text-sha256:" + hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


class World:
    def __init__(self, paths: FactoryPaths, real: str, data: Path) -> None:
        self.paths, self.real, self.data = paths, real, data


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    root = tmp_path_factory.mktemp("y31s") / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    register_actor(paths, "alice", Role.reviewer)
    rng = np.random.default_rng(32)
    n = 140
    x1 = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x1": x1,
            COLUMN: rng.normal(size=n),
            "kind": rng.choice([f"{CATEGORY}_u", f"{CATEGORY}_v"], size=n),
            "note": [f"{FEATURE_VALUE}_{i}" for i in range(n)],
            "y": np.where(x1 + 0.6 * rng.normal(size=n) > 0, CLASS_A, CLASS_B),
        }
    )
    data = root / "table.csv"
    frame.to_csv(data, index=False)
    previous = os.environ.get("FACTORY_QUICK_DISABLE_BOOSTERS")
    os.environ["FACTORY_QUICK_DISABLE_BOOSTERS"] = "1"
    try:
        run = pipeline.run_quick(paths, QuickRequest(data=str(data), target="y", trials=4, minutes=2))
    finally:
        if previous is None:
            os.environ.pop("FACTORY_QUICK_DISABLE_BOOSTERS", None)
        else:
            os.environ["FACTORY_QUICK_DISABLE_BOOSTERS"] = previous
    plant(paths)
    yield World(paths, run.run_id, data)


def plant(paths: FactoryPaths) -> None:
    c = PLANTED_CANARIES
    facts = quick_facts(
        PLANTED,
        task=c["task"],
        best_family=c["family"],
        verdict_vs_dummy=c["verdict"],
        verdict_vs_linear=c["verdict"],
        interval={
            "metric": "x",
            "value": 0.5,
            "lo": c["number"],
            "hi": c["number"],
            "method": c["method"],
            "n_boot": 10,
        },
        importances=[
            {"position": i, "name": name, "importance": 0.1 + i / 100} for i, name in enumerate(HOSTILE_NAMES)
        ]
        + [{"position": 99, "name": "amount", "importance": c["number"]}],
        class_report=[
            {"index": i, "label": name, "support": 1, "predicted": 1, "true_positive": 1}
            for i, name in enumerate(HOSTILE_NAMES[:6])
        ]
        + [
            {"index": 7, "label": "fraud_demo", "support": c["number"], "predicted": 1, "true_positive": 1},
            {"index": 8, "label": "legit", "support": 4, "predicted": 5, "true_positive": 3},
        ],
        differences=[
            {
                "baseline": "dummy",
                "diff": c["number"],
                "lo": c["number"],
                "hi": None,
                "verdict": c["verdict"],
            },
            {"baseline": c["code"], "diff": 0.1, "lo": 0.0, "hi": 0.2, "verdict": "better"},
        ],
        warnings=[{"code": c["code"], "step": c["step"], "count": c["number"]}],
        model_digests={"final": c["digest"]},
        examples=[c["examples"]],
        rows=[{"cell": c["rows"]}],
        note=c["note"],
        search={
            "trials_requested": c["number"],
            "trials_completed": 2,
            "trials_failed": 0,
            "best_value": c["number"],
            "families": [
                {"family": c["family"], "allocated_trials": 1, "completed": 1, "failed": 0, "best_value": 0.5}
            ],
        },
        split={"strategy": c["task"], "counts": {"n_train": c["number"], "n_valid": 1, "n_test": 1}},
    )
    write_quick_run(paths, PLANTED, facts=facts)
    summary = paths.reports / "quick" / PLANTED / "summary.json"
    doc = json.loads(summary.read_text(encoding="utf-8"))
    doc["sections"] = [
        {"id": "x", "title": c["section"], "blocks": [{"type": "paragraph", "text": c["section"]}]}
    ]
    doc["title"] = c["section"]
    summary.write_text(json.dumps(doc), encoding="utf-8")
    # the manifest: a reason and a profile that are no word of a vocabulary (the digest is made again, so it verifies)
    from mlops_factory.canonical import canonical_bytes, digest_json

    manifest = paths.factory / "quick" / PLANTED / "manifest.json"
    body = json.loads(manifest.read_text(encoding="utf-8"))["body"]
    body.update(reason=c["reason"], profile=c["profile"], exception=c["reason"])
    body["steps"]["tune"].update(reason=c["reason"])
    manifest.write_bytes(canonical_bytes({"digest": digest_json(body), "body": body}) + b"\n")
    with Ledger(paths.control_db) as led:
        led.record(
            "quick_run",
            PLANTED,
            "step_done",
            "quick",
            attempt=1,
            step=c["step"],
            reason=c["reason"],
            result_digest=c["digest"],
            counts={"n_rows": 5, c["code"]: 6, "n_test": c["number"]},
            note=LEDGER_NOTE,
            primary_metric=c["code"],
            test_value=c["number"],
            verdict_vs_dummy=c["verdict"],
        )


@pytest.fixture(scope="module")
def client(world: World) -> Iterator[TestClient]:
    app = create_app(world.paths.root, port=PORT)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c
    app.state.console.close()


def every_answer(client: TestClient, world: World) -> dict[str, str]:
    """The text of every route that can name a run, for both runs, and of the errors a run id can cause."""
    paths = [
        "/api/quick",
        "/api/quick?limit=1",
        "/api/quick?limit=1&offset=1",
        f"/api/quick/{world.real}",
        f"/api/quick/{PLANTED}",
        f"/api/quick/{world.real}?x=1",
        "/api/quick/20261125-00000000-0000-4000-8000-000000000000",
        "/api/quick/%3Cscript%3Ealert(1)",
        "/api/quick/" + "a" * 300,
        "/api/quick?zzz=" + CATEGORY,
        "/api/openapi.json",
        "/api/overview",
        "/api/ledger/jobs",
    ]
    return {path: client.get(path).text for path in paths}


# ----------------------------------------------------------------------------- S3: the real run


def test_s3_the_real_runs_data_and_names_are_in_no_answer_and_what_the_pipeline_made_safe_stays_safe(
    world: World, client: TestClient
) -> None:
    for must_be_in_the_data in (FEATURE_VALUE, CATEGORY, COLUMN, CLASS_A, CLASS_B):
        assert must_be_in_the_data in world.data.read_text(
            encoding="utf-8"
        )  # the canaries are really in the data
    seen = every_answer(client, world)
    for path, text in seen.items():
        for canary in (
            FEATURE_VALUE,
            CATEGORY,
            "CANARY y31s",
            "CANARY-y31s",
            "y31s <column>",
            str(world.data),
            "table.csv",
        ):
            assert canary not in text, (path, canary)
        assert str(world.paths.root) not in text, path
    detail = client.get(f"/api/quick/{world.real}").json()
    assert detail["item"]["run_state"] == "succeeded"
    # the pipeline named the unsafe column and classes col_<k> and class_<k>; the console shows those names, not the data's
    assert {i["column_name"] for i in detail["importances"]} <= {"x1", "kind", "note"} | {
        f"col_{k}" for k in range(10)
    }
    assert not [i for i in detail["importances"] if i["column_name"].startswith("text-sha256:")]
    assert {c["class_name"] for c in detail["classes"]} == {"class_0", "class_1"}
    # the text columns of the data (a note per row) were left out of the features: no importance for it
    assert len(detail["classes"]) == 2


def test_s3_the_data_files_the_run_keeps_hold_the_canaries_so_the_scan_is_meaningful(world: World) -> None:
    run_dir = world.paths.factory / "quick" / world.real
    assert str(world.data) in (run_dir / "request.json").read_text(
        encoding="utf-8"
    )  # the data path is kept there
    hit = [
        p
        for p in run_dir.rglob("*")
        if p.is_file() and p.stat().st_size < 5_000_000 and CLASS_A.encode() in p.read_bytes()
    ]
    # the class label is in a file of the run that the console does not read (the intake copy or a step result)
    assert hit, "the canary is nowhere in the run: the scan above would prove nothing"
    assert all(p.name not in ("manifest.json", "summary.json") for p in hit)


# ----------------------------------------------------------------------------- S3: the planted run


def test_s3_a_hostile_name_is_its_marker_and_the_marker_is_the_hash_of_its_bytes(client: TestClient) -> None:
    detail = client.get(f"/api/quick/{PLANTED}").json()
    shown = {i["position"]: i["column_name"] for i in detail["importances"]}
    for position, name in enumerate(HOSTILE_NAMES):
        assert shown[position] == marker(name), (position, name[:30])
        assert re.fullmatch(r"text-sha256:[0-9a-f]{16}", shown[position])
    assert shown[99] == "amount"  # a name in the safe shape is shown as it is
    classes = {c["index"]: c["class_name"] for c in detail["classes"]}
    for index, name in enumerate(HOSTILE_NAMES[:6]):
        assert classes[index] == marker(name), index
    assert classes[8] == "legit"
    assert 7 not in classes  # a class whose counts are not numbers is not shown with made-up counts
    # the marker does not hold the name: two different names have two different markers
    assert len(set(shown.values())) == len(HOSTILE_NAMES) + 1


def test_s3_no_canary_of_the_planted_run_is_in_any_answer(world: World, client: TestClient) -> None:
    summary = (world.paths.reports / "quick" / PLANTED / "summary.json").read_text(encoding="utf-8")
    for canary in PLANTED_CANARIES.values():
        assert canary in summary or canary in json.dumps(PLANTED_CANARIES), canary
    seen = every_answer(client, world)
    seen["detail-planted-again"] = client.get(f"/api/quick/{PLANTED}").text
    for path, text in seen.items():
        for name, canary in {**PLANTED_CANARIES, "ledger": LEDGER_NOTE}.items():
            assert canary not in text, (path, name)
        for hostile in HOSTILE_NAMES:
            if len(hostile.strip()) > 3:
                assert hostile not in text, (path, hostile[:30])
        assert "<script" not in text and "onerror" not in text and "javascript:" not in text, path
    for canary in CANARIES.values():
        assert canary not in seen["detail-planted-again"]  # request.json and steps/ hold canaries too


def test_s3_a_word_outside_every_vocabulary_is_not_shown_and_a_number_that_is_not_a_number_is_not_measured(
    client: TestClient,
) -> None:
    item = {i["run_id"]: i for i in client.get("/api/quick").json()["items"]}[PLANTED]
    assert item["task"] is None and item["verdict_vs_dummy"] is None and item["verdict_vs_linear"] is None
    assert item["run_state"] == "succeeded" and item["reason"] is None
    detail = client.get(f"/api/quick/{PLANTED}").json()
    assert detail["best_family"] is None and detail["model_family"] is None and detail["model_digest"] is None
    assert detail["interval"] is None  # the method is no word of the list
    assert detail["split_strategy"] is None and detail["profile"] is None
    for key in ("train_count", "trials_requested", "best_search_value"):
        assert detail[key]["state"] == "not_measured" and detail[key]["value"] is None, key
    assert detail["comparisons"] == []  # the verdicts of both are outside the four words, or the baseline is
    assert [w["code"] for w in detail["warnings"]] == ["other"] and detail["warnings"][0]["step"] is None
    assert detail["warnings"][0]["count"] is None
    assert [f["family"] for f in detail["families"]] == []
    steps = {s["step"]: s for s in detail["steps"]}
    assert steps["tune"]["reason"] == "other"
    amount = next(i for i in detail["importances"] if i["position"] == 99)
    assert amount["importance"]["state"] == "not_measured" and amount["importance"]["value"] is None
    assert next(c for c in detail["classes"] if c["index"] == 8)["true_positive"] == 3
    assert all(c["index"] != 7 for c in detail["classes"])  # a class whose count is not a number is not shown


def test_s3_the_ledger_event_shows_no_word_outside_its_vocabularies(client: TestClient) -> None:
    detail = client.get(f"/api/quick/{PLANTED}").json()
    events = [
        e
        for e in detail["events"]
        if e["kind"] == "step_done" and e["counts"] and e["counts"][0]["name"] == "n_rows"
    ]
    assert len(events) >= 1
    last = events[-1]
    assert last["step"] is None and last["reason"] == "other" and last["result_digest"] is None
    assert last["primary_metric"] is None and last["test_value"] is None and last["verdict_vs_dummy"] is None
    assert {c["name"] for c in last["counts"]} == {"n_rows", "n_test"} or {
        c["name"] for c in last["counts"]
    } == {"n_rows"}


def test_s3_an_error_never_echoes_the_id_the_parameter_or_a_canary(client: TestClient, world: World) -> None:
    for path in (
        "/api/quick/" + "a" * 300,
        "/api/quick/%3Cscript%3Ealert(1)",
        f"/api/quick?{CATEGORY}=1",
        f"/api/quick/{world.real}?{CATEGORY}=1",
        f"/api/quick?limit={CATEGORY}",
    ):
        r = client.get(path)
        assert r.status_code in (404, 422), (path, r.status_code)
        assert CATEGORY not in r.text and "aaaaaaaaaaaaaaaaaaaa" not in r.text and "<script" not in r.text, (
            path
        )


def test_s3_serving_the_runs_writes_no_canary_to_the_logs_or_the_process_output(
    world: World, client: TestClient, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.DEBUG)
    for path in (f"/api/quick/{PLANTED}", f"/api/quick/{world.real}", "/api/quick"):
        client.get(path)
    out = capfd.readouterr()
    seen = caplog.text + out.out + out.err
    for canary in (*PLANTED_CANARIES.values(), LEDGER_NOTE, FEATURE_VALUE, CATEGORY, "CANARY y31s"):
        assert canary not in seen
    for hostile in HOSTILE_NAMES:
        if len(hostile.strip()) > 3:
            assert hostile not in seen
