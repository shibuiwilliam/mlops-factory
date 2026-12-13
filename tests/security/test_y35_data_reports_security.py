"""Y35-S1 (security): the Data & Reports answers carry no row, value, label, free text or secret, and nothing of the
operator area or of a data body, whatever the manifests, the cards and the ledger hold (design 17 sections 5 and
8.5, ADR-0077).

A project is made in which a canary stands in every place a person, an agent or an external source can write: the
data bodies, the operator area, the case-run logs, every free field of a manifest (also the fields the contract
types as identifiers), file names, the whole text of the cards (title, headings, table cells, the lines near the
candidate line) and the names of local card files, and every column of the ledger the case runs are made of. The
canaries are of several shapes (a sentence, a card number, a phone number, an address with a token, a name in the
shape of an identifier), so that a filter by shape would not pass the test.

Checked: no canary in any answer of the three routes (every page), in a refusal, in the logs or in the process
output; no absolute path; the operator area cannot be reached through a symbolic link or a second name of a file;
no file of the project is changed. The real server is also run as a process over the same project.
"""

# ruff: noqa: E501  (the long lines are sentences of the description and fixtures)

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from mlops_factory.approval.tokens import register_actor
from mlops_factory.console.app import create_app
from mlops_factory.console.webcheck import offline_env
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
PORT = 8357
BASE = f"http://127.0.0.1:{PORT}"
D = "sha256:" + "ab" * 32
NOW = "2026-11-20T01:02:03Z"
ROUTES = ("/api/data/manifests", "/api/data/cards", "/api/data/runs")
# shapes a person, an agent or a source could write; none may leave
CANARIES: dict[str, str] = {
    "sms": "CANARY-SMS win a free prize reply STOP",
    "card": "4111111111111111",
    "phone": "090-1234-5678",
    "url": "https://canary.example/path?token=CANARYTOKEN123",
    "name": "canary-customer-taro",
    "ident": "canary_label_spam",
    "secret": "sk-live-CANARY0a1b2c3d4e5f",
    "japanese": "カナリア顧客の本文",
}
OPERATOR_SECRET = "CANARY-OPERATOR-ACCEPTANCE-ROW"
BODY_SECRET = "CANARY-DATA-BODY-ROW"
LOG_SECRET = "CANARY-RUN-LOG-OUTPUT"
OPERATOR_DIGEST = "sha256:" + hashlib.sha256(OPERATOR_SECRET.encode()).hexdigest()
ALL_CANARIES = (
    *CANARIES.values(),
    OPERATOR_SECRET,
    BODY_SECRET,
    LOG_SECRET,
    "CANARY",
    "canary",
    OPERATOR_DIGEST,
    OPERATOR_DIGEST[7:],
)


def raw(paths: FactoryPaths, sql: str, *args: Any) -> None:
    conn = sqlite3.connect(paths.control_db)
    try:
        conn.execute("PRAGMA ignore_check_constraints=1")
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def plant(root: Path) -> FactoryPaths:
    root.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    register_actor(paths, "alice", Role.reviewer)

    def write(rel: str, text: str) -> Path:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    # data bodies, the operator area and a run log
    write(".factory/data/raw/ai4i2020/ai4i2020.csv", f"id,text\n1,{BODY_SECRET}\n")
    write(".factory/data/splits/anomaly_demo/train.csv", BODY_SECRET)
    secret_file = write(".factory/operator/acceptance/anomaly_demo/acceptance.csv", OPERATOR_SECRET)
    operator_manifest = write(
        ".factory/operator/acceptance/anomaly_demo/pending.manifest.json",
        json.dumps(
            {
                "schema_version": "factory.manifest.data/v1",
                "asset_id": "ai4i2020",
                "notes": [OPERATOR_SECRET],
                "files": [{"path": "a", "digest": OPERATOR_DIGEST, "bytes": 1}],
            }
        ),
    )
    write(".factory/reports/case-runs/anomaly/anomaly-demo-0.log", LOG_SECRET)
    write(
        ".factory/reports/eda/anomaly/profile.json", json.dumps({"sections": {"train": {"x": BODY_SECRET}}})
    )

    # manifests: a canary in every free field, in every file name and in the identifiers
    c = CANARIES
    hostile = {
        "schema_version": "factory.manifest.data/v1",
        "asset_id": c["ident"],
        "kind": c["name"],
        "case": c["name"],
        "source": {
            "url": c["url"],
            "license": c["sms"],
            "publisher": c["japanese"],
            "retrieved_at": c["phone"],
            "generator": c["secret"],
        },
        "files": [
            {"path": f"data/raw/{c['name']}/{c['card']}.csv", "digest": D, "bytes": 3},
            {"path": f"operator/acceptance/{c['name']}.csv", "digest": OPERATOR_DIGEST, "bytes": 31},
            {"path": c["sms"], "digest": c["secret"], "bytes": c["card"]},
        ],
        "columns": [{"name": c["name"], "dtype": c["sms"]}],
        "row_id": c["ident"],
        "row_count": c["card"],
        "split_counts": {c["name"]: 3, c["sms"]: c["phone"], "train": 4},
        "time_semantics": {"available_at_rule": c["sms"]},
        "transforms": [{"name": c["ident"], "version": c["sms"]}],
        "exclusions": [{"reason": c["ident"], "count": 1, "detail": c["sms"]}],
        "parents": [c["secret"]],
        "created_at": c["sms"],
        "notes": list(c.values()),
        c["name"]: c["sms"],
    }
    manifests = ".factory/data/manifests"
    write(f"{manifests}/ai4i2020.manifest.json", json.dumps(hostile))
    write(f"{manifests}/{c['name']}.manifest.json", json.dumps(hostile))
    write(f"{manifests}/{c['phone']}.manifest.json", f"not json {c['sms']}")
    write(
        f"{manifests}/{c['card']}.manifest.json",
        json.dumps({"schema_version": c["sms"], "asset_id": c["ident"]}),
    )
    (root / manifests / "linked.manifest.json").symlink_to(operator_manifest)
    os.link(operator_manifest, root / manifests / "second-name.manifest.json")
    (root / manifests / "body.manifest.json").symlink_to(secret_file)

    # cards: free text everywhere, a candidate line with text around it, names of local files
    body = (
        f"# Model Card: anomaly / `{c['ident']}`\n\n> {c['sms']}\n\n## Identity\n\n| item | value |\n|---|---|\n"
        f"| candidate | `{D}` |\n| candidate | {c['sms']} |\n| case / model | {c['name']} / {c['phone']} |\n\n"
        f"## {c['japanese']}\n### {c['sms']}\n## Facts from the files\n- **{c['name']}**: {c['card']}\n{c['url']}\n{c['secret']}\n"
    )
    write("docs/user/cards/data/anomaly_demo.md", body)
    write("docs/user/cards/data/fraud_demo.md", f"# {c['sms']}\n")
    write("docs/dev/report/cards/anomaly_demo/model-card.md", body)
    write(
        "docs/dev/report/cards/anomaly_demo/data-card.md",
        f"# Data Card: anomaly {c['sms']}\n## Identity {c['name']}\n",
    )
    write(f".factory/reports/model-cards/anomaly_demo/{c['name']}-{'a' * 16}.md", body)
    write(f".factory/reports/model-cards/anomaly_demo/iforest-{'b' * 16}.md", body)
    write(f".factory/reports/model-cards/anomaly_demo/{c['sms']}.txt", body)
    write(f".factory/reports/model-cards/{c['name']}/iforest-{'c' * 16}.md", body)
    (root / "docs/user/cards/data/vision_demo.md").symlink_to(secret_file)
    os.link(secret_file, root / "docs/user/cards/data/nlp_demo.md")

    # the ledger: every column the case runs are made of, and columns they are not made of
    def job(key: str, state: str, **over: Any) -> None:
        row: dict[str, Any] = {
            "job_id": f"job-{hashlib.sha256((key + state).encode()).hexdigest()[:16]}",
            "operation": "report.case_step",
            "state": state,
            "idempotency_key": key,
            "payload_json": json.dumps({"note": c["sms"]}),
            "payload_digest": c["secret"],
            "failure_class": None,
            "exit_code": 0,
            "result_json": None,
            "job_token": c["secret"],
            "external_run_id": c["name"],
            "case_id": c["name"],
            "request_id": c["phone"],
            "created_at": NOW,
            "updated_at": NOW,
        }
        row.update(over)
        raw(paths, f"INSERT INTO jobs({','.join(row)}) VALUES ({','.join('?' for _ in row)})", *row.values())

    job(
        "final:anomaly:lite:setup#1",
        "succeeded",
        result_json=json.dumps(
            {
                "waiting_human": c["sms"],
                "error": c["secret"],
                "output_digest": c["url"],
                "duration_seconds": c["card"],
                "peak_rss_mib": c["phone"],
                c["name"]: c["sms"],
            }
        ),
        exit_code=c["card"],
        updated_at=c["sms"],
    )
    job("final:anomaly:lite:doctor#1", "cancelled", failure_class=c["sms"], result_json=c["sms"])
    job("final:fraud:lite:setup#1", c["name"])
    job(f"{c['name']}:anomaly:lite:setup#1", "failed")
    job(f"final:{c['name']}:{c['ident']}:{c['phone']}#1", "failed")
    job(c["sms"], "failed", updated_at=c["secret"])
    for entity_id, kind in (
        ("final:fraud:lite:doctor", "waiting_human"),
        (c["sms"], "approved"),
        ("final:nlp:lite:setup", c["sms"]),
        (f"final:{c['name']}:x:y", "approved"),
    ):
        raw(
            paths,
            "INSERT INTO events(ts, entity, entity_id, kind, actor, from_state, to_state, detail_json, prev_hash, hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
            c["phone"],
            "case_step",
            entity_id,
            kind,
            c["name"],
            c["sms"],
            c["secret"],
            json.dumps({"note": c["sms"], "reason": c["japanese"], "role": c["name"]}),
            c["card"],
            c["url"],
        )
    return paths


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> FactoryPaths:
    return plant(tmp_path_factory.mktemp("y35sec").resolve() / "proj")


@pytest.fixture(scope="module")
def client(world: FactoryPaths) -> Iterator[TestClient]:
    app = create_app(world.root, port=PORT, default_static=False)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c
    app.state.console.close()


def requests() -> list[str]:
    pages = [f"/api/data/manifests?limit=1&offset={n}" for n in range(10)]
    pages += ["/api/data/manifests", "/api/data/manifests?offset=5000", "/api/data/cards", "/api/data/runs"]
    pages += [f"{route}?project=anomaly_demo&model=iforest" for route in ROUTES]
    return pages


def leaks(text: str) -> list[str]:
    """The canaries a text holds, as written and as JSON escapes them."""
    return [c for c in ALL_CANARIES if c in text or json.dumps(c)[1:-1] in text]


def decoded(body: str) -> str:
    return json.dumps(json.loads(body), ensure_ascii=False)


def tree(root: Path) -> dict[str, tuple[int, int]]:
    out = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel.endswith((".sqlite-shm", ".sqlite-wal")) or rel.startswith(".factory/runtime"):
            continue
        st = path.lstat()
        out[rel] = (st.st_size, st.st_mtime_ns if not path.is_dir() else 0)
    return out


def test_s1_the_scan_is_meaningful_the_canaries_are_in_the_files_that_are_read(world: FactoryPaths) -> None:
    read = "".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in [
            *(world.data / "manifests").glob("*.json"),
            *world.root.glob("docs/**/*.md"),
            *(world.reports / "model-cards").rglob("*.md"),
        ]
        if p.is_file()
    )
    for value in CANARIES.values():
        assert value in read or json.dumps(value)[1:-1] in read, value
    assert leaks(world.control_db.read_bytes().decode("utf-8", errors="replace"))


def test_s1_no_canary_no_operator_value_and_no_absolute_path_is_in_any_answer_or_log(
    world: FactoryPaths,
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    before = tree(world.root)
    answered = 0
    with caplog.at_level(logging.DEBUG):
        for url in requests():
            answer = client.get(url)
            assert answer.status_code == 200, (url, answer.status_code, answer.text[:300])
            answered += 1
            for text in (answer.text, decoded(answer.text), json.dumps(dict(answer.headers))):
                assert leaks(text) == [], (url, leaks(text))
                assert str(world.root) not in text and "/Users/" not in text and "/private/" not in text, url
                assert "operator/" not in text and "data/raw" not in text and "data/splits" not in text, url
    assert answered == len(requests())
    out = capfd.readouterr()
    for text in (caplog.text, out.out, out.err):
        assert leaks(text) == [], leaks(text)
    assert tree(world.root) == before


def test_s1_the_answers_really_read_the_planted_records(client: TestClient) -> None:
    """The scan above would pass on empty answers: these are not."""
    manifests = client.get("/api/data/manifests").json()
    assert manifests["total"]["value"] == 7
    states = [i["manifest_state"] for i in manifests["items"]]
    assert states.count("read") == 2 and states.count("refused") == 5
    problems = sorted(i["problem"] for i in manifests["items"] if i["problem"])
    assert problems == ["invalid_json", "linked_file", "not_a_manifest", "symlink_in_path", "symlink_in_path"]
    hostile = next(i for i in manifests["items"] if i["file_asset_id"] == "ai4i2020")
    assert hostile["publisher"].startswith("text-sha256:") and hostile["publisher_length"] == len(
        CANARIES["japanese"]
    )
    assert hostile["license_name"].startswith("text-sha256:") and hostile["source_url"].startswith(
        "text-sha256:"
    )
    assert {"kind", "case", "retrieved_at", "created_at", "row_count", "split_counts", "files"} <= set(
        hostile["invalid_fields"]
    )
    assert hostile["note_count"] == len(CANARIES) and hostile["operator_file_count"] == 1
    cards = client.get("/api/data/cards").json()
    present = [c for c in cards["slots"] if c["card_state"] == "present"]
    assert len(present) == 4 and len(cards["local_cards"]) == 2
    refused = {(c["case"], c["problem"]) for c in cards["slots"] if c["card_state"] == "refused"}
    assert refused == {("vision_demo", "symlink_in_path"), ("nlp_demo", "linked_file")}
    assert any(c["candidate"] is None and c["candidate_line"] in ("none", "one", "several") for c in present)
    assert sum(c["other_heading_count"] or 0 for c in present) > 0
    assert cards["local_stores"][0]["unrecognised_count"] == 1
    runs = client.get("/api/data/runs").json()
    # one job and one event name no step (so how many records are of other labels or cases is not known)
    assert runs["store"] == "present" and runs["unattributed"]["value"] == 2 and runs["complete"] is False
    assert runs["unlisted"]["state"] == "not_measured" and runs["unlisted"]["value"] is None
    step = next(
        r
        for r in runs["items"]
        if (r["run_kind"], r["case"], r["profile"]) == ("case_run", "anomaly_demo", "lite")
    )["steps"][0]
    assert step["step_state"] == "done"
    assert set(step["invalid_fields"]) == {
        "exit_code",
        "updated_at",
        "duration_seconds",
        "peak_rss_mib",
        "output_digest",
    }


def test_s1_a_refusal_never_echoes_what_was_asked(client: TestClient) -> None:
    for url in (
        f"/api/data/manifests?project={CANARIES['name']}",
        f"/api/data/manifests?{CANARIES['ident']}=1",
        f"/api/data/runs?model={CANARIES['name']}",
        f"/api/data/cards?limit={CANARIES['card']}",
        f"/api/data/manifests?offset={CANARIES['sms']}",
        f"/api/data/{CANARIES['name']}",
    ):
        answer = client.get(url)
        assert answer.status_code in (404, 422), (url, answer.status_code)
        for value in (CANARIES["sms"], CANARIES["name"]):
            assert value not in answer.text, url


def test_s1_a_linked_directory_down_to_the_operator_area_shows_nothing_of_it(tmp_path: Path) -> None:
    paths = plant(tmp_path.resolve() / "p")
    manifests = paths.data / "manifests"
    manifests.rename(tmp_path / "old")
    manifests.symlink_to(paths.operator / "acceptance" / "anomaly_demo")
    cards = paths.root / "docs" / "user" / "cards" / "data"
    cards.rename(tmp_path / "cards")
    cards.symlink_to(paths.operator / "acceptance" / "anomaly_demo")
    local = paths.reports / "model-cards" / "anomaly_demo"
    local.rename(tmp_path / "local")
    local.symlink_to(paths.operator / "acceptance" / "anomaly_demo")
    app = create_app(paths.root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            first = c.get("/api/data/manifests")
            second = c.get("/api/data/cards")
    finally:
        app.state.console.close()
    assert first.json()["store"] == "refused" and first.json()["items"] is None
    assert second.json()["local_stores"][0]["store"] == "refused" and second.json()["local_cards"] == []
    assert {s["card_state"] for s in second.json()["slots"] if s["place"] == "split_card"} == {"refused"}
    assert leaks(first.text) == [] and leaks(second.text) == []


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_s1_the_console_process_prints_no_canary_while_it_serves_the_routes(
    world: FactoryPaths, tmp_path: Path
) -> None:
    port = free_port()
    log = tmp_path / "console.log"
    env = offline_env(os.environ, sys.executable)
    env["FACTORY_PROJECT_ROOT"] = str(world.root)
    with log.open("wb") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "mlops_factory.cli.main", "console", "serve", "--port", str(port)],
            cwd=world.root,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 60
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30, trust_env=False) as c:
                while True:
                    assert proc.poll() is None, log.read_text(encoding="utf-8", errors="replace")[-800:]
                    try:
                        if c.get("/api/health").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    assert time.monotonic() < deadline, "the console did not start"
                    time.sleep(0.2)
                for url in requests():
                    answer = c.get(url)
                    assert answer.status_code == 200, (url, answer.status_code)
                    assert leaks(answer.text) == [], url
        finally:
            proc.terminate()
            proc.wait(timeout=30)
    printed = log.read_text(encoding="utf-8", errors="replace")
    # the access lines hold the paths asked for (no canary in them): the log is not empty
    assert "/api/data/runs" in printed
    assert leaks(printed) == [] and "Traceback" not in printed
