"""A07-S2 (M11): Quick modeling never lets the data out, never reaches for the network and never uses pickle.

A07-S2  A table is built with **canary** values: a distinctive string in the cells of a categorical column
        (also a unicode one), a free-text column, an ID column, a numeric outlier, a column whose NAME is
        unsafe. The run is the real command (`factory quick run`, a fresh `python -I` process, boosters
        enabled, a socket guard that records every IP connection attempt) and its stdout and stderr are
        captured. The scan then covers the captured output and every file under `.factory` except the
        working area of the run that legitimately holds the data (its `data/` copy, its `models/` and its
        `request.json`): the MLflow store (`mlflow.db` and its artifacts), the report (`report.md`,
        `report.html`, `summary.json`, the figures), the ledger (`control.sqlite`, with its write-ahead
        log), `manifest.json`, the step results, the study, the logs. A canary is searched as UTF-8, as the
        JSON escape of it and as a distinctive prefix, so a copy, an escaped copy or a truncated one is
        found. The scanner's own sensitivity is checked first on known leaks. Target class labels are
        exempt when they are safe (design 18 section 5.4.2); an unsafe label is replaced by `class_<k>` and
        is searched for like a canary.

        A successful run is silent on stderr (a fresh HOME makes matplotlib build its font cache: that
        message must not reach stderr). Failing runs leak nothing either: a cell that breaks the parser, a
        time column that cannot be read, too many classes (the labels), a column name that is not in the
        header.

        An input that is a symlink (also through a directory link), a file under `.factory`, the operator
        area, `data/raw`, another project's `.factory`, a hard link of such a file, a FIFO or a directory is
        refused without a run. A run makes no IP connection (recorded in the child, also with the
        in-process socket recorder). The quick sources import no pickle-like module and call no loader of
        pickled data (an AST scan whose sensitivity is checked), and no file the run wrote is in pickle
        format.
"""

from __future__ import annotations

import ast
import json
import os
import pickletools
import sqlite3
import subprocess
import sys
import textwrap
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import pipeline
from mlops_factory.quick.cli import quick_app
from mlops_factory.quick.ids import QuickPaths
from mlops_factory.quick.request import QuickRequest

REPO = Path(__file__).resolve().parents[2]
QUICK_SRC = REPO / "src" / "mlops_factory" / "quick"
PREFIX = "ZQXCANARY"
UNICODE_PREFIX = "ZQXカナリア"
OUTLIER = "7351846.2951"
OUTLIER_PREFIX = "7351846"
REPEAT = "424242.4242"
REPEAT_PREFIX = "424242.42"
UNSAFE_NAME = "ZQXCANARY$secret col"  # not in `^[A-Za-z0-9_.\- ]{1,80}$`: printed as `col_<k>` or not at all
CANARIES = (PREFIX, UNICODE_PREFIX, OUTLIER_PREFIX, REPEAT_PREFIX)

app = typer.Typer()
app.add_typer(quick_app, name="quick")


# ----------------------------------------------------------------------------- the table with canaries


def canary_table(n: int = 360, seed: int = 301) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    city = rng.choice(
        [f"{PREFIX}_city_alpha", f"{PREFIX}_city_beta", f"{UNICODE_PREFIX}_gamma_δ", f"{PREFIX}-東京"], size=n
    )
    effect = (
        pd.Series(city).map({f"{PREFIX}_city_alpha": 1.0, f"{PREFIX}_city_beta": -1.0}).fillna(0.0).to_numpy()
    )
    y = (x1 + effect + 0.5 * rng.normal(size=n) > 0).astype(int)
    big = x2.copy()
    big[7] = float(OUTLIER)  # one distinctive cell
    repeat = np.where(
        np.arange(n) % 90 == 3, float(REPEAT), rng.normal(size=n)
    )  # a distinctive value, 4 cells
    notes = [
        f"{PREFIX} customer wrote: please call 0770012{i % 250:04d} about the order and the refund, thanks"
        for i in range(
            n
        )  # 250 distinct texts in 360 rows: long and repeated enough to be free text, not an ID
    ]
    frame = pd.DataFrame(
        {
            "amount": big,
            "city": city,
            "customer_id": [f"{PREFIX}-UID-{i:06d}" for i in range(n)],
            "note": notes,
            "reading": repeat,
            UNSAFE_NAME: x1 * 0.1 + rng.normal(size=n),
            "outcome": np.where(y == 1, "yes", "no"),
        }
    )
    return frame


class Project:
    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
        self.root = root
        self.paths = FactoryPaths(root)

    def csv(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.root / name
        frame.to_csv(path, index=False)
        return path

    def quick_dirs(self) -> list[str]:
        base = self.paths.factory / "quick"
        return sorted(p.name for p in base.iterdir()) if base.exists() else []


# ----------------------------------------------------------------------------- the scanner


def variants(canary: str) -> list[bytes]:
    """How a canary can appear in a byte stream: UTF-8, JSON-escaped (ASCII), lower case, percent-encoded."""
    from urllib.parse import quote

    forms = {
        canary.encode("utf-8"),
        json.dumps(canary, ensure_ascii=True)[1:-1].encode("ascii"),
        canary.lower().encode("utf-8"),
        quote(canary).encode("ascii"),
        canary.encode("utf-16-le"),
    }
    return sorted(forms)


ALL_VARIANTS = {c: variants(c) for c in CANARIES}


def hits(data: bytes) -> list[str]:
    folded = data.lower()
    return [c for c, forms in ALL_VARIANTS.items() if any(f in data or f.lower() in folded for f in forms)]


def zip_members(path: Path) -> Iterator[tuple[str, bytes]]:
    if not zipfile.is_zipfile(path):
        return
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            yield info.filename, z.read(info)


def exempt(rel: Path) -> bool:
    """The working area of a run holds the data on purpose (design 18 section 4.2): its copy of the table, the
    fitted models (a category vocabulary) and the stored request. Nothing else is exempt."""
    parts = rel.parts
    if len(parts) >= 3 and parts[0] == "quick":
        return parts[2] in ("data", "models") or (len(parts) == 3 and parts[2] == "request.json")
    return False


def scan_tree(paths: FactoryPaths) -> tuple[list[str], list[str]]:
    """(files scanned relative to `.factory`, descriptions of the canaries found)."""
    scanned, found = [], []
    for path in sorted(paths.factory.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(paths.factory)
        if exempt(rel):
            continue
        scanned.append(rel.as_posix())
        data = path.read_bytes()
        found += [f"{rel.as_posix()}: {c}" for c in hits(data)]
        for member, blob in zip_members(path):  # zip containers (npz, skops) are opened
            found += [f"{rel.as_posix()}!{member}: {c}" for c in hits(blob)]
        if path.suffix in (".db", ".sqlite") or path.name.endswith(".sqlite-wal"):
            found += [f"{rel.as_posix()} (rows): {c}" for c in hits(dump_sqlite(path))]
    return scanned, found


def dump_sqlite(path: Path) -> bytes:
    """Every cell of every table as text (a value inside a page is also in the raw bytes; this catches a value
    that the page format stores in a form the raw scan misses, such as a UTF-16 database)."""
    out: list[str] = []
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return b""
    try:
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for row in conn.execute(f'SELECT * FROM "{table}"'):
                out.append(" ".join(str(v) for v in row))
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return "\n".join(out).encode("utf-8", errors="replace")


# ----------------------------------------------------------------------------- the scanner is sensitive


def test_s2_the_scanner_finds_what_it_is_meant_to_find(tmp_path: Path) -> None:
    project = Project(tmp_path / "proj")
    factory = project.paths.factory
    assert hits(f"cell {PREFIX}_city_alpha".encode()) == [PREFIX]  # plain
    assert hits(json.dumps({"v": UNICODE_PREFIX + "_gamma"}).encode()) == [UNICODE_PREFIX]  # \u escapes
    assert hits(f"cell {PREFIX.lower()}".encode()) == [PREFIX]  # lower case
    assert hits(UNICODE_PREFIX.encode("utf-16-le")) == [UNICODE_PREFIX]  # another encoding
    assert hits(f"max = {OUTLIER}".encode()) == [OUTLIER_PREFIX]  # a numeric cell, truncated at the prefix
    assert hits(b"nothing of the table here, 1234.5678 and n_rows=360") == []
    # a file, a file inside a zip and a row of a database are all found; the working area is exempt
    (factory / "reports").mkdir(parents=True)
    (factory / "reports" / "r.md").write_text(f"| city | {PREFIX}_a |", encoding="utf-8")
    with zipfile.ZipFile(factory / "reports" / "z.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("inner.txt", f"{UNICODE_PREFIX}")
    conn = sqlite3.connect(factory / "control.sqlite")
    conn.execute("CREATE TABLE events (detail TEXT)")
    conn.execute("INSERT INTO events VALUES (?)", (json.dumps({"x": f"{PREFIX}-UID"}),))
    conn.commit()
    conn.close()
    run = factory / "quick" / "20260101-00000000-0000-4000-8000-000000000000"
    (run / "data").mkdir(parents=True)
    (run / "data" / "frame.parquet").write_text(PREFIX)  # exempt: the data's own copy
    (run / "request.json").write_text(PREFIX)  # exempt: the stored request
    (run / "manifest.json").write_text(PREFIX)  # NOT exempt
    scanned, found = scan_tree(project.paths)
    assert (
        "reports/r.md" in scanned
        and "quick/20260101-00000000-0000-4000-8000-000000000000/manifest.json" in scanned
    )
    assert not any("data/frame.parquet" in s or "request.json" in s for s in scanned)
    kinds = {f.split(":")[0] for f in found}
    assert "reports/r.md" in kinds and "reports/z.zip!inner.txt" in kinds
    assert any(k.startswith("control.sqlite") for k in kinds)
    assert "quick/20260101-00000000-0000-4000-8000-000000000000/manifest.json" in kinds


# ----------------------------------------------------------------------------- the real run in a child


CHILD = textwrap.dedent(
    """
    import json, socket, sys

    attempts = []
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def _ip(sock):
        return sock.family in (socket.AF_INET, socket.AF_INET6)

    def connect(self, address):
        if _ip(self):
            attempts.append("connect")
            raise OSError("blocked by the A07 guard")
        return real_connect(self, address)

    def connect_ex(self, address):
        if _ip(self):
            attempts.append("connect_ex")
            return 1
        return real_connect_ex(self, address)

    def getaddrinfo(*args, **kwargs):
        attempts.append("getaddrinfo")
        raise OSError("blocked by the A07 guard")

    socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = connect, connect_ex, getaddrinfo

    def gethostbyname(*args, **kwargs):
        attempts.append("gethostbyname")
        raise OSError("blocked by the A07 guard")

    socket.gethostbyname = gethostbyname

    from mlops_factory.cli.main import main

    code = main(sys.argv[2:])
    with open(sys.argv[1], "w") as fh:
        json.dump(attempts, fh)
    sys.exit(code)
    """
)


def child_env(root: Path, *, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",  # sysctl lives in /usr/sbin (joblib counts cores with it)
        "HOME": str(root / "home"),  # nothing of the user's home (no ~/.mlflow, no cached credentials)
        "FACTORY_PROJECT_ROOT": str(root),
        "FACTORY_NO_NETWORK": "1",
    }
    env.update(extra or {})
    return env


def run_child(
    project: Project, *args: str, extra_env: dict[str, str] | None = None
) -> tuple[int, bytes, bytes, list[str]]:
    (project.root / "home").mkdir(exist_ok=True)
    guard_file = project.root / "attempts.json"
    proc = subprocess.run(
        [sys.executable, "-I", "-c", CHILD, str(guard_file), "quick", *args],
        capture_output=True,
        timeout=420,
        check=False,
        cwd=project.root,
        env=child_env(project.root, extra=extra_env),
    )
    attempts = json.loads(guard_file.read_text()) if guard_file.exists() else ["no-record"]
    return proc.returncode, proc.stdout, proc.stderr, attempts


@pytest.fixture(scope="module")
def real_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    project = Project(tmp_path_factory.mktemp("a07sec") / "proj")
    csv = project.csv("customers.csv", canary_table())
    code, out, err, attempts = run_child(
        project, "run", "--data", str(csv), "--target", "outcome", "--trials", "8", "--minutes", "3"
    )
    return {"project": project, "code": code, "out": out, "err": err, "attempts": attempts, "csv": csv}


def test_s2_the_real_run_succeeded_and_printed_only_its_summary(real_run: dict[str, Any]) -> None:
    out = real_run["out"].decode("utf-8")
    assert real_run["code"] == 0, real_run["err"][-2000:]
    (line,) = out.splitlines()
    payload = json.loads(line)
    assert payload["state"] == "succeeded" and payload["run_created"] is True
    assert (
        payload["task"] == "binary"
        and payload["steps"]
        and all(s["state"] == "done" for s in payload["steps"])
    )
    # the sensitive columns were handled as designed: the ID and the free text are not features
    project: Project = real_run["project"]
    summary = json.loads((project.root / payload["summary"]).read_text(encoding="utf-8"))
    excluded = {e["reason"] for e in summary["facts"]["excluded"]}
    assert {"id_like", "text_like"} <= excluded  # the ID and the free text are left out, each with its reason
    assert str(real_run["csv"]) not in out and "customers.csv" not in out  # nor the path of the table
    # the run used the boosters when this Mac can fit them (the default environment, nothing disabled)
    tune = json.loads(
        (project.paths.factory / "quick" / payload["run_id"] / "steps" / "tune.json").read_text(
            encoding="utf-8"
        )
    )["result"]
    families = {f["family"] for f in tune["families"]}
    assert {"hgb", "logistic"} <= families
    assert families in ({"hgb", "logistic"}, {"hgb", "logistic", "lightgbm", "xgboost"})


def test_s2_no_canary_value_is_in_stdout_stderr_or_any_file_the_run_wrote(real_run: dict[str, Any]) -> None:
    assert real_run["code"] == 0
    project: Project = real_run["project"]
    assert hits(real_run["out"]) == [] and hits(real_run["err"]) == []
    scanned, found = scan_tree(project.paths)
    assert found == [], found
    # the scan was not vacuous: every kind of output the contract names was looked at
    names = " ".join(scanned)
    for needle in (
        "mlflow",  # the MLflow store (database and artifacts)
        "report.md",
        "report.html",
        "summary.json",
        ".png",  # the figures
        "control.sqlite",  # the ledger with the audit events
        "manifest.json",
        "steps/intake.json",
        "steps/final.json",
        "study.db",
        "logs/resources.json",
    ):
        assert needle in names, needle
    assert sum(1 for s in scanned if s.endswith(".png")) >= 3
    # a safe run prints nothing on stderr: no library warning that could quote a value
    assert real_run["err"] == b"", real_run["err"][-600:]


def test_s2_the_run_wrote_nothing_outside_factory_and_only_a_font_cache_into_the_home(
    real_run: dict[str, Any],
) -> None:
    project: Project = real_run["project"]
    top = {p.name for p in project.root.iterdir()}
    assert top == {"pyproject.toml", "customers.csv", ".factory", "home", "attempts.json"}
    home = project.root / "home"
    # matplotlib keeps its font cache under HOME (not data); nothing else is written there, and no value is
    assert {p.name for p in home.iterdir()} <= {".matplotlib"}
    for path in home.rglob("*"):
        if path.is_file():
            assert hits(path.read_bytes()) == [], path.name


def test_s2_the_run_made_no_network_connection(real_run: dict[str, Any]) -> None:
    assert real_run["code"] == 0
    assert real_run["attempts"] == [], real_run["attempts"]  # no IP connect, no name lookup in the child


def test_s2_an_in_process_run_makes_no_connection_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    import socket

    attempts: list[str] = []

    def record(name: str) -> Any:
        def inner(*a: Any, **k: Any) -> Any:
            attempts.append(name)
            raise OSError("blocked by the A07 guard")

        return inner

    monkeypatch.setattr(socket.socket, "connect", record("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", record("connect_ex"))
    monkeypatch.setattr(socket, "getaddrinfo", record("getaddrinfo"))
    monkeypatch.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
    project = Project(tmp_path / "proj")
    csv = project.csv("c.csv", canary_table(200))
    qr = pipeline.run_quick(project.paths, QuickRequest(data=str(csv), target="outcome", trials=3, minutes=2))
    assert qr.outcome.state == "succeeded"
    assert attempts == []
    captured = capfd.readouterr()
    assert hits(captured.out.encode()) == [] and hits(captured.err.encode()) == []
    _, found = scan_tree(project.paths)
    assert found == []


# ----------------------------------------------------------------------------- unsafe labels and names


def test_s2_labels_that_are_not_safe_are_replaced_and_unsafe_column_names_are_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
    project = Project(tmp_path / "proj")
    frame = canary_table(240).rename(columns={"outcome": "y"})
    unsafe = {"yes": f"{UNICODE_PREFIX} 正例", "no": f"{PREFIX}/負例"}  # not `^[A-Za-z0-9_.\- ]+$`
    frame["y"] = frame["y"].map(unsafe)
    csv = project.csv("labels.csv", frame)
    qr = pipeline.run_quick(project.paths, QuickRequest(data=str(csv), target="y", trials=2, minutes=1))
    assert qr.outcome.state == "succeeded"
    assert qr.outcome.results["profile"].positive_label.startswith("class_")  # type: ignore[attr-defined]
    captured = capfd.readouterr()
    assert hits(captured.out.encode() + captured.err.encode()) == []
    _, found = scan_tree(project.paths)
    assert found == [], found
    report = (QuickPaths(project.paths, qr.run_id).report_dir / "report.md").read_text(encoding="utf-8")
    assert "class_0" in report and "class_1" in report  # the classes are told apart by rank, not by name
    assert "col_" in report  # the column whose name is unsafe is named by its position


def test_s2_safe_class_labels_may_appear_but_never_a_cell_of_a_feature(real_run: dict[str, Any]) -> None:
    """The exemption is the target's class labels only: `yes`/`no` can be in the report, the cells cannot."""
    project: Project = real_run["project"]
    payload = json.loads(real_run["out"].decode("utf-8"))
    report = (project.root / payload["report"]).read_text(encoding="utf-8")
    assert "yes" in report or "no" in report
    assert hits(report.encode()) == []


# ----------------------------------------------------------------------------- failures leak nothing


def invoke(project: Project, *args: str) -> tuple[int, str, str]:
    env: dict[str, str | None] = {
        "FACTORY_NO_NETWORK": "1",
        "FACTORY_QUICK_DISABLE_BOOSTERS": "1",
        "FACTORY_PROJECT_ROOT": str(project.root),
    }
    r = CliRunner().invoke(app, ["quick", *args], env=env, catch_exceptions=False)
    return r.exit_code, r.stdout, r.stderr


def test_s2_failures_do_not_echo_a_value_of_the_table(tmp_path: Path) -> None:
    project = Project(tmp_path / "proj")
    base = canary_table(120)
    # (a) a quoted cell that never closes: the parser's own message would quote the cell
    bad_quote = project.root / "quote.csv"
    bad_quote.write_bytes(
        base.drop(columns=[UNSAFE_NAME]).to_csv(index=False).encode() + f'1.0,"{PREFIX}-open'.encode()
    )
    # (b) a row longer than the header
    ragged = project.root / "ragged.csv"
    ragged.write_bytes(
        base.drop(columns=[UNSAFE_NAME]).to_csv(index=False).encode() + f"1.0,{PREFIX},x,y,z,w,v\n".encode()
    )
    # (c) a time column that is not time
    stamp = project.csv("stamp.csv", base.assign(stamp=[f"2024-01-{PREFIX}-{i}" for i in range(len(base))]))
    # (d) many classes: their labels must not be listed
    many = project.csv(
        "many.csv", base.assign(outcome=[f"{PREFIX}-class-{i % 70}" for i in range(len(base))])
    )
    # (e) a Parquet file that is not one, with a canary in it
    junk = project.root / "junk.parquet"
    junk.write_bytes(f"{PREFIX} not parquet".encode() * 50)
    # (f) a single class whose label is a canary
    single = project.csv("single.csv", base.assign(outcome=f"{PREFIX}-only"))
    cases = [
        (bad_quote, "outcome", [], 1),
        (ragged, "outcome", [], 1),
        (stamp, "outcome", ["--time-column", "stamp"], 1),
        (many, "outcome", [], 1),
        (junk, "outcome", [], 1),
        (single, "outcome", [], 1),
        (project.root / "customers.csv", f"{PREFIX}-no-such-column", [], 64),
    ]
    project.csv("customers.csv", base)
    for path, target, extra, code in cases:
        rc, out, err = invoke(
            project, "run", "--data", str(path), "--target", target, "--trials", "2", "--minutes", "1", *extra
        )
        assert rc == code, (path.name, rc, out, err)
        assert hits((out + err).encode()) == [], path.name
        assert path.name not in out + err  # the path of the table is not printed either
        assert len(out.splitlines()) == 1 and err.count("\n") <= 1
    _, found = scan_tree(project.paths)
    assert found == [], found  # the audit events of the failed runs and their manifests hold no value
    # at least one of the failures made a run with an audit event: the ledger was looked at
    with sqlite3.connect(project.paths.control_db) as conn:
        kinds = {row[0] for row in conn.execute("SELECT kind FROM events WHERE entity='quick_run'")}
    assert "failed" in kinds


def test_s2_an_unexpected_exception_is_reported_by_its_class_name_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = Project(tmp_path / "proj")
    csv = project.csv("c.csv", canary_table(120))

    def boom(*a: object, **k: object) -> None:
        raise RuntimeError(f"{PREFIX} secret cell {OUTLIER}")

    from mlops_factory.quick import profile as quick_profile

    monkeypatch.setattr(quick_profile, "profile_frame", boom)
    rc, out, err = invoke(
        project, "run", "--data", str(csv), "--target", "outcome", "--trials", "2", "--minutes", "1"
    )
    assert rc == 1 and hits((out + err).encode()) == [] and "RuntimeError" in out
    payload = json.loads(out)
    assert payload["reason"] == "internal_error" and payload["exception"] == "RuntimeError"
    _, found = scan_tree(project.paths)
    assert found == [], found  # neither the ledger nor the manifest took the message


# ----------------------------------------------------------------------------- the paths that are refused


def refuse(project: Project, path: Path | str, *extra: str) -> dict[str, Any]:
    before = project.quick_dirs()
    rc, out, err = invoke(project, "run", "--data", str(path), "--target", "outcome", *extra)
    payload: dict[str, Any] = json.loads(out)
    assert rc == 1 and payload["reason"] == "path_refused" and payload["run_created"] is False, (rc, out)
    assert payload["state"] == "failed" and err.strip() == "quick: path_refused"
    assert Path(str(path)).name not in out + err  # the refused path is not echoed
    assert project.quick_dirs() == before  # no run directory, no checkpoint
    return payload


def test_s2_a_symlink_is_refused_also_through_a_directory_link(tmp_path: Path) -> None:
    project = Project(tmp_path / "proj")
    real = project.csv("real.csv", canary_table(120))
    (project.root / "link.csv").symlink_to(real)
    refuse(project, project.root / "link.csv")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "inner.csv").write_text(real.read_text(encoding="utf-8"), encoding="utf-8")
    (project.root / "dirlink").symlink_to(elsewhere, target_is_directory=True)
    (elsewhere / "pointer.csv").symlink_to(real)
    refuse(project, project.root / "dirlink" / "pointer.csv")  # the file itself is a link
    ok = invoke(
        project,
        "run",
        "--data",
        str(project.root / "dirlink" / "inner.csv"),
        "--target",
        "outcome",
        "--trials",
        "1",
        "--minutes",
        "1",
    )
    assert (
        ok[0] == 0 or json.loads(ok[1])["reason"] != "path_refused"
    )  # a real file behind a directory link: read


def test_s2_the_operator_area_the_raw_data_and_any_factory_directory_are_refused(tmp_path: Path) -> None:
    project = Project(tmp_path / "proj")
    frame = canary_table(120)
    areas = {
        "operator": project.paths.operator,
        "raw": project.paths.raw,
        "factory": project.paths.factory,
        "derived": project.paths.factory / "data" / "derived",
        "labels": project.paths.factory / "data" / "labels",
        "splits": project.paths.factory / "data" / "splits",
        "quick": project.paths.factory / "quick" / "someone",
    }
    for name, area in areas.items():
        area.mkdir(parents=True, exist_ok=True)
        frame.to_csv(area / f"{name}.csv", index=False)
        refuse(project, area / f"{name}.csv")
    # reached by a `..` path, by a directory link into the area, in another project's `.factory`, in
    # upper case (a case-insensitive volume names one directory two ways), and by a hard link
    refuse(project, project.root / "x" / ".." / ".factory" / "operator" / "operator.csv")
    (project.root / "viewdir").symlink_to(project.paths.raw, target_is_directory=True)
    refuse(project, project.root / "viewdir" / "raw.csv")
    other = tmp_path / "other_project" / ".factory" / "data"
    other.mkdir(parents=True)
    frame.to_csv(other / "o.csv", index=False)
    refuse(project, other / "o.csv")
    upper = project.paths.factory.parent / ".FACTORY" / "operator" / "operator.csv"
    if (
        upper.exists()
    ):  # a case-insensitive volume (the default on macOS): the same file under another spelling
        refuse(project, upper)
    hard = project.root / "hard.csv"
    os.link(project.paths.raw / "raw.csv", hard)  # a copy of a raw file placed outside by a hard link
    refuse(project, hard)


def test_s2_a_fifo_a_directory_and_a_wrong_extension_are_refused(tmp_path: Path) -> None:
    project = Project(tmp_path / "proj")
    fifo = project.root / "pipe.csv"
    os.mkfifo(fifo)
    refuse(project, fifo)  # opening it for reading would block: it is refused from its type
    directory = project.root / "dir.csv"
    directory.mkdir()
    refuse(project, directory)
    txt = project.root / "table.txt"
    txt.write_text("a,b\n1,2\n", encoding="utf-8")
    refuse(project, txt)
    refuse(project, project.root / "missing.csv")


# ----------------------------------------------------------------------------- no pickle


PICKLE_MODULES = {
    "pickle",
    "cPickle",
    "_pickle",
    "joblib",
    "cloudpickle",
    "dill",
    "shelve",
    "marshal",
    "jsonpickle",
}
LOADER_CALLS = {
    ("pickle", "load"),
    ("pickle", "loads"),
    ("pickle", "Unpickler"),
    ("joblib", "load"),
    ("joblib", "dump"),
    ("cloudpickle", "load"),
    ("cloudpickle", "loads"),
    ("dill", "load"),
    ("dill", "loads"),
    ("shelve", "open"),
    ("marshal", "load"),
    ("marshal", "loads"),
    ("torch", "load"),
}


def pickle_findings(source: str) -> list[str]:
    """What in a module's source reaches for pickled data: imports of the pickle-like modules (also lazy and
    `importlib.import_module("pickle")`), calls of their loaders (also through an alias), `allow_pickle=True`
    and the plain `skops.io` (the repository wrapper carries the trust rules)."""
    tree = ast.parse(source)
    found: list[str] = []
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in PICKLE_MODULES or alias.name == "skops.io":
                    found.append(f"import {alias.name}")
                bound[alias.asname or root] = root
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in PICKLE_MODULES or node.module == "skops.io":
                found.append(f"from {node.module} import ...")
            for alias in node.names:
                if (root, alias.name) in LOADER_CALLS or alias.name in PICKLE_MODULES:
                    found.append(f"from {node.module} import {alias.name}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                module = bound.get(func.value.id, func.value.id)
                if (module, func.attr) in LOADER_CALLS:
                    found.append(f"{module}.{func.attr}()")
            dynamic = (isinstance(func, ast.Attribute) and func.attr == "import_module") or (
                isinstance(func, ast.Name) and func.id in ("__import__", "import_module")
            )
            if dynamic and node.args:
                first = node.args[0]
                if (
                    isinstance(first, ast.Constant)
                    and isinstance(first.value, str)
                    and (first.value.split(".")[0] in PICKLE_MODULES or first.value == "skops.io")
                ):
                    found.append(f"dynamic import {first.value}")
            for kw in node.keywords:
                if kw.arg == "allow_pickle" and not (
                    isinstance(kw.value, ast.Constant) and kw.value.value is False
                ):
                    found.append("allow_pickle")
                if kw.arg == "trust_remote_code":
                    found.append("trust_remote_code")
    return found


def test_s2_the_quick_sources_use_no_pickle_or_joblib() -> None:
    sources = sorted(QUICK_SRC.glob("*.py"))
    assert len(sources) >= 20  # every module of the package, none skipped
    bad = {p.name: pickle_findings(p.read_text(encoding="utf-8")) for p in sources}
    assert {k: v for k, v in bad.items() if v} == {}
    # the models are written and read through the repository's wrappers, which carry the trust rules
    text = "\n".join(p.read_text(encoding="utf-8") for p in sources)
    assert "mlops_factory.skops_io" in text and "skops_io" in text


def test_s2_the_pickle_scanner_finds_what_it_is_meant_to_find() -> None:
    cases = {
        "import pickle": ["import pickle"],
        "import joblib as jl\njl.load(p)": ["import joblib", "joblib.load()"],
        "from pickle import loads": ["from pickle import ...", "from pickle import loads"],
        "def f():\n    import cloudpickle\n": ["import cloudpickle"],
        "import numpy as np\nnp.load(p, allow_pickle=True)": ["allow_pickle"],
        "import importlib\nimportlib.import_module('pickle')": ["dynamic import pickle"],
        "import skops.io as sio": ["import skops.io"],
        "from skops.io import load": ["from skops.io import ..."],
        "import torch\ntorch.load(p)": ["torch.load()"],
        "m = AutoModel.from_pretrained(x, trust_remote_code=True)": ["trust_remote_code"],
    }
    for source, expected in cases.items():
        got = pickle_findings(source)
        assert all(e in got for e in expected), (source, got)
    assert pickle_findings("import numpy as np\nnp.load(p, allow_pickle=False)\nimport json\n") == []


def is_pickle(data: bytes) -> bool:
    try:
        ops = list(pickletools.genops(data))
    except Exception:  # noqa: BLE001 - anything pickletools cannot read is not a pickle stream
        return False
    return bool(ops) and ops[-1][0].name == "STOP"


def test_s2_the_pickle_detector_is_sensitive() -> None:
    assert is_pickle(b"\x80\x04N.")  # protocol 4, None
    assert is_pickle(b"(dp0\nS'a'\np1\nI1\nsS'b'\np2\nI2\ns.")  # protocol 0 dictionary
    assert not is_pickle(b"tree\nversion=v4\n")  # a LightGBM text model
    assert not is_pickle(b'{"learner": {}}')  # an XGBoost json model
    assert not is_pickle(b"PK\x03\x04")


def test_s2_no_model_file_the_run_wrote_is_in_pickle_format(real_run: dict[str, Any]) -> None:
    project: Project = real_run["project"]
    payload = json.loads(real_run["out"].decode("utf-8"))
    models = project.paths.factory / "quick" / payload["run_id"] / "models"
    files = sorted(p for p in models.rglob("*") if p.is_file())
    assert len(files) >= 4  # the fitted features and the models of the final step
    for path in files:
        data = path.read_bytes()
        assert not is_pickle(data), path.name
        assert not data.startswith(b"\x80"), path.name  # a pickle protocol 2+ header
        if zipfile.is_zipfile(path):  # skops: a zip of json and arrays, never a pickle stream
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
                assert "schema.json" in names, (path.name, names[:5])  # the skops container's schema
                for member in names:
                    assert not is_pickle(z.read(member)), (path.name, member)
                    assert not member.endswith((".pkl", ".pickle")), (path.name, member)
    assert not any(p.suffix in (".pkl", ".pickle", ".joblib") for p in models.rglob("*"))
    # and no step result, study or report is a pickle either
    for path in project.paths.factory.rglob("*"):
        if (
            path.is_file()
            and path.suffix in (".json", ".md", ".html", ".png", ".npz")
            and not exempt(path.relative_to(project.paths.factory))
        ):
            assert not is_pickle(path.read_bytes()), path.name


def test_s2_the_stored_files_load_without_a_pickle_loader(real_run: dict[str, Any]) -> None:
    """The npz of the saved predictions is read without pickle (a numeric array only)."""
    import numpy as np

    project: Project = real_run["project"]
    payload = json.loads(real_run["out"].decode("utf-8"))
    npz = project.paths.factory / "quick" / payload["run_id"] / "steps" / "final_predictions.npz"
    with np.load(npz, allow_pickle=False) as arrays:  # an object array would raise here
        assert arrays.files and all(arrays[name].dtype != object for name in arrays.files)
