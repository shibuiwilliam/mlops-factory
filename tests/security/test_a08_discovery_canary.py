"""A08-S2 (M22, ADR-0088): `factory discover profile` never lets a data value out, and words or strings that
look like commands are data.

A08-S2  A table is built with **canary** values: a distinctive string in the cells of a categorical
        column (also a unicode one), an ID column, a free-text column, e-mail and phone-like cells,
        a numeric outlier, a repeated number, a date of birth, and column NAMES outside the safe-
        name rule (a symbol, Japanese text, shell syntax). The goal carries canaries too (the KPI, a
        lever, the decision), some of them shaped like shell commands. The real commands run (in
        this process, and in a fresh `python -I` child with its real stdout and stderr). The scan
        covers the captured output and EVERY file under the project: `profile.json`, the ledger
        (`control.sqlite` with its write-ahead log, also row by row), any log. The goal words may be
        in `goal.json` and nowhere else; the data canaries are nowhere, `goal.json` included. A
        canary is searched as UTF-8, as the JSON escape of it, lower case, percent-encoded and as
        UTF-16, so a copy, an escaped copy or a truncated one is found. The scanner's own
        sensitivity is checked first on known leaks.

        Failing profiles leak nothing either: a ragged row, bytes that are not UTF-8, a file with
        one row, a nested column, a link, a file under `.factory`, a wrong extension, an id that is
        a path. A string that looks like a command (`$(touch X)`, a backtick, `; rm -rf`, a
        spreadsheet formula) is stored or counted as data and nothing is run. The commands make no
        IP connection, and the discovery sources import no pickle-like or network module and call no
        `eval`, `exec` or process starter (an AST scan whose sensitivity is checked).

        The profile has no value-derived item: a time column gets only a span in whole months and the
        number of distinct months, and no date or day appears anywhere in it.
"""

from __future__ import annotations

import ast
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.discovery.cli import discover_app

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "mlops_factory" / "discovery"
ROOT_ENV = "FACTORY_PROJECT_ROOT"

# canaries of the DATA: nowhere in any output or file
CELL = "ZQXCELL"
UNICODE_CELL = "ZQXセル"
IDENT = "ZQXID"
MAIL = "zqxmail"
PHONE_PREFIX = "090-7351"
OUTLIER = "7351846.2951"
OUTLIER_PREFIX = "7351846"
REPEAT = "424242.4242"
REPEAT_PREFIX = "424242.42"
BIRTH_PREFIX = "1931-07"
IP_PREFIX = "203.0.113"
BAD_NAME = "ZQXCOL$secret col"
JP_NAME = "顧客ZQX列"
SHELL_NAME = "ZQXSHELL;$(touch PWNED_NAME)"
DATA_CANARIES = (
    CELL,
    UNICODE_CELL,
    IDENT,
    MAIL,
    PHONE_PREFIX,
    OUTLIER_PREFIX,
    REPEAT_PREFIX,
    BIRTH_PREFIX,
    IP_PREFIX,
    "ZQXCOL",
    "ZQXSHELL",
    "ZQX列",
    "PWNED_NAME",
    "PWNED_CELL",
)
# canaries of the GOAL: only in goal.json
GOAL_KPI = "ZQXGOALKPI rate $(touch PWNED_GOAL_KPI)"
GOAL_LEVER_ONE = "ZQXゴール; rm -rf / && echo ZQXGOALLEVER"
GOAL_LEVER_TWO = "send `touch PWNED_GOAL_LEVER` mail"
GOAL_DECISION = "ZQXGOALDEC | cat /etc/passwd > PWNED_GOAL_DEC"
GOAL_CANARIES = ("ZQXGOAL", "ZQXゴール", "PWNED_GOAL", "etc/passwd")
PATH_CANARY = "ZQXPATHDIR"
ALL_CANARIES = (*DATA_CANARIES, *GOAL_CANARIES, PATH_CANARY)

app = typer.Typer()
app.add_typer(discover_app, name="discover")


def variants(canary: str) -> list[bytes]:
    forms = {
        canary.encode("utf-8"),
        json.dumps(canary, ensure_ascii=True)[1:-1].encode("ascii"),
        canary.lower().encode("utf-8"),
        quote(canary).encode("ascii"),
        canary.encode("utf-16-le"),
    }
    return sorted(forms)


VARIANTS = {c: variants(c) for c in ALL_CANARIES}


def hits(data: bytes, canaries: tuple[str, ...] = ALL_CANARIES) -> list[str]:
    folded = data.lower()
    return [c for c in canaries if any(f in data or f.lower() in folded for f in VARIANTS[c])]


def dump_sqlite(path: Path) -> bytes:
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


def scan_tree(
    root: Path, *, exempt: tuple[Path, ...] = (), goal_exempt: tuple[Path, ...] = ()
) -> tuple[list[str], list[str]]:
    """(files scanned, canaries found as `file: canary`). `exempt` files are the inputs the user wrote;
    in a `goal_exempt` file the GOAL canaries are allowed (the user's own words)."""
    scanned: list[str] = []
    found: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path in exempt:
            continue
        rel = path.relative_to(root).as_posix()
        scanned.append(rel)
        allowed = GOAL_CANARIES if path in goal_exempt else ()
        wanted = tuple(c for c in ALL_CANARIES if c not in allowed)
        blobs = [path.read_bytes()]
        if path.suffix in (".db", ".sqlite") or path.name.endswith(".sqlite-wal"):
            blobs.append(dump_sqlite(path))
        for blob in blobs:
            found += [f"{rel}: {c}" for c in hits(blob, wanted)]
    return scanned, found


# ----------------------------------------------------------------------------- the scanner is sensitive


def test_s2_the_scanner_finds_what_it_is_meant_to_find(tmp_path: Path) -> None:
    assert hits(f"cell {CELL}_alpha".encode()) == [CELL]
    assert hits(json.dumps({"v": UNICODE_CELL}).encode()) == [UNICODE_CELL]  # \u escapes
    assert hits(CELL.lower().encode()) == [CELL]
    assert hits(UNICODE_CELL.encode("utf-16-le")) == [UNICODE_CELL]
    assert hits(f"max = {OUTLIER}".encode()) == [OUTLIER_PREFIX]
    assert "ZQXゴール" in hits(f"on {quote(GOAL_LEVER_ONE)}".encode())  # percent-encoded
    assert hits(b"nothing of the table here, 1234.5678 and n_rows=360") == []
    root = tmp_path / "tree"
    (root / ".factory").mkdir(parents=True)
    (root / ".factory" / "profile.json").write_text(f'{{"top": "{CELL}_x"}}', encoding="utf-8")
    (root / ".factory" / "goal.json").write_text(GOAL_KPI, encoding="utf-8")
    (root / "input.csv").write_text(CELL, encoding="utf-8")
    conn = sqlite3.connect(root / ".factory" / "control.sqlite")
    conn.execute("CREATE TABLE events (detail TEXT)")
    conn.execute("INSERT INTO events VALUES (?)", (json.dumps({"x": GOAL_DECISION}),))
    conn.commit()
    conn.close()
    scanned, found = scan_tree(
        root, exempt=(root / "input.csv",), goal_exempt=(root / ".factory" / "goal.json",)
    )
    assert "input.csv" not in scanned
    kinds = {f.split(":")[0] for f in found}
    assert ".factory/profile.json" in kinds  # a data canary in a profile
    assert ".factory/goal.json" not in kinds  # the goal words are allowed in goal.json ...
    assert any(k.startswith(".factory/control.sqlite") for k in kinds)  # ... and found anywhere else


# ----------------------------------------------------------------------------- the table and the goal


def canary_table(n: int = 360, seed: int = 301) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cities = [
        f"{CELL}_alpha",
        f"{CELL}_beta",
        f"{UNICODE_CELL}_gamma_δ",
        f"{CELL}-東京",
        "=cmd|' /C calc'!A0",
    ]
    big = rng.normal(size=n)
    big[7] = float(OUTLIER)
    repeat = np.where(np.arange(n) % 90 == 3, float(REPEAT), rng.normal(size=n))
    return pd.DataFrame(
        {
            "amount": big,
            "city": rng.choice(cities, size=n),
            "customer_id": [f"{IDENT}-UID-{i:06d}" for i in range(n)],
            "note": [
                f"{CELL} wrote: call {PHONE_PREFIX}-{i % 250:04d}, the refund, $(touch PWNED_CELL) thanks"
                for i in range(n)
            ],
            "email": [f"{MAIL}.{i}@{MAIL}-domain.example" for i in range(n)],
            "phone": [f"{PHONE_PREFIX}-{1000 + i % 9000:04d}" for i in range(n)],
            "reading": repeat,
            "visit_date": pd.date_range("2021-02-01", periods=n, freq="D").astype(str),
            "date_of_birth": [f"{BIRTH_PREFIX}-{1 + i % 28:02d}" for i in range(n)],
            "churned": rng.integers(0, 2, size=n),
            "origin_host": [f"{IP_PREFIX}.{i % 250}" for i in range(n)],
            BAD_NAME: rng.normal(size=n),
            JP_NAME: rng.integers(0, 3, size=n),
            SHELL_NAME: rng.normal(size=n),
        }
    )


class Result:
    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.out, self.err = code, out, err

    @property
    def json(self) -> dict[str, Any]:
        lines = self.out.splitlines()
        assert len(lines) == 1, self.out
        payload = json.loads(lines[0])
        assert isinstance(payload, dict)
        return payload


class Project:
    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
        self.root = root
        self.inputs = root / "inputs" / PATH_CANARY
        self.inputs.mkdir(parents=True)
        self.cwd = root / "cwd"
        self.cwd.mkdir()
        self.outputs: list[Result] = []

    def run(self, *args: str) -> Result:
        env: dict[str, str | None] = {"FACTORY_NO_NETWORK": "1", ROOT_ENV: str(self.root)}
        result = CliRunner().invoke(app, ["discover", *args], env=env, catch_exceptions=False)
        out = Result(result.exit_code, result.stdout, result.stderr)
        self.outputs.append(out)
        return out

    def table(self, name: str, frame: pd.DataFrame) -> Path:
        path = self.inputs / name
        frame.to_csv(path, index=False)
        return path

    def start(self) -> str:
        r = self.run(
            "init",
            "--kpi-name",
            GOAL_KPI,
            "--lever",
            GOAL_LEVER_ONE,
            "--lever",
            GOAL_LEVER_TWO,
            "--decision",
            GOAL_DECISION,
            "--direction",
            "increase",
        )
        assert r.code == 0, (r.out, r.err)
        return str(r.json["discovery_id"])

    def goal_path(self, discovery_id: str) -> Path:
        return self.root / ".factory" / "discovery" / discovery_id / "goal.json"

    def assert_clean(self, *goal_files: Path, exempt: tuple[Path, ...] = ()) -> list[str]:
        """No canary in any output or file; the goal words only in the goal files. Returns the files."""
        for r in self.outputs:
            assert hits(r.out.encode()) == [] and hits(r.err.encode()) == [], (r.out, r.err)
        scanned, found = scan_tree(self.root, exempt=exempt, goal_exempt=goal_files)
        assert found == [], found
        stray = sorted(p.name for p in self.root.rglob("PWNED*")) + sorted(
            p.name for p in Path("/tmp").glob("PWNED*")
        )
        assert stray == [], "a command that was only data was run"
        return scanned


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Project:
    proj = Project(tmp_path / "proj")
    monkeypatch.chdir(proj.cwd)  # a file a command would create by accident lands here
    return proj


# ----------------------------------------------------------------------------- a successful profile


def test_s2_a_profile_of_a_table_full_of_canaries_leaks_none(project: Project) -> None:
    discovery_id = project.start()
    data = project.table("canary.csv", canary_table())
    r = project.run("profile", "--id", discovery_id, "--data", str(data))
    assert r.code == 0 and r.err == "", (r.out, r.err)
    goal = project.goal_path(discovery_id)
    scanned = project.assert_clean(goal, exempt=(data,))
    rels = [s for s in scanned if s.startswith(".factory/discovery/")]
    assert sorted(rels) == sorted(
        [f".factory/discovery/{discovery_id}/goal.json", f".factory/discovery/{discovery_id}/profile.json"]
    )
    assert any(s.startswith(".factory/control.sqlite") for s in scanned)  # the ledger was scanned
    assert list(project.cwd.iterdir()) == []  # nothing was run or written in the working directory
    # the user's own words ARE in goal.json, verbatim and as data
    fields = json.loads(goal.read_text(encoding="utf-8"))["fields"]
    assert fields["kpi_name"]["value"] == GOAL_KPI
    assert fields["levers"]["value"] == [GOAL_LEVER_ONE, GOAL_LEVER_TWO]
    assert fields["decision"]["value"] == GOAL_DECISION


def test_s2_the_profile_still_says_what_it_should_without_the_values(project: Project) -> None:
    discovery_id = project.start()
    data = project.table("canary.csv", canary_table())
    r = project.run("profile", "--id", discovery_id, "--data", str(data))
    doc = json.loads(
        (project.root / ".factory" / "discovery" / discovery_id / "profile.json").read_text(encoding="utf-8")
    )
    by_name = {c["name"]: c for c in doc["columns"]}
    assert (
        by_name["customer_id"]["cardinality"] == "unique"
        and "id" in by_name["customer_id"]["role_candidates"]
    )
    assert by_name["city"]["n_unique"] == 5
    assert by_name["amount"]["missing_rate"] == 0.0
    shapes = {(w["position"], w["shape"]) for w in doc["warnings"] if w["code"] == "personal_like_shape"}
    assert (list(canary_table().columns).index("email"), "email") in shapes
    assert (list(canary_table().columns).index("phone"), "phone") in shapes
    assert (list(canary_table().columns).index("origin_host"), "ip") in shapes  # the IP shape is counted
    names = [c["name"] for c in doc["columns"]]
    assert names[-3:] == ["col_11", "col_12", "col_13"]  # the three unsafe names are replaced
    assert all(c["name_replaced"] for c in doc["columns"][-3:])
    assert "name_digest" not in json.dumps(doc)
    assert r.json["warning_counts"]["personal_like_shape"] >= 2


def test_s2_a_time_column_gives_a_span_in_months_and_no_date_at_all(project: Project) -> None:
    discovery_id = project.start()
    data = project.table("canary.csv", canary_table(n=360))
    project.run("profile", "--id", discovery_id, "--data", str(data))
    text = (project.root / ".factory" / "discovery" / discovery_id / "profile.json").read_text(
        encoding="utf-8"
    )
    doc = json.loads(text)
    span = next(c for c in doc["columns"] if c["name"] == "visit_date")["time_span"]
    assert span == {"span_months": 11, "n_distinct_months": 12}
    assert "time_span" not in next(c for c in doc["columns"] if c["name"] == "date_of_birth")  # withheld
    own = [doc["created_at"], doc["discovery_id"]]  # the document's own clock and id are not cells
    bare = text
    for item in own:
        bare = bare.replace(item, "")
    assert re.findall(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", bare) == []  # no date: not the first, last or any day
    assert not re.search(r"2021|2022", bare) and "1931" not in bare


def test_s2_a_fresh_process_prints_and_writes_nothing_of_the_data(project: Project, tmp_path: Path) -> None:
    child = textwrap.dedent(
        """
        import sys
        import typer
        from mlops_factory.discovery.cli import discover_app

        app = typer.Typer()
        app.add_typer(discover_app, name="discover")
        app()
        """
    )
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path / "home"),
        "FACTORY_NO_NETWORK": "1",
        ROOT_ENV: str(project.root),
    }
    (tmp_path / "home").mkdir()

    def child_run(*args: str) -> subprocess.CompletedProcess[bytes]:
        done = subprocess.run(
            [sys.executable, "-I", "-c", child, "discover", *args],
            cwd=project.cwd,
            env=env,
            capture_output=True,
            timeout=300,
            check=False,
        )
        project.outputs.append(Result(done.returncode, done.stdout.decode(), done.stderr.decode()))
        return done

    init = child_run("init", "--kpi-name", GOAL_KPI, "--lever", GOAL_LEVER_ONE, "--decision", GOAL_DECISION)
    assert init.returncode == 0 and init.stderr == b""
    discovery_id = json.loads(init.stdout)["discovery_id"]
    data = project.table("canary.csv", canary_table())
    done = child_run("profile", "--id", discovery_id, "--data", str(data))
    assert done.returncode == 0 and done.stderr == b"", done.stderr
    project.assert_clean(project.goal_path(discovery_id), exempt=(data,))
    assert list(project.cwd.iterdir()) == []
    # a refusal in the child is as quiet
    bad = child_run("profile", "--id", discovery_id, "--data", str(project.inputs / "missing.csv"))
    assert bad.returncode == 1 and bad.stderr == b"discover: path_refused\n"
    project.assert_clean(project.goal_path(discovery_id), exempt=(data,))


# ----------------------------------------------------------------------------- refusals leak nothing


def raw_file(project: Project, name: str, content: bytes) -> Path:
    path = project.inputs / name
    path.write_bytes(content)
    return path


def test_s2_failing_profiles_leak_nothing(project: Project) -> None:
    discovery_id = project.start()
    goal = project.goal_path(discovery_id)
    good = canary_table(n=80)
    ragged = f"a,b\n1,2\n{CELL}_x,{OUTLIER},{IDENT}-extra,$(touch PWNED_CELL)\n3,4\n".encode()
    not_utf8 = f"a,b\n{CELL}_ok,1\n".encode() + b"\xff\xfe" + f"{CELL}_bad,2\n".encode() * 5
    one_row = f"a,b\n{CELL},{OUTLIER}\n".encode()
    cases: dict[str, bytes] = {
        "ragged.csv": ragged,
        "binary.csv": not_utf8,
        "one_row.csv": one_row,
        "no_header.csv": f"{OUTLIER},{REPEAT}\n1,2\n3,4\n".encode(),
        "dup.csv": f"{CELL},{CELL}\n1,2\n3,4\n5,6\n".encode(),
        f"{PATH_CANARY}_wrong.json": f'{{"{CELL}": 1}}'.encode(),
    }
    paths = [raw_file(project, name, content) for name, content in cases.items()]
    for path in paths:
        r = project.run("profile", "--id", discovery_id, "--data", str(path))
        assert r.code in (1, 64), (path.name, r.out, r.err)
        assert r.err.strip() == f"discover: {r.json['reason']}"
    # a nested column in a parquet file
    nested = project.inputs / "nested.parquet"
    pd.DataFrame({"a": range(60), "b": [[f"{CELL}_{i}"] for i in range(60)]}).to_parquet(nested)
    r = project.run("profile", "--id", discovery_id, "--data", str(nested))
    assert r.code == 1
    # a link, a file under .factory, a missing file, a directory
    link = project.inputs / f"{PATH_CANARY}_link.csv"
    link.symlink_to(project.table("good.csv", good))
    inside = project.root / ".factory" / f"{PATH_CANARY}_inside.csv"
    inside.write_text(f"{CELL}\n1\n", encoding="utf-8")
    for path in (link, inside, project.inputs / f"{PATH_CANARY}_absent.csv", project.inputs):
        assert project.run("profile", "--id", discovery_id, "--data", str(path)).code == 1
    # ids that are not ids
    for bad in ("../../etc", f"{PATH_CANARY}/../..", f"{GOAL_KPI}", "20261213-" + "z" * 36):
        r = project.run("profile", "--id", bad, "--data", str(paths[0]))
        assert r.code == 64 and r.json["reason"] == "discovery_not_found"
    inputs = (*project.inputs.iterdir(), inside)
    scanned = project.assert_clean(goal, exempt=inputs)
    assert not any(s.endswith("profile.json") for s in scanned)  # none of them produced a profile


def test_s2_goal_input_that_is_refused_is_not_echoed(project: Project) -> None:
    for args in (
        ("--direction", f"{GOAL_CANARIES[0]} sideways"),
        ("--kpi-name", "n/a", "--decision", GOAL_DECISION + "\n second line"),
        ("--lever", f"{GOAL_LEVER_ONE}\x07"),
        ("--kpi-name", GOAL_KPI * 40),
    ):
        r = project.run("init", *args)
        assert r.code == 64
    assert (
        not (project.root / ".factory" / "discovery").exists()
        or list((project.root / ".factory" / "discovery").iterdir()) == []
    )
    project.assert_clean()


def test_s2_a_goal_that_was_edited_to_carry_a_command_is_data_when_refused(project: Project) -> None:
    discovery_id = project.start()
    goal = project.goal_path(discovery_id)
    doc = json.loads(goal.read_text(encoding="utf-8"))
    doc["fields"]["data"] = {"status": "unknown", "value": GOAL_DECISION}  # an invented value
    goal.write_text(json.dumps(doc), encoding="utf-8")
    data = project.table("canary.csv", canary_table(n=80))
    r = project.run("profile", "--id", discovery_id, "--data", str(data))
    assert r.code == 1 and r.json["reason"] == "goal_invalid"
    assert hits(r.out.encode()) == [] and hits(r.err.encode()) == []


def test_s2_an_exception_that_quotes_a_canary_leaves_as_its_class_name(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.discovery import profile as profile_mod
    from mlops_factory.discovery import store

    discovery_id = project.start()
    data = project.table("canary.csv", canary_table(n=80))

    def quoting(*args: object, **kwargs: object) -> Any:
        raise ValueError(f"cell {CELL}_alpha {OUTLIER} {GOAL_LEVER_ONE}")

    with monkeypatch.context() as patch:
        patch.setattr(profile_mod, "profile_frame", quoting)  # the intake and the profile code
        r = project.run("profile", "--id", discovery_id, "--data", str(data))
    assert r.code == 1 and r.json["detail"] == {"exception": "ValueError"}
    with monkeypatch.context() as patch:
        patch.setattr(store, "run_profile", quoting)  # the outer handler of the command
        r = project.run("profile", "--id", discovery_id, "--data", str(data))
    assert r.code == 1 and r.json["exception"] == "ValueError"
    project.assert_clean(project.goal_path(discovery_id), exempt=(data,))


def test_s2_a_table_of_a_few_rows_leaks_no_cell(project: Project) -> None:
    discovery_id = project.start()
    frame = pd.DataFrame(
        {
            "d": ["1931-07-29", f"{BIRTH_PREFIX}-30"],
            "x": [float(OUTLIER), float(REPEAT)],
            "city": [f"{CELL}_alpha", f"{UNICODE_CELL}_beta"],
            "mail": [f"{MAIL}@{MAIL}-domain.example", f"{MAIL}2@{MAIL}-domain.example"],
        }
    )
    data = project.table("tiny.csv", frame)
    assert project.run("profile", "--id", discovery_id, "--data", str(data)).code == 0
    project.assert_clean(project.goal_path(discovery_id), exempt=(data,))


# ----------------------------------------------------------------------------- no network, no code from data


def test_s2_the_commands_make_no_ip_connection(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[object] = []

    def refuse(self: socket.socket, address: object) -> None:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            attempts.append(address)
        raise OSError("blocked")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", lambda self, address: attempts.append(address) or 1)
    discovery_id = project.start()
    data = project.table("canary.csv", canary_table(n=120))
    assert project.run("profile", "--id", discovery_id, "--data", str(data)).code == 0
    assert attempts == []


FORBIDDEN_IMPORTS = {
    "pickle",
    "cPickle",
    "dill",
    "joblib",
    "cloudpickle",
    "shelve",
    "marshal",
    "socket",
    "urllib",
    "http",
    "requests",
    "httpx",
    "ftplib",
    "subprocess",
}
FORBIDDEN_NAME_CALLS = {"eval", "exec", "compile", "__import__"}
FORBIDDEN_ATTRIBUTE_CALLS = {"system", "popen", "Popen", "spawn", "execv", "execve", "fork"}


def violations(source: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] in FORBIDDEN_IMPORTS]
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] in FORBIDDEN_IMPORTS
        ):
            found.append(node.module)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_NAME_CALLS:
                found.append(func.id)
            elif isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_ATTRIBUTE_CALLS:
                found.append(func.attr)
    return found


def test_s2_the_sources_import_no_pickle_or_network_module_and_start_no_process() -> None:
    assert violations("import pickle\nimport urllib.request\nfrom http import client\n") == [
        "pickle",
        "urllib.request",
        "http",
    ]
    assert violations("import os\nos.system('x')\neval('1')\nre.compile('x')\n") == ["system", "eval"]
    files = sorted(SRC.glob("*.py"))
    assert len(files) >= 6
    for path in files:
        assert violations(path.read_text(encoding="utf-8")) == [], path.name
