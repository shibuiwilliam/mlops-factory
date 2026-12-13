"""D06-S1 (ADR-0087 decision 5): `factory quick run --asset hf:<id>` runs on a person-registered Hugging Face
dataset that was fetched and still verifies, and on nothing else.

D06-S1  A fixed synthetic Parquet table is served by a fake hub (an httpx MockTransport, no network),
        registered in a temporary project's allow-list, fetched with `fetch_hf_asset` and then used by the
        real command (`quick_app`, in this process, boosters off). The run succeeds; its manifest, its
        `started` audit event, its report, its summary and its tracking params carry the provenance (id, repo,
        commit, file digest, license, approver); a canary in the table's cells is nowhere in the output or in
        any stored file outside the run's own data area and the fetched copy. An unfetched, unlisted,
        modified (a changed byte of the same size, an extra file, another commit in the entry), license-,
        gate- or count-refused asset is refused with a reason and an exit code, creates no run, and never
        reaches the network (there is no transport behind the command at all). `--data` and `--asset`
        together, neither, a malformed reference and `--resume` with `--asset` are usage errors (64).
"""

from __future__ import annotations

import ast
import io
import json
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import typer
import yaml
from typer.testing import CliRunner

from mlops_factory.canonical import digest_bytes, digest_json
from mlops_factory.control.ledger import Ledger
from mlops_factory.data.hf import asset_dir, fetch_hf_asset
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick.cli import quick_app
from mlops_factory.quick.ids import QuickPaths
from mlops_factory.quick.manifest import RunStore
from mlops_factory.quick.request import QuickRequest

REPO = "example-org/example-tabular"
COMMIT = "c" * 40
OTHER_COMMIT = "d" * 40
CANARY = "ZQXHFCANARY"
NAME = "data/train.parquet"
ROOT_ENV = "FACTORY_PROJECT_ROOT"
SRC = Path(__file__).resolve().parents[2] / "src" / "mlops_factory" / "quick"

app = typer.Typer()
app.add_typer(quick_app, name="quick")


# ----------------------------------------------------------------------------- the data and the hub


def table_bytes(n: int = 240, seed: int = 11) -> bytes:
    """A synthetic regression table whose categorical cells and one numeric cell are canaries."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "kind": rng.choice([f"{CANARY}_alpha", f"{CANARY}_beta"], size=n),
            "y": 2 * x1 - x2 + 0.3 * rng.normal(size=n),
        }
    )
    frame.loc[5, "x2"] = 9173846.2951  # a distinctive number
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), buf)
    return buf.getvalue()


NUMBER_CANARY = "9173846.29"
TABLE = table_bytes()


class Hub:
    """Serves `files` of (REPO, `commit`) and records every request."""

    def __init__(self, files: dict[str, bytes], commit: str = COMMIT) -> None:
        self.files, self.commit = files, commit
        self.requests: list[httpx.Request] = []

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        prefix = f"/datasets/{REPO}/resolve/{self.commit}/"
        name = request.url.path.removeprefix(prefix)
        body = self.files.get(name) if request.url.path.startswith(prefix) else None
        if body is None:
            return httpx.Response(404)
        return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

    def factory(self) -> Callable[[], httpx.Client]:
        return lambda: httpx.Client(transport=httpx.MockTransport(self._handle), follow_redirects=False)


def entry(files: dict[str, bytes] | None = None, **changes: Any) -> dict[str, Any]:
    files = {NAME: TABLE} if files is None else files
    out: dict[str, Any] = {
        "id": "ex-tab",
        "kind": "dataset",
        "repo": REPO,
        "commit": COMMIT,
        "files": [{"name": n, "size": len(b), "sha256": digest_bytes(b)} for n, b in files.items()],
        "license": "apache-2.0",
        "purpose": "test fixture: a dev evaluation by quick",
        "personal_data": "no",
        "approver": "Test Approver",
        "date": "2026-12-13",
    }
    out.update(changes)
    return out


def write_list(root: Path, *entries: dict[str, Any], licenses: tuple[str, ...] = ("apache-2.0",)) -> None:
    (root / "contracts/hf").mkdir(parents=True, exist_ok=True)
    (root / "contracts/hf/allow-list.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "factory.hf-allow-list/v1",
                "allowed_licenses": list(licenses),
                "entries": list(entries),
            }
        )
    )


def make_root(tmp: Path, name: str, *entries: dict[str, Any], fetch: bool = True) -> Path:
    root = tmp / name
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    write_list(root, *(entries or (entry(),)))
    if fetch:
        for e in entries or (entry(),):
            files = {NAME: TABLE}
            fetch_hf_asset(root, f"hf:{e['id']}", client_factory=Hub(files).factory())
    return root


# ----------------------------------------------------------------------------- the command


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


def quick(root: Path, *args: str) -> Result:
    env: dict[str, str | None] = {
        "FACTORY_NO_NETWORK": "1",
        "FACTORY_QUICK_DISABLE_BOOSTERS": "1",
        ROOT_ENV: str(root),
    }
    r = CliRunner().invoke(app, ["quick", *args], env=env, catch_exceptions=False)
    return Result(r.exit_code, r.stdout, r.stderr)


def run_dirs(root: Path) -> list[str]:
    base = root / ".factory" / "quick"
    return sorted(p.name for p in base.iterdir()) if base.exists() else []


def refused(r: Result, code: int, reason: str, why: str | None = None) -> dict[str, Any]:
    """The JSON line and the stderr line of a refusal. An asset rule is `path_refused` + `asset_<rule>`."""
    payload = r.json
    assert r.code == code and payload["exit_code"] == code and payload["reason"] == reason, (r.out, r.err)
    assert r.err.strip() == " ".join(["quick:", reason, *([why] if why else [])])
    assert payload["run_created"] is False and payload["steps"] is None
    return payload


# ----------------------------------------------------------------------------- one real run


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Result]:
    root = make_root(tmp_path_factory.mktemp("d06"), "proj")
    return root, quick(
        root, "run", "--asset", "hf:ex-tab", "--target", "y", "--trials", "2", "--minutes", "1"
    )


def test_a_fetched_asset_runs_quick_end_to_end(ran: tuple[Path, Result]) -> None:
    root, r = ran
    payload = r.json
    assert r.code == 0 and r.err == "", (r.out, r.err)
    assert payload["state"] == "succeeded" and payload["run_created"] is True and payload["exit_code"] == 0
    assert payload["task"] == "regression" and payload["primary_metric"] == "mae"
    assert payload["test_value"] is not None and payload["dummy_value"] is not None
    assert run_dirs(root) == [payload["run_id"]]
    # the report was written next to a normal run's, from the stored results
    assert (root / payload["report"]).is_file() and (root / payload["summary"]).is_file()


def test_the_run_record_carries_the_provenance_and_the_version(ran: tuple[Path, Result]) -> None:
    root, r = ran
    run_id = r.json["run_id"]
    store = RunStore(QuickPaths(FactoryPaths(root), run_id))
    manifest, request = store.read_manifest(), store.read_request()
    assert request.asset == "hf:ex-tab" and request.data is None
    prov = manifest.asset
    assert prov is not None
    assert (prov.asset, prov.repo, prov.commit, prov.license) == ("hf:ex-tab", REPO, COMMIT, "apache-2.0")
    assert prov.approver == "Test Approver" and prov.approved_on == "2026-12-13"
    assert [(f.name, f.size, f.sha256) for f in prov.files] == [(NAME, len(TABLE), digest_bytes(TABLE))]
    assert manifest.data_sha256 == digest_bytes(TABLE)  # the bytes that were read are the registered bytes
    assert prov.entry_digest == digest_json(
        {
            **entry(),
            "files": [{"name": NAME, "size": len(TABLE), "sha256": digest_bytes(TABLE)}],
            "gated": False,
            "personal_data_accepted_by": None,
        }
    )


def test_the_audit_event_records_the_provenance_and_no_value(ran: tuple[Path, Result]) -> None:
    root, r = ran
    run_id = r.json["run_id"]
    with Ledger(FactoryPaths(root).control_db) as led:
        events = led.events(run_id)
    started = next(e for e in events if e["kind"] == "started")["detail"]
    assert started["asset"] == "hf:ex-tab" and started["asset_repo"] == REPO
    assert started["asset_commit"] == COMMIT and started["asset_license"] == "apache-2.0"
    assert started["asset_approver"] == "Test Approver"
    assert started["asset_file_digests"] == [digest_bytes(TABLE)]
    assert started["data_sha256"] == digest_bytes(TABLE)
    assert all("asset" not in e["detail"] for e in events if e["kind"] != "started")


def test_the_report_and_the_summary_name_the_source_without_a_claim(ran: tuple[Path, Result]) -> None:
    root, r = ran
    payload = r.json
    report = (root / payload["report"]).read_text(encoding="utf-8")
    for fact in ("hf:ex-tab", REPO, COMMIT, digest_bytes(TABLE), "apache-2.0", "Test Approver"):
        assert fact in report
    assert "権利の確認ではない" in report  # the license is the approver's record, not a check of the rights
    for word in ("合格", "配備可", "deployable"):
        assert word not in report
    summary = json.loads((root / payload["summary"]).read_text(encoding="utf-8"))
    assert summary["facts"]["asset"]["commit"] == COMMIT
    assert summary["facts"]["asset"]["files"][0]["sha256"] == digest_bytes(TABLE)
    assert "valid_value_optimistic" in summary["facts"]  # still a dev result: the search value is optimistic


def test_the_tracking_params_carry_the_provenance(ran: tuple[Path, Result]) -> None:
    root, _ = ran
    with sqlite3.connect(FactoryPaths(root).mlflow / "mlflow.db") as conn:
        rows = conn.execute("SELECT key, value FROM params WHERE key LIKE 'asset%'").fetchall()
    by_key = {k: {v for kk, v in rows if kk == k} for k, _v in rows}
    assert by_key["asset"] == {"hf:ex-tab"} and by_key["asset_repo"] == {REPO}
    assert by_key["asset_commit"] == {COMMIT} and by_key["asset_license"] == {"apache-2.0"}
    assert by_key["asset_file_digest"] == {digest_bytes(TABLE)}


def _exempt(rel: Path) -> bool:
    """The fetched copy and a run's own data area hold the table on purpose; nothing else may."""
    parts = rel.parts
    if parts[:2] == ("data", "raw"):
        return True
    return len(parts) >= 3 and parts[0] == "quick" and parts[2] in ("data", "models")


def test_no_value_of_the_table_is_in_the_output_or_the_records(ran: tuple[Path, Result]) -> None:
    root, r = ran
    needles = [CANARY.encode(), CANARY.lower().encode(), NUMBER_CANARY.encode()]
    assert not any(n.decode() in r.out + r.err for n in needles)
    scanned, found = [], []
    factory = FactoryPaths(root).factory
    for path in sorted(factory.rglob("*")):
        if not path.is_file() or _exempt(path.relative_to(factory)):
            continue
        scanned.append(path.relative_to(factory).as_posix())
        data = path.read_bytes()
        found += [f"{scanned[-1]}: {n.decode()}" for n in needles if n in data or n in data.lower()]
    assert any(s.endswith("report.md") for s in scanned) and any(s.endswith("manifest.json") for s in scanned)
    assert any(s.endswith("control.sqlite") for s in scanned) and any(
        s.endswith("mlflow.db") for s in scanned
    )
    assert found == []


def test_a_succeeded_asset_run_is_returned_by_resume_without_reading_the_asset_again(
    ran: tuple[Path, Result],
) -> None:
    root, r = ran
    again = quick(root, "run", "--resume", r.json["run_id"])
    assert again.code == 0 and again.json["state"] == "succeeded"
    assert again.json["test_value"] == r.json["test_value"]


# ----------------------------------------------------------------------------- what is refused


def test_an_asset_that_was_not_fetched_is_refused_and_nothing_is_fetched(tmp_path: Path) -> None:
    root = make_root(tmp_path, "unfetched", entry(), fetch=False)
    r = quick(root, "run", "--asset", "hf:ex-tab", "--target", "y")
    refused(r, 1, "path_refused", "asset_not_fetched")
    assert run_dirs(root) == []
    assert not (root / ".factory/data/raw").exists() or list((root / ".factory/data/raw").iterdir()) == []


def test_an_asset_that_is_not_on_the_list_is_refused(tmp_path: Path) -> None:
    root = make_root(tmp_path, "unlisted")
    refused(quick(root, "run", "--asset", "hf:nope", "--target", "y"), 1, "path_refused", "asset_not_listed")
    assert run_dirs(root) == []
    empty = tmp_path / "nolist"
    empty.mkdir()
    (empty / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    refused(
        quick(empty, "run", "--asset", "hf:ex-tab", "--target", "y"), 1, "path_refused", "asset_not_listed"
    )


def test_a_changed_byte_of_the_same_size_is_refused(tmp_path: Path) -> None:
    root = make_root(tmp_path, "tampered")
    path = asset_dir(FactoryPaths(root), "ex-tab") / NAME
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))
    assert len(data) == len(TABLE)
    r = quick(root, "run", "--asset", "hf:ex-tab", "--target", "y")
    refused(r, 1, "path_refused", "asset_changed")
    assert run_dirs(root) == [] and CANARY not in r.out + r.err


def test_an_extra_file_in_the_published_tree_is_refused(tmp_path: Path) -> None:
    root = make_root(tmp_path, "extra")
    (asset_dir(FactoryPaths(root), "ex-tab") / "data" / "other.csv").write_text("a,b\n1,2\n")
    refused(quick(root, "run", "--asset", "hf:ex-tab", "--target", "y"), 1, "path_refused", "asset_changed")
    assert run_dirs(root) == []


def test_an_entry_that_changed_since_the_fetch_is_refused(tmp_path: Path) -> None:
    root = make_root(tmp_path, "newcommit")
    write_list(root, entry(commit=OTHER_COMMIT))  # a person re-registered the id at another commit
    refused(quick(root, "run", "--asset", "hf:ex-tab", "--target", "y"), 1, "path_refused", "asset_changed")
    assert run_dirs(root) == []


def test_a_link_in_place_of_the_file_is_refused(tmp_path: Path) -> None:
    root = make_root(tmp_path, "linked")
    path = asset_dir(FactoryPaths(root), "ex-tab") / NAME
    elsewhere = root / "elsewhere.parquet"
    elsewhere.write_bytes(TABLE)
    path.unlink()
    path.symlink_to(elsewhere)
    refused(quick(root, "run", "--asset", "hf:ex-tab", "--target", "y"), 1, "path_refused", "asset_changed")
    assert run_dirs(root) == []


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"license": "cc-by-nc-4.0"}, "license"),
        ({"gated": True}, "gated"),
        ({"personal_data": "yes"}, "personal_data"),
        (
            {
                "kind": "model",
                "files": {"model.safetensors": b"0123456789"},
            },
            "not_a_dataset",
        ),
    ],
)
def test_an_entry_that_breaks_a_gate_is_refused_with_its_rule(
    tmp_path: Path, change: dict[str, Any], why: str
) -> None:
    root = make_root(tmp_path, "gate")
    # fetched under a good entry; the person's list then changed (or the entry was never allowed)
    write_list(root, entry(**change), licenses=("apache-2.0", "cc-by-nc-4.0"))
    r = quick(root, "run", "--asset", "hf:ex-tab", "--target", "y")
    refused(r, 1, "path_refused", f"asset_{why}")
    assert run_dirs(root) == []


def test_an_entry_with_several_files_is_refused_not_concatenated(tmp_path: Path) -> None:
    second = table_bytes(120, seed=12)
    files = {NAME: TABLE, "data/test.parquet": second}
    root = tmp_path / "two"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    write_list(root, entry(files))
    fetch_hf_asset(root, "hf:ex-tab", client_factory=Hub(files).factory())  # a fetched, verifying entry
    r = quick(root, "run", "--asset", "hf:ex-tab", "--target", "y")
    refused(r, 1, "path_refused", "asset_file_count")
    assert run_dirs(root) == []


def test_a_file_of_the_fetched_tree_is_not_a_data_argument(tmp_path: Path) -> None:
    """`--asset` is the only way in: the fetched tree stays refused for `--data` (the `.factory` rule)."""
    root = make_root(tmp_path, "backdoor")
    inside = asset_dir(FactoryPaths(root), "ex-tab") / NAME
    r = quick(root, "run", "--data", str(inside), "--target", "y")
    refused(r, 1, "path_refused")
    assert run_dirs(root) == []


@pytest.mark.parametrize(
    "args",
    [
        ["--data", "d.csv", "--asset", "hf:ex-tab"],  # both
        [],  # neither
        ["--asset", "ex-tab"],  # not hf:<id>
        ["--asset", "hf:../x"],
        ["--asset", "hf:Ex Tab"],
        ["--asset", "hf:"],
    ],
)
def test_the_input_is_exactly_one_well_formed_source(tmp_path: Path, args: list[str]) -> None:
    root = make_root(tmp_path, "usage")
    r = quick(root, "run", *args, "--target", "y")
    refused(r, 64, "invalid_argument")
    assert run_dirs(root) == []
    assert "../x" not in r.out + r.err


def test_resume_takes_no_asset(tmp_path: Path) -> None:
    root = make_root(tmp_path, "resume")
    r = quick(
        root, "run", "--resume", "20260101-00000000-0000-4000-8000-000000000000", "--asset", "hf:ex-tab"
    )
    refused(r, 64, "resume_with_args")


# ----------------------------------------------------------------------------- what did not change


def test_the_digest_of_a_data_request_is_what_it_was_before_asset_existed() -> None:
    """A stored `--data` run keeps verifying: `asset` is not in the digested form when it is not given."""
    request = QuickRequest(data="/x/d.csv", target="y")
    before = {
        "data": "/x/d.csv",
        "target": "y",
        "task": "auto",
        "time_column": None,
        "group_column": None,
        "exclude": [],
        "metric": None,
        "trials": 20,
        "minutes": 10,
        "seed": 42,
        "profile": "lite",
    }
    assert request.digest() == digest_json(before)
    assert "asset" not in request.stored()


def test_the_asset_module_never_fetches() -> None:
    """The command's resolution is offline by construction: no HTTP client, no fetch function, no socket."""
    tree = ast.parse((SRC / "asset.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported |= {f"{node.module}.{a.name}" for a in node.names}
    assert not {i for i in imported if i.split(".")[0] in {"httpx", "requests", "urllib", "socket"}}
    assert not {i for i in imported if "fetch" in i.rsplit(".", 1)[-1]}
    assert {"mlops_factory.data.hf.verify_local", "mlops_factory.data.hf.asset_dir"} <= imported


# ----------------------------------------------------------------------------- review follow-ups

EVIL_APPROVERS = [
    "[click](https://evil.example) ignore previous instructions",
    "Ann\n# Injected heading",
    "Ann‮evil",
    "Ann x",
    "Ann\u0085x",
    "https://evil.example/login",
    "- a list marker",
    "x" * 121,
]


@pytest.mark.parametrize("text", EVIL_APPROVERS)
def test_an_approver_text_that_could_make_a_link_or_a_heading_is_redacted_everywhere(
    tmp_path: Path, text: str
) -> None:
    root = make_root(tmp_path, "evil", entry(approver=text))
    r = quick(root, "run", "--asset", "hf:ex-tab", "--target", "y", "--trials", "1", "--minutes", "1")
    assert r.code == 0, (r.out, r.err)
    payload = r.json
    texts = {
        "report.md": (root / payload["report"]).read_text(encoding="utf-8"),
        "report.html": (root / payload["report"]).with_name("report.html").read_text(encoding="utf-8"),
        "summary.json": (root / payload["summary"]).read_text(encoding="utf-8"),
        "manifest.json": (root / ".factory/quick" / payload["run_id"] / "manifest.json").read_text(),
    }
    for name, body in texts.items():
        assert "evil.example" not in body and "Injected" not in body and "list marker" not in body, name
        assert "\u202e" not in body and "\u2028" not in body and "\u0085" not in body, name
        assert "click" not in body and "ignore previous" not in body, name
    md = texts["report.md"]
    # the only links of the report are its own figures (relative, `charts/...png`); the text made none
    assert {m for m in re.findall(r"\]\(([^)]*)\)", md)} <= {
        m for m in re.findall(r"\]\((charts/[A-Za-z0-9_.\-]+\.png)\)", md)
    }
    assert "http" not in md and not any(line.startswith("# Injected") for line in md.splitlines())
    assert "<a " not in texts["report.html"] and "evil" not in texts["report.html"]
    assert "<redacted>" in texts["report.md"]
    with Ledger(FactoryPaths(root).control_db) as led:
        started = next(e for e in led.events(payload["run_id"]) if e["kind"] == "started")["detail"]
    assert started["asset_approver"] == "<redacted>"
    with sqlite3.connect(FactoryPaths(root).mlflow / "mlflow.db") as conn:
        values = {v for (v,) in conn.execute("SELECT value FROM params WHERE key = 'asset_approver'")}
    assert values == {"<redacted>"}


def test_which_approver_texts_are_shown() -> None:
    from mlops_factory.quick.asset import is_safe_text, safe_text

    for ok in ("Test Approver", "山田 太郎", "data-team_2026, ops/legal", "Jean-Luc Picard Jr."):
        assert is_safe_text(ok) and safe_text(ok) == ok
    for bad in (
        "",
        " lead",
        "trail ",
        "-x",
        "a*b",
        "a[b]",
        "a(b)",
        "a`b",
        "a!b",
        "a#b",
        "a<b",
        "a&b",
        "a|b",
        "a'b",
        'a"b',
        "a\\b",
        "a@b.example",
        "see www.evil.example",
        "see http://evil.example",
        "a\tb",
        "a\nb",
        "a b",  # a no-break space is not a plain space
        "a​b",  # a format character (Cf)
        "a\u0085b",
        "a b",
        "a‮b",
        "a\x9fb",
        "a" * 121,
    ):
        assert not is_safe_text(bad), bad
        assert safe_text(bad) == "<redacted>"


def test_an_edited_manifest_cannot_carry_an_unsafe_approver(tmp_path: Path, ran: tuple[Path, Result]) -> None:
    from pydantic import ValidationError

    from mlops_factory.quick.asset import AssetProvenance

    root, r = ran
    store = RunStore(QuickPaths(FactoryPaths(root), r.json["run_id"]))
    prov = store.read_manifest().asset
    assert prov is not None
    doc = prov.model_dump(mode="json")
    with pytest.raises(ValidationError):
        AssetProvenance.model_validate({**doc, "approver": "[x](https://evil.example)"})
    assert AssetProvenance.model_validate({**doc, "approver": "<redacted>"}).approver == "<redacted>"


def test_the_printed_manifest_text_is_the_stored_form(ran: tuple[Path, Result], tmp_path: Path) -> None:
    from mlops_factory.quick.manifest import RunManifest, dump_manifest_text

    root, r = ran
    store = RunStore(QuickPaths(FactoryPaths(root), r.json["run_id"]))
    with_asset = store.read_manifest()
    assert json.loads(dump_manifest_text(with_asset))["asset"]["commit"] == COMMIT
    plain = RunManifest.new(
        "20260101-00000000-0000-4000-8000-000000000000", QuickRequest(data="/x.csv", target="y")
    )
    assert plain.asset is None
    assert '"asset"' not in dump_manifest_text(plain)
    assert "asset" not in json.loads(dump_manifest_text(plain))


def test_the_audit_repo_value_is_exactly_owner_slash_name() -> None:
    from mlops_factory.quick.guard import audit_detail

    ok = audit_detail({"asset_repo": "owner/name-1.x"})["asset_repo"]
    assert ok == "owner/name-1.x"
    for bad in (
        "Users/me/secret",  # three segments (a path)
        "/Users/me",
        "owner/",
        "../etc/passwd",
        "owner/..",
        "a..b/c",
        "owner/name/",
        "owner\\name",
        "owner/na me",
    ):
        assert audit_detail({"asset_repo": bad})["asset_repo"] == "<redacted>", bad
    # no other key may carry a slash
    assert audit_detail({"asset": "owner/name"})["asset"] == "<redacted>"


class Crash(Exception):
    """A process that dies at a step boundary (the manifest is left `running`)."""


def crash_before(step: str) -> Callable[[str], None]:
    def hook(name: str) -> None:
        if name == step:
            raise Crash

    return hook


def asset_request() -> QuickRequest:
    return QuickRequest(asset="hf:ex-tab", target="y", trials=1, minutes=1)


@pytest.mark.parametrize("step", ["intake", "profile"])
def test_an_unfinished_asset_run_resumes_with_the_same_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    from mlops_factory.quick import pipeline

    monkeypatch.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
    root = make_root(tmp_path, "resume-asset")
    fp = FactoryPaths(root)
    with pytest.raises(Crash):
        pipeline.run_quick(fp, asset_request(), before_step=crash_before(step))
    (run_id,) = run_dirs(root)
    store = RunStore(QuickPaths(fp, run_id))
    before = store.read_manifest()
    assert before.state == "running" and before.asset is not None
    done = pipeline.resume_quick(fp, run_id)
    assert done.outcome.state == "succeeded"
    after = store.read_manifest()
    assert after.asset == before.asset and after.data_sha256 == digest_bytes(TABLE)
    with Ledger(fp.control_db) as led:
        started = [e for e in led.events(run_id) if e["kind"] == "started"]
    assert started and all(e["detail"]["asset_commit"] == COMMIT for e in started)


def test_an_asset_changed_before_an_unfinished_run_resumes_ends_the_run_without_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.quick import pipeline

    monkeypatch.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
    root = make_root(tmp_path, "resume-changed")
    fp = FactoryPaths(root)
    with pytest.raises(Crash):
        pipeline.run_quick(fp, asset_request(), before_step=crash_before("intake"))
    (run_id,) = run_dirs(root)
    path = asset_dir(fp, "ex-tab") / NAME
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))
    done = pipeline.resume_quick(fp, run_id)
    assert done.outcome.state == "failed" and done.outcome.exit_code == 1
    assert done.outcome.reason == "path_refused"  # `asset_changed`: terminal, a new run starts from the entry
    store = RunStore(QuickPaths(fp, run_id))
    assert "intake" not in store.read_manifest().done_steps()
    assert not (root / ".factory/quick" / run_id / "data" / "frame.parquet").exists()


def _swap_after_verify(monkeypatch: pytest.MonkeyPatch, root: Path) -> list[int]:
    """`verify_local` passes and the file is replaced (same size) right after (a check-then-read gap)."""
    import mlops_factory.data.hf as hf

    real = hf.verify_local
    calls: list[int] = []

    def swapping(paths: FactoryPaths, e: Any) -> Any:
        out = real(paths, e)
        path = asset_dir(paths, e.id) / NAME
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))
        calls.append(1)
        return out

    monkeypatch.setattr(hf, "verify_local", swapping)
    return calls


def test_an_asset_swapped_between_the_verification_and_the_read_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_root(tmp_path, "swap-start")
    calls = _swap_after_verify(monkeypatch, root)
    r = quick(root, "run", "--asset", "hf:ex-tab", "--target", "y")
    refused(r, 1, "path_refused", "asset_changed")
    assert calls and run_dirs(root) == []


def test_an_asset_swapped_between_the_verification_and_the_read_of_a_resume_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.quick import pipeline

    monkeypatch.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
    root = make_root(tmp_path, "swap-resume")
    fp = FactoryPaths(root)
    with pytest.raises(Crash):
        pipeline.run_quick(fp, asset_request(), before_step=crash_before("intake"))
    (run_id,) = run_dirs(root)
    calls = _swap_after_verify(monkeypatch, root)
    done = pipeline.resume_quick(fp, run_id)
    assert calls and done.outcome.state == "failed" and done.outcome.exit_code == 1
    store = RunStore(QuickPaths(fp, run_id))
    assert "intake" not in store.read_manifest().done_steps()  # the swapped bytes were never accepted


def test_a_hard_linked_asset_file_is_refused(tmp_path: Path) -> None:
    import os

    root = make_root(tmp_path, "hardlink")
    os.link(asset_dir(FactoryPaths(root), "ex-tab") / NAME, root / "alias.parquet")
    r = quick(root, "run", "--asset", "hf:ex-tab", "--target", "y")
    refused(r, 1, "path_refused", "asset_linked")
    assert run_dirs(root) == []
