"""D05-S1 (ADR-0087): only the repo, commit SHA and files an allow-list entry names are fetched; a branch, a
tag, a gated repo and an unlisted id are refused. No network: an httpx MockTransport stands in for the hub and
records every request. The fixture list below is a test fixture; the real list is a person's file."""

from __future__ import annotations

import io
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import typer
import yaml
from typer.testing import CliRunner

from mlops_factory.canonical import digest_bytes
from mlops_factory.data import hf_cli
from mlops_factory.data.fetch import (
    FetchCorrupt,
    FetchRefused,
    FetchStopped,
    FetchUnavailable,
    scrub_text,
    scrub_url,
)
from mlops_factory.data.hf import (
    PROVENANCE_FILE,
    asset_dir,
    default_client,
    fetch_hf_asset,
    inspect_repo,
    resolve_url,
)
from mlops_factory.data.hf_allowlist import (
    MANIFEST_FILE,
    MAX_ALLOW_LIST_BYTES,
    MAX_JSON_SCAN_BYTES,
    HfRefused,
    check_file_name,
    load_allow_list,
    parse_allow_list,
)
from mlops_factory.paths import FactoryPaths

REPO = "example-org/example-data"
COMMIT = "a" * 40
OTHER_COMMIT = "b" * 40
REPO_ROOT = Path(__file__).resolve().parents[2]


def _parquet() -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.table({"x": [1, 2, 3], "y": [0.5, 0.25, 0.125]}), buf)
    return buf.getvalue()


PARQUET = _parquet()
FILES: dict[str, bytes] = {"data/train.parquet": PARQUET}


class FakeHub:
    """Serves `files` of (repo, commit) and records every request (method, URL, headers)."""

    def __init__(self, files: dict[str, bytes], *, commit: str = COMMIT, repo: str = REPO) -> None:
        self.files = files
        self.commit = commit
        self.repo = repo
        self.requests: list[httpx.Request] = []
        self.status: int | None = None  # force a status for every file request
        self.redirect_to: str | None = None
        self.metadata: dict[str, Any] | None = None
        self.body_override: dict[str, bytes] = {}
        self.set_cookie: str | None = None  # a Set-Cookie value sent with every response
        self.extra_headers: dict[str, str] = {}  # sent with every response

    @property
    def headers_seen(self) -> list[dict[str, str]]:
        """The request headers (lower-case names) of every recorded request."""
        return [{k.lower(): v for k, v in r.headers.items()} for r in self.requests]

    def _handle(self, request: httpx.Request) -> httpx.Response:
        resp = self._respond(request)
        if self.set_cookie is not None:
            resp.headers["set-cookie"] = self.set_cookie
        for k, v in self.extra_headers.items():
            resp.headers[k] = v
        return resp

    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.startswith("/api/"):
            if self.status is not None:
                return httpx.Response(self.status)
            return httpx.Response(200, json=self.metadata or {})
        if self.status is not None:
            return httpx.Response(self.status)
        prefix = f"/datasets/{self.repo}/resolve/{self.commit}/"
        if not path.startswith(prefix):
            return httpx.Response(404)
        name = path.removeprefix(prefix)
        if self.redirect_to is not None:
            return httpx.Response(302, headers={"location": self.redirect_to})
        body = self.body_override.get(name, self.files.get(name))
        if body is None:
            return httpx.Response(404)
        return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

    def factory(self) -> Callable[[], httpx.Client]:
        return lambda: httpx.Client(transport=httpx.MockTransport(self._handle), follow_redirects=False)

    @property
    def urls(self) -> list[str]:
        return [str(r.url) for r in self.requests]


def _entry(**changes: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": "ex-data",
        "kind": "dataset",
        "repo": REPO,
        "commit": COMMIT,
        "files": [{"name": n, "size": len(b), "sha256": digest_bytes(b)} for n, b in FILES.items()],
        "license": "apache-2.0",
        "purpose": "test fixture: dev evaluation by quick",
        "personal_data": "no",
        "approver": "a test person",
        "date": "2026-12-13",
    }
    entry.update(changes)
    return entry


def _list_text(*entries: dict[str, Any], licenses: tuple[str, ...] = ("apache-2.0", "mit")) -> str:
    return yaml.safe_dump(
        {
            "schema_version": "factory.hf-allow-list/v1",
            "allowed_licenses": list(licenses),
            "entries": list(entries),
        }
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "contracts/hf").mkdir(parents=True)
    (tmp_path / "contracts/hf/allow-list.yaml").write_text(_list_text(_entry()))
    return tmp_path


def _fetch(root: Path, hub: FakeHub, ref: str = "hf:ex-data", **kw: Any) -> Any:
    return fetch_hf_asset(root, ref, client_factory=hub.factory(), **kw)


def _published(root: Path) -> list[str]:
    raw = FactoryPaths(root).raw
    return sorted(p.name for p in raw.iterdir()) if raw.exists() else []


# ---- the shipped list -----


def test_the_shipped_allow_list_admits_nothing() -> None:
    """The factory ships no entry and no allowed license: a person registers both (ADR-0087 decision 1)."""
    path = REPO_ROOT / "contracts/hf/allow-list.yaml"
    assert path.is_file()  # a missing file would also admit nothing; the shipped one must exist
    lst = load_allow_list(path)
    assert lst.entries == ()
    assert lst.allowed_licenses == ()
    assert lst.schema_version == "factory.hf-allow-list/v1"


def test_a_missing_list_admits_nothing(tmp_path: Path) -> None:
    hub = FakeHub(FILES)
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(tmp_path, "hf:ex-data", client_factory=hub.factory())
    assert exc.value.code == "unlisted"
    assert hub.requests == []


# ---- only what is listed is fetched -----


def test_only_the_listed_repo_commit_and_files_are_requested(root: Path) -> None:
    hub = FakeHub({**FILES, "data/other.parquet": PARQUET, "README.md": b"card text"})
    man, how = _fetch(root, hub)
    assert how == "downloaded"
    assert hub.urls == [resolve_url("dataset", REPO, COMMIT, "data/train.parquet")]
    assert hub.urls == [f"https://huggingface.co/datasets/{REPO}/resolve/{COMMIT}/data/train.parquet"]
    base = asset_dir(FactoryPaths(root), "ex-data")
    assert sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()) == sorted(
        [PROVENANCE_FILE, MANIFEST_FILE, "data/train.parquet"]
    )
    assert (base / "data/train.parquet").read_bytes() == PARQUET
    assert [(f.path, f.digest, f.bytes) for f in man.files] == [
        ("data/train.parquet", digest_bytes(PARQUET), len(PARQUET))
    ]
    assert man.asset_id == "hf-ex-data"
    assert man.source.license == "apache-2.0"


def test_provenance_records_repo_commit_files_license_approver(root: Path) -> None:
    _fetch(root, FakeHub(FILES))
    prov = json.loads((asset_dir(FactoryPaths(root), "ex-data") / PROVENANCE_FILE).read_text())
    assert prov["repo"] == REPO
    assert prov["commit"] == COMMIT
    assert prov["kind"] == "dataset"
    assert prov["files"] == [
        {"name": "data/train.parquet", "size": len(PARQUET), "sha256": digest_bytes(PARQUET)}
    ]
    assert prov["license"] == "apache-2.0"
    assert prov["approver"] == "a test person"
    assert prov["approved_on"] == "2026-12-13"
    assert prov["anonymous"] is True
    assert prov["download_hosts"] == ["huggingface.co"]


def test_second_fetch_is_cached_without_a_request_and_offline_serves_it(root: Path) -> None:
    hub = FakeHub(FILES)
    _fetch(root, hub)
    n = len(hub.requests)
    _man, how = _fetch(root, hub)
    assert how == "cached" and len(hub.requests) == n
    _man, how = _fetch(root, hub, offline=True)
    assert how == "cached" and len(hub.requests) == n


def test_offline_without_a_verified_copy_is_refused(root: Path) -> None:
    hub = FakeHub(FILES)
    with pytest.raises(HfRefused) as exc:
        _fetch(root, hub, offline=True)
    assert exc.value.code == "offline" and hub.requests == []


def test_a_local_file_that_changed_is_not_cached(root: Path) -> None:
    hub = FakeHub(FILES)
    _fetch(root, hub)
    (asset_dir(FactoryPaths(root), "ex-data") / "data/train.parquet").write_bytes(b"tampered")
    _man, how = _fetch(root, hub)
    assert how == "downloaded"
    assert (asset_dir(FactoryPaths(root), "ex-data") / "data/train.parquet").read_bytes() == PARQUET


def test_a_new_commit_in_the_entry_is_not_served_from_the_old_copy(root: Path) -> None:
    _fetch(root, FakeHub(FILES))
    (root / "contracts/hf/allow-list.yaml").write_text(_list_text(_entry(commit=OTHER_COMMIT)))
    hub2 = FakeHub(FILES, commit=OTHER_COMMIT)
    _man, how = _fetch(root, hub2)
    assert how == "downloaded"
    assert hub2.urls == [resolve_url("dataset", REPO, OTHER_COMMIT, "data/train.parquet")]
    prov = json.loads((asset_dir(FactoryPaths(root), "ex-data") / PROVENANCE_FILE).read_text())
    assert prov["commit"] == OTHER_COMMIT


# ---- what is refused -----


@pytest.mark.parametrize("ref", ["hf:other-id", "hf:EX-DATA", "hf:ex-data/../x", "ex-data", "hf:"])
def test_an_unlisted_or_malformed_id_is_refused_before_any_request(root: Path, ref: str) -> None:
    hub = FakeHub(FILES)
    with pytest.raises(HfRefused) as exc:
        _fetch(root, hub, ref)
    assert exc.value.code == "unlisted"
    assert hub.requests == [] and _published(root) == []


@pytest.mark.parametrize("commit", ["main", "v1.0", "refs/pr/1", "a" * 39, "A" * 40, "a" * 41, "a" * 7])
def test_a_branch_a_tag_or_a_short_sha_in_an_entry_is_refused(root: Path, commit: str) -> None:
    (root / "contracts/hf/allow-list.yaml").write_text(_list_text(_entry(commit=commit)))
    hub = FakeHub(FILES)
    with pytest.raises(HfRefused) as exc:
        _fetch(root, hub)
    assert exc.value.code == "allow_list_invalid"
    assert "40-hex" in str(exc.value)
    assert commit not in str(exc.value)  # a value is not echoed
    assert hub.requests == [] and _published(root) == []


@pytest.mark.parametrize("revision", ["main", "v1.0", "refs/convert/parquet", "a" * 39, "g" * 40])
def test_inspect_refuses_a_branch_or_a_tag_before_any_request(revision: str) -> None:
    hub = FakeHub(FILES)
    with pytest.raises(HfRefused) as exc:
        inspect_repo(REPO, revision, client_factory=hub.factory())
    assert exc.value.code == "revision" and hub.requests == []


def test_a_gated_entry_is_refused_before_any_request(root: Path) -> None:
    (root / "contracts/hf/allow-list.yaml").write_text(_list_text(_entry(gated=True)))
    hub = FakeHub(FILES)
    with pytest.raises(HfRefused) as exc:
        _fetch(root, hub)
    assert exc.value.code == "gated" and hub.requests == [] and _published(root) == []


@pytest.mark.parametrize("status", [401, 403])
def test_a_host_that_refuses_an_anonymous_request_is_not_called_gated(root: Path, status: int) -> None:
    """The entry is not marked gated: a refusal by a host (a CDN link, access rules) is the host's, and is
    reported as that. Only the entry's own `gated` flag (or the hub's metadata) says gated."""
    hub = FakeHub(FILES)
    hub.status = status
    with pytest.raises(HfRefused) as exc:
        _fetch(root, hub)
    assert exc.value.code == "host_refused" and "gated" in str(exc.value)  # it says what it is not
    assert "not marked gated" in str(exc.value)
    assert _published(root) == []


def test_not_found_at_the_commit_publishes_nothing(root: Path) -> None:
    hub = FakeHub(FILES, commit=OTHER_COMMIT)  # the hub knows another commit: the pinned one is a 404
    with pytest.raises(FetchUnavailable):
        _fetch(root, hub)
    assert _published(root) == []


def test_bytes_that_differ_from_the_listed_digest_publish_nothing(root: Path) -> None:
    hub = FakeHub(FILES)
    hub.body_override["data/train.parquet"] = PARQUET[:-1] + b"X"  # same size, other content
    with pytest.raises(FetchCorrupt):
        _fetch(root, hub)
    assert _published(root) == []
    assert not (FactoryPaths(root).data / "manifests/hf-ex-data.manifest.json").exists()


def test_a_body_larger_than_the_listed_size_is_refused(root: Path) -> None:
    hub = FakeHub(FILES)
    hub.body_override["data/train.parquet"] = PARQUET + b"extra"
    with pytest.raises(FetchRefused):
        _fetch(root, hub)
    assert _published(root) == []


def test_a_body_smaller_than_the_listed_size_is_corrupt(root: Path) -> None:
    hub = FakeHub(FILES)
    hub.body_override["data/train.parquet"] = PARQUET[:-5]
    with pytest.raises(FetchCorrupt):
        _fetch(root, hub)
    assert _published(root) == []


def test_a_redirect_to_a_host_outside_the_allow_list_is_refused(root: Path) -> None:
    hub = FakeHub(FILES)
    hub.redirect_to = "https://evil.example.invalid/x"
    with pytest.raises(FetchRefused):
        _fetch(root, hub)
    assert _published(root) == []
    assert [r.url.host for r in hub.requests] == ["huggingface.co"]  # the second hop was never requested


def test_a_redirect_to_the_file_host_works_and_only_hosts_are_recorded(root: Path) -> None:
    hub = FakeHub(FILES)
    hub.redirect_to = "https://cdn-lfs.huggingface.co/blob?X-Amz-Signature=SECRETSIG"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn-lfs.huggingface.co":
            hub.requests.append(request)
            return httpx.Response(200, content=PARQUET, headers={"content-length": str(len(PARQUET))})
        return hub._handle(request)

    _fetch_ok = fetch_hf_asset(
        root, "hf:ex-data", client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert _fetch_ok[1] == "downloaded"
    text = (asset_dir(FactoryPaths(root), "ex-data") / PROVENANCE_FILE).read_text()
    assert "SECRETSIG" not in text and "X-Amz" not in text
    assert json.loads(text)["download_hosts"] == ["cdn-lfs.huggingface.co", "huggingface.co"]


def test_a_stop_request_publishes_nothing(root: Path) -> None:
    with pytest.raises(FetchStopped):
        _fetch(root, FakeHub(FILES), should_stop=lambda: True)
    assert _published(root) == []


def test_a_file_that_is_not_parquet_is_refused_whole(root: Path) -> None:
    junk = b"not parquet at all"
    (root / "contracts/hf/allow-list.yaml").write_text(
        _list_text(
            _entry(files=[{"name": "data/train.parquet", "size": len(junk), "sha256": digest_bytes(junk)}])
        )
    )
    with pytest.raises(HfRefused) as exc:
        _fetch(root, FakeHub({"data/train.parquet": junk}))
    assert exc.value.code == "content" and _published(root) == []


# ---- list format -----


def test_the_list_refuses_a_duplicate_id_unknown_fields_anchors_and_unquoted_dates() -> None:
    with pytest.raises(HfRefused):
        parse_allow_list(_list_text(_entry(), _entry()))
    with pytest.raises(HfRefused):
        parse_allow_list(_list_text(_entry(token="x")))
    with pytest.raises(HfRefused):
        parse_allow_list("entries: []\nallowed_licenses: &a []\nother: *a\n")
    with pytest.raises(HfRefused):
        parse_allow_list(_list_text(_entry()).replace("'2026-12-13'", "2026-12-13"))
    assert parse_allow_list("entries: []\n").allowed_licenses == ()
    assert parse_allow_list("entries: []\n").entries == ()


def test_a_broken_list_is_an_error_not_an_empty_list(tmp_path: Path) -> None:
    p = tmp_path / "allow-list.yaml"
    p.write_text("entries: [unclosed\n")
    with pytest.raises(HfRefused) as exc:
        load_allow_list(p)
    assert exc.value.code == "allow_list_invalid"


# ---- inspect -----


def _metadata() -> dict[str, Any]:
    return {
        "sha": COMMIT,
        "gated": False,
        "private": False,
        "cardData": {"license": "apache-2.0", "description": "CARD-TEXT-SENTINEL"},
        "readme": "CARD-TEXT-SENTINEL",
        "siblings": [
            {"rfilename": "data/train.parquet", "size": 1234, "lfs": {"sha256": "c" * 64, "size": 1234}},
            {"rfilename": "data/small.csv", "size": 99},
            {"rfilename": "loader.py", "size": 5},
            {"rfilename": "pytorch_model.bin", "size": 5},
            {"rfilename": "../escape.parquet", "size": 5},
        ],
    }


def test_inspect_proposes_from_metadata_and_never_prints_card_text() -> None:
    hub = FakeHub(FILES)
    hub.metadata = _metadata()
    out = inspect_repo(REPO, COMMIT, allowed_licenses=("apache-2.0",), client_factory=hub.factory())
    assert hub.urls == [f"https://huggingface.co/api/datasets/{REPO}/revision/{COMMIT}?blobs=true"]
    entry = out["entry"]
    assert entry["commit"] == COMMIT and entry["repo"] == REPO and entry["license"] == "apache-2.0"
    assert entry["files"] == [
        {"name": "data/train.parquet", "size": 1234, "sha256": "sha256:" + "c" * 64},
        {"name": "data/small.csv", "size": 99, "sha256": None},  # the hub gives no SHA-256: a person pins it
    ]
    assert entry["approver"] == "" and entry["purpose"] == "" and entry["personal_data"] == "unknown"
    assert out["verdicts"]["license"] == "passes the allowed licenses"
    assert out["verdicts"]["files_refused_by_kind"] == 3
    assert {r["name"] for r in out["refused_files"]} == {
        "loader.py",
        "pytorch_model.bin",
    }  # the unsafe name is not echoed
    text = yaml.safe_dump(out)
    assert "CARD-TEXT-SENTINEL" not in text and "escape" not in text


def test_an_inspect_proposal_is_not_a_valid_entry_until_a_person_fills_it() -> None:
    hub = FakeHub(FILES)
    hub.metadata = _metadata()
    out = inspect_repo(REPO, COMMIT, client_factory=hub.factory())
    with pytest.raises(HfRefused):
        parse_allow_list(yaml.safe_dump({"entries": [out["entry"]]}))
    assert "allowed licenses" in out["verdicts"]["license"]  # nothing is allowed until a person decides


def test_inspect_flags_a_gated_repo_and_a_license_the_gate_refuses() -> None:
    hub = FakeHub(FILES)
    meta = _metadata()
    meta.update(gated="manual", cardData={"license": "cc-by-nc-4.0"})
    hub.metadata = meta
    out = inspect_repo(REPO, COMMIT, allowed_licenses=("cc-by-nc-4.0",), client_factory=hub.factory())
    assert out["entry"]["gated"] is True and "refused" in out["verdicts"]["gated"]
    assert "non-commercial" in out["verdicts"]["license"]


def test_inspect_refuses_an_answer_for_another_commit() -> None:
    hub = FakeHub(FILES)
    hub.metadata = {**_metadata(), "sha": OTHER_COMMIT}
    with pytest.raises(HfRefused) as exc:
        inspect_repo(REPO, COMMIT, client_factory=hub.factory())
    assert exc.value.code == "revision"


def test_inspect_cli_prints_yaml_and_exits_zero(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    hub = FakeHub(FILES)
    hub.metadata = _metadata()
    monkeypatch.setattr(hf_cli, "client_factory", hub.factory())
    app = typer.Typer()
    app.add_typer(hf_cli.hf_app, name="hf")  # as cli/commands/hf.py mounts it
    result = CliRunner().invoke(app, ["hf", "inspect", REPO, "--revision", COMMIT])
    assert result.exit_code == 0, result.output
    proposal = yaml.safe_load(result.output)
    assert proposal["entry"]["commit"] == COMMIT
    assert "CARD-TEXT-SENTINEL" not in result.output
    bad = CliRunner().invoke(app, ["hf", "inspect", REPO, "--revision", "main"])
    assert bad.exit_code == 64


def test_fetch_command_exit_codes(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    hub = FakeHub(FILES)
    monkeypatch.setattr(hf_cli, "client_factory", hub.factory())
    assert hf_cli.fetch_command("hf:ex-data") == 0
    assert hf_cli.fetch_command("hf:ex-data", offline=True) == 0
    assert hf_cli.fetch_command("hf:nope") == 1


# ---- the cached tree is exactly the entry (review fixes) -----


def _tree(root: Path) -> Path:
    return asset_dir(FactoryPaths(root), "ex-data")


def test_the_manifest_is_published_with_the_tree_and_a_missing_copy_is_rewritten(root: Path) -> None:
    hub = FakeHub(FILES)
    _fetch(root, hub)
    copy = FactoryPaths(root).data / "manifests/hf-ex-data.manifest.json"
    assert (_tree(root) / MANIFEST_FILE).read_text() == copy.read_text()
    copy.unlink()  # a crash after the publish but before the copy: the tree is the authority
    n = len(hub.requests)
    _man, how = _fetch(root, hub)
    assert how == "cached" and len(hub.requests) == n and copy.is_file()


def test_a_tree_whose_manifest_differs_from_the_entry_is_not_cached(root: Path) -> None:
    hub = FakeHub(FILES)
    _fetch(root, hub)
    mp = _tree(root) / MANIFEST_FILE
    doc = json.loads(mp.read_text())
    doc["files"][0]["digest"] = digest_bytes(b"other")
    mp.write_text(json.dumps(doc))
    assert _fetch(root, hub)[1] == "downloaded"
    doc = json.loads(mp.read_text())
    doc["source"]["license"] = "mit"
    mp.write_text(json.dumps(doc))
    assert _fetch(root, hub)[1] == "downloaded"
    mp.unlink()
    with pytest.raises(HfRefused):
        _fetch(root, hub, offline=True)
    assert _fetch(root, hub)[1] == "downloaded" and mp.is_file()


def test_an_extra_file_in_the_tree_means_not_cached_and_the_refetch_removes_it(root: Path) -> None:
    hub = FakeHub(FILES)
    _fetch(root, hub)
    (_tree(root) / "evil.py").write_text("print('x')")
    with pytest.raises(HfRefused) as exc:
        _fetch(root, hub, offline=True)
    assert exc.value.code == "offline"
    _man, how = _fetch(root, hub)
    assert how == "downloaded" and not (_tree(root) / "evil.py").exists()
    (_tree(root) / "data/evil.sh").write_text("x")
    assert _fetch(root, hub)[1] == "downloaded" and not (_tree(root) / "data/evil.sh").exists()
    (_tree(root) / "stray-dir").mkdir()
    assert _fetch(root, hub)[1] == "downloaded" and not (_tree(root) / "stray-dir").exists()


def test_a_symlinked_directory_or_file_in_the_tree_is_not_cached(root: Path, tmp_path_factory: Any) -> None:
    hub = FakeHub(FILES)
    _fetch(root, hub)
    outside = tmp_path_factory.mktemp("outside")
    (outside / "train.parquet").write_bytes(PARQUET)  # the same bytes: only the link makes it wrong
    shutil.rmtree(_tree(root) / "data")
    (_tree(root) / "data").symlink_to(outside, target_is_directory=True)
    assert _fetch(root, hub)[1] == "downloaded"
    assert not (_tree(root) / "data").is_symlink() and (outside / "train.parquet").read_bytes() == PARQUET
    (_tree(root) / "data/train.parquet").unlink()
    (_tree(root) / "data/train.parquet").symlink_to(outside / "train.parquet")
    assert _fetch(root, hub)[1] == "downloaded"
    assert not (_tree(root) / "data/train.parquet").is_symlink()


def test_a_symlinked_asset_directory_is_replaced_not_followed(root: Path, tmp_path_factory: Any) -> None:
    hub = FakeHub(FILES)
    _fetch(root, hub)
    outside = tmp_path_factory.mktemp("outside")
    shutil.copytree(_tree(root), outside / "copy")
    shutil.rmtree(_tree(root))
    _tree(root).symlink_to(outside / "copy", target_is_directory=True)
    assert _fetch(root, hub)[1] == "downloaded"
    assert not _tree(root).is_symlink() and (outside / "copy/data/train.parquet").is_file()


def test_a_previous_tree_left_as_old_by_a_crash_is_put_back(root: Path) -> None:
    hub = FakeHub(FILES)
    _fetch(root, hub)
    final = _tree(root)
    final.rename(final.with_name(final.name + ".old"))  # a crash between the two renames
    n = len(hub.requests)
    _man, how = _fetch(root, hub, offline=True)
    assert how == "cached" and len(hub.requests) == n and final.is_dir()
    assert not final.with_name(final.name + ".old").exists()


def test_a_failed_publish_restores_the_previous_copy(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub(FILES)
    _fetch(root, hub)
    (_tree(root) / "evil.py").write_text("x")  # forces a refetch
    real_rename = Path.rename

    def failing(self: Path, target: Any) -> Path:
        if self.name.startswith(".hf-staging-"):
            raise OSError("disk says no")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", failing)
    with pytest.raises(FetchUnavailable):
        _fetch(root, hub)
    monkeypatch.undo()
    assert (_tree(root) / "data/train.parquet").read_bytes() == PARQUET  # the old copy is back
    assert [p.name for p in FactoryPaths(root).raw.iterdir()] == ["hf-ex-data"]


def test_staging_directories_of_dead_processes_are_removed_and_live_ones_kept(root: Path) -> None:
    raw = FactoryPaths(root).raw
    raw.mkdir(parents=True, exist_ok=True)
    dead = raw / ".hf-staging-ex-data-4000000"  # beyond any pid macOS hands out
    live = raw / f".hf-staging-other-{os.getppid()}"  # the parent of this process is alive
    for d in (dead, live):
        (d / "x").mkdir(parents=True)
    _fetch(root, FakeHub(FILES))
    assert not dead.exists() and live.exists()


# ---- cookies, messages, newlines, trust_env (review fixes) -----


def test_a_cookie_the_hub_sets_on_a_redirect_is_neither_stored_nor_sent_and_the_fetch_works(
    root: Path,
) -> None:
    hub = FakeHub(FILES)
    hub.redirect_to = "https://huggingface.co/datasets/cdn-copy"
    hub.set_cookie = "session=HUBCOOKIE; Path=/"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/datasets/cdn-copy":
            hub.requests.append(request)
            return httpx.Response(
                200,
                content=PARQUET,
                headers={"content-length": str(len(PARQUET)), "set-cookie": "a=HUBCOOKIE"},
            )
        return hub._handle(request)

    _man, how = fetch_hf_asset(
        root, "hf:ex-data", client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert how == "downloaded" and len(hub.requests) == 2
    assert all("cookie" not in h for h in hub.headers_seen)
    assert "HUBCOOKIE" not in "".join(p.read_text() for p in _tree(root).glob("*.json"))


def test_a_cookie_header_added_by_a_client_is_removed_but_authorization_is_refused(root: Path) -> None:
    hub = FakeHub(FILES)
    _fetch_ok = fetch_hf_asset(
        root,
        "hf:ex-data",
        client_factory=lambda: httpx.Client(
            transport=httpx.MockTransport(hub._handle), headers={"Cookie": "x=PLANTED"}
        ),
    )
    assert _fetch_ok[1] == "downloaded" and all("cookie" not in h for h in hub.headers_seen)
    for header in ("Authorization", "Proxy-Authorization"):
        with pytest.raises(HfRefused) as exc:
            fetch_hf_asset(
                root,
                "hf:ex-data",
                allow_list=parse_allow_list(_list_text(_entry(commit=OTHER_COMMIT))),
                client_factory=lambda header=header: httpx.Client(
                    transport=httpx.MockTransport(hub._handle), headers={header: "Bearer PLANTED"}
                ),
            )
        assert exc.value.code == "credentials" and "PLANTED" not in str(exc.value)


def test_the_default_client_ignores_the_proxy_environment_and_keeps_no_cookies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:3128")
    url = httpx.URL("https://huggingface.co/x")
    assert httpx.Client(trust_env=True)._transport_for_url(url) is not httpx.Client(trust_env=True)._transport
    plain = default_client()
    assert plain._transport_for_url(url) is plain._transport  # no env proxy is mounted
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"set-cookie": "k=v"})

    client = default_client(transport=httpx.MockTransport(handler))
    client.get("https://huggingface.co/a")
    client.get("https://huggingface.co/b")
    assert len(client.cookies) == 0 and all("cookie" not in r.headers for r in seen)


def test_an_error_message_holds_no_signed_query_no_userinfo_and_no_control_characters(root: Path) -> None:
    hub = FakeHub(FILES)
    hub.redirect_to = "https://cdn-lfs.huggingface.co/blob?X-Amz-Signature=SECRETSIG"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cdn-lfs.huggingface.co":
            return httpx.Response(500)
        return hub._handle(request)

    with pytest.raises(FetchUnavailable) as exc:
        fetch_hf_asset(
            root, "hf:ex-data", client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler))
        )
    assert str(exc.value) == "HTTP 500 for https://cdn-lfs.huggingface.co/blob"
    hub.redirect_to = (
        "https://cdn-lfs.huggingface.co/blob?X-Amz-Signature=SECRETSIG\x1b[31m"  # httpx refuses it
    )
    with pytest.raises(FetchUnavailable) as exc3:
        fetch_hf_asset(
            root, "hf:ex-data", client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler))
        )
    assert "SECRETSIG" not in str(exc3.value) and "\x1b" not in str(exc3.value).replace("\\x1b", "")
    hub.redirect_to = "http://user:pw@huggingface.co/x?sig=SECRETSIG"  # not HTTPS
    with pytest.raises(FetchRefused) as exc2:
        _fetch(root, hub)
    assert "SECRETSIG" not in str(exc2.value) and "pw" not in str(exc2.value).replace("HTTPS", "")


def test_scrub_text_and_scrub_url_directly() -> None:
    assert scrub_url("https://u:p@h.example/a/b?sig=S#f") == "https://h.example/a/b"
    out = scrub_text("x \x1b[31m\x00‮ y https://h.example/p?q=SECRET z")
    assert "SECRET" not in out and "\x1b" not in out and "\x00" not in out and "‮" not in out
    assert len(scrub_text("a" * 5000)) < 300
    assert scrub_url("https://[bad/x") == "<unparsable URL>"


def test_a_content_length_that_is_not_a_number_is_corrupt(root: Path) -> None:
    hub = FakeHub(FILES)
    hub.extra_headers = {"content-length": "12abc"}
    with pytest.raises(FetchCorrupt) as exc:
        _fetch(root, hub)
    assert "12abc" not in str(exc.value) and _published(root) == []


def test_a_trailing_newline_never_passes_a_pattern(root: Path) -> None:
    hub = FakeHub(FILES)
    for revision in (COMMIT + "\n", "\n" + COMMIT, COMMIT + " "):
        with pytest.raises(HfRefused) as exc:
            inspect_repo(REPO, revision, client_factory=hub.factory())
        assert exc.value.code == "revision"
    with pytest.raises(HfRefused) as exc3:
        inspect_repo(REPO + "\n", COMMIT, client_factory=hub.factory())
    assert exc3.value.code == "usage" and hub.requests == []
    for ref in ("hf:ex-data\n", "hf:ex-data ", "hf:\nex-data"):
        with pytest.raises(HfRefused) as exc4:
            _fetch(root, hub, ref)
        assert exc4.value.code == "unlisted" and "ex-data" not in str(exc4.value)
    for field, value in (
        ("commit", COMMIT + "\n"),
        ("id", "ex-data\n"),
        ("license", "mit\n"),
        ("date", "2026-12-13\n"),
    ):
        with pytest.raises(HfRefused):
            parse_allow_list(_list_text(_entry(**{field: value})))
    assert check_file_name("dataset", "a.csv\n") is not None


def test_inspect_cli_with_a_newline_in_the_revision_is_a_clean_refusal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    hub = FakeHub(FILES)
    monkeypatch.setattr(hf_cli, "client_factory", hub.factory())
    app = typer.Typer()
    app.add_typer(hf_cli.hf_app, name="hf")
    result = CliRunner().invoke(app, ["hf", "inspect", REPO, "--revision", COMMIT + "\n"])
    assert result.exit_code == 64
    assert "Traceback" not in result.output and hub.requests == []


def test_inspect_turns_an_invalid_url_into_a_refusal() -> None:
    def invalid() -> httpx.Client:
        client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))

        def boom(*a: Any, **k: Any) -> Any:
            raise httpx.InvalidURL("bad")

        client.stream = boom  # type: ignore[method-assign]
        return client

    with pytest.raises(HfRefused) as exc:
        inspect_repo(REPO, COMMIT, client_factory=invalid)
    assert exc.value.code == "usage"


# ---- the list loader and the entry gates (review fixes) -----


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# only a comment\n",
        "entries:\n",
        "entries: []\nallowed_licenses:\n",
        "entries: []\nentries: []\n",
        "allowed_licenses: [mit]\nallowed_licenses: [apache-2.0]\n",
        "base: &b {a: 1}\nentries: []\n",
        "entries: []\n<<: {allowed_licenses: [mit]}\n",
        "[]\n",
    ],
)
def test_a_list_that_is_empty_null_duplicated_or_merged_is_an_error_not_an_empty_list(text: str) -> None:
    with pytest.raises(HfRefused) as exc:
        parse_allow_list(text)
    assert exc.value.code == "allow_list_invalid"


def test_a_duplicate_key_inside_an_entry_is_refused() -> None:
    text = _list_text(_entry()).replace("  kind: dataset\n", "  kind: dataset\n  kind: model\n", 1)
    assert text.count("kind:") == 2
    with pytest.raises(HfRefused):
        parse_allow_list(text)


def test_an_oversized_list_is_refused_from_its_size(tmp_path: Path) -> None:
    p = tmp_path / "allow-list.yaml"
    p.write_text("# " + "x" * (MAX_ALLOW_LIST_BYTES + 1) + "\nentries: []\n")
    with pytest.raises(HfRefused) as exc:
        load_allow_list(p)
    assert "too large" in str(exc.value)


def test_a_listed_json_over_the_scan_cap_is_refused_before_any_request(root: Path) -> None:
    cfg = json.dumps({"k": 1}).encode()
    files = [
        {"name": "config.json", "size": MAX_JSON_SCAN_BYTES + 1, "sha256": digest_bytes(cfg)},
    ]
    (root / "contracts/hf/allow-list.yaml").write_text(_list_text(_entry(kind="model", files=files)))
    hub = FakeHub({})
    with pytest.raises(HfRefused) as exc:
        _fetch(root, hub)
    assert exc.value.code == "file_too_large" and hub.requests == []


def test_two_listed_files_that_differ_only_in_case_are_refused_before_any_request(root: Path) -> None:
    files = [
        {"name": "Data.csv", "size": 3, "sha256": digest_bytes(b"abc")},
        {"name": "data.csv", "size": 3, "sha256": digest_bytes(b"abd")},
    ]
    (root / "contracts/hf/allow-list.yaml").write_text(_list_text(_entry(files=files)))
    hub = FakeHub({})
    with pytest.raises(HfRefused) as exc:
        _fetch(root, hub)
    assert exc.value.code == "file_collision" and hub.requests == []
