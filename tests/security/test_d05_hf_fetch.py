"""D05-S2 (ADR-0087): the Hugging Face import refuses a license that is not allowed, pickle, code, `auto_map`
and files that are too large, sends no token and records none. No network: an httpx MockTransport stands in
for the hub, and the credentials the environment, the token file and netrc could hold are planted to show they
are not read."""

from __future__ import annotations

import io
import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from typer.testing import CliRunner

from mlops_factory.canonical import digest_bytes
from mlops_factory.data import hf_cli
from mlops_factory.data.fetch import FetchRefused
from mlops_factory.data.hf import default_client, fetch_hf_asset, inspect_repo
from mlops_factory.data.hf_allowlist import (
    MAX_ENTRY_BYTES,
    MAX_FILE_BYTES,
    HfRefused,
    check_file_name,
    license_verdict,
)
from mlops_factory.paths import FactoryPaths

COMMIT = "a" * 40
SECRET = "hf_SECRETTOKENVALUE0123456789"


def _parquet() -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.table({"x": [1, 2, 3]}), buf)
    return buf.getvalue()


def _safetensors() -> bytes:
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00"


def _json(doc: Any) -> bytes:
    return json.dumps(doc).encode()


PARQUET = _parquet()
WEIGHTS = _safetensors()
CONFIG = _json({"hidden_size": 4, "model_type": "bert"})
TOKENIZER = _json({"version": "1.0", "model": {"type": "WordPiece"}})


class Hub:
    """A fake hub: serves `files` for (kind, repo, commit), records every request."""

    def __init__(self, files: dict[str, bytes], *, kind: str, repo: str = "org/thing") -> None:
        self.files, self.kind, self.repo = files, kind, repo
        self.requests: list[httpx.Request] = []
        self.metadata: dict[str, Any] = {}

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.startswith("/api/"):
            return httpx.Response(200, json=self.metadata)
        base = f"/datasets/{self.repo}" if self.kind == "dataset" else f"/{self.repo}"
        prefix = f"{base}/resolve/{COMMIT}/"
        body = self.files.get(path.removeprefix(prefix)) if path.startswith(prefix) else None
        if body is None:
            return httpx.Response(404)
        return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

    def factory(self) -> Callable[[], httpx.Client]:
        return lambda: httpx.Client(transport=httpx.MockTransport(self._handle))


def _files_entry(files: dict[str, bytes]) -> list[dict[str, Any]]:
    return [{"name": n, "size": len(b), "sha256": digest_bytes(b)} for n, b in files.items()]


def _entry(
    files: dict[str, bytes], *, kind: str = "dataset", sizes: dict[str, int] | None = None, **changes: Any
) -> dict[str, Any]:
    listed = _files_entry(files)
    for f in listed:
        if sizes and f["name"] in sizes:
            f["size"] = sizes[f["name"]]
    entry: dict[str, Any] = {
        "id": "thing",
        "kind": kind,
        "repo": "org/thing",
        "commit": COMMIT,
        "files": listed,
        "license": "apache-2.0",
        "purpose": "test fixture",
        "personal_data": "no",
        "approver": "a test person",
        "date": "2026-12-13",
    }
    entry.update(changes)
    return entry


def _setup(tmp_path: Path, entry: dict[str, Any], licenses: tuple[str, ...] = ("apache-2.0", "mit")) -> Path:
    (tmp_path / "contracts/hf").mkdir(parents=True, exist_ok=True)
    (tmp_path / "contracts/hf/allow-list.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "factory.hf-allow-list/v1",
                "allowed_licenses": list(licenses),
                "entries": [entry],
            }
        )
    )
    return tmp_path


def _published(root: Path) -> list[str]:
    raw = FactoryPaths(root).raw
    return sorted(p.name for p in raw.iterdir()) if raw.exists() else []


def _all_bytes(root: Path) -> bytes:
    return b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file())


# ---- the license gate -----


@pytest.mark.parametrize(
    "license_id",
    [
        "other",
        "none",
        "unknown",
        "OTHER",
        "cc-by-nc-4.0",
        "cc-by-nc-sa-4.0",
        "cc-by-nc-nd-3.0",
        "CC-BY-NC-4.0",
        "llama2",
        "gemma",
        "custom",
        "research-only",
    ],
)
def test_a_forbidden_license_is_refused_even_when_a_person_listed_it(tmp_path: Path, license_id: str) -> None:
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}, license=license_id), licenses=(license_id,))
    hub = Hub({"d.parquet": PARQUET}, kind="dataset")
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert exc.value.code == "license"
    assert hub.requests == [] and _published(root) == []


def test_a_license_outside_the_allowed_set_is_refused_and_an_empty_set_admits_nothing(tmp_path: Path) -> None:
    for licenses in ((), ("mit",)):
        root = _setup(
            tmp_path, _entry({"d.parquet": PARQUET}), licenses=licenses
        )  # apache-2.0 is not allowed
        hub = Hub({"d.parquet": PARQUET}, kind="dataset")
        with pytest.raises(HfRefused) as exc:
            fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
        assert exc.value.code == "license" and hub.requests == []


def test_an_allowed_license_passes_the_gate_and_the_fetch_goes_through(tmp_path: Path) -> None:
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}))
    hub = Hub({"d.parquet": PARQUET}, kind="dataset")
    _man, how = fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert how == "downloaded" and len(hub.requests) == 1


def test_license_verdict_function_directly() -> None:
    assert license_verdict("mit", ("MIT",)) is None
    assert license_verdict("mit", ()) is not None
    assert license_verdict("cc-by-nc-4.0", ("cc-by-nc-4.0",)) is not None
    assert license_verdict("", ("",)) is not None


@pytest.mark.parametrize("personal", ["yes", "unknown"])
def test_personal_data_needs_a_persons_acceptance(tmp_path: Path, personal: str) -> None:
    hub = Hub({"d.parquet": PARQUET}, kind="dataset")
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}, personal_data=personal))
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert exc.value.code == "personal_data" and hub.requests == []
    root = _setup(
        tmp_path, _entry({"d.parquet": PARQUET}, personal_data=personal, personal_data_accepted_by="a person")
    )
    _man, how = fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert how == "downloaded"


# ---- formats: pickle, code, remote code -----


REFUSED_FOR_MODELS = [
    "pytorch_model.bin",
    "model.pt",
    "model.pth",
    "model.ckpt",
    "weights.pkl",
    "weights.pickle",
    "weights.joblib",
    "weights.npy",
    "weights.npz",
    "model.h5",
    "model.onnx",
    "model.gguf",
    "modeling_custom.py",
    "configuration_custom.py",
    "tokenization.py",
    "setup.py",
    "libx.so",
    "libx.dylib",
    "run.sh",
    "bundle.zip",
    "bundle.tar.gz",
    "README.md",
    "train.parquet",
    "model.safetensors.pkl",
    "MODEL.BIN",
    "Model.PY",
]


@pytest.mark.parametrize("name", REFUSED_FOR_MODELS)
def test_a_model_may_carry_only_safetensors_config_and_tokenizer(tmp_path: Path, name: str) -> None:
    files = {"model.safetensors": WEIGHTS, name: b"x"}
    root = _setup(tmp_path, _entry(files, kind="model"))
    hub = Hub(files, kind="model")
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert exc.value.code == "file_kind"
    assert hub.requests == [] and _published(root) == []


@pytest.mark.parametrize(
    "name",
    [
        "a.pkl",
        "a.bin",
        "a.pt",
        "a.joblib",
        "a.py",
        "a.npy",
        "a.json",
        "a.safetensors",
        "a.txt",
        "a.parquet.pkl",
    ],
)
def test_a_dataset_may_carry_only_parquet_and_csv(tmp_path: Path, name: str) -> None:
    files = {name: b"x"}
    root = _setup(tmp_path, _entry(files))
    hub = Hub(files, kind="dataset")
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert exc.value.code == "file_kind" and hub.requests == []


@pytest.mark.parametrize(
    "name",
    ["../escape.parquet", "/abs.parquet", "a/../b.parquet", "a\\b.parquet", "a//b.parquet", ".hidden.csv"],
)
def test_an_unsafe_file_name_is_refused_without_being_echoed(tmp_path: Path, name: str) -> None:
    files = {name: b"x"}
    root = _setup(tmp_path, _entry(files))
    hub = Hub(files, kind="dataset")
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert exc.value.code == "file_kind" and name not in str(exc.value) and hub.requests == []
    assert check_file_name("dataset", name) is not None


def test_a_safe_model_is_fetched_as_a_positive_control(tmp_path: Path) -> None:
    files = {"model.safetensors": WEIGHTS, "config.json": CONFIG, "tokenizer.json": TOKENIZER}
    root = _setup(tmp_path, _entry(files, kind="model"))
    hub = Hub(files, kind="model")
    _man, how = fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert how == "downloaded"
    assert [r.url.path for r in hub.requests] == [f"/org/thing/resolve/{COMMIT}/{n}" for n in files]


@pytest.mark.parametrize(
    "config",
    [
        {"auto_map": {"AutoModel": "modeling_x.X"}},
        {"model_type": "bert", "nested": {"deeper": [{"auto_map": {}}]}},
        {"trust_remote_code": True},
        {"trust_remote_code": False},
        {"custom_pipelines": {"x": {}}},
    ],
)
def test_a_config_that_asks_for_remote_code_is_refused_and_nothing_is_published(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    files = {"model.safetensors": WEIGHTS, "config.json": _json(config)}
    root = _setup(tmp_path, _entry(files, kind="model"))
    hub = Hub(files, kind="model")
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert exc.value.code == "remote_code"
    assert _published(root) == []
    assert not (FactoryPaths(root).data / "manifests/hf-thing.manifest.json").exists()


def test_a_tokenizer_config_with_auto_map_is_refused_too(tmp_path: Path) -> None:
    files = {"tokenizer_config.json": _json({"auto_map": {"AutoTokenizer": ["t.py", None]}})}
    root = _setup(tmp_path, _entry(files, kind="model"))
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=Hub(files, kind="model").factory())
    assert exc.value.code == "remote_code" and _published(root) == []


def test_a_json_that_cannot_be_checked_is_refused(tmp_path: Path) -> None:
    files = {"config.json": b"{ not json"}
    root = _setup(tmp_path, _entry(files, kind="model"))
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=Hub(files, kind="model").factory())
    assert exc.value.code == "content" and _published(root) == []


@pytest.mark.parametrize(
    "payload",
    [
        b"\x80\x04\x95pickle-protocol-4-bytes" + b"\x00" * 16,
        b"PK\x03\x04zip",
        b"{}",
        struct.pack("<Q", 10**12) + b"{}",
    ],
)
def test_bytes_that_are_not_safetensors_are_refused_whatever_they_are_named(
    tmp_path: Path, payload: bytes
) -> None:
    files = {"model.safetensors": payload}
    root = _setup(tmp_path, _entry(files, kind="model"))
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=Hub(files, kind="model").factory())
    assert exc.value.code == "content" and _published(root) == []


def test_pickle_bytes_named_parquet_are_refused(tmp_path: Path) -> None:
    files = {"d.parquet": b"\x80\x04\x95" + b"\x00" * 32}
    root = _setup(tmp_path, _entry(files))
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=Hub(files, kind="dataset").factory())
    assert exc.value.code == "content" and _published(root) == []


# ---- size -----


def test_a_file_over_the_cap_is_refused_before_any_request(tmp_path: Path) -> None:
    for kind, name in (("dataset", "d.parquet"), ("model", "model.safetensors")):
        files = {name: PARQUET if kind == "dataset" else WEIGHTS}
        root = _setup(tmp_path, _entry(files, kind=kind, sizes={name: MAX_FILE_BYTES[kind] + 1}))
        hub = Hub(files, kind=kind)
        with pytest.raises(HfRefused) as exc:
            fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
        assert exc.value.code == "file_too_large"
        assert hub.requests == [] and _published(root) == []


def test_an_entry_over_the_total_cap_is_refused_before_any_request(tmp_path: Path) -> None:
    names = [f"model-0000{i}.safetensors" for i in range(3)]
    files = {n: WEIGHTS for n in names}
    root = _setup(tmp_path, _entry(files, kind="model", sizes={n: MAX_FILE_BYTES["model"] for n in names}))
    assert 3 * MAX_FILE_BYTES["model"] > MAX_ENTRY_BYTES
    hub = Hub(files, kind="model")
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert exc.value.code == "file_too_large" and hub.requests == []


def test_a_hub_that_serves_more_than_the_listed_size_is_stopped_at_the_listed_size(tmp_path: Path) -> None:
    served = PARQUET + b"\x00" * 100_000
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}))
    hub = Hub({"d.parquet": served}, kind="dataset")
    with pytest.raises(FetchRefused):
        fetch_hf_asset(root, "hf:thing", client_factory=hub.factory())
    assert _published(root) == []


# ---- no token sent, none recorded -----


@pytest.fixture
def credentials(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> str:
    """Plant a token everywhere a hub client looks for one: the environment, the token file and netrc."""
    home = tmp_path_factory.mktemp("home")
    (home / ".cache/huggingface").mkdir(parents=True)
    (home / ".cache/huggingface/token").write_text(SECRET)
    (home / ".netrc").write_text(f"machine huggingface.co login user password {SECRET}\n")
    (home / ".netrc").chmod(0o600)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HF_HOME", str(home / ".cache/huggingface"))
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        monkeypatch.setenv(var, SECRET)
    monkeypatch.setenv("NETRC", str(home / ".netrc"))
    return SECRET


def _no_credentials(requests: list[httpx.Request]) -> None:
    assert requests
    for r in requests:
        names = {k.lower() for k in r.headers}
        assert not names & {"authorization", "cookie", "proxy-authorization"}, names
        assert SECRET not in str(r.url) and SECRET not in repr(dict(r.headers))
        assert r.url.username == "" and r.url.password == ""


def test_the_default_client_sends_no_token_from_the_environment_the_token_file_or_netrc(
    tmp_path: Path, credentials: str
) -> None:
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}))
    hub = Hub({"d.parquet": PARQUET}, kind="dataset")
    fetch_hf_asset(
        root, "hf:thing", client_factory=lambda: default_client(transport=httpx.MockTransport(hub._handle))
    )
    _no_credentials(hub.requests)
    hub.metadata = {"sha": COMMIT, "cardData": {"license": "mit"}, "siblings": []}
    inspect_repo(
        "org/thing",
        COMMIT,
        client_factory=lambda: default_client(transport=httpx.MockTransport(hub._handle)),
    )
    assert len(hub.requests) == 2
    _no_credentials(hub.requests)


def test_a_client_that_would_send_a_credential_is_stopped_before_the_request(
    tmp_path: Path, credentials: str
) -> None:
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}))
    hub = Hub({"d.parquet": PARQUET}, kind="dataset")

    def leaky() -> httpx.Client:
        return httpx.Client(
            transport=httpx.MockTransport(hub._handle), headers={"Authorization": f"Bearer {credentials}"}
        )

    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=leaky)
    assert exc.value.code == "credentials" and hub.requests == [] and _published(root) == []
    assert credentials not in str(exc.value)
    with pytest.raises(HfRefused):
        inspect_repo("org/thing", COMMIT, client_factory=leaky)
    assert hub.requests == []


def test_no_written_file_holds_a_token_and_no_output_either(
    tmp_path: Path, credentials: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}))
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    hub = Hub({"d.parquet": PARQUET}, kind="dataset")
    hub.metadata = {"sha": COMMIT, "cardData": {"license": "mit"}, "siblings": []}
    monkeypatch.setattr(
        hf_cli, "client_factory", lambda: default_client(transport=httpx.MockTransport(hub._handle))
    )
    assert hf_cli.fetch_command("hf:thing") == 0
    import typer

    app = typer.Typer()
    app.add_typer(hf_cli.hf_app, name="hf")
    out = CliRunner().invoke(app, ["hf", "inspect", "org/thing", "--revision", COMMIT])
    assert out.exit_code == 0
    _no_credentials(hub.requests)
    # the project tree (the raw tree, the manifest, the provenance and the allow-list) holds no token or query
    blob = _all_bytes(root)
    assert SECRET.encode() not in blob and b"Bearer" not in blob and b"X-Amz" not in blob
    assert SECRET not in out.output
    prov = json.loads((FactoryPaths(root).raw / "hf-thing" / "provenance.json").read_text())
    assert prov["anonymous"] is True


def test_a_refusal_message_does_not_carry_a_token(tmp_path: Path, credentials: str) -> None:
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}, license="other"), licenses=("other",))
    with pytest.raises(HfRefused) as exc:
        fetch_hf_asset(root, "hf:thing", client_factory=Hub({}, kind="dataset").factory())
    assert credentials not in str(exc.value)


def test_a_cookie_set_by_the_hub_is_never_sent_back_or_recorded(tmp_path: Path) -> None:
    """A hub that sets a cookie on every answer (and on a same-host redirect) does not break the fetch, and
    the cookie is in no request header and no written file."""
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}))
    hub = Hub({"d.parquet": PARQUET}, kind="dataset")
    state = {"redirected": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("d.parquet") and not state["redirected"]:
            hub.requests.append(request)
            state["redirected"] = True
            return httpx.Response(
                302,
                headers={"location": "https://huggingface.co/again/d.parquet", "set-cookie": "s=COOKIEVALUE"},
            )
        if request.url.path == "/again/d.parquet":
            hub.requests.append(request)
            return httpx.Response(
                200,
                content=PARQUET,
                headers={"content-length": str(len(PARQUET)), "set-cookie": "t=COOKIEVALUE"},
            )
        return hub._handle(request)

    _man, how = fetch_hf_asset(
        root, "hf:thing", client_factory=lambda: default_client(transport=httpx.MockTransport(handler))
    )
    assert how == "downloaded" and len(hub.requests) == 2
    assert all("cookie" not in r.headers for r in hub.requests)
    assert b"COOKIEVALUE" not in _all_bytes(root)


def test_a_dead_host_refusal_message_names_no_remote_text(tmp_path: Path) -> None:
    root = _setup(tmp_path, _entry({"d.parquet": PARQUET}))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://evil.invalid/x?token=REMOTESECRET"})

    with pytest.raises(FetchRefused) as exc:
        fetch_hf_asset(
            root, "hf:thing", client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler))
        )
    assert "REMOTESECRET" not in str(exc.value) and _published(root) == []
