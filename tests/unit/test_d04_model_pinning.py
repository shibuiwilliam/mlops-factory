"""D04 (ADR-0087): the pinned-model fetch checks the models.yaml version and the lock, sends no
environment token, and names the case explicitly. No network: a fake downloader, and a mock transport."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from mlops_factory.canonical import digest_bytes
from mlops_factory.data.fetch import FetchError
from mlops_factory.data.materialize import fetch_model, model_case
from mlops_factory.paths import FactoryPaths

MODEL = "all-MiniLM-L6-v2"  # a model the nlp case descriptor lists
REV_A = "a" * 40
REV_B = "b" * 40
FILES = {"model.safetensors": b"weights-v1", "config.json": b'{"k": 1}'}
SPEC: dict[str, Any] = {
    "repo_id": "example-org/example-model",
    "revision": REV_A,
    "license": "apache-2.0",
    "allow_patterns": ["model.safetensors", "config.json"],
    "loader": "test",
    "limits": "test model",
}


def _write_spec(root: Path, **changes: Any) -> dict[str, Any]:
    spec = {**SPEC, **changes}
    (root / "assets").mkdir(parents=True, exist_ok=True)
    (root / "assets/models.yaml").write_text(
        yaml.safe_dump({"schema_version": "factory.models/v1", "models": {MODEL: spec}})
    )
    return spec


def _write_lock(root: Path, files: dict[str, bytes], asset: str = f"model-{MODEL.lower()}") -> None:
    lock = {
        "schema_version": "factory.assets-lock/v1",
        "files": {f"{asset}/{k}": digest_bytes(v) for k, v in files.items()},
    }
    (root / "assets/assets.lock.json").write_text(json.dumps(lock))


class FakeDownloader:
    """Stands in for snapshot_download: writes `files` into local_dir and records what it was called with."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.calls: list[dict[str, Any]] = []
        self.env_seen: list[dict[str, str | None]] = []

    def __call__(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        self.env_seen.append({k: os.environ.get(k) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")})
        out = Path(kwargs["local_dir"])
        out.mkdir(parents=True, exist_ok=True)
        for name, data in self.files.items():
            (out / name).write_bytes(data)
        return str(out)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # fetch_model sets these two for the hub client; monkeypatch restores them after the test
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
    _write_spec(tmp_path)
    _write_lock(tmp_path, FILES)
    return tmp_path


def _local(root: Path) -> Path:
    return FactoryPaths(root).models / MODEL


def test_d04_s1_version_change_is_not_cached(root: Path) -> None:
    dl = FakeDownloader(FILES)
    man, how = fetch_model(root, MODEL, downloader=dl)
    assert how == "downloaded" and len(dl.calls) == 1
    assert fetch_model(root, MODEL, downloader=dl)[1] == "cached"
    assert len(dl.calls) == 1  # the unchanged version is not fetched again

    # models.yaml now names another commit: the stored copy is not the version asked for
    _write_spec(root, revision=REV_B)
    with pytest.raises(FetchError, match="no verified local copy of revision " + REV_B):
        fetch_model(root, MODEL, offline=True, downloader=dl)
    assert len(dl.calls) == 1  # offline: nothing fetched, nothing reported as cached

    _, how = fetch_model(root, MODEL, downloader=dl)  # same bytes, still pinned by the lock
    assert how == "downloaded" and len(dl.calls) == 2
    assert dl.calls[1]["revision"] == REV_B
    stored = json.loads(
        (FactoryPaths(root).data / "manifests" / f"model-{MODEL.lower()}.manifest.json").read_text()
    )
    assert f"revision {REV_B}" in stored["notes"]
    assert man.source.url.endswith(REV_A)


def test_d04_s1_other_repo_or_file_set_is_not_cached(root: Path) -> None:
    dl = FakeDownloader(FILES)
    fetch_model(root, MODEL, downloader=dl)
    _write_spec(root, repo_id="other-org/other-model")
    with pytest.raises(FetchError, match="no verified local copy"):
        fetch_model(root, MODEL, offline=True, downloader=dl)
    _write_spec(root, allow_patterns=["model.safetensors", "config.json", "vocab.txt"])
    with pytest.raises(FetchError, match="no verified local copy"):
        fetch_model(root, MODEL, offline=True, downloader=dl)
    _write_spec(
        root, allow_patterns=["model.safetensors"]
    )  # the copy holds a file the entry no longer asks for
    with pytest.raises(FetchError, match="no verified local copy"):
        fetch_model(root, MODEL, offline=True, downloader=dl)


def test_d04_s1_local_file_differing_from_lock_is_refused(root: Path) -> None:
    dl = FakeDownloader(FILES)
    fetch_model(root, MODEL, downloader=dl)
    (_local(root) / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(FetchError, match=r"model\.safetensors: local file differs from the pinned value"):
        fetch_model(root, MODEL, downloader=dl)
    with pytest.raises(FetchError, match="differs from the pinned value"):
        fetch_model(root, MODEL, offline=True, downloader=dl)
    assert len(dl.calls) == 1  # the tampered copy was neither used nor silently replaced
    assert (_local(root) / "model.safetensors").read_bytes() == b"tampered"


def test_d04_s1_manifest_disagreeing_with_lock_is_refused(root: Path) -> None:
    dl = FakeDownloader(FILES)
    fetch_model(root, MODEL, downloader=dl)
    # the lock was changed to another digest: the manifest and the file no longer match what is pinned
    _write_lock(root, {**FILES, "config.json": b"something else"})
    with pytest.raises(FetchError, match=r"config\.json: manifest digest differs from the pinned value"):
        fetch_model(root, MODEL, offline=True, downloader=dl)


def test_d04_s1_missing_lock_entry_is_not_cached(root: Path) -> None:
    dl = FakeDownloader(FILES)
    fetch_model(root, MODEL, downloader=dl)
    _write_lock(root, {"model.safetensors": FILES["model.safetensors"]})  # no pin for config.json
    with pytest.raises(FetchError, match="no verified local copy"):
        fetch_model(root, MODEL, offline=True, downloader=dl)


def test_d04_s1_downloaded_file_differing_from_lock_is_refused(root: Path) -> None:
    dl = FakeDownloader({**FILES, "model.safetensors": b"other weights"})
    with pytest.raises(FetchError, match=r"model\.safetensors: digest differs from the pinned value"):
        fetch_model(root, MODEL, downloader=dl)
    paths = FactoryPaths(root)
    assert not _local(root).exists()  # nothing published
    assert not list(paths.models.glob(".incoming-*"))  # staging cleaned up
    assert not (paths.data / "manifests" / f"model-{MODEL.lower()}.manifest.json").exists()


def test_d04_s1_downloader_gets_token_false_and_an_explicit_endpoint(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret_from_environment")
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example")
    dl = FakeDownloader(FILES)
    fetch_model(root, MODEL, downloader=dl)
    assert dl.calls[0]["token"] is False  # explicit anonymous request
    assert dl.calls[0]["endpoint"] == "https://huggingface.co"  # not whatever the environment holds
    # the caller's environment is neither scrubbed nor rewritten (no race with other threads)
    assert dl.env_seen[0]["HF_TOKEN"] == "hf_secret_from_environment"
    assert os.environ["HF_TOKEN"] == "hf_secret_from_environment"
    assert os.environ["HF_ENDPOINT"] == "https://mirror.example"


def test_d04_s1_default_downloader_is_anonymous(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    calls: list[dict[str, Any]] = []

    def fake_snapshot(**kwargs: Any) -> str:
        calls.append(kwargs)
        return FakeDownloader(FILES)(**kwargs)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    _, how = fetch_model(root, MODEL)  # no downloader given: the default path
    assert how == "downloaded"
    assert calls[0]["token"] is False and calls[0]["endpoint"] == "https://huggingface.co"
    assert calls[0]["revision"] == REV_A


def _hostile_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every place the hub client or httpx could take a credential from. Returns the secrets."""
    home = tmp_path / "home"
    (home / ".cache/huggingface").mkdir(parents=True)
    (home / ".netrc").write_text("machine huggingface.co login u password NETRC_SECRET\n")
    (home / ".netrc").chmod(0o600)
    (home / ".cache/huggingface/token").write_text("hf_HOMEFILE_SECRET")
    tokfile = tmp_path / "tokfile"
    tokfile.write_text("hf_TOKENFILE_SECRET")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HF_TOKEN_PATH", str(tokfile))
    monkeypatch.setenv("HF_TOKEN", "hf_ENV_SECRET")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_ENV2_SECRET")
    return ["hf_HOMEFILE_SECRET", "hf_TOKENFILE_SECRET", "hf_ENV_SECRET", "hf_ENV2_SECRET", "NETRC_SECRET"]


def _fetch_through_fake_transport(root: Path, downloader: Any = None) -> list[Any]:
    import httpx2
    from huggingface_hub import utils
    from huggingface_hub.errors import LocalEntryNotFoundError
    from huggingface_hub.utils._http import default_client_factory

    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(404, json={"error": "fake transport"})

    utils.set_client_factory(
        lambda: httpx2.Client(transport=httpx2.MockTransport(handler), follow_redirects=True)
    )
    try:
        with pytest.raises(LocalEntryNotFoundError):  # the fake transport knows no such repo
            if downloader is None:
                fetch_model(root, MODEL)  # the default downloader: the real snapshot_download
            else:
                fetch_model(root, MODEL, downloader=downloader)
    finally:
        utils.set_client_factory(default_client_factory)
    return seen


def test_d04_s1_real_hub_client_sends_no_credential_from_env_file_or_netrc(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets = _hostile_credentials(tmp_path, monkeypatch)
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example")  # env endpoint must not redirect the fetch
    seen = _fetch_through_fake_transport(root)
    assert seen, "the real client made no request through the fake transport"
    assert {r.url.host for r in seen} == {"huggingface.co"}
    for r in seen:
        assert "authorization" not in {k.lower() for k in r.headers}
        text = str(r.headers) + str(r.url)
        assert not [x for x in secrets if x in text]


def test_d04_s1_control_the_probe_does_see_a_token_file_without_token_false(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `token=False` the same setup leaks the token file, so the test above has the power to fail."""
    from huggingface_hub import snapshot_download

    _hostile_credentials(tmp_path, monkeypatch)

    def leaky(**kwargs: Any) -> Any:
        kwargs.pop("token")
        return snapshot_download(**kwargs)

    seen = _fetch_through_fake_transport(root, downloader=leaky)
    assert any("authorization" in {k.lower() for k in r.headers} for r in seen)


def _cached(root: Path) -> FakeDownloader:
    dl = FakeDownloader(FILES)
    fetch_model(root, MODEL, downloader=dl)
    return dl


def test_d04_s1_cached_tree_with_extra_file_is_refused(root: Path) -> None:
    dl = _cached(root)
    (_local(root) / "tokenizer.json").write_bytes(b"{}")
    with pytest.raises(FetchError, match=r"files the manifest does not list: \['tokenizer\.json'\]"):
        fetch_model(root, MODEL, offline=True, downloader=dl)
    sub = _local(root) / "nested"
    sub.mkdir()
    (sub / "x.txt").write_text("x")
    (_local(root) / "tokenizer.json").unlink()
    with pytest.raises(FetchError, match=r"nested/x\.txt"):
        fetch_model(root, MODEL, offline=True, downloader=dl)


def test_d04_s1_cached_tree_with_forbidden_suffix_or_symlink_is_refused(root: Path, tmp_path: Path) -> None:
    dl = _cached(root)
    (_local(root) / "model.bin").write_bytes(b"x")
    with pytest.raises(FetchError, match=r"refused non-safetensors file model\.bin"):
        fetch_model(root, MODEL, offline=True, downloader=dl)
    (_local(root) / "model.bin").unlink()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(FILES["model.safetensors"])  # same bytes, so the digest would match
    (_local(root) / "model.safetensors").unlink()
    (_local(root) / "model.safetensors").symlink_to(outside)
    with pytest.raises(FetchError, match=r"model\.safetensors is a symlink"):
        fetch_model(root, MODEL, offline=True, downloader=dl)


def test_d04_s1_hub_metadata_is_not_published_and_does_not_break_the_cache(root: Path) -> None:
    class WithMetadata(FakeDownloader):
        def __call__(self, **kwargs: Any) -> str:
            out = super().__call__(**kwargs)
            meta = Path(kwargs["local_dir"]) / ".cache/huggingface/download"
            meta.mkdir(parents=True)
            (meta / "model.safetensors.metadata").write_text("etag")
            return out

    man, how = fetch_model(root, MODEL, downloader=WithMetadata(FILES))
    assert how == "downloaded"
    published = sorted(p.relative_to(_local(root)).as_posix() for p in _local(root).rglob("*") if p.is_file())
    assert published == sorted(f.path for f in man.files)  # the tree is the manifest's files
    assert fetch_model(root, MODEL, offline=True)[1] == "cached"
    # a directory published by an earlier version of this code still holds `.cache`; that is tolerated
    meta = _local(root) / ".cache/huggingface"
    meta.mkdir(parents=True)
    (meta / "x").write_text("old")
    assert fetch_model(root, MODEL, offline=True)[1] == "cached"


def test_d04_s1_staged_files_changed_after_the_check_are_not_published(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.data import materialize

    real = materialize.digest_file
    first: set[Path] = set()

    def swapping(p: Path) -> str:
        digest = real(p)
        if ".incoming-" in str(p) and p.name == "model.safetensors" and p not in first:
            first.add(p)
            p.write_bytes(b"swapped after the digest was taken")
        return digest

    monkeypatch.setattr(materialize, "digest_file", swapping)
    with pytest.raises(FetchError, match="changed while they were being checked"):
        fetch_model(root, MODEL, downloader=FakeDownloader(FILES))
    paths = FactoryPaths(root)
    assert not _local(root).exists()
    assert not list(paths.models.glob(".incoming-*"))
    assert not (paths.data / "manifests" / f"model-{MODEL.lower()}.manifest.json").exists()
    lock = json.loads((root / "assets/assets.lock.json").read_text())
    assert set(lock["files"]) == {f"model-{MODEL.lower()}/{k}" for k in FILES}  # the lock is untouched


def test_d04_s1_each_fetch_stages_in_its_own_directory(root: Path) -> None:
    dl = FakeDownloader(FILES)
    (FactoryPaths(root).models / f".incoming-{MODEL}").mkdir(
        parents=True, exist_ok=True
    )  # a leftover with the old fixed name
    (FactoryPaths(root).models / f".incoming-{MODEL}" / "stale.bin").write_bytes(b"stale")
    fetch_model(root, MODEL, downloader=dl)
    _write_spec(root, revision=REV_B)
    fetch_model(root, MODEL, downloader=dl)
    staged = [Path(c["local_dir"]) for c in dl.calls]
    assert len(set(staged)) == 2
    assert all(d.name.startswith(f".incoming-{MODEL}-") for d in staged)
    assert not (_local(root) / "stale.bin").exists()


@pytest.mark.parametrize(
    "bad", ["../escape.safetensors", "/abs/model.safetensors", "", "a/../../b", ".cache/x"]
)
def test_d04_s1_manifest_paths_are_validated(root: Path, bad: str) -> None:
    dl = _cached(root)
    mp = FactoryPaths(root).data / "manifests" / f"model-{MODEL.lower()}.manifest.json"
    doc = json.loads(mp.read_text())
    doc["files"][0]["path"] = bad
    mp.write_text(json.dumps(doc))
    with pytest.raises(FetchError, match=r"unsafe file path in a model manifest|stored manifest is invalid"):
        fetch_model(root, MODEL, offline=True, downloader=dl)


def test_d04_s1_case_is_explicit(root: Path) -> None:
    man, _ = fetch_model(root, MODEL, downloader=FakeDownloader(FILES))
    assert man.case == "nlp_demo"  # from the nlp case descriptor, not guessed from the model name
    assert model_case("mobilenetv3_small_100", {}) == "vision_demo"
    # a name that looks like another case does not decide it
    assert model_case(MODEL, {"case": "nlp_demo"}) == "nlp_demo"
    with pytest.raises(FetchError, match="not a case that uses this model"):
        model_case(MODEL, {"case": "vision_demo"})
    with pytest.raises(FetchError, match="cannot tell which case"):
        model_case("mobilenet-lookalike", {})
    with pytest.raises(FetchError, match="not a case"):
        model_case("mobilenet-lookalike", {"case": "unknown-case"})
