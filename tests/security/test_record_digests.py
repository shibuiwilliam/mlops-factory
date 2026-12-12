"""S07: keyed (HMAC-SHA256) input digests in the online prediction records.

The real app runs in-process (Starlette TestClient) with a real `PredictionStore` on a temporary
project's `.factory/control.sqlite`; what was stored is observed through a separate SQLite
connection, the exported PredictionEvent JSONL and the raw files under `.factory`. The inputs are
short synthetic texts in the nlp request form `{"text": str}` (none from the SMS corpus): exactly
the kind of input a dictionary of known sentences would reverse from a plain SHA-256.

Expected digests are recomputed here from the key file's bytes with the framing ADR-0047 specifies
(`HMAC-SHA256(key, label + "\\n" + canonical JSON)`), never taken from the implementation.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import hashlib
import hmac
import json
import logging
import os
import re
import socket
import sqlite3
import stat
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.testclient import TestClient

from mlops_factory.canonical import canonical_bytes, digest_json
from mlops_factory.interfaces.predictor import InvalidInput, ToyPredictor
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving import events as events_mod
from mlops_factory.serving import records as records_mod
from mlops_factory.serving import worker as worker_mod
from mlops_factory.serving.app import InferenceOutcome, RecordUnavailable, create_app
from mlops_factory.serving.events import events_dir, export_events, read_events
from mlops_factory.serving.loader import LoadedCandidate
from mlops_factory.serving.records import (
    DigestKeyUnavailable,
    PredictionStore,
    RecordDigester,
    ReleaseRef,
    digest_key_of,
    rotate_digest_key,
)

C1 = "sha256:" + "a1" * 32
ARTIFACT = "sha256:" + "cd" * 32
BUNDLE = "sha256:" + "ef" * 32
PREDICT = "/v1/predict"
# what an attacker would try: short, common, public sentences (synthetic, not corpus SMS)
DICTIONARY = (
    "ok",
    "k",
    "yes",
    "no",
    "call me",
    "ok thanks",
    "on my way",
    "good night",
    "see you at 5",
    "where are you?",
    "sorry, busy now",
    "free entry, win now",
)
SENT = ("ok", "call me", "free entry, win now", "on my way")
KEYED_REQUEST = re.compile(r"hmac-sha256:([0-9a-f]{16}):[0-9a-f]{64}")
CONTRACT_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
IS_ROOT = os.geteuid() == 0
# the framing of ADR-0047 (public): labels separate the key id, request and record digests
SPEC_KEY_ID_LABEL = b"mlops-factory/record-digest/key-id/v1"
SPEC_REQUEST_LABEL = b"mlops-factory/record-digest/request/v1"
SPEC_RECORD_LABEL = b"mlops-factory/record-digest/record/v1"
SPEC_LABELS = (SPEC_KEY_ID_LABEL, SPEC_REQUEST_LABEL, SPEC_RECORD_LABEL)


# ------------------------------------------------------------------------------------ spec


def spec_mac(secret: bytes, label: bytes, value: Any) -> str:
    return hmac.new(secret, label + b"\n" + canonical_bytes(value), hashlib.sha256).hexdigest()


def spec_key_id(secret: bytes) -> str:
    return hmac.new(secret, SPEC_KEY_ID_LABEL, hashlib.sha256).hexdigest()[:16]


def spec_request(secret: bytes, records: list[dict[str, Any]]) -> str:
    return f"hmac-sha256:{spec_key_id(secret)}:{spec_mac(secret, SPEC_REQUEST_LABEL, records)}"


def spec_record(secret: bytes, record: dict[str, Any]) -> str:
    return "sha256:" + spec_mac(secret, SPEC_RECORD_LABEL, record)


def public_guesses(
    texts: Sequence[str], requests: Sequence[list[dict[str, Any]]], public: Sequence[str]
) -> set[str]:
    """Hex digests an attacker can compute from known texts and everything stored that is not the
    key (the key ids, the ADR's labels): plain SHA-256 in every form S02 used, and SHA-256/HMAC keyed
    by public values only."""
    values: list[Any] = [*requests]
    for t in texts:
        values += [{"text": t}, [{"text": t}], t]
    out: set[str] = set()
    for value in values:
        body = canonical_bytes(value)
        out |= {hashlib.sha256(body).hexdigest(), hashlib.sha256(json.dumps(value).encode()).hexdigest()}
        if isinstance(value, str):
            out.add(hashlib.sha256(value.encode()).hexdigest())
        for label in SPEC_LABELS:
            framed = label + b"\n" + body
            out |= {hashlib.sha256(framed).hexdigest(), hmac.new(b"", framed, hashlib.sha256).hexdigest()}
            out.add(hmac.new(label, body, hashlib.sha256).hexdigest())
            for pub in public:
                p = pub.encode()
                out |= {
                    hashlib.sha256(p + framed).hexdigest(),
                    hashlib.sha256(p + label + body).hexdigest(),
                    hmac.new(p, framed, hashlib.sha256).hexdigest(),
                }
        for pub in public:
            p = pub.encode()
            out |= {
                hashlib.sha256(p + body).hexdigest(),
                hashlib.sha256(body + p).hexdigest(),
                hmac.new(p, body, hashlib.sha256).hexdigest(),
            }
    return out


# ------------------------------------------------------------------------------------ secret scans


def secret_windows(secret: bytes, n: int = 8) -> tuple[list[bytes], list[str]]:
    """Every n-byte window of the key, raw and as hex / base64 / base32 text, plus every window of
    the whole key's base64 encodings that carries at least n bytes."""
    raw: list[bytes] = []
    text: list[str] = []
    for i in range(len(secret) - n + 1):
        w = secret[i : i + n]
        raw.append(w)
        text += [
            w.hex(),
            w.hex().upper(),
            base64.b64encode(w).decode().rstrip("="),
            base64.urlsafe_b64encode(w).decode().rstrip("="),
            base64.b32encode(w).decode().rstrip("="),
        ]
    width = (n * 8 + 5) // 6  # base64 characters that carry n bytes
    for enc in (base64.b64encode(secret).decode(), base64.urlsafe_b64encode(secret).decode()):
        enc = enc.rstrip("=")
        text += [enc[j : j + width] for j in range(len(enc) - width + 1)]
    text.append(repr(secret)[2:20])
    return raw, text


def text_leaks(secrets_: Sequence[bytes], *texts: str) -> list[str]:
    found = []
    for s in secrets_:
        _, forms = secret_windows(s)
        found += [f for t in texts for f in forms if f in t]
    return found


def files_holding_key(root: Path, secrets_: Sequence[bytes]) -> list[str]:
    """Every file under `.factory` outside the key directory that holds an 8-byte window of a key,
    raw or encoded (control database and its WAL, exports, logs)."""
    factory = FactoryPaths(root).factory
    found: list[str] = []
    for s in secrets_:
        raw, text = secret_windows(s)
        needles = raw + [t.encode() for t in text]
        for p in sorted(factory.rglob("*")):
            rel = p.relative_to(factory).as_posix()
            if not p.is_file() or p.is_symlink() or rel.startswith("operator/keys/"):
                continue
            data = p.read_bytes()
            found.extend(rel for n in needles if n in data)
    return found


# ------------------------------------------------------------------------------------ helpers


class TextToy(ToyPredictor):
    """A test double with the nlp request form `{"text": str}`. It counts its calls and keeps no
    input. The text "explode" makes it fail (500 inference_failed)."""

    FIELDS = ("text",)  # type: ignore[assignment]  # the nlp form, not the toy pair

    def __init__(self, candidate: str = C1) -> None:
        super().__init__(candidate)
        self._info = replace(self.info, case="nlp_demo", model_id="toy-text")
        self.calls = 0
        self._lock = threading.Lock()

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        errors = [
            {"index": i, "field": "text", "error": "must be a string"}
            for i, r in enumerate(records)
            if set(r) != {"text"} or not isinstance(r.get("text"), str)
        ]
        if errors:
            raise InvalidInput(errors)
        return [{"text": r["text"]} for r in records]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            self.calls += 1
        rows = self.validate(records)
        if any(r["text"] == "explode" for r in rows):
            raise RuntimeError("model failure")
        return [{"score": round(len(r["text"]) / 100, 4), "positive": "win" in r["text"]} for r in rows]

    def warmup(self) -> None:
        self.validate([{"text": "warm"}])
        self.warmed = True


class Capturing(PredictionStore):
    """The real store; it also keeps the input digest each completed outcome carried."""

    outcome_digests: list[str]

    def record(self, outcome: InferenceOutcome) -> None:
        self.__dict__.setdefault("outcome_digests", []).append(outcome.input_digest)
        super().record(outcome)


def release_of(p: ToyPredictor) -> ReleaseRef:
    return ReleaseRef.single(p.info, artifact_digest=ARTIFACT, bundle=BUNDLE)


def open_store(root: Path, p: ToyPredictor) -> PredictionStore:
    return PredictionStore.open(FactoryPaths(root).control_db, release_of(p), timeout_s=10.0)


def client(app: Any) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


def post(c: TestClient, recs: list[dict[str, Any]], key: str) -> Any:
    return c.post(PREDICT, json={"records": recs}, headers={"Idempotency-Key": key})


@contextlib.contextmanager
def db(root: Path) -> Iterator[sqlite3.Connection]:
    """An observer connection of its own (sees committed state only)."""
    conn = sqlite3.connect(FactoryPaths(root).control_db, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def table(root: Path, name: str) -> list[dict[str, Any]]:
    with db(root) as conn:
        return [dict(r) for r in conn.execute(f"SELECT * FROM {name}")]


def row(root: Path, key: str) -> dict[str, Any] | None:
    with db(root) as conn:
        r = conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key=?", (key,)).fetchone()
    return dict(r) if r is not None else None


def events_of(root: Path, key: str) -> list[dict[str, Any]]:
    with db(root) as conn:
        rows = conn.execute(
            "SELECT event_json FROM prediction_events WHERE idempotency_key=? ORDER BY seq", (key,)
        ).fetchall()
    return [json.loads(r["event_json"]) for r in rows]


def all_db_text(root: Path) -> str:
    out: list[str] = []
    with db(root) as conn:
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for name in names:
            for r in conn.execute(f"SELECT * FROM {name}"):
                out.extend(
                    bytes(v).decode("utf-8", "replace") if isinstance(v, bytes) else str(v) for v in tuple(r)
                )
    return "\n".join(out)


def key_path_of(root: Path) -> Path:
    return Path(FactoryPaths(root).operator, "keys", "record-digest.key")


def write_private(path: Path, data: bytes) -> None:
    """Replace `path` atomically with a 0600 file holding `data` (as someone editing it by hand)."""
    tmp = path.with_name(path.name + ".new")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def records_of_events(
    evs: Sequence[Mapping[str, Any]], sent: Mapping[str, list[dict[str, Any]]]
) -> list[Any]:
    """The request record each event refers to (by its idempotency key and record index)."""
    return [sent[e["idempotency_key"]][int(e["prediction_id"].rsplit(".", 1)[1])] for e in evs]


def _project(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text('[project]\nname = "t"\n\n[tool.mlops-factory]\nroot = true\n')


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def worker_refuses(monkeypatch: pytest.MonkeyPatch, root: Path, p: ToyPredictor) -> int:
    """Run the production worker entry point with a stand-in candidate; serving must not start."""
    manifest = SimpleNamespace(case="nlp_demo", run=SimpleNamespace(mlflow_model_version=1))
    loaded = LoadedCandidate(C1, BUNDLE, root, manifest, p, False)  # type: ignore[arg-type]
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(root))
    monkeypatch.setattr(worker_mod, "load_predictor", lambda paths, digest, warmup: loaded)

    def must_not_serve(*args: Any, **kw: Any) -> int:
        raise AssertionError("served without a usable record digest key")

    monkeypatch.setattr(worker_mod, "serve", must_not_serve)
    return worker_mod.main(["--candidate", C1, "--port", str(_free_port())])


# ------------------------------------------------------------------------------------ S07-S1


def test_record_digests_resist_dictionary_lookup(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """S07-S1: the stored request and record digests are HMAC-SHA256 under the key file's bytes
    (recomputed here independently). A dictionary of known texts hashed with plain SHA-256, or keyed
    only by public values (the stored key id, the ADR's labels), matches none of them; another
    project's key matches none of them; no 8-byte window of the key is anywhere."""
    caplog.set_level(logging.DEBUG)
    root = tmp_path / "a"
    paths = FactoryPaths(root)
    p = TextToy()
    store = Capturing.open(paths.control_db, release_of(p), timeout_s=10.0)
    assert isinstance(store, Capturing)
    sent: dict[str, list[dict[str, Any]]] = {f"s1-{i}": [{"text": t}] for i, t in enumerate(SENT)}
    sent["s1-multi"] = [{"text": "see you at 5"}, {"text": "ok"}]
    sent["s1-again"] = [{"text": "ok"}]  # the same short text again, under another idempotency key
    responses: list[str] = []
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        for key, recs in sent.items():
            r = post(c, recs, key)
            assert r.status_code == 200, r.text
            responses.append(r.text + json.dumps(dict(r.headers)))
    returned = {key: store.get(key) for key in sent}
    store.close()
    assert export_events(paths).exported == sum(len(v) for v in sent.values()) == 7

    secret = key_path_of(root).read_bytes()
    kid = spec_key_id(secret)
    requests = {r["idempotency_key"]: r for r in table(root, "prediction_requests")}
    stored_events = [json.loads(r["event_json"]) for r in table(root, "prediction_events")]
    exported = [e.model_dump(mode="json") for e in read_events(paths)]
    assert set(requests) == set(sent) and len(stored_events) == len(exported) == 7
    assert {e["prediction_id"]: e["input_ref"] for e in exported} == {
        e["prediction_id"]: e["input_ref"] for e in stored_events
    }

    # every surface carries exactly the HMAC of the key file's bytes (ADR-0047 framing)
    for key, recs in sent.items():
        assert requests[key]["input_digest"] == spec_request(secret, recs)
        rec = returned[key]
        assert rec is not None and rec.input_digest == spec_request(secret, recs) and rec.digest_key_id == kid
    assert sorted(store.outcome_digests) == sorted(spec_request(secret, recs) for recs in sent.values())
    for e, rec in zip(exported, records_of_events(exported, sent), strict=True):
        assert e["input_ref"]["digest"] == spec_record(secret, rec)
        assert CONTRACT_DIGEST.fullmatch(e["input_ref"]["digest"])
        assert e["input_ref"]["uri"].startswith("urn:mlops-factory:online-input:")
        assert e["input_ref"]["uri"].endswith(f":hmac-sha256:{kid}")
    digester = RecordDigester.for_paths(paths)  # the key holder (operator side) recomputes them
    assert digester.current().key_id == kid
    for e, rec in zip(exported, records_of_events(exported, sent), strict=True):
        assert digester.record_digest(rec) == e["input_ref"]["digest"]
    for key, recs in sent.items():
        assert digester.request_digest(recs) == requests[key]["input_digest"]
    assert f"created record digest key {kid}" in caplog.text  # the logged id is the key's HMAC id
    logged_ids = set(re.findall(r"record digest key ([0-9a-f]{16})", caplog.text))
    assert logged_ids == {kid}

    # deterministic under one key: the same text has one digest, different texts differ
    by_text: dict[str, set[str]] = {}
    for e, rec in zip(exported, records_of_events(exported, sent), strict=True):
        by_text.setdefault(rec["text"], set()).add(e["input_ref"]["digest"])
    assert all(len(ds) == 1 for ds in by_text.values()) and len(by_text) == 5
    assert len(set().union(*by_text.values())) == 5

    # the attacker: known texts, the exact requests sent, and everything stored except the key
    stored = {r["input_digest"] for r in requests.values()} | {e["input_ref"]["digest"] for e in exported}
    stored_hex = {s.rsplit(":", 1)[1] for s in stored}
    public = sorted({kid, *(e["input_ref"]["uri"] for e in exported), C1, ARTIFACT, BUNDLE})
    guesses = public_guesses(DICTIONARY, list(sent.values()), public)
    assert len(guesses) > 1000 and not stored_hex & guesses
    db_text = all_db_text(root)
    exported_text = "".join(f.read_text("utf-8") for f in events_dir(paths).iterdir())
    assert [g for g in guesses if g in db_text or g in exported_text] == []
    for key, recs in sent.items():  # explicitly: what S02 stored is not what is stored now
        assert requests[key]["input_digest"] != digest_json(recs)

    # without this project's key the dictionary is useless: another key digests the same texts
    # to unrelated values (the digest depends on the secret, not only on the text)
    other_root = tmp_path / "b"
    open_store(other_root, TextToy()).close()
    other_secret = key_path_of(other_root).read_bytes()
    assert other_secret != secret and spec_key_id(other_secret) != kid
    others = {spec_record(other_secret, {"text": t}) for t in DICTIONARY}
    others |= {spec_request(other_secret, recs) for recs in sent.values()}
    assert not others & stored

    # the key id is the key's HMAC of a fixed label: not a fragment or plain hash of the key, and
    # no 8-byte window of the key is in a row, event, uri, export, log or response
    assert kid not in secret.hex() and hashlib.sha256(secret).hexdigest()[:16] != kid
    leaks = text_leaks([secret], db_text, exported_text, caplog.text, *responses, *public)
    assert leaks == [] and files_holding_key(root, [secret]) == []


# ------------------------------------------------------------------------------------ S07-S2


def test_idempotency_still_detects_a_different_input(tmp_path: Path) -> None:
    """S07-S2: under one key the same input has the same digest, so a resend is replayed and the
    same idempotency key with another input is refused (409) as before. The key id is recorded
    with every digest; a row recorded under another key (or a plain digest from before S07) is
    neither replayed nor resumed nor rewritten (409 idempotency_key_digest_changed)."""
    paths = FactoryPaths(tmp_path)
    p = TextToy()
    store = open_store(tmp_path, p)
    secret = key_path_of(tmp_path).read_bytes()
    kid = spec_key_id(secret)
    first = [{"text": "see you at 5"}, {"text": "on my way"}]
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        r1 = post(c, first, "idem-1")
        assert r1.status_code == 200 and p.calls == 1
        before = row(tmp_path, "idem-1")
        assert before is not None and before["state"] == "ok"
        assert before["input_digest"] == spec_request(secret, first)  # the key version is in it

        # same key, same input (other whitespace): the stored answer, no inference
        body = b'{ "records" : [ {"text":"see you at 5"} ,\n {"text": "on my way"} ] }'
        headers = {"Content-Type": "application/json", "Idempotency-Key": "idem-1"}
        r = c.post(PREDICT, content=body, headers=headers)
        assert r.status_code == 200 and r.content == r1.content and r.headers["idempotent-replayed"] == "true"
        assert p.calls == 1

        # same key, another input (one character, one record fewer, another order): refused
        for changed in (
            [{"text": "see you at 6"}, {"text": "on my way"}],
            [{"text": "see you at 5"}],
            [{"text": "on my way"}, {"text": "see you at 5"}],
        ):
            r = post(c, changed, "idem-1")
            assert r.status_code == 409 and r.json()["error"] == "idempotency_key_reused", r.text
        assert p.calls == 1 and row(tmp_path, "idem-1") == before and len(events_of(tmp_path, "idem-1")) == 2

        # the same input under another idempotency key: a new inference, the same digests
        assert post(c, first, "idem-2").status_code == 200 and p.calls == 2
        second = row(tmp_path, "idem-2")
        assert second is not None and second["input_digest"] == before["input_digest"]
        digests_1 = [e["input_ref"]["digest"] for e in events_of(tmp_path, "idem-1")]
        assert [e["input_ref"]["digest"] for e in events_of(tmp_path, "idem-2")] == digests_1
        assert digests_1 == [spec_record(secret, rec) for rec in first]

        # the key version is recorded with every digest
        rec = store.get("idem-1")
        assert rec is not None and rec.digest_key_id == kid
        assert all(
            e["input_ref"]["uri"].endswith(f":hmac-sha256:{kid}") for e in events_of(tmp_path, "idem-2")
        )

        # a failed attempt, to be resumed later
        assert post(c, [{"text": "explode"}], "idem-failed").status_code == 500 and p.calls == 3
    store.close()

    # a restarted worker (a new store on the same project) has the same key: the same behaviour
    again = open_store(tmp_path, p)
    with client(create_app(p, warm_up=False, recorder=again)) as c:
        r = post(c, first, "idem-1")
        assert r.status_code == 200 and r.content == r1.content and p.calls == 3
        r = post(c, [{"text": "see you at 6"}, {"text": "on my way"}], "idem-1")
        assert r.status_code == 409 and r.json()["error"] == "idempotency_key_reused"

        # rows from before keyed digests (S02 stored the plain SHA-256): a resend cannot be
        # compared, so it is neither replayed (ok) nor resumed (failed), and the row stays as it is
        with db(tmp_path) as conn:
            conn.execute(
                "UPDATE prediction_requests SET input_digest=? WHERE idempotency_key='idem-2'",
                (digest_json(first),),
            )
            conn.execute(
                "UPDATE prediction_requests SET input_digest=? WHERE idempotency_key='idem-failed'",
                (digest_json([{"text": "explode"}]),),
            )
            conn.commit()
        legacy_ok, legacy_failed = row(tmp_path, "idem-2"), row(tmp_path, "idem-failed")
        assert legacy_ok is not None and legacy_failed is not None and legacy_failed["state"] == "failed"
        for key, recs in (("idem-2", first), ("idem-failed", [{"text": "explode"}])):
            r = post(c, recs, key)
            assert r.status_code == 409 and r.json()["error"] == "idempotency_key_digest_changed", r.text
        assert p.calls == 3
        assert (row(tmp_path, "idem-2"), row(tmp_path, "idem-failed")) == (legacy_ok, legacy_failed)

        # the operator rotates the key: the running worker keeps its pinned key and answers 503
        old_id, new_id = rotate_digest_key(paths)
        assert old_id == kid and new_id != kid
        assert post(c, first, "idem-3").status_code == 503 and row(tmp_path, "idem-3") is None
    again.close()

    # after the restart: new digests carry the new key id; keys recorded under the old key are
    # refused the same way, and their rows keep the old id
    new_secret = key_path_of(tmp_path).read_bytes()
    assert spec_key_id(new_secret) == new_id
    restarted = open_store(tmp_path, p)
    with client(create_app(p, warm_up=False, recorder=restarted)) as c:
        assert post(c, first, "idem-3").status_code == 200 and p.calls == 4
        third = row(tmp_path, "idem-3")
        assert third is not None and third["input_digest"] == spec_request(new_secret, first)
        assert digest_key_of(third["input_digest"]) == new_id != kid
        r = post(c, first, "idem-1")
        assert r.status_code == 409 and r.json()["error"] == "idempotency_key_digest_changed"
        assert row(tmp_path, "idem-1") == before and p.calls == 4
        assert post(c, first, "idem-3").content == post(c, first, "idem-3").content and p.calls == 4
        r = post(c, [{"text": "see you at 6"}, {"text": "on my way"}], "idem-3")
        assert r.status_code == 409 and r.json()["error"] == "idempotency_key_reused"
    restarted.close()


# ------------------------------------------------------------------------------------ S07-S3


def test_key_is_private_and_missing_key_fails_closed(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S07-S3: the key is created once, 0600 in the operator area, and no 8-byte window of it
    appears in a record, event, export, log, error, CLI output or response. Without a usable key
    nothing is recorded: the store does not open (the worker does not start), and a running app
    answers 503 without inference or a row; it never falls back to a plain digest."""
    caplog.set_level(logging.DEBUG)
    _project(tmp_path)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(tmp_path))
    paths = FactoryPaths(tmp_path)
    key_path = key_path_of(tmp_path)
    assert not key_path.exists()

    # created once: eight digesters racing on a fresh project end with one key, created by one
    barrier = threading.Barrier(8)
    results: list[tuple[str, bool]] = []
    errors: list[BaseException] = []

    def ensure() -> None:
        barrier.wait()
        try:
            key, created = RecordDigester.for_paths(paths).ensure(None)
            results.append((key.key_id, created))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=ensure) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert errors == [] and len(results) == 8
    assert len({kid for kid, _ in results}) == 1 and sum(created for _, created in results) == 1

    # private, in the operator area, and nothing else left in its directory
    st = os.lstat(key_path)
    assert stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o600 and st.st_size == 32
    assert st.st_uid == os.getuid()
    assert stat.S_IMODE(os.stat(key_path.parent).st_mode) == 0o700
    assert key_path.is_relative_to(paths.operator) and os.listdir(key_path.parent) == ["record-digest.key"]
    secret = key_path.read_bytes()
    kid = spec_key_id(secret)
    assert results[0][0] == kid

    # opening stores again never rewrites it
    p = TextToy()
    store = open_store(tmp_path, p)
    open_store(tmp_path, p).close()
    after = os.lstat(key_path)
    assert (after.st_ino, after.st_mtime_ns, key_path.read_bytes()) == (st.st_ino, st.st_mtime_ns, secret)
    assert store.digester.current().key_id == kid

    responses: list[str] = []
    messages: list[str] = []

    def refused(c: TestClient, key: str) -> None:
        calls = p.calls
        r = post(c, [{"text": "ok"}], key)
        responses.append(r.text)
        assert r.status_code == 503 and r.json()["error"] == "record_unavailable", r.text
        assert p.calls == calls and row(tmp_path, key) is None  # no inference, nothing recorded

    aside = tmp_path / "aside.key"
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        for key, recs in (("k-ok", [{"text": "ok"}]), ("k-2", [{"text": "call me"}, {"text": "ok"}])):
            r = post(c, recs, key)
            responses.append(r.text)
            assert r.status_code == 200
        bad = post(c, [{"text": 5}], "k-invalid")
        failed = post(c, [{"text": "explode"}], "k-failed")
        responses += [bad.text, failed.text]
        assert (bad.status_code, failed.status_code) == (422, 500)
        [ok_event] = events_of(tmp_path, "k-ok")
        n_rows = len(table(tmp_path, "prediction_requests"))

        # 1. the key disappears while serving: 503, and it is not silently re-created
        os.replace(key_path, aside)
        refused(c, "k-missing")
        assert not key_path.exists()
        os.replace(aside, key_path)
        # 2. readable by group/others
        os.chmod(key_path, 0o644)
        refused(c, "k-loose")
        os.chmod(key_path, 0o600)
        # 3. not 32 bytes
        os.replace(key_path, aside)
        write_private(key_path, secret[:16])
        refused(c, "k-short")
        os.replace(aside, key_path)
        # 4. a symlink (to a private copy of the very same key)
        os.replace(key_path, aside)
        os.symlink(aside, key_path)
        refused(c, "k-symlink")
        key_path.unlink()
        os.replace(aside, key_path)
        # 5. a key directory other users can write
        os.chmod(key_path.parent, 0o777)
        refused(c, "k-open-dir")
        os.chmod(key_path.parent, 0o700)
        # 6. unreadable (a root process can read any file)
        if not IS_ROOT:
            os.chmod(key_path, 0o000)
            refused(c, "k-unreadable")
            os.chmod(key_path, 0o600)

        # restored: recording resumes, the same input has the same digest as before
        r = post(c, [{"text": "ok"}], "k-restored")
        assert r.status_code == 200
        [restored_event] = events_of(tmp_path, "k-restored")
        assert restored_event["input_ref"]["digest"] == ok_event["input_ref"]["digest"]
        assert ok_event["input_ref"]["digest"] == spec_record(secret, {"text": "ok"})
    store.close()
    rows = table(tmp_path, "prediction_requests")
    assert len(rows) == n_rows + 1  # the refused requests left no row
    assert all(digest_key_of(r["input_digest"]) == kid for r in rows)  # no plain digest, ever
    assert "the record digest key" in caplog.text and "is missing" in caplog.text  # the reason, logged

    # a store does not open without a usable key; the file is neither replaced nor "repaired"
    os.chmod(key_path, 0o644)
    with pytest.raises(DigestKeyUnavailable) as refused_open:
        open_store(tmp_path, p)
    assert isinstance(refused_open.value, RecordUnavailable)
    assert key_path.read_bytes() == secret and stat.S_IMODE(os.lstat(key_path).st_mode) == 0o644
    messages.append(str(refused_open.value))

    # the worker entry point refuses to start (no prediction without a durable record)
    capsys.readouterr()
    assert worker_refuses(monkeypatch, tmp_path, p) == worker_mod.EXIT_RECORDS
    worker_out = capsys.readouterr()
    assert "record digest key" in worker_out.err and "chmod 600" in worker_out.err
    os.chmod(key_path, 0o600)

    # a key file of another length is refused when a store opens on it (not only through the pin)
    for size in (16, 33):
        odd = key_path_of(tmp_path / f"odd-{size}")
        odd.parent.mkdir(parents=True, mode=0o700)
        write_private(odd, os.urandom(size))
        with pytest.raises(DigestKeyUnavailable) as wrong_size:
            open_store(tmp_path / f"odd-{size}", TextToy())
        assert "bytes instead of 32" in str(wrong_size.value)
        messages.append(str(wrong_size.value))

    # a key that cannot be created (its directory is read-only) fails closed too
    if not IS_ROOT:
        fresh = tmp_path / "fresh"
        keys = FactoryPaths(fresh).operator / "keys"
        keys.mkdir(parents=True)
        os.chmod(keys, 0o500)
        try:
            with pytest.raises(DigestKeyUnavailable) as no_key:
                open_store(fresh, TextToy())
            messages.append(str(no_key.value))
            assert "cannot be created" in str(no_key.value) and os.listdir(keys) == []
        finally:
            os.chmod(keys, 0o700)

    # the export CLI (`factory events export`) and the key's in-memory forms
    capsys.readouterr()
    assert events_mod.main([]) == 0
    cli_out = capsys.readouterr()
    assert json.loads(cli_out.out)["exported"] == len(table(tmp_path, "prediction_events")) > 0
    digest_key = RecordDigester.for_paths(paths).current()
    with pytest.raises(TypeError):
        copy.deepcopy(digest_key)
    in_memory = [
        repr(digest_key),
        str(digest_key),
        repr(RecordDigester.for_paths(paths)),
        repr(store.digester),
    ]
    assert kid in repr(digest_key)

    # no 8-byte window of the key anywhere: records, events, exports, logs, errors, CLI, responses
    leaks = text_leaks(
        [secret],
        all_db_text(tmp_path),
        caplog.text,
        worker_out.out,
        worker_out.err,
        cli_out.out,
        cli_out.err,
        *responses,
        *messages,
        *in_memory,
    )
    assert leaks == [] and files_holding_key(tmp_path, [secret]) == []
    exported_files = list(events_dir(paths).iterdir())
    assert exported_files and all(f.is_relative_to(paths.factory) for f in exported_files)


# ------------------------------------------------------------------------------------ review fixes


def test_a_missing_key_is_never_replaced_while_keyed_records_exist(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review fix 1: with keyed records, a missing key is never re-created (a second worker does not
    open, the entry point exits 74), and a running worker never switches to another key (503): the
    stored digests stay recomputable once the operator's key is back."""
    caplog.set_level(logging.DEBUG)
    _project(tmp_path)
    key_path = key_path_of(tmp_path)
    p = TextToy()
    a = open_store(tmp_path, p)  # worker A on a fresh project: the key is created here
    secret = key_path.read_bytes()
    kid = spec_key_id(secret)
    aside = tmp_path / "aside.key"
    with client(create_app(p, warm_up=False, recorder=a)) as ca:
        r1 = post(ca, [{"text": "ok"}], "k1")
        assert r1.status_code == 200

        # the key file disappears: A refuses even a replay (the input cannot be compared)
        os.replace(key_path, aside)
        assert post(ca, [{"text": "ok"}], "k1").status_code == 503
        # a second worker (e.g. the Green slot) starting now does not create a new key
        with pytest.raises(DigestKeyUnavailable) as no_open:
            open_store(tmp_path, p)
        assert kid in str(no_open.value) and "restore" in str(no_open.value)
        assert not key_path.exists() and os.listdir(key_path.parent) == []
        assert worker_refuses(monkeypatch, tmp_path, p) == worker_mod.EXIT_RECORDS
        assert not key_path.exists()
        assert post(ca, [{"text": "call me"}], "k2").status_code == 503 and row(tmp_path, "k2") is None

        # another key put there by hand (not a rotation): A keeps its key (503), no store opens
        write_private(key_path, os.urandom(32))
        assert post(ca, [{"text": "call me"}], "k2").status_code == 503 and row(tmp_path, "k2") is None
        with pytest.raises(DigestKeyUnavailable) as not_rotated:
            open_store(tmp_path, p)
        assert kid in str(not_rotated.value) and "rotat" in str(not_rotated.value)

        # the operator's key is back: A records again, under the same key id
        os.replace(aside, key_path)
        r2 = post(ca, [{"text": "call me"}], "k2")
        assert r2.status_code == 200
        replay = post(ca, [{"text": "ok"}], "k1")
        assert replay.status_code == 200 and replay.content == r1.content
    a.close()
    rows = {r["idempotency_key"]: r for r in table(tmp_path, "prediction_requests")}
    assert set(rows) == {"k1", "k2"} and {digest_key_of(r["input_digest"]) for r in rows.values()} == {kid}
    assert rows["k2"]["input_digest"] == spec_request(secret, [{"text": "call me"}])
    b = open_store(tmp_path, p)  # with the key back, a second worker opens on the same key
    assert b.digester.current().key_id == kid
    b.close()

    # a project with only plain (pre-S07) digests and no key yet gets a key: nothing keyed is lost
    legacy = tmp_path / "legacy"
    store = open_store(legacy, p)
    with client(create_app(p, warm_up=False, recorder=store)) as c:
        assert post(c, [{"text": "ok"}], "old").status_code == 200
    store.close()
    with db(legacy) as conn:
        conn.execute("UPDATE prediction_requests SET input_digest=?", (digest_json([{"text": "ok"}]),))
        conn.commit()
    key_path_of(legacy).unlink()
    caplog.clear()
    open_store(legacy, p).close()
    assert key_path_of(legacy).is_file() and "1 stored request(s) carry a plain digest" in caplog.text
    assert text_leaks([secret, key_path_of(legacy).read_bytes()], caplog.text, str(no_open.value)) == []


def test_key_rotation_is_an_explicit_operator_step(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review fix 1: rotation (`python -m mlops_factory.serving.records rotate-digest-key`) keeps the
    old key retired (its digests stay recomputable for label joins), installs a new one, and running
    workers answer 503 until restarted. A lost key is replaced only with `--old-key-lost`."""
    caplog.set_level(logging.DEBUG)
    _project(tmp_path)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(tmp_path))
    paths = FactoryPaths(tmp_path)
    key_path = key_path_of(tmp_path)
    p = TextToy()
    a = open_store(tmp_path, p)
    secret1 = key_path.read_bytes()
    kid1 = spec_key_id(secret1)
    rec1, rec2 = {"text": "on my way"}, {"text": "good night"}
    outputs: list[str] = []
    with client(create_app(p, warm_up=False, recorder=a)) as ca:
        r1 = post(ca, [rec1], "r1")
        assert r1.status_code == 200
        [event1] = events_of(tmp_path, "r1")

        capsys.readouterr()
        assert records_mod.main(["rotate-digest-key"]) == 0
        out = capsys.readouterr()
        outputs += [out.out, out.err]
        rotated = json.loads(out.out)
        secret2 = key_path.read_bytes()
        kid2 = spec_key_id(secret2)
        assert rotated == {"retired_key_id": kid1, "key_id": kid2, "restart_workers": True} and kid2 != kid1
        kept = key_path.parent / "retired" / f"{kid1}.key"
        assert kept.read_bytes() == secret1 and stat.S_IMODE(os.lstat(kept).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(kept.parent).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(key_path).st_mode) == 0o600 and len(secret2) == 32

        # the running worker keeps its pinned key: 503 (also for a replay) until it is restarted
        assert post(ca, [rec1], "r1").status_code == 503
        assert post(ca, [rec2], "r2").status_code == 503 and row(tmp_path, "r2") is None
    a.close()

    # restarted: the latest records are under the retired key, so the store opens on the new key
    b = open_store(tmp_path, p)
    with client(create_app(p, warm_up=False, recorder=b)) as cb:
        r = post(cb, [rec1], "r1")
        assert r.status_code == 409 and r.json()["error"] == "idempotency_key_digest_changed"
        assert post(cb, [rec2], "r2").status_code == 200
    b.close()
    r2_row = row(tmp_path, "r2")
    assert r2_row is not None and r2_row["input_digest"] == spec_request(secret2, [rec2])
    [event2] = events_of(tmp_path, "r2")

    # label joins across the rotation: each event's key id (in its uri) reaches its key
    for event, rec, secret in ((event1, rec1, secret1), (event2, rec2, secret2)):
        key_id = event["input_ref"]["uri"].rsplit(":", 1)[1]
        assert key_id == spec_key_id(secret)
        assert RecordDigester.for_key_id(paths, key_id).record_digest(rec) == event["input_ref"]["digest"]
        assert event["input_ref"]["digest"] == spec_record(secret, rec)
    with pytest.raises(ValueError):
        RecordDigester.for_key_id(paths, "../record-digest")
    with pytest.raises(DigestKeyUnavailable):
        RecordDigester.for_key_id(paths, "0" * 16)

    # the key is lost: no store opens, a plain rotation is refused, `--old-key-lost` records the loss
    key_path.unlink()
    with pytest.raises(DigestKeyUnavailable):
        open_store(tmp_path, p)
    capsys.readouterr()
    assert records_mod.main(["rotate-digest-key"]) == 1
    out = capsys.readouterr()
    outputs += [out.out, out.err]
    assert "rotation refused" in out.err and not key_path.exists()
    assert records_mod.main(["rotate-digest-key", "--old-key-lost"]) == 0
    out = capsys.readouterr()
    outputs += [out.out, out.err]
    secret3 = key_path.read_bytes()
    assert json.loads(out.out)["retired_key_id"] == kid2 and json.loads(out.out)["key_id"] == spec_key_id(
        secret3
    )
    assert (key_path.parent / "retired" / f"{kid2}.lost").is_file()
    assert not (key_path.parent / "retired" / f"{kid2}.key").exists()
    with pytest.raises(DigestKeyUnavailable):  # its digests can never be recomputed
        RecordDigester.for_key_id(paths, kid2)
    c = open_store(tmp_path, p)  # the loss is recorded: workers start on the new key
    assert c.digester.current().key_id == spec_key_id(secret3)
    c.close()
    assert records_mod.main(["rotate-digest-key", "--old-key-lost"]) == 1  # the key exists now
    out = capsys.readouterr()
    outputs += [out.out, out.err]
    assert key_path.read_bytes() == secret3

    # rotation output, logs and records hold key ids only, never a window of any key
    every = [secret1, secret2, secret3]
    assert text_leaks(every, *outputs, caplog.text, all_db_text(tmp_path)) == []
    assert files_holding_key(tmp_path, every) == []
