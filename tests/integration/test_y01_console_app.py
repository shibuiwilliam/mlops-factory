"""Y01-S3 / Y01-S4 under the no-login contract (Y20): response schemas, the OpenAPI document, startup
checks, the
port and the operating subject.

S3: every response model of the console rejects unknown fields and cannot carry a field named like
raw data or a secret (the guard refuses the class when it is defined, and `create_app` refuses an
app that exposes such a model); the OpenAPI document is identical every time it is produced, from the
app, the route and the CLI, and holds no raw-data field.
S4: a busy port makes `serve` fail with a reason code while the process holding it keeps running and
is never contacted; the project root, ledger and actor registry are checked before anything listens and the
operating subject is resolved (`--as` that cannot operate is refused); one real uvicorn process serves
open reading
and the open operations as its subject and keeps the audit chain valid.

Temporary project roots and a throwaway actor registry only (never the real `.factory/`).
"""

from __future__ import annotations

import json
import os
import random
import signal
import socket
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
import pytest
from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, ValidationError, computed_field
from pydantic import Field as PField
from typer.testing import CliRunner

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import register_actor, registry_path
from mlops_factory.console import schemas
from mlops_factory.console.app import (
    ConsoleStartupError,
    create_app,
    dump_openapi,
    openapi_document,
)
from mlops_factory.console.cli import console_app
from mlops_factory.console.schemas import (
    REQUEST_MODELS,
    ConsoleResponse,
    all_response_models,
    app_model_problems,
    forbidden_field_reason,
)
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

# ----------------------------------------------------------------------------- helpers


def make_project(root: Path) -> tuple[FactoryPaths, dict[str, str]]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths, {
        "human": register_actor(paths, "alice", Role.reviewer),
        "agent": register_actor(paths, "claude", Role.agent),
    }


@pytest.fixture
def project(tmp_path: Path) -> tuple[FactoryPaths, dict[str, str]]:
    return make_project(tmp_path / "proj")


def free_port() -> int:
    """A free loopback port from a slice of the range owned by this xdist worker (so two workers
    never pick the same port between the check and the use)."""
    worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    index = int(worker[2:]) if worker[2:].isdigit() else 0
    low = 20000 + 1000 * index
    for _ in range(200):
        port = random.randrange(low, low + 1000)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port in this worker's slice")


RAW_NAMES = [
    "sms",
    "text",
    "body",
    "message_text",
    "message",
    "image",
    "images",
    "pixels",
    "history",
    "customer_history",
    "label",
    "labels",
    "true_labels",
    "ground_truth",
    "groundTruth",
    "y_true",
    "secret",
    "client_secret",
    "token",
    "access_token",
    "password",
    "api_key",
    "apiKey",
    "imageBytes",
    "sms_body",
    "raw",
    "input",
    "payload",
    "authorization",
    "cookie",
    # names that slipped through the first, segment-based guard
    "smsbody",
    "SmsBody",
    "rows",
    "data",
    "prompts",
    "transcripts",
    "content",
    "key",
    "customerHistory",
    "metadata",
    "rowset",
    "sms-text",
]
SAFE_NAMES = ["label_count", "labels_digest", "text_digest", "token_status", "message_count", "image_total"]


# a prefixed identifier: it matches none of the free-text probes (the Y02 follow-up strengthened the guard:
# a pattern that admits a plain word such as `spam` no longer counts as constrained)
Ident = Annotated[str, PField(pattern=r"^id-[a-z0-9_]{1,36}$")]
Digest = Annotated[str, PField(pattern=r"^sha256:[0-9a-f]{64}$")]


def define(**fields: Any) -> type[ConsoleResponse]:
    """A model with these `name: annotation` fields, defined through the real base class."""
    ns: dict[str, Any] = {"__annotations__": dict(fields), "__module__": __name__}
    return type("Probe", (ConsoleResponse,), ns)


# ============================================================================== S3: schemas


@pytest.mark.parametrize("name", RAW_NAMES)
def test_a_response_model_cannot_declare_a_raw_data_or_secret_field(name: str) -> None:
    before = len(all_response_models())
    with pytest.raises(TypeError, match=r"raw data|secret"):
        define(**{name: str})
    assert len(all_response_models()) == before  # a refused class is not registered
    assert forbidden_field_reason(name) is not None


@pytest.mark.parametrize("name", SAFE_NAMES)
def test_names_that_describe_data_are_allowed(name: str) -> None:
    model = define(**{name: int})
    assert model.model_fields[name].annotation is int
    assert forbidden_field_reason(name) is None


def test_aliases_computed_fields_and_open_types_are_refused_too() -> None:
    with pytest.raises(TypeError, match="body"):

        class Alias(ConsoleResponse):
            note: str = PField(alias="body")

    # a field that is harmless under its own name but is serialised under a raw-data alias
    with pytest.raises(TypeError, match="sms"):

        class Aliased(ConsoleResponse):
            note: str = PField(serialization_alias="sms")

    with pytest.raises(TypeError, match="text"):

        class Computed(ConsoleResponse):
            n: int = 0

            @computed_field  # type: ignore[prop-decorator]
            @property
            def text(self) -> str:
                return "x"

    for ann in (Any, object, dict, list, dict[str, Any], list[Any], dict[str, object]):
        with pytest.raises(TypeError, match=r"Any|object|container"):
            define(info=ann)
    with pytest.raises(TypeError, match="not a ConsoleResponse"):

        class Plain(BaseModel):
            x: int

        define(inner=Plain)
    with pytest.raises(TypeError, match="not a ConsoleResponse"):

        class Plain2(BaseModel):
            x: int

        define(inner=list[Plain2])
    # an allowed nested structure still works
    inner = define(count=int)
    outer = define(items=list[inner], by_name=dict[Ident, inner])  # type: ignore[valid-type]
    assert outer(items=[inner(count=1)], by_name={"id-a": inner(count=2)}).items[0].count == 1  # type: ignore[call-arg,attr-defined]


def test_extra_cannot_be_opened_in_a_subclass() -> None:
    with pytest.raises(TypeError, match="forbid"):

        class Open(ConsoleResponse):
            model_config = ConfigDict(extra="allow")
            n: int = 0

    with pytest.raises(TypeError, match="forbid"):

        class Ignoring(ConsoleResponse):
            model_config = ConfigDict(extra="ignore")
            n: int = 0


@pytest.mark.parametrize(
    ("name", "ann"),
    [
        # an aggregate-qualified name passed the old guard whatever its type
        ("label_count", list[str]),
        ("label_count", str),
        ("labels_digest", list[str]),
        ("text_digest", str),
        ("token_status", dict[str, str]),
        ("message_count", list[Any]),
        ("image_total", bytes),
        ("label_count", Annotated[str, PField(max_length=10)]),  # bounded is not constrained
        ("label_count", Annotated[str, PField(pattern=r"^.*$")]),  # a pattern that admits any text
        ("label_count", Annotated[str, PField(pattern=r"^[a-z]+$")]),  # unbounded
        ("label_count", Annotated[str, PField(pattern=r"[a-z0-9_]{1,10}")]),  # unanchored
        ("label_count", list[Annotated[str, PField(max_length=5)]]),
        ("label_count", dict[str, int]),  # the keys are free strings
        ("label_count", int | list[str]),
        ("label_count", list[int | str]),
        ("label_count", Annotated[list[Annotated[str, PField(max_length=9)]], PField(max_length=3)]),
        # a free string without a raw-data name is refused unless it is allowlisted
        ("notes", str),
        ("ids", list[str]),
        ("summary", str | None),
        ("detail", dict[str, int]),
        ("detail", list[dict[str, str]]),
        ("name", Annotated[str, PField(max_length=50)]),  # bounded but not allowlisted
        ("blob_free", bytes),
    ],
)
def test_the_guard_looks_at_the_type_not_only_the_name(name: str, ann: Any) -> None:
    before = len(all_response_models())
    with pytest.raises(TypeError):
        define(**{name: ann})
    assert len(all_response_models()) == before


@pytest.mark.parametrize(
    ("name", "ann"),
    [
        ("label_count", int),
        ("label_count", int | None),
        ("label_count", list[int]),
        ("label_count", dict[Ident, int]),
        ("label_digest", Digest),
        ("label_digest", list[Digest]),
        ("text_status", Literal["ok", "late"]),
        ("token_state", Role),
        ("message_age", float),
        ("sms_total", bool),
        ("image_size", int),
        ("label_maturity", Literal["mature", "immature"] | None),
        ("candidate", Digest),
        ("run_id", Ident),
        ("states", list[Annotated[str, PField(pattern=r"^state-[a-z_]{1,14}$")]]),
    ],
)
def test_types_that_cannot_hold_text_are_allowed_under_a_qualified_name(name: str, ann: Any) -> None:
    model = define(**{name: ann})
    assert name in model.model_fields


def test_an_allowlisted_free_string_must_enforce_its_length(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(schemas.FREE_STRING_FIELDS, "Probe.note", 20)
    assert "note" in define(note=Annotated[str, PField(max_length=20)]).model_fields
    assert "note" in define(note=list[Annotated[str, PField(max_length=5)]]).model_fields
    for ann in (str, Annotated[str, PField(max_length=21)], list[str], dict[Ident, str]):
        with pytest.raises(TypeError, match="max_length"):
            define(note=ann)
    # a limit on the list is not a limit on its elements
    with pytest.raises(TypeError, match="max_length"):
        define(note=Annotated[list[str], PField(max_length=2)])


def test_free_strings_need_an_allowlist_entry_and_a_length_the_type_enforces() -> None:
    # the allowlist names the field; a model of another name cannot borrow it
    assert schemas.FREE_STRING_FIELDS == {"ErrorResponse.reasons": 200, "MeResponse.actor_id": 128}
    with pytest.raises(TypeError, match="free string"):
        define(reasons=list[str])  # the model is called Probe: not allowlisted
    # the real models are allowlisted and their types enforce the length
    assert schemas.ErrorResponse.model_validate({"error": "x", "reasons": ["r" * 200]})
    with pytest.raises(ValidationError):
        schemas.ErrorResponse.model_validate({"error": "x", "reasons": ["r" * 201]})
    with pytest.raises(ValidationError):
        schemas.ErrorResponse.model_validate({"error": "Not Machine Readable!", "reasons": []})
    with pytest.raises(ValidationError):
        schemas.MeResponse.model_validate(
            {"actor_id": "a" * 129, "role": "reviewer", "read_only": False, "expires_in_s": 1}
        )
    with pytest.raises(ValidationError):
        schemas.CsrfResponse.model_validate({"csrf": "not-a-csrf-value", "header": "X-CSRF-Token"})
    # a string whose pattern is anchored and bounded needs no entry
    assert "run_id" in define(run_id=Ident).model_fields


@pytest.fixture
def live_app(project: tuple[FactoryPaths, dict[str, str]]) -> Iterator[Any]:
    app = create_app(project[0].root)
    yield app
    app.state.console.close()


def test_every_response_model_of_the_app_rejects_unknown_fields_and_has_no_raw_data_field(
    live_app: Any,
) -> None:
    doc = live_app.openapi()
    by_name = {m.__name__: m for m in all_response_models()}
    models = set()
    for ops in doc["paths"].values():
        for op in ops.values():
            for resp in op["responses"].values():
                ref = resp["content"]["application/json"]["schema"]["$ref"]
                models.add(by_name[ref.rsplit("/", 1)[-1]])  # KeyError: not a registered response model
    assert {m.__name__ for m in models} >= {"HealthResponse", "MeResponse", "CsrfResponse"}
    for model in set(models) | set(all_response_models()):
        assert issubclass(model, ConsoleResponse), model
        assert model.model_config["extra"] == "forbid", model.__name__
        assert model.model_config["frozen"] is True
        for fname, info in model.model_fields.items():
            for n in (fname, info.alias, info.serialization_alias):
                assert n is None or forbidden_field_reason(n) is None, (model.__name__, n)
        # behaviour, not just configuration: a payload with an extra field is refused
        valid = _example(model)
        if valid is not None:
            model.model_validate(valid)
            with pytest.raises(ValidationError):
                model.model_validate({**valid, "unexpected": 1})
            with pytest.raises(ValidationError):
                model.model_validate({**valid, "sms": "hello"})
    assert app_model_problems(live_app) == []


def _example(model: type[BaseModel]) -> dict[str, Any] | None:
    known: dict[str, dict[str, Any]] = {
        "ErrorResponse": {"error": "x", "reasons": []},
        "HealthResponse": {
            "service": "mlops-factory-console",
            "status": "ok",
            "schema_version": "factory.console.health/v1",
        },
        "MeResponse": {
            "can_operate": True,
            "actor_id": "a",
            "role": "reviewer",
            "read_only": False,
            "reason": None,
            "remedies": [],
            "auto_selected": False,
        },
        "CsrfResponse": {"csrf": "c" * 43, "header": "X-CSRF-Token"},
    }
    return known.get(model.__name__)


def test_the_documented_response_models_are_the_known_ones() -> None:
    names = {m.__name__ for m in all_response_models()}
    assert {"ErrorResponse", "HealthResponse", "MeResponse", "CsrfResponse"} <= names
    for m in all_response_models():
        if m.__name__ in {"ErrorResponse", "HealthResponse", "MeResponse", "CsrfResponse"}:
            assert _example(m) is not None, f"{m.__name__} needs an example in this test"
    # there is no login (ADR-0073): no request model of the console's own may name a token
    assert REQUEST_MODELS == () and not hasattr(schemas, "LoginRequest")


def test_no_schema_of_the_console_names_a_token_or_a_session_login() -> None:
    from mlops_factory.console.actions import ActionRequest

    for model in (ActionRequest, *ActionRequest.__subclasses__()):
        assert not [n for n in model.model_fields if n in ("token", "password", "secret")], model.__name__
    me = schemas.MeResponse
    assert set(me.model_fields) == {
        "can_operate",
        "actor_id",
        "role",
        "read_only",
        "reason",
        "remedies",
        "auto_selected",
    }
    assert not [f for f in me.model_fields if f in ("authenticated", "expires_in_s")]


def test_an_app_that_exposes_an_unsafe_model_cannot_be_built(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    class Leaky(BaseModel):  # a plain model, with a raw-data field, declared as a response
        sms_text: str

    leaky = APIRouter(prefix="/api/leak")

    @leaky.get("/one", response_model=Leaky)
    def one() -> Leaky:
        return Leaky(sms_text="hello")

    with pytest.raises(TypeError, match="not a ConsoleResponse"):
        create_app(project[0].root, routers=[leaky])

    bare = APIRouter(prefix="/api/bare")

    @bare.get("/one")
    def untyped():  # type: ignore[no-untyped-def]  # no annotation, no response model
        return {"sms_text": "hello"}

    @bare.get("/two")
    def annotated() -> dict[str, str]:  # FastAPI takes the annotation as the response model
        return {"sms_text": "hello"}

    with pytest.raises(TypeError, match="no response model"):
        create_app(project[0].root, routers=[bare])

    hidden = APIRouter(prefix="/api/hidden")

    @hidden.get("/one", response_model=schemas.CsrfResponse, include_in_schema=False)
    def one_hidden() -> schemas.CsrfResponse:
        return schemas.CsrfResponse(csrf="c" * 43, header="X-CSRF-Token")

    with pytest.raises(TypeError, match="hidden route"):
        create_app(project[0].root, routers=[hidden])  # a hidden route would escape the schema checks


def test_a_router_must_be_under_api_and_every_write_must_depend_on_require_operator(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    from fastapi import Depends

    from mlops_factory.console.security import require_operator

    class Out(ConsoleResponse):
        done: bool

    def build(path: str, method: str, guarded: bool) -> APIRouter:
        router = APIRouter()

        def handler() -> Out:
            return Out(done=True)

        deps = [Depends(require_operator)] if guarded else []
        router.add_api_route(path, handler, methods=[method], response_model=Out, dependencies=deps)
        return router

    root = project[0].root

    def refused(router: APIRouter, match: str) -> None:
        with pytest.raises(TypeError, match=match):
            create_app(root, routers=[router])

    # a write without require_operator, for each unsafe method
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        refused(build("/api/w/nodep", method, False), "require_operator")
    # a path outside /api (it would sit beside the frontend, outside the API's checks)
    refused(build("/leak", "GET", False), "under /api/")
    refused(build("/apix/leak", "GET", False), "under /api/")
    refused(build("/api", "GET", False), "under /api/")
    # a nested router is held to the same rules, with its prefix
    outer = APIRouter(prefix="/api/outer")
    outer.include_router(build("/inner", "POST", False))
    refused(outer, "require_operator")
    outside = APIRouter()
    outside.include_router(build("/inner", "GET", False), prefix="/elsewhere")
    refused(outside, "under /api/")
    # the correct shapes are accepted: a guarded write, a read, a nested guarded write
    nested = APIRouter(prefix="/api/ok")
    nested.include_router(build("/inner", "POST", True))
    for router in (build("/api/w/ok", "POST", True), build("/api/r/ok", "GET", False), nested):
        create_app(root, routers=[router]).state.console.close()
    # no write is exempt any more: the login and logout of a session are gone (ADR-0073)
    refused(build("/api/session", "POST", False), "require_operator")
    refused(build("/api/session", "DELETE", False), "require_operator")


def test_the_schema_scan_finds_a_leaky_schema_in_any_app() -> None:
    from fastapi import FastAPI

    class Leaky(BaseModel):  # open to extra fields and naming raw data
        sms_text: str
        n: int = 0

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    @app.get("/leak", response_model=Leaky)
    def leak() -> Leaky:
        return Leaky(sms_text="hello")

    problems = " | ".join(app_model_problems(app))
    assert "not a registered ConsoleResponse" in problems
    assert "'sms'" in problems and "unknown fields are not refused" in problems


def test_openapi_is_stable_and_holds_no_raw_data_field(
    live_app: Any, project: tuple[FactoryPaths, dict[str, str]]
) -> None:
    first = dump_openapi(live_app.openapi())
    assert dump_openapi(live_app.openapi()) == first  # twice from one app
    assert dump_openapi(openapi_document()) == first  # from the routes alone (no ledger)
    other = create_app(project[0].root)
    try:
        assert dump_openapi(other.openapi()) == first  # from another app instance
    finally:
        other.state.console.close()
    doc = json.loads(first)
    assert first.endswith("\n") and json.dumps(doc, indent=2, sort_keys=True) + "\n" == first
    assert doc["info"] == {"title": "mlops-factory console", "version": "1"}
    assert {"/api/health", "/api/me", "/api/csrf"} <= set(doc["paths"])
    assert "/api/session" not in doc["paths"]  # no login route
    assert all(set(ops) <= {"get", "head"} for ops in doc["paths"].values())  # the read API alone is GET only
    # no FastAPI default validation schema (it would admit unknown fields and echo inputs)
    names = set(doc["components"]["schemas"])
    assert "HTTPValidationError" not in names and "ValidationError" not in names
    assert not REQUEST_MODELS
    for name, schema in doc["components"]["schemas"].items():
        if schema.get("enum") is not None:
            assert name == "Role"  # the contract's role names: an enumeration, no field
            continue
        for prop in schema.get("properties", {}):
            assert forbidden_field_reason(prop) is None, (name, prop)
        assert schema.get("additionalProperties") is False, name  # unknown fields are refused
    # every documented response is one of the response models
    for path, ops in doc["paths"].items():
        for op, body in ops.items():
            for status, resp in body["responses"].items():
                ref = resp.get("content", {}).get("application/json", {}).get("schema", {}).get("$ref", "")
                assert ref.rsplit("/", 1)[-1] in names, (op, path, status)


def test_the_openapi_route_returns_the_same_document_as_the_cli(
    live_app: Any, project: tuple[FactoryPaths, dict[str, str]], tmp_path: Path
) -> None:
    from starlette.testclient import TestClient

    base = "http://127.0.0.1:8300"
    with TestClient(live_app, base_url=base) as c:
        served = c.get("/api/openapi.json")  # reading is open: no login first
    assert served.status_code == 200 and served.text == dump_openapi(live_app.openapi())
    out = CliRunner().invoke(console_app, ["openapi"])
    assert out.exit_code == 0 and out.output == served.text
    target = tmp_path / "openapi.json"
    res = CliRunner().invoke(console_app, ["openapi", "--output", str(target)])
    assert res.exit_code == 0 and target.read_text(encoding="utf-8") == served.text
    # no project and no ledger are needed to export the document
    env_free = subprocess.run(
        [sys.executable, "-c", "from mlops_factory.console.cli import console_app; console_app()", "openapi"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if k != "FACTORY_PROJECT_ROOT"},
        timeout=120,
        check=False,
    )
    assert env_free.returncode == 0 and env_free.stdout == served.text


# ============================================================================== S4: startup checks


def _expect(root: Path, code: str, **kw: Any) -> None:
    with pytest.raises(ConsoleStartupError) as err:
        create_app(root, **kw)
    assert err.value.code == code, err.value
    assert str(err.value) and "fct_" not in str(err.value)


def test_a_directory_that_is_not_a_project_is_refused(tmp_path: Path) -> None:
    bare = tmp_path / "not-a-project"
    bare.mkdir()
    _expect(bare, "no_project_root")


def test_a_missing_empty_or_broken_actor_registry_is_refused_or_views_only(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths = project[0]
    reg = registry_path(paths)
    good = reg.read_text(encoding="utf-8")
    reg.write_text("{ not json", encoding="utf-8")
    os.chmod(reg, 0o600)
    _expect(paths.root, "actor_registry_invalid")
    for shape in (
        '{"actors": []}',
        "[]",
        "null",
        '{"actors": {"a": 5}}',
        '{"actors": "x"}',
        '{"actors": {"a": null}}',
    ):
        reg.write_text(shape, encoding="utf-8")
        _expect(paths.root, "actor_registry_invalid")  # never an AttributeError or a traceback
    reg.write_text(
        json.dumps({"schema_version": "x", "actors": {"a": {"role": "wizard", "sha256": "0" * 64}}}),
        encoding="utf-8",
    )
    _expect(paths.root, "actor_registry_invalid")  # an unknown role
    # no actor in a well-formed registry: the console starts read-only (Y11), and `--as` has nobody to name
    reg.write_text(json.dumps({"schema_version": "x", "actors": {}}), encoding="utf-8")
    app = create_app(paths.root)
    assert app.state.console.subject is None and app.state.console.subject_reason == "no_actor_registered"
    app.state.console.close()
    _expect(paths.root, "subject_unknown", operate_as="alice")
    reg.write_text(good, encoding="utf-8")
    os.chmod(reg, 0o644)  # readable by others: refused (the file holds token hashes)
    _expect(paths.root, "actor_registry_permissions")
    os.chmod(reg, 0o600)
    reg.unlink()
    create_app(paths.root).state.console.close()  # no registry at all: viewing only
    _expect(paths.root, "subject_unknown", operate_as="alice")
    # and with the registry back the app builds again
    reg.write_text(good, encoding="utf-8")
    os.chmod(reg, 0o600)
    create_app(paths.root).state.console.close()


def test_a_missing_unreadable_or_tampered_ledger_is_refused(tmp_path: Path) -> None:
    paths, tokens = make_project(tmp_path / "p1")
    paths.control_db.unlink()
    for ext in ("-wal", "-shm"):
        Path(str(paths.control_db) + ext).unlink(missing_ok=True)
    _expect(paths.root, "ledger_missing")  # not created behind the operator's back
    assert not paths.control_db.exists()

    paths2, _ = make_project(tmp_path / "p2")
    paths2.control_db.write_bytes(b"this is not a sqlite database" * 100)
    with pytest.raises(ConsoleStartupError) as err:
        create_app(paths2.root)
    assert err.value.code in ("ledger_unavailable", "ledger_invalid")

    # a rewritten audit entry breaks the hash chain: the console does not start on a broken audit
    paths3, _ = make_project(tmp_path / "p3")
    conn = connect(paths3.control_db)
    from datetime import UTC, datetime

    AuditTrail(conn).append("probe", outcome="recorded", at=datetime(2026, 11, 20, tzinfo=UTC))
    AuditTrail(conn).append("probe", outcome="recorded", at=datetime(2026, 11, 20, tzinfo=UTC))
    conn.execute("DROP TRIGGER approval_audit_no_update")
    conn.execute("UPDATE approval_audit SET kind='tampered' WHERE seq=1")
    conn.close()
    _expect(paths3.root, "ledger_audit_broken")
    del tokens


def test_startup_failures_exit_nonzero_with_a_reason_and_listen_on_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    port = free_port()
    cases: list[tuple[str, int]] = []
    # 1. not a project
    bare = tmp_path / "bare"
    bare.mkdir()
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(bare))
    res = runner.invoke(console_app, ["serve", "--port", str(port)])
    cases.append((res.output, res.exit_code))
    assert res.exit_code == 3 and "reason=no_project_root" in res.output
    # 2. `--as` names an actor that cannot operate: an agent, or nobody
    paths, _ = make_project(tmp_path / "p")
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(paths.root))
    res = runner.invoke(console_app, ["serve", "--port", str(port), "--as", "claude"])
    assert res.exit_code == 4 and "reason=subject_not_human" in res.output
    res = runner.invoke(console_app, ["serve", "--port", str(port), "--as", "nobody"])
    assert res.exit_code == 4 and "reason=subject_unknown" in res.output
    assert "fct_" not in res.output
    res = runner.invoke(console_app, ["serve", "--port", str(port), "--require-login"])
    assert res.exit_code == 2  # no such option: there is no login to require (a usage error)
    # 3. no ledger
    paths2, _ = make_project(tmp_path / "q")
    paths2.control_db.unlink()
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(paths2.root))
    res = runner.invoke(console_app, ["serve", "--port", str(port)])
    assert res.exit_code == 4 and "reason=ledger_missing" in res.output
    # nothing was left listening on the port by any of them
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


# ============================================================================== S4: the port


OCCUPIER = textwrap.dedent(
    """
    import socket, sys
    host, port, log = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))
    s.listen(8)
    print("READY", flush=True)
    while True:
        conn, _ = s.accept()
        with open(log, "a") as fh:
            fh.write("CONNECTION\\n")
        conn.close()
    """
)


def _serve_cmd(port: int, *extra: str) -> list[str]:
    code = "from mlops_factory.console.cli import console_app; console_app()"
    return [sys.executable, "-c", code, "serve", "--port", str(port), *extra]


def _env(root: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("FACTORY_NO_NETWORK",)}
    env["FACTORY_PROJECT_ROOT"] = str(root)
    return env


@pytest.mark.parametrize("bind_host", ["127.0.0.1", "0.0.0.0"])
def test_a_busy_port_fails_with_a_reason_and_the_other_process_is_left_alone(
    tmp_path: Path, project: tuple[FactoryPaths, dict[str, str]], bind_host: str
) -> None:
    port = free_port()
    log = tmp_path / "occupier.log"
    occupier = subprocess.Popen(
        [sys.executable, "-c", OCCUPIER, bind_host, str(port), str(log)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert occupier.stdout is not None and occupier.stdout.readline().strip() == "READY"
        res = subprocess.run(
            _serve_cmd(port),
            capture_output=True,
            text=True,
            env=_env(project[0].root),
            timeout=120,
            check=False,
        )
        assert res.returncode == 5, (res.stdout, res.stderr)
        assert "reason=port_busy" in res.stderr
        assert "Traceback" not in res.stderr and project[1]["human"] not in res.stderr + res.stdout
        # the holder was not signalled, not connected to, and still serves its port
        assert occupier.poll() is None
        assert not log.exists(), "the console connected to the process holding the port"
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass
        for _ in range(50):
            if log.exists():
                break
            time.sleep(0.1)
        assert log.read_text().splitlines() == ["CONNECTION"]  # exactly our own probe, nothing earlier
        assert occupier.poll() is None
    finally:
        occupier.kill()
        occupier.wait(timeout=10)


def test_a_busy_port_is_refused_in_process_without_touching_the_holder(
    project: tuple[FactoryPaths, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen(4)
    port = holder.getsockname()[1]
    holder.settimeout(0.3)
    monkeypatch.setenv("FACTORY_PROJECT_ROOT", str(project[0].root))
    try:
        res = CliRunner().invoke(console_app, ["serve", "--port", str(port)])
        assert res.exit_code == 5 and "reason=port_busy" in res.output
        with pytest.raises(TimeoutError):
            holder.accept()  # nobody connected to the holder
    finally:
        holder.close()


# ============================================================================== S4: a real server


def _wait_ready(base: str, proc: subprocess.Popen[str]) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"console exited early: {proc.stderr.read() if proc.stderr else ''}")
        try:
            if httpx.get(f"{base}/api/health", timeout=2, trust_env=False).status_code == 200:
                return
        except httpx.TransportError:
            time.sleep(0.2)
    raise AssertionError("console did not become ready")


def _install_policy(paths: FactoryPaths) -> None:
    """The decision function reads the project's operation policy: give the throwaway project the real one."""
    import shutil

    dest = paths.root / "contracts" / "policy"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        Path(__file__).resolve().parents[2] / "contracts/policy/operations.yaml", dest / "operations.yaml"
    )


def _stop_server(proc: subprocess.Popen[str]) -> tuple[str, str]:
    proc.send_signal(signal.SIGTERM)
    try:
        return proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise


def test_a_real_server_reads_and_operates_as_its_subject_without_a_login_and_logs_no_token(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    tokens["operator"] = register_actor(paths, "olga", Role.model_operator)
    _install_policy(paths)
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        _serve_cmd(port, "--as", "olga"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_env(paths.root),
    )
    out = err = ""
    stop = "/api/operations/kill-switch/stop"
    body = {"request_id": "y20-real-server-stop", "reason": "a real server stop for the test"}
    try:
        _wait_ready(base, proc)
        with httpx.Client(base_url=base, timeout=10, trust_env=False) as c:
            health = c.get("/api/health")
            assert health.json() == {
                "service": "mlops-factory-console",
                "status": "ok",
                "schema_version": "factory.console.health/v1",
            }
            assert "server" not in health.headers  # no server banner
            assert "default-src 'self'" in health.headers["content-security-policy"]
            # reading is open and says who the operations run as; nothing is signed in
            me = c.get("/api/me")
            assert (
                me.status_code == 200 and me.json()["actor_id"] == "olga" and me.json()["can_operate"] is True
            )
            assert "set-cookie" not in me.headers
            assert c.get("/api/openapi.json").status_code == 200
            assert c.request(
                "POST", "/api/session", json={"token": tokens["human"]}, headers={"Origin": base}
            ).status_code in (403, 404, 405)
            assert c.get("/api/health", headers={"Host": "evil.example"}).status_code == 403
            assert c.get("/api/me", headers={"Host": "evil.example"}).status_code == 403
            # a write needs the Origin, then the CSRF value (the cookie AND the header)
            assert c.post(stop, json=body, headers={"Origin": "http://evil.example"}).status_code == 403
            assert c.post(stop, json=body, headers={"Origin": base}).status_code == 403  # no CSRF value yet
            csrf = c.get("/api/csrf")
            assert (
                "httponly" in csrf.headers["set-cookie"].lower()
                and "samesite=strict" in csrf.headers["set-cookie"].lower()
            )
            value = csrf.json()["csrf"]
            assert c.post(stop, json=body, headers={"Origin": base}).status_code == 403  # cookie only
            done = c.post(stop, json=body, headers={"Origin": base, "X-CSRF-Token": value})
            assert done.status_code == 200 and done.json()["result"] == "set", done.text
            assert (
                c.post(stop, json=body, headers={"Origin": base, "X-CSRF-Token": value}).json()["outcome"]
                == "replayed"
            )
            preflight = c.options(
                stop, headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"}
            )
            assert preflight.status_code == 403 and not [
                h for h in preflight.headers if h.startswith("access-control")
            ]
    finally:
        out, err = _stop_server(proc)
    # uvicorn re-raises SIGTERM after a graceful shutdown, so a clean stop is 0 or -SIGTERM
    assert proc.returncode in (0, -signal.SIGTERM), err[-2000:]
    assert "Application shutdown complete" in err
    for secret in tokens.values():
        assert secret not in out and secret not in err
    assert "loopback only" in err and "no login" in err and "olga" in err  # the startup line says how it runs
    # the audit kept its chain: the refused write, the intent-free (fail-open) stop, its replay
    conn = connect(paths.control_db)
    try:
        trail = AuditTrail(conn)
        assert trail.verify() == []
        rows = [(e.kind, e.outcome, e.actor_id, e.detail.get("via")) for e in trail.entries()]
    finally:
        conn.close()
    assert rows == [
        ("console_refused", "deny", None, "console_open"),  # the write to the removed login route (no CSRF)
        ("console_refused", "deny", None, "console_open"),  # the stop without the CSRF value
        ("console_refused", "deny", None, "console_open"),  # the stop with the cookie half only
        ("console_action", "allow", "olga", "console_open"),
        ("console_action", "allow", "olga", "console_open"),
    ]


def test_a_real_server_without_a_subject_is_read_only_and_says_so(
    project: tuple[FactoryPaths, dict[str, str]],
) -> None:
    paths, tokens = project
    tokens["owner"] = register_actor(paths, "olivia", Role.data_owner)  # two humans: none is chosen for you
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        _serve_cmd(port), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_env(paths.root)
    )
    try:
        _wait_ready(base, proc)
        with httpx.Client(base_url=base, timeout=10, trust_env=False) as c:
            me = c.get("/api/me").json()
            assert me["can_operate"] is False and me["reason"] == "several_human_actors"
            assert c.get("/api/overview").status_code == 200
            value = c.get("/api/csrf").json()["csrf"]
            r = c.post(
                "/api/operations/kill-switch/stop",
                json={"request_id": "y20-real-readonly", "reason": "must not run at all"},
                headers={"Origin": base, "X-CSRF-Token": value},
            )
            assert r.status_code == 403 and r.json()["error"] == "no_operating_subject"
    finally:
        out, err = _stop_server(proc)
    assert proc.returncode in (0, -signal.SIGTERM), err[-2000:]
    assert "READ-ONLY" in err and "--as <actor-id>" in err and "no login" in err
    for secret in tokens.values():
        assert secret not in out and secret not in err


# ======================================================================= Y02 follow-up: free-text probes


@pytest.mark.parametrize(
    "pattern",
    [
        r"^[a-z]{1,10}$",  # a plain word: `spam`
        r"^[a-z0-9]+(-[a-z0-9]+){0,7}$",  # a strict identifier admits `spam` and `spam-ham`
        r"^[a-z0-9_]{1,40}$",
        r"^[A-Za-z0-9._-]{1,64}$",
        r"^[A-Za-z0-9+/=._-]{10,200}$",  # JWT-like dotted base64
        r"^[A-Za-z0-9_-]{8,40}$",  # `sk-live-...`, `ghp_...` style tokens
        r"^[0-9 +()-]{5,20}$",  # phone-like
        r"^[A-Za-z0-9 ._:/@+=<>()%,;\-]{1,200}$",  # the old note charset: sentences and URLs
        r"^[A-Za-z0-9 ,.:?-]{1,120}$",  # a sentence
        r"^https?://[A-Za-z0-9./?=&_-]{1,100}$",  # a URL
    ],
)
def test_a_pattern_that_admits_free_text_no_longer_counts_as_constrained(pattern: str) -> None:
    with pytest.raises(TypeError, match="free string"):
        define(run_id=Annotated[str, PField(pattern=pattern)])
    assert not schemas._constrained(pattern)


@pytest.mark.parametrize(
    "pattern",
    [
        r"^sha256:[0-9a-f]{64}$",
        r"^job-[0-9a-f]{16}$",
        r"^(?:set|clear)$",  # a closed vocabulary
        r"^http://127\.0\.0\.1:[0-9]{1,5}$",
        r"^[A-Za-z0-9_-]{43}$",  # a fixed-length random value (the CSRF token)
        r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$",
    ],
)
def test_patterns_of_fixed_shapes_are_still_constrained(pattern: str) -> None:
    assert schemas._constrained(pattern)
    assert "run_id" in define(run_id=Annotated[str, PField(pattern=pattern)]).model_fields


def test_the_probe_battery_covers_each_kind_of_free_text() -> None:
    probes = schemas._FREE_PROBES
    assert any(" " in p and p.endswith("STOP") for p in probes)  # a sentence
    assert any("://" in p for p in probes)  # a URL
    assert any(p.count(".") == 2 and p.startswith("eyJ") for p in probes)  # JWT-like
    assert any(p.startswith(("sk-", "ghp_")) for p in probes)  # tokens
    assert {"spam", "ham"} <= set(probes)  # plain words
    assert {"0800 123 456", "+1-555-010-0199", "090-1234-5678"} <= set(probes)  # phone-like
    assert max(len(p) for p in probes) >= 256 and "" in probes  # long runs and the empty string
    for length in (8, 43, 128, 300):  # sentences are also tested at the lengths a model may bound
        assert any(len(p) == length and " " in p for p in probes), length


def test_reviewed_code_fields_need_an_entry_a_pattern_and_a_length(monkeypatch: pytest.MonkeyPatch) -> None:
    word = r"^[a-z]{1,10}$"
    # not listed: refused although it has a pattern
    with pytest.raises(TypeError, match="free string"):
        define(code=Annotated[str, PField(pattern=word, max_length=10)])
    monkeypatch.setitem(schemas.REVIEWED_CODE_FIELDS, "Probe.code", 10)
    assert "code" in define(code=Annotated[str, PField(pattern=word, max_length=10)]).model_fields
    with pytest.raises(TypeError, match="max_length"):  # the type itself must enforce the length
        define(code=Annotated[str, PField(pattern=word)])
    with pytest.raises(TypeError, match="max_length"):
        define(code=Annotated[str, PField(pattern=word, max_length=11)])
    with pytest.raises(TypeError, match="free string"):  # a listed field is not a free-text field
        define(code=Annotated[str, PField(max_length=10)])
    # the entries are fixed: the Y01 allowlist is untouched and the reviewed ones are the code names
    assert schemas.FREE_STRING_FIELDS == {"ErrorResponse.reasons": 200, "MeResponse.actor_id": 128}
    monkeypatch.undo()
    assert set(schemas.REVIEWED_CODE_FIELDS) == {
        "ErrorResponse.error",
        "Measure.metric",
        "Measure.unit",
        "Measure.value",
        "SourceItem.table",
        "CandidateItem.model_id",
        # Y31, a deliberate exception: strings from the user's data, limited by shape and length
        # (ADR-0077 decision 3, design 18 section 5.4.2)
        "QuickImportanceItem.column_name",
        "QuickClassItem.class_name",
    }
