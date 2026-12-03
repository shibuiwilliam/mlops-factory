"""The console's FastAPI app: identity of the operations, the CSRF value and the OpenAPI document (Y01; Y20).

Endpoints (the domain read APIs are `routes/read.py`, included by default; the write operations
come in Y06 through the `routers=` hook):

| route | answer |
|---|---|
| `GET`/`HEAD /api/health` | `{"service", "status", "schema_version"}`; no path, version or secret |
| `GET /api/me` | `can_operate`, the operating subject's actor id and role, or why it cannot, and what to do |
| `GET /api/csrf` | this start's CSRF value (also a SameSite=Strict cookie): send it as `X-CSRF-Token` |
| `GET /api/openapi.json` | the OpenAPI document (identical to `factory console openapi`) |

There is no login (ADR-0073 decision 9): no `/api/session`, no cookie but the CSRF one, no token. Reading is
open (ADR-0072). A write needs Host, Origin, the CSRF value (cookie + header) and an operating subject the
console resolved at start (`--as <actor-id>`, or the one registered human actor); without one the console is
read-only and every write is a coded 403 (`security.ConsoleGuard`). Other paths are the frontend: `static_dir`
(default `<root>/console/dist` when that directory exists) is mounted last, GET only, by `SafeStaticFiles`
(no dotfile, no `.map` file, no symlink).

The app is built by `create_app(root)`: it checks the project root, the control ledger (opens,
migrates, the approval audit's hash chain verifies) and the actor registry, and resolves the
operating subject,
before it serves anything; a failure is a `ConsoleStartupError` with a reason code. A registry that does not
exist, or has no actor, starts the console read-only; a registry that exists must be a readable regular file
of mode 0600 and a known shape, else it is refused. `--as` that names an unregistered, agent or service actor
is refused (`subject_unknown`, `subject_not_human`). The audit trail is the approval audit of the control
ledger (`approval/audit.py`).

No token is read, echoed, logged or audited; request validation errors carry field names and rules, never the
input. No telemetry, no CORS, no OpenAPI/Swagger UI route of FastAPI's own.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.telemetry import TelemetryConfig
from starlette.exceptions import HTTPException as StarletteHTTPException

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.control.db import MigrationError, connect, migrate
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

from .auth import (
    REMEDIES,
    ConsoleAudit,
    ConsoleRuntime,
    RegistryProblem,
    RegistryUnavailable,
    Subject,
    SubjectError,
    read_actor_registry,
    resolve_subject,
)
from .routes import default_routers
from .schemas import (
    CsrfResponse,
    ErrorResponse,
    HealthResponse,
    MeResponse,
    RequestModel,
    app_model_problems,
    router_problems,
)
from .security import ConsoleError, ConsoleGuard

LOG = logging.getLogger("mlops_factory.console")

DEFAULT_PORT = 8300
API_TITLE = "mlops-factory console"
API_VERSION = "1"
_NO_TELEMETRY: TelemetryConfig = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    403: {"model": ErrorResponse, "description": "refused (host, origin, CSRF or no operating subject)"},
    422: {"model": ErrorResponse, "description": "invalid request (field names only, never the input)"},
}


class ConsoleStartupError(Exception):
    """The console must not start: a reason code (for the exit status) and a message without secrets."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


@dataclass(frozen=True)
class Preflight:
    paths: FactoryPaths
    actors: int
    subject: Subject | None
    subject_reason: str | None


def preflight(
    root: Path | None,
    now: Callable[[], datetime] | None = None,
    clock: Callable[[], float] | None = None,
    operate_as: str | None = None,
) -> tuple[Preflight, ConsoleAudit]:
    """Check the project root, ledger and actor registry and resolve the operating subject; returns what was
    found and an audit writer.

    Nothing is created: a missing ledger means the factory is not set up, and that is reported, not repaired
    here. A missing actor registry, or one with no actor, is allowed (a fresh environment can be viewed; no
    operation is possible until `factory permit actor-add`). A registry that exists but is suspect (corrupt,
    loose, not a file, unreadable) is always refused, and so is an `operate_as` that names an actor that
    cannot operate (ADR-0073 decision 9).
    """
    try:
        project = find_project_root(root, use_env=root is None)
    except ProjectRootError as exc:
        raise ConsoleStartupError("no_project_root", str(exc)) from exc
    paths = FactoryPaths(project)
    try:
        actors = read_actor_registry(paths)  # a missing registry has no actor; a suspect one raises
    except RegistryProblem as exc:
        raise ConsoleStartupError(exc.code, exc.message) from exc
    try:
        subject, subject_reason = resolve_subject(actors, operate_as)
    except SubjectError as exc:
        raise ConsoleStartupError(exc.code, exc.message) from exc
    if not paths.control_db.is_file():
        raise ConsoleStartupError("ledger_missing", "no control ledger; run `make setup` first")
    try:
        conn = connect(paths.control_db)
    except Exception as exc:
        raise ConsoleStartupError(
            "ledger_unavailable", f"the control ledger cannot be opened ({type(exc).__name__})"
        ) from exc
    try:
        migrate(conn)
        problems = AuditTrail(conn).verify()
    except MigrationError as exc:
        conn.close()
        raise ConsoleStartupError(
            "ledger_invalid", f"the control ledger schema is inconsistent: {exc}"
        ) from exc
    except Exception as exc:
        conn.close()
        raise ConsoleStartupError(
            "ledger_unavailable", f"the control ledger cannot be read ({type(exc).__name__})"
        ) from exc
    if problems:
        conn.close()
        raise ConsoleStartupError(
            "ledger_audit_broken",
            f"the approval audit does not verify: {problems[0]} ({len(problems)} problem(s))",
        )
    return Preflight(paths, len(actors), subject, subject_reason), ConsoleAudit(
        conn, now or (lambda: datetime.now(UTC)), clock or time.monotonic
    )


def dump_openapi(doc: dict[str, Any]) -> str:
    """The canonical text of an OpenAPI document: sorted keys, 2-space indent, trailing newline."""
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


class SafeStaticFiles(StaticFiles):
    """The built frontend, served to anyone who can reach the console (the shell is public).

    Only what the bundle needs: a request is a 404 when any path component starts with `.` (`.env`,
    `.git`), when the file is a source map (`*.map`) or when the file, or a directory on the way to it,
    is a symlink. (Starlette's own check already refuses a path that leaves the directory.)"""

    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        parts = [p for p in path.replace("\\", "/").split("/") if p]
        # (the root is looked up as "."; a ".." never survives Starlette's normalisation, and is refused too)
        if any((p.startswith(".") and p != ".") or p.lower().endswith(".map") for p in parts):
            return "", None
        full_path, stat_result = super().lookup_path(path)
        if stat_result is None:
            return full_path, stat_result
        base = Path(os.fspath(self.directory)) if self.directory is not None else None
        if base is None:
            return "", None
        current = base
        for part in parts:
            current = current / part
            if current.is_symlink():
                return "", None
        return full_path, stat_result


def _clean(name: str) -> str:
    return "".join(c for c in name if c.isprintable())[:40]


def _request_field_names() -> frozenset[str]:
    """Field names the console itself declares in request models (the only names an error may echo)."""
    out: set[str] = set()
    stack: list[type[RequestModel]] = [RequestModel]
    while stack:
        cls = stack.pop()
        for sub in cls.__subclasses__():
            out.update(sub.model_fields)
            stack.append(sub)
    return frozenset(out)


_LOCATIONS = frozenset({"body", "query", "path", "header", "cookie"})


def _validation_reasons(exc: RequestValidationError) -> list[str]:
    """Field names the console declares and the rule that failed. A client-supplied name (an extra
    key, a dict key) is never echoed: it becomes `unknown_field`, and `input` is never used."""
    known = _request_field_names()
    out = []
    for e in exc.errors()[:20]:
        loc = [
            str(x) if isinstance(x, int) or str(x) in known or str(x) in _LOCATIONS else "unknown_field"
            for x in e.get("loc", ())
        ]
        if e.get("type") == "extra_forbidden" and loc:
            loc[-1] = "unknown_field"
        out.append(f"{'.'.join(loc) or 'body'}: {_clean(str(e.get('type', 'invalid')))}")
    return out


def _http_reason(status: int) -> tuple[str, str]:
    return {
        404: ("not_found", "no such resource"),
        405: ("method_not_allowed", "this method is not allowed here"),
    }.get(status, ("http_error", "the request was refused"))


def _assemble(
    runtime: ConsoleRuntime,
    routers: Sequence[APIRouter],
    static_dir: Path | None,
) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            runtime.close()

    app = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        telemetry=_NO_TELEMETRY,
        lifespan=lifespan,
    )
    app.state.console = runtime

    # -- errors: one JSON shape, never an input value

    @app.exception_handler(ConsoleError)
    async def _console_error(_request: Request, exc: ConsoleError) -> JSONResponse:
        return JSONResponse(
            {"error": exc.code, "reasons": exc.reasons}, status_code=exc.status, headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def _invalid(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"error": "invalid_request", "reasons": _validation_reasons(exc)}, status_code=422
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code, reason = _http_reason(exc.status_code)
        headers = {k: v for k, v in (exc.headers or {}).items() if k.lower() == "allow"}
        return JSONResponse(
            {"error": code, "reasons": [reason]}, status_code=exc.status_code, headers=headers
        )

    # -- routes

    api = APIRouter(prefix="/api")

    # GET and HEAD: the guard lists both as public, so HEAD must answer like GET (not 405)
    @api.head("/health", response_model=HealthResponse, responses=ERROR_RESPONSES, operation_id="health_head")
    @api.get("/health", response_model=HealthResponse, responses=ERROR_RESPONSES, operation_id="health")
    async def health() -> HealthResponse:
        return HealthResponse(
            service="mlops-factory-console", status="ok", schema_version="factory.console.health/v1"
        )

    @api.get("/me", response_model=MeResponse, responses=ERROR_RESPONSES)
    async def me() -> MeResponse:
        try:
            subject, why = runtime.operating()
        except RegistryUnavailable:
            subject, why = None, "registry_unavailable"
        if subject is None:
            return MeResponse(
                can_operate=False,
                actor_id=None,
                role=None,
                read_only=True,
                reason=why,  # ty: ignore[invalid-argument-type]
                auto_selected=False,
                remedies=list(REMEDIES.get(why or "", ())),  # ty: ignore[invalid-argument-type]
            )
        return MeResponse(
            can_operate=True,
            actor_id=subject.actor_id,
            role=subject.role,
            read_only=False,
            reason=None,
            remedies=[],
            auto_selected=subject.auto_selected,
        )

    @api.get("/csrf", response_model=CsrfResponse, responses=ERROR_RESPONSES)
    async def csrf(response: Response) -> CsrfResponse:
        # the cookie half of the double submit: SameSite=Strict, host-only, not readable by script (the page
        # gets the value from this answer's body and sends it as the header)
        response.set_cookie(
            runtime.csrf_cookie_name,
            runtime.csrf,
            path="/",
            httponly=True,
            samesite="strict",
            secure=False,  # http on loopback; a Secure cookie is not sent by every browser to http://127.0.0.1
        )
        return CsrfResponse(csrf=runtime.csrf, header="X-CSRF-Token")

    # the only hidden route: it serves the description of the checked routes, not data
    hidden = APIRouter(prefix="/api")

    @hidden.get("/openapi.json", include_in_schema=False)
    async def openapi_json() -> Response:
        return Response(dump_openapi(app.openapi()), media_type="application/json")

    problems = router_problems(api) + [p for r in routers for p in router_problems(r)]
    if problems:
        raise TypeError("unsafe console routes: " + "; ".join(problems))
    app.include_router(api)
    app.include_router(hidden)
    for router in routers:
        app.include_router(router)

    problems = app_model_problems(app)
    if problems:
        raise TypeError("unsafe console schema: " + "; ".join(problems))

    # the frontend hook (Y03): the built bundle is served last, so no static file can shadow /api
    if static_dir is not None:
        app.mount("/", SafeStaticFiles(directory=static_dir, html=True), name="frontend")

    app.add_middleware(ConsoleGuard, runtime=runtime)
    return app


DEFAULT_STATIC_RELATIVE = ("console", "dist")  # the bundle Y03 builds


def default_static_dir(root: Path) -> Path | None:
    """`<root>/console/dist` when it is a directory (Y03 builds it), else None."""
    candidate = root.joinpath(*DEFAULT_STATIC_RELATIVE)
    return candidate if candidate.is_dir() else None


def create_app(
    root: Path | None,
    *,
    port: int = DEFAULT_PORT,
    routers: Sequence[APIRouter] = (),
    static_dir: Path | None = None,
    default_routes: bool = True,
    default_static: bool = True,
    clock: Callable[[], float] | None = None,
    now: Callable[[], datetime] | None = None,
    operate_as: str | None = None,
) -> FastAPI:
    """The console app for the project at `root` (None: the project root of the environment or cwd).

    Reading is open (ADR-0072) and so are the operations, as the subject resolved here (ADR-0073):
    `operate_as`
    (`--as`), else the one registered human actor, else the console is read-only.

    `port` is the port the app is bound to: the Host header must name it. The read routers
    (`routes.default_routers()`) are included unless `default_routes` is false; `routers` are added
    to them under the same guard and checks (Y06's operations). `static_dir` is the built frontend;
    when it is not given, `<root>/console/dist` is served if that directory exists (and
    `default_static` is true). `clock` (monotonic seconds) and `now` (UTC) exist for tests. Raises
    `ConsoleStartupError` when the project, ledger or actor registry fail their checks or `operate_as`
    cannot operate.
    """
    clock = clock or time.monotonic
    checked, audit = preflight(root, now, clock, operate_as)
    if static_dir is None and default_static:
        static_dir = default_static_dir(checked.paths.root)
    runtime = ConsoleRuntime(
        checked.paths,
        audit=audit,
        clock=clock,
        port=port,
        public_static=static_dir is not None,
        actors_at_start=checked.actors,
        subject=checked.subject,
        subject_reason=checked.subject_reason,
    )
    return _assemble(runtime, [*(default_routers() if default_routes else []), *routers], static_dir)


def openapi_document() -> dict[str, Any]:
    """The OpenAPI document without a project: the routes alone define it (no ledger is opened)."""
    runtime = ConsoleRuntime(None, audit=None, clock=time.monotonic, port=DEFAULT_PORT)
    return _assemble(runtime, default_routers(), None).openapi()
