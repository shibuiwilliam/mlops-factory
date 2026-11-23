"""The console's FastAPI app: session login, identity, CSRF value and the OpenAPI document (Y01).

Endpoints (the domain read APIs are `routes/read.py`, included by default; the write operations
come in Y06 through the `routers=` hook):

| route | auth | answer |
|---|---|---|
| `GET`/`HEAD /api/health` | none | `{"service", "status", "schema_version"}`; no path, version or secret |
| `POST /api/session` | Origin; `{token}` | 200 `MeResponse` + cookie; 401 `invalid_credentials`; 429 |
| `DELETE /api/session` | session + CSRF | 200; the session ends and the cookie is cleared |
| `GET /api/me` | none (a session if any) | actor id, role, `read_only`, `authenticated` (false: the viewer) |
| `GET /api/csrf` | session | the CSRF value of this session, to send as `X-CSRF-Token` (401 for the viewer) |
| `GET /api/openapi.json` | none | the OpenAPI document (identical to `factory console openapi`) |

Reading is open by default (ADR-0072): a GET under `/api` needs no session (HEAD is answered by `/api/health`
only; any other HEAD is the route table's 405, with or without a session), and a write still needs the
session, Origin, a human role and the CSRF value. `create_app(require_login=True)` (`--require-login`) refuses
everything under `/api` without a session but `/api/health` and the login (`security.ConsoleGuard`).
Other paths are the frontend: `static_dir` (default `<root>/console/dist` when that directory exists) is
mounted last, GET only, by `SafeStaticFiles` (no dotfile, no `.map` file, no symlink).

The app is built by `create_app(root)`: it checks the project root, the control ledger (opens,
migrates, the approval audit's hash chain verifies) and the actor registry before it serves anything;
a failure is a `ConsoleStartupError` with a reason code. A registry that does not exist, or has no actor,
starts the console for viewing only (nobody can sign in; the login is the 401 of any wrong token, and the
registry is read again on every use, so an actor registered later signs in without a restart); a registry
that exists must be a readable regular file of mode 0600 and a known shape, else it is refused. With
`require_login` at least one actor is needed (`no_actors`). The audit trail is the approval audit of the
control ledger (`approval/audit.py`).

The token is read once, from the login body, and is never echoed, logged or audited; request
validation errors carry field names and rules, never the input. No telemetry, no CORS, no
OpenAPI/Swagger UI route of FastAPI's own.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.telemetry import TelemetryConfig
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import cookie_parser

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.approval.tokens import registry_path
from mlops_factory.control.db import MigrationError, connect, migrate
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

from .auth import (
    AUDIT_FAILURES_PER_WINDOW,
    AUDIT_LOGINS_PER_WINDOW,
    ConsoleAudit,
    ConsoleRuntime,
    RegistryProblem,
    RegistryUnavailable,
    Session,
    read_actor_registry,
)
from .routes import default_routers
from .schemas import (
    SESSION_WRITES,
    CsrfResponse,
    ErrorResponse,
    HealthResponse,
    LoginRequest,
    MeResponse,
    RequestModel,
    StatusResponse,
    app_model_problems,
    router_problems,
)
from .security import ConsoleError, ConsoleGuard, current_session, current_viewer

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
    401: {"model": ErrorResponse, "description": "no live session"},
    403: {"model": ErrorResponse, "description": "refused (origin, CSRF or read-only role)"},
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


def preflight(
    root: Path | None,
    now: Callable[[], datetime] | None = None,
    clock: Callable[[], float] | None = None,
    require_login: bool = False,
) -> tuple[Preflight, ConsoleAudit]:
    """Check the project root, ledger and actor registry; returns what was found and an audit writer.

    Nothing is created: a missing ledger means the factory is not set up, and that is reported, not repaired
    here. A missing actor registry, or one with no actor, is allowed (ADR-0072: a fresh environment can be
    viewed; nobody can sign in until `factory permit actor-add`) unless `require_login`. A registry that
    exists but is suspect (corrupt, loose, not a file, unreadable) is always refused.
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
    if not actors and require_login:
        raise ConsoleStartupError(
            "no_actors",
            "the actor registry has no actor; register one first (`factory permit actor-add`)"
            if registry_path(paths).exists()
            else "no actor registry; register an actor first (`factory permit actor-add`)",
        )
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
    return Preflight(paths, len(actors)), ConsoleAudit(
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
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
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

    def _me(sess: Session) -> MeResponse:
        return MeResponse(
            actor_id=sess.actor_id,
            role=None if sess.anonymous else sess.role,  # the viewer has no role to show
            read_only=sess.read_only,
            expires_in_s=0 if sess.anonymous else runtime.sessions.expires_in(sess),
            authenticated=not sess.anonymous,
        )

    @api.post("/session", response_model=MeResponse, responses=ERROR_RESPONSES)
    async def login(body: LoginRequest, request: Request, response: Response) -> MeResponse:
        audit = runtime.audit
        if audit is None:
            raise ConsoleError(503, "audit_unavailable", ["the audit trail is not available"])
        token = body.token.get_secret_value()
        try:
            who = await run_in_threadpool(runtime.identify, token)
        except RegistryUnavailable:
            raise ConsoleError(503, "registry_unavailable", ["the actor registry cannot be read"]) from None
        if who is None:
            # only a FAILED verification is slowed (never a correct token), and its audit is budgeted
            delay = runtime.throttle.record_failure()
            await run_in_threadpool(
                _best_effort_audit,
                audit,
                "console_login",
                "deny",
                {"reason": "invalid_credentials"},
                bucket=("login_failure", AUDIT_FAILURES_PER_WINDOW),
            )
            await runtime.throttle.wait(delay)
            raise ConsoleError(401, "invalid_credentials", ["the token is not a registered actor's"])
        actor_id, role, token_sha = who
        await run_in_threadpool(
            _best_effort_audit,
            audit,
            "console_login",
            "allow",
            {},
            actor_id=actor_id,
            role=role,
            bucket=(f"login:{actor_id}", AUDIT_LOGINS_PER_WINDOW),
        )
        # a new id on every login (an old cookie is ended, so a planted id is never adopted)
        runtime.sessions.destroy(_cookie_sid(request, runtime.cookie_name))
        sid, sess = runtime.sessions.create(actor_id, role, token_sha)
        response.set_cookie(
            runtime.cookie_name,
            sid,
            max_age=int(runtime.sessions.ttl_s),
            path="/",
            httponly=True,
            samesite="strict",
            secure=False,  # http on loopback; a Secure cookie is not sent by every browser to http://127.0.0.1
        )
        return _me(sess)

    @api.delete("/session", response_model=StatusResponse, responses=ERROR_RESPONSES)
    def logout(
        request: Request, response: Response, sess: Session = Depends(current_session)
    ) -> StatusResponse:
        runtime.sessions.destroy(_cookie_sid(request, runtime.cookie_name))
        if runtime.audit is not None:
            _best_effort_audit(
                runtime.audit, "console_logout", "recorded", {}, actor_id=sess.actor_id, role=sess.role
            )
        response.delete_cookie(runtime.cookie_name, path="/", httponly=True, samesite="strict")
        return StatusResponse(status="ok")

    @api.get("/me", response_model=MeResponse, responses=ERROR_RESPONSES)
    async def me(sess: Session = Depends(current_viewer)) -> MeResponse:
        return _me(sess)

    @api.get("/csrf", response_model=CsrfResponse, responses=ERROR_RESPONSES)
    async def csrf(sess: Session = Depends(current_session)) -> CsrfResponse:
        return CsrfResponse(csrf=sess.csrf, header="X-CSRF-Token")

    # the only hidden route: it serves the description of the checked routes, not data
    hidden = APIRouter(prefix="/api")

    @hidden.get("/openapi.json", include_in_schema=False)
    async def openapi_json(_sess: Session = Depends(current_viewer)) -> Response:
        return Response(dump_openapi(app.openapi()), media_type="application/json")

    problems = router_problems(api, exempt_writes=SESSION_WRITES) + [
        p for r in routers for p in router_problems(r)
    ]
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


def _cookie_sid(request: Request, name: str) -> str | None:
    header = request.headers.get("cookie")
    if header is None:
        return None
    try:
        return cookie_parser(header).get(name)
    except Exception:  # noqa: BLE001 - a malformed cookie header is no session
        return None


def _best_effort_audit(
    audit: ConsoleAudit,
    kind: str,
    outcome: str,
    detail: dict[str, Any],
    *,
    actor_id: str | None = None,
    role: Any = None,
    bucket: tuple[str, int] | None = None,
) -> None:
    try:
        if bucket is None:
            audit.record(kind, outcome, actor_id=actor_id, actor_role=role, detail=detail)
        else:  # login rows are budgeted per window (a summary row counts the rest)
            audit.record_limited(
                bucket[0], bucket[1], kind, outcome, actor_id=actor_id, actor_role=role, detail=detail
            )
    except Exception:  # noqa: BLE001 - a refusal is still a refusal when the audit is down
        LOG.error("console audit failed for %s", kind)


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
    require_login: bool = False,
) -> FastAPI:
    """The console app for the project at `root` (None: the project root of the environment or cwd).

    Reading needs no session by default (ADR-0072); `require_login=True` restores the default deny of
    ADR-0071 (a read is a 401 without a session). Writes need a session either way.

    `port` is the port the app is bound to: the Host header must name it. The read routers
    (`routes.default_routers()`) are included unless `default_routes` is false; `routers` are added
    to them under the same guard and checks (Y06's operations). `static_dir` is the built frontend;
    when it is not given, `<root>/console/dist` is served if that directory exists (and
    `default_static` is true). `clock` (monotonic seconds) and `now` (UTC) exist for tests. Raises
    `ConsoleStartupError` when the project, ledger or actor registry fail their checks.
    """
    clock = clock or time.monotonic
    checked, audit = preflight(root, now, clock, require_login)
    if static_dir is None and default_static:
        static_dir = default_static_dir(checked.paths.root)
    runtime = ConsoleRuntime(
        checked.paths,
        audit=audit,
        clock=clock,
        port=port,
        public_static=static_dir is not None,
        require_login=require_login,
        actors_at_start=checked.actors,
    )
    return _assemble(runtime, [*(default_routers() if default_routes else []), *routers], static_dir)


def openapi_document() -> dict[str, Any]:
    """The OpenAPI document without a project: the routes alone define it (no ledger is opened)."""
    runtime = ConsoleRuntime(None, audit=None, clock=time.monotonic, port=DEFAULT_PORT)
    return _assemble(runtime, default_routers(), None).openapi()
