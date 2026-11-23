"""`factory console serve|openapi` (Y01, ADR-0071; open reading: Y08, ADR-0072).

`serve` runs the console on a loopback address only (default 127.0.0.1:8300; one process, no reload,
no proxy headers, no `Server` header), separate from the inference APIs. Before it listens it
checks, in this order, and refuses with a reason code and a nonzero exit:

| reason code | exit | when |
|---|---|---|
| `host_not_loopback` | 64 | `--host` is not 127.0.0.1, localhost or ::1 (nothing is bound) |
| `bad_port` | 64 | the port is not in 1..65535 |
| `no_project_root` | 3 | no MLOps Factory project root |
| `actor_registry_*`, `ledger_*` (`app.preflight`) | 4 | registry corrupt, loose or unreadable; ledger fails |
| `no_actors` | 4 | `--require-login` and no actor is registered (by default none is fine: viewing only) |
| `port_busy` | 5 | something already listens on (or has bound) the port |
| `bind_failed` | 6 | the address cannot be bound for another reason |

A busy port is detected by binding the socket without `SO_REUSEADDR` (which on BSD/macOS would let
a bind succeed next to a wildcard listener); the console never connects to the port, never sends a
byte to it and never signals the process that holds it. The socket that was bound is the one handed
to uvicorn, so no other process can take the port between the check and the listen.

By default reading needs no login (ADR-0072): `GET` of `/api/*` (HEAD: `/api/health` only) and the UI
are served to anyone who reaches the loopback address; writes (kill switch, cancel, permit, review) still
need the actor-token login, the CSRF value, Origin and a human role. `--require-login` restores the default
deny (a read is a 401 without a session), for a shared Mac or before the port is forwarded anywhere.
Either way the console binds loopback only and checks the Host header.

`serve` includes the read API (`routes.default_routers()`), the write operations (Y06,
`routes.operation_routers()`) and serves `<root>/console/dist` (the
bundle Y03 builds) when that directory exists; both come from `app.create_app`'s defaults.

`openapi` writes the OpenAPI document (sorted keys, no project or ledger needed) to stdout or a file.
Nothing printed or logged here contains a token.
"""

from __future__ import annotations

import errno
import socket
import sys
from pathlib import Path
from typing import Annotated

import typer

from .app import DEFAULT_PORT, ConsoleStartupError, create_app, dump_openapi, openapi_document
from .routes import operation_routers

EXIT_USAGE, EXIT_BOUNDARY, EXIT_STARTUP, EXIT_PORT_BUSY, EXIT_BIND = 64, 3, 4, 5, 6
LOOPBACK_HOSTS: dict[str, tuple[socket.AddressFamily, str]] = {
    "127.0.0.1": (socket.AF_INET, "127.0.0.1"),
    "localhost": (socket.AF_INET, "127.0.0.1"),
    "::1": (socket.AF_INET6, "::1"),
}

console_app = typer.Typer(no_args_is_help=True, help="the management console backend (M7, ADR-0071)")


def _refuse(code: str, message: str, exit_code: int) -> typer.Exit:
    typer.echo(f"console refused: reason={code}: {message}", err=True)
    return typer.Exit(exit_code)


def check_address(host: str, port: int) -> None:
    """Refuse a non-loopback host or an impossible port before anything is bound."""
    if host not in LOOPBACK_HOSTS:
        raise _refuse(
            "host_not_loopback", f"{host!r} is not a loopback address (127.0.0.1, localhost, ::1)", EXIT_USAGE
        )
    if not 0 < port < 65536:
        raise _refuse("bad_port", f"{port} is not a TCP port", EXIT_USAGE)


def bind_loopback(host: str, port: int) -> socket.socket:
    """A listening socket on a loopback address, or `typer.Exit` with a reason code.

    Without `SO_REUSEADDR`, so a port that another process listens on (or holds) is refused; the
    holder is never contacted.
    """
    check_address(host, port)
    family, address = LOOPBACK_HOSTS[host]
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.bind((address, port))
        sock.listen(128)
    except OSError as exc:
        sock.close()
        if exc.errno == errno.EADDRINUSE:
            raise _refuse(
                "port_busy", f"{address}:{port} is already in use; nothing was changed", EXIT_PORT_BUSY
            ) from exc
        raise _refuse("bind_failed", f"{address}:{port} cannot be bound ({exc.strerror})", EXIT_BIND) from exc
    return sock


@console_app.command("serve")
def serve(
    host: Annotated[
        str, typer.Option(help="loopback address only (127.0.0.1, localhost, ::1)")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="TCP port of the console")] = DEFAULT_PORT,
    require_login: Annotated[
        bool,
        typer.Option(
            "--require-login",
            help="require a login for reading too (default: reading needs no login; writes always do)",
        ),
    ] = False,
) -> None:
    """Run the console on a loopback address (never a non-loopback host).

    Reading is open without a login unless --require-login is given; writes always need the login."""
    import uvicorn

    check_address(host, port)
    try:
        app = create_app(None, port=port, routers=operation_routers(), require_login=require_login)
    except ConsoleStartupError as exc:
        raise _refuse(
            exc.code, exc.message, EXIT_BOUNDARY if exc.code == "no_project_root" else EXIT_STARTUP
        ) from exc
    try:
        sock = bind_loopback(host, port)
    except typer.Exit:
        app.state.console.close()
        raise
    config = uvicorn.Config(
        app,
        host=LOOPBACK_HOSTS[host][1],
        port=port,
        reload=False,
        workers=1,
        proxy_headers=False,
        server_header=False,
        log_level="info",
    )
    mode = (
        "login required for reading too"
        if require_login
        else "reading is open without a login; writes need the actor-token login"
    )
    typer.echo(
        f"console listening on http://{LOOPBACK_HOSTS[host][1]}:{port} (loopback only; {mode})", err=True
    )
    if (
        getattr(app.state.console, "actors_at_start", None) == 0
    ):  # (require_login never gets here without one)
        typer.echo(
            "no actor is registered: viewing only; register one with `factory permit actor-add` "
            "to sign in and operate",
            err=True,
        )
    try:
        uvicorn.Server(config).run(sockets=[sock])
    finally:
        sock.close()


@console_app.command("openapi")
def openapi(
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="write here instead of stdout")
    ] = None,
) -> None:
    """Write the OpenAPI document (deterministic; no project needed)."""
    text = dump_openapi(openapi_document())
    if output is None:
        sys.stdout.write(text)
    else:
        output.write_text(text, encoding="utf-8")
