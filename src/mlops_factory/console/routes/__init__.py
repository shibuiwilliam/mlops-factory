"""The console's routers (Y02: the read API; Y05: the workflow views; Y06: the operations, same hook)."""

from __future__ import annotations

from fastapi import APIRouter

from .operations import operation_routers
from .read import build_read_router
from .workflows import build_workflow_router


def default_routers() -> list[APIRouter]:
    """The routers `create_app` includes by default: the read API and the workflow views (GET only; their
    tests say so). The write operations (Y06) are `operation_routers()`, passed as `create_app(routers=)`."""
    return [build_read_router(), build_workflow_router()]


__all__ = ["default_routers", "operation_routers"]
