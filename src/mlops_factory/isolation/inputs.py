"""Checks for what a person, a request or a candidate names: paths, model references, service URLs
(Q02, ADR-0062). Each raises `InputRefused` with a stable code; the message never echoes more than the
code and the kind of input, so a hostile string is not copied into logs or prompts.

- `resolve_under(base, user_path)`: a path below `base`, or a refusal. No absolute path, no `..`
  (also percent-encoded or with backslashes), no NUL or control character, no `~`, and no symbolic
  link on the way (a link inside `base` can point out of it).
- `check_model_ref(ref)`: a candidate digest (`sha256:<64 hex>`) or a registry reference
  (`models:/<name>/<version>`); nothing else (no file path, URL or `runs:/` artifact path).
- `check_service_url(url)`: `http`/`https` to a loopback address with an explicit port; no user
  information, no other host (so also no metadata address or DNS name), no control characters.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

_CONTROL = re.compile(r"[\x00-\x1f\x7f\s]")
_DRIVE = re.compile(r"^[A-Za-z]:")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_REGISTRY = re.compile(r"models:/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}/[1-9][0-9]{0,8}")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class InputRefused(ValueError):
    def __init__(self, code: str, kind: str) -> None:
        super().__init__(f"{kind} refused ({code})")
        self.code = code
        self.kind = kind


def resolve_under(base: Path, user_path: str) -> Path:
    if not user_path or _CONTROL.search(user_path):
        raise InputRefused("control_character_or_empty", "path")
    candidates = {user_path, unquote(user_path), unquote(unquote(user_path))}
    for text in candidates:
        norm = text.replace("\\", "/")
        if norm.startswith(("/", "~")) or _DRIVE.match(norm) or ".." in norm.split("/"):
            raise InputRefused("outside_base", "path")
    root = base.resolve()
    here = root
    for part in Path(user_path).parts:
        here = here / part
        if here.is_symlink():
            raise InputRefused("symlink", "path")
    target = Path(os.path.realpath(root / user_path))
    if not target.is_relative_to(root):
        raise InputRefused("outside_base", "path")
    return root / user_path


def check_model_ref(ref: str) -> str:
    if _DIGEST.fullmatch(ref) or _REGISTRY.fullmatch(ref):
        return ref
    raise InputRefused("not_a_candidate_or_registry_reference", "model reference")


def check_service_url(url: str) -> str:
    if _CONTROL.search(url) or "\\" in url:
        raise InputRefused("control_character", "URL")
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        raise InputRefused("bad_port", "URL") from None
    if parts.scheme not in ("http", "https"):
        raise InputRefused("scheme", "URL")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise InputRefused("user_information", "URL")
    if (parts.hostname or "") not in LOOPBACK_HOSTS:
        raise InputRefused("host_not_loopback", "URL")
    if port is None or port == 0:
        raise InputRefused("port_required", "URL")
    return url
