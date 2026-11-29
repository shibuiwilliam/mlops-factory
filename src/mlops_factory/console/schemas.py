"""Response models of the console API and the guard that keeps raw data out of them (Y01, ADR-0071).

Every response of the console is a `ConsoleResponse`: a frozen Pydantic model that forbids unknown
fields. A subclass is checked when it is *defined*, so a model that could carry raw data cannot
exist. The check looks at the name and at the type, because a name alone is easy to dodge:

* names are normalised (case-folded, `_` and `-` removed) and matched against a raw-data and secret
  vocabulary (`sms`, `text`, `body`, `message`, `prompt`, `transcript`, `content`, `label`, `image`,
  `pixel`, `history`, `ground_truth`, `secret`, `token`, `password`, `key`, `row(s)`, `data`,
  `record`, `payload`, `raw`, ...), as substrings for the long words, as a prefix, suffix or word for
  the short ones. Such a field (or alias, or computed field) is refused, unless the name also says
  it is an aggregate or an identifier (`label_count`, `text_digest`, `token_status`);
* an aggregate-qualified name is allowed only with a type that cannot hold text: int, float, bool,
  Literal, Enum, date/datetime, a nested ConsoleResponse, or a string whose pattern is anchored and
  bounded (a digest regex). `label_count: list[str]` is refused;
* every other free string (`str`, `list[str]`, `dict[str, ...]` keys and values) is refused unless the
  field is in `FREE_STRING_FIELDS` with a maximum length and the type itself enforces a length no
  larger than that. A string with a real pattern (anchored, bounded: it must not match free text)
  needs no entry;
* an annotation that can hold anything (`Any`, `object`, `bytes`, a bare `dict`/`list`, a Pydantic
  model that is not itself a `ConsoleResponse`) is refused;
* `extra` must stay `forbid`.

Every refusal is a `TypeError` raised when the class is defined, so the class is not registered.
`all_response_models()` lists every model defined so far; `router_problems(router)` checks the routes
a router declares (documented, under `/api/`, a ConsoleResponse model, no hidden or mounted route, and
a `require_operator` dependency on every write) and `app_model_problems(app)` checks the OpenAPI document
an application publishes. `create_app` refuses to build an app with a problem in either. The login
request carries the actor token and is therefore a request model, not a response model: it is the
only schema allowed to name `token` (`REQUEST_MODELS`).

Limit: this is a guard, not a classifier. A bounded, allowlisted free string called `notes` could still
hold an SMS fragment; the allowlist is central so that each such field is reviewed, and Y02's
per-endpoint scan checks real answers.
"""

from __future__ import annotations

import datetime as dt
import re
import types
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field
from pydantic.fields import FieldInfo

from mlops_factory.contracts.base import Role

# long words: matched anywhere in the normalised name (so `smsbody` and `customerhistory` are caught)
SUBSTRING_WORDS = frozenset(
    {
        "sms",
        "text",
        "body",
        "message",
        "prompt",
        "transcript",
        "content",
        "label",
        "image",
        "pixel",
        "history",
        "histories",
        "groundtruth",
        "ytrue",
        "secret",
        "token",
        "password",
        "passwd",
        "credential",
        "cookie",
        "authorization",
        "apikey",
        "payload",
        "customer",
    }
)
# short words: a whole word (snake or camel case), or the start or end of the normalised name
EDGE_WORDS = frozenset({"key", "keys", "row", "rows", "data"})
# words that are only matched as a whole word (they are common inside other words)
WORD_ONLY = frozenset(
    {"raw", "record", "records", "input", "inputs", "session", "sessions", "blob", "dump", "dumps"}
)
# a name that also has one of these words describes the data (a count, a digest ...), it does not hold it
AGGREGATE_WORDS = frozenset(
    {
        "count",
        "counts",
        "total",
        "rate",
        "ratio",
        "share",
        "fraction",
        "digest",
        "status",
        "state",
        "age",
        "maturity",
        "present",
        "available",
        "size",
        "length",
        "num",
    }
)
# free strings a response may carry: "Model.field" -> the longest value (the type must enforce it)
FREE_STRING_FIELDS: dict[str, int] = {
    "ErrorResponse.reasons": 200,  # sentences the console produced, never an input value
    "MeResponse.actor_id": 128,  # an actor id of the registry
}
# Reviewed code vocabularies (Y02): strings that this code, not a client or a record, chooses (error codes,
# metric names, units, table names, model names). Their type has a pattern AND a maximum length, and the
# field is listed here with that maximum, so a name that could hold a plain word is a reviewed decision.
# Dimensions, notes and the values of non-name metrics are not listed: they are closed vocabularies.
REVIEWED_CODE_FIELDS: dict[str, int] = {
    "ErrorResponse.error": 40,
    "Measure.metric": 64,
    "Measure.unit": 64,
    "Measure.value": 80,
    "SourceItem.table": 64,
    "CandidateItem.model_id": 64,
    # Y31: a deliberate exception to "code vocabularies": these two strings come from the USER'S DATA (a
    # column name and a target class label of the table a quick run read). They are limited by shape and
    # length only (the report's safe-name shape, `quick.shown_column` / `quick.shown_class`; ADR-0077
    # decision 3, design 18 section 5.4.2), not by meaning: a name made of plain words is shown (design 17
    # section 8.1).
    "QuickImportanceItem.column_name": 80,
    "QuickClassItem.class_name": 40,
}

# Free-text probes: a pattern counts as "constrained" only if it matches NONE of these (Y02 follow-up):
# sentences, URLs, JWT-like dotted base64, `sk-`/`ghp_`-style tokens, plain words, phone-like strings, a
# long run and the empty string. The texts are padded to several lengths so a pattern bounded to a
# model's `max_length` is tested at that length too (words and tokens are not padded: a fixed-length
# random value such as a CSRF token must stay expressible).
_SENTENCES = (
    "The quick brown fox, jumps over 13 lazy dogs! \u3053\u3093\u306b\u3061\u306f",
    "Win a free prize, call 0800 now: reply STOP",
    "Hi Bob, can you send me the report by Friday? Thanks",
    "A1 b2,c3.d4;e5 ",
    "https://evil.example.com/path?q=1&x=2",
    "http://example.org/a/b/c.csv",
    "ftp://files.example.net/x.csv",
)
_FIXED_PROBES = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
    "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0.c2ln",
    "sk-live-0a1b2c3d4e5f6a7b8c9d0e1f",
    "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    "AKIAIOSFODNN7EXAMPLE",
    "xoxb-1234-5678-abcdefghijkl",
    "spam",
    "ham",
    "hello",
    "spam-ham",
    "0800 123 456",
    "+1-555-010-0199",
    "090-1234-5678",
    "a" * 300,
    "",
)
_PAD_LENGTHS = (8, 16, 24, 32, 43, 64, 100, 128, 200, 256, 300)


def _padded(text: str, length: int) -> str:
    return (text * (length // len(text) + 1))[:length]


def _free_probes() -> tuple[str, ...]:
    out = list(_FIXED_PROBES)
    for sentence in _SENTENCES:
        out.append(sentence)
        out.extend(_padded(sentence + " ", n) for n in _PAD_LENGTHS)
    return tuple(out)


_FREE_PROBES = _free_probes()
_WORD_SPLIT = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])")


def _words(name: str) -> set[str]:
    return {w.casefold() for w in _WORD_SPLIT.split(name) if w}


def _normalise(name: str) -> str:
    return re.sub(r"[_\-\s]+", "", name).casefold()


def raw_words(name: str) -> list[str]:
    """The raw-data or secret words this field name contains (empty: the name is clean)."""
    norm, words = _normalise(name), _words(name)
    hits = {w for w in SUBSTRING_WORDS if w in norm}
    hits |= {w for w in EDGE_WORDS if w in words or norm.startswith(w) or norm.endswith(w)}
    hits |= WORD_ONLY & words
    return sorted(hits)


def is_aggregate_name(name: str) -> bool:
    return bool(_words(name) & AGGREGATE_WORDS)


def forbidden_field_reason(name: str) -> str | None:
    """Why this field name may not appear in a response model whatever its type, or None. (A
    name that is aggregate-qualified passes here and is then held to a safe type.)"""
    hits = raw_words(name)
    if hits and not is_aggregate_name(name):
        return f"field {name!r} contains {hits[0]!r}: raw data or a secret"
    return None


@dataclass(frozen=True)
class _Leaf:
    pattern: str | None = None
    max_length: int | None = None


def _meta_of(extras: Any) -> list[Any]:
    out: list[Any] = []
    for e in extras:
        out.extend(e.metadata if isinstance(e, FieldInfo) else [e])
    return out


def _constrained(pattern: str | None) -> bool:
    """An anchored, bounded pattern that rejects free text."""
    if pattern is None or not (pattern.startswith("^") and pattern.endswith("$")):
        return False
    try:
        rx = re.compile(pattern)
    except re.error:
        return False
    return not any(rx.fullmatch(p) for p in _FREE_PROBES)


_SAFE_SCALARS: tuple[type, ...] = (bool, int, float, dt.datetime, dt.date, dt.timedelta, type(None))


def _walk(ann: Any, meta: list[Any], where: str) -> tuple[list[_Leaf], bool, list[str]]:
    """(free string leaves, whether any non-string safe leaf exists, problems) of an annotation."""
    if ann is None or ann is type(None):
        return [], False, []
    if ann is Any or ann is object:
        return [], False, [f"{where}: Any/object can carry anything"]
    if isinstance(ann, str):
        return [], False, [f"{where}: unresolved annotation {ann!r}"]
    if ann in (dict, list, set, frozenset, tuple):
        return [], False, [f"{where}: a bare container has no element type"]
    if ann is str:
        pattern = next((m.pattern for m in meta if getattr(m, "pattern", None) is not None), None)
        lengths = [m.max_length for m in meta if getattr(m, "max_length", None) is not None]
        return [_Leaf(pattern, min(lengths) if lengths else None)], False, []
    if isinstance(ann, type):
        if issubclass(ann, BaseModel):
            if issubclass(ann, ConsoleResponse):
                return [], True, []
            return [], False, [f"{where}: {ann.__name__} is not a ConsoleResponse"]
        if issubclass(ann, Enum) or ann in _SAFE_SCALARS:
            return [], True, []
        return [], False, [f"{where}: type {ann.__name__} is not allowed in a response"]
    origin = get_origin(ann)
    args = get_args(ann)
    if origin is Annotated:
        return _walk(args[0], meta + _meta_of(args[1:]), where)
    if origin is Literal:
        return [], True, []
    if origin in (Union, types.UnionType):
        return _merge([_walk(a, meta, where) for a in args])
    if origin in (list, set, frozenset, tuple, dict):
        # constraints on a container are not constraints on its elements
        return _merge([_walk(a, [], where) for a in args if a is not Ellipsis])
    return [], False, [f"{where}: annotation {ann!r} is not allowed in a response"]


def _merge(parts: list[tuple[list[_Leaf], bool, list[str]]]) -> tuple[list[_Leaf], bool, list[str]]:
    leaves: list[_Leaf] = []
    safe = False
    problems: list[str] = []
    for lv, sf, pr in parts:
        leaves += lv
        safe = safe or sf
        problems += pr
    return leaves, safe, problems


def _field_problems(model: str, fname: str, ann: Any, meta: list[Any], names: list[str]) -> list[str]:
    where = f"{model}.{fname}"
    leaves, _safe, problems = _walk(ann, meta, where)
    for name in names:
        if (why := forbidden_field_reason(name)) is not None:
            problems.append(f"{model}: {why}")
    qualified = any(raw_words(n) for n in names)  # (a hard-forbidden name is reported above)
    for leaf in leaves:
        if _constrained(leaf.pattern):
            continue
        if qualified:
            problems.append(
                f"{where}: a name with a raw-data word needs a numeric, bool, Literal, Enum, date or "
                "pattern-constrained type, not a free string"
            )
            continue
        reviewed = REVIEWED_CODE_FIELDS.get(where)
        if reviewed is not None and leaf.pattern is not None:
            if leaf.max_length is None or leaf.max_length > reviewed:
                problems.append(f"{where}: the type must enforce max_length <= {reviewed}")
            continue
        limit = FREE_STRING_FIELDS.get(where)
        if limit is None:
            problems.append(
                f"{where}: a free string must be allowlisted in FREE_STRING_FIELDS or have a pattern "
                "that matches none of the free-text probes"
            )
        elif leaf.max_length is None or leaf.max_length > limit:
            problems.append(f"{where}: the type must enforce max_length <= {limit}")
    return problems


def model_problems(model: type[BaseModel]) -> list[str]:
    """Every reason `model` may not be a console response model (empty when it may)."""
    problems: list[str] = []
    if model.model_config.get("extra") != "forbid":
        problems.append(f"{model.__name__}: extra must be 'forbid'")
    if not model.__pydantic_complete__:
        problems.append(f"{model.__name__}: the model is not fully defined")
        return problems
    for fname, info in model.model_fields.items():
        names = [fname] + [a for a in (info.alias, info.serialization_alias) if isinstance(a, str)]
        problems += _field_problems(model.__name__, fname, info.annotation, list(info.metadata), names)
    for cname, computed in model.model_computed_fields.items():
        problems += _field_problems(model.__name__, cname, computed.return_type, [], [cname])
    return problems


_REGISTRY: list[type[ConsoleResponse]] = []


class ConsoleResponse(BaseModel):
    """Base of every console response. Subclasses are validated as they are defined."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        problems = model_problems(cls)
        if problems:
            raise TypeError("; ".join(problems))
        _REGISTRY.append(cls)


def all_response_models() -> tuple[type[ConsoleResponse], ...]:
    return tuple(_REGISTRY)


# ----------------------------------------------------------------------------- request models


class RequestModel(BaseModel):
    """Base of request bodies: unknown fields are refused (a client cannot claim a role)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# the only schemas allowed to name a secret (none: the console takes no token)
REQUEST_MODELS: tuple[type[BaseModel], ...] = ()


# ----------------------------------------------------------------------------- responses

ErrorCode = Annotated[str, Field(pattern=r"^[a-z_]{1,40}$", max_length=40)]
Reason = Annotated[str, Field(max_length=200)]
ActorId = Annotated[str, Field(max_length=128)]
CsrfValue = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{43}$")]


class ErrorResponse(ConsoleResponse):
    """Every refusal: a machine code and reasons the console produced (never an input value)."""

    error: ErrorCode
    reasons: list[Reason]


class HealthResponse(ConsoleResponse):
    service: Literal["mlops-factory-console"]
    status: Literal["ok"]
    schema_version: Literal["factory.console.health/v1"]


CannotOperate = Literal[
    "no_actor_registered",
    "no_human_actor",
    "several_human_actors",
    "subject_changed",
    "registry_unavailable",
]
Remedy = Literal["factory permit actor-add", "factory console serve --as <actor-id>", "restart the console"]


class MeResponse(ConsoleResponse):
    """Who the console's operations run as (ADR-0073: there is no login, so nobody is "signed in").

    `can_operate` is true when the console resolved an operating subject at start (`--as <actor-id>`, or
    the one
    registered human actor) and it is still registered as it was: then `actor_id` and `role` name it (an actor
    id is not a secret) and `reason` is null. Otherwise the console is read-only: `actor_id` and `role` are
    null, `reason` says why (a code) and `remedies` lists the commands that fix it. `read_only` is the
    opposite of `can_operate`. `auto_selected` is true when the subject was chosen by the start (the one
    registered human actor) and not named with `--as`: the registry can be edited by any process of the same
    user, so the person is shown it and told how to pin it. It says nothing about who is asking: anyone who
    reaches the console shares it."""

    can_operate: bool
    actor_id: ActorId | None
    role: Role | None
    read_only: bool
    reason: CannotOperate | None
    remedies: list[Remedy]
    auto_selected: bool


class CsrfResponse(ConsoleResponse):
    """The CSRF value of this start (also set as a cookie): send it back in `X-CSRF-Token` on every write."""

    csrf: CsrfValue
    header: Literal["X-CSRF-Token"]


def _depends_on(dependant: Any, target: Any) -> bool:
    return any(d.call is target or _depends_on(d, target) for d in dependant.dependencies)


_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def router_problems(
    router: Any,
    prefix: str = "",
    *,
    exempt_writes: frozenset[tuple[str, str]] = frozenset(),
) -> list[str]:
    """Problems with the routes a router declares. Every route must be

    * a documented API route (no hidden route, no mounted sub-application) under `/api/`, so the
      guard's default deny and the schema checks cover it;
    * answered with a ConsoleResponse (or a list of them);
    * for every method other than GET/HEAD/OPTIONS, dependent on `require_operator` (`exempt_writes`
      names a write that needs none: there is none today).
    """
    from fastapi.routing import APIRoute

    from .security import require_operator

    problems: list[str] = []
    for route in router.routes:
        inner = getattr(route, "original_router", None)  # a router included in this one
        if inner is not None:
            extra = getattr(getattr(route, "include_context", None), "prefix", "") or ""
            problems += router_problems(inner, prefix + extra, exempt_writes=exempt_writes)
            continue
        path = prefix + getattr(route, "path", "?")
        if not isinstance(route, APIRoute):
            problems.append(f"{path}: only API routes are allowed")
            continue
        if not path.startswith("/api/"):
            problems.append(f"{path}: every route must be under /api/")
        if not route.include_in_schema:
            problems.append(f"{path}: a hidden route cannot be checked")
            continue
        unsafe = sorted((route.methods or set()) - _SAFE_METHODS)
        if (
            unsafe
            and not _depends_on(route.dependant, require_operator)
            and not all((m, path) in exempt_writes for m in unsafe)
        ):
            problems.append(f"{path}: a write route ({unsafe[0]}) must depend on require_operator")
        rm = route.response_model
        if rm is None:
            problems.append(f"{path}: a documented route has no response model")
            continue
        target = get_args(rm)[0] if get_origin(rm) is list else rm
        if not (isinstance(target, type) and issubclass(target, ConsoleResponse)):
            problems.append(f"{path}: response model {rm!r} is not a ConsoleResponse")
    return problems


def _schema_holds_text(schema: dict[str, Any]) -> bool:
    """Whether an OpenAPI property schema can hold free text (a string without a pattern or fixed values)."""
    if "$ref" in schema or "const" in schema or "enum" in schema or "pattern" in schema:
        return False
    if schema.get("type") in ("integer", "number", "boolean", "null"):
        return False
    if schema.get("format") in ("date-time", "date"):
        return False
    parts = schema.get("anyOf", []) + schema.get("oneOf", []) + schema.get("allOf", [])
    if parts:
        return any(_schema_holds_text(p) for p in parts)
    if schema.get("type") == "array":
        return _schema_holds_text(schema.get("items", {}))
    if isinstance(schema.get("additionalProperties"), dict):
        return _schema_holds_text(schema["additionalProperties"])
    return True


def app_model_problems(app: Any) -> list[str]:
    """Problems with the schemas an application publishes in its OpenAPI document: every response
    must be a registered ConsoleResponse, no schema may name raw data or a secret, and unknown
    fields must be refused (request models are the allowlisted exceptions)."""
    problems: list[str] = []
    doc = app.openapi()
    schemas_ = doc.get("components", {}).get("schemas", {})
    registered = {m.__name__ for m in all_response_models()}
    allowed_requests = {m.__name__ for m in REQUEST_MODELS}
    for path, ops in doc.get("paths", {}).items():
        for method, op in ops.items():
            for status, resp in op.get("responses", {}).items():
                schema = resp.get("content", {}).get("application/json", {}).get("schema")
                if schema is None:
                    continue
                ref = schema.get("$ref") or schema.get("items", {}).get("$ref", "")
                name = ref.rsplit("/", 1)[-1]
                if name not in registered:
                    problems.append(f"{method.upper()} {path} {status}: not a registered ConsoleResponse")
    for name, schema in schemas_.items():
        if name in allowed_requests:
            continue
        if schema.get("type") == "string" and "enum" in schema:
            continue  # an enumeration of the contract (Role): no field
        if name not in registered:
            problems.append(f"schema {name}: not a registered ConsoleResponse")
        for prop, pschema in schema.get("properties", {}).items():
            if (why := forbidden_field_reason(prop)) is not None:
                problems.append(f"schema {name}: {why}")
            elif raw_words(prop) and _schema_holds_text(pschema):
                problems.append(f"schema {name}: {prop!r} is aggregate-qualified but can hold text")
        if schema.get("type") == "object" and schema.get("additionalProperties") is not False:
            problems.append(f"schema {name}: unknown fields are not refused")
    return problems


__all__ = [
    "FREE_STRING_FIELDS",
    "REQUEST_MODELS",
    "REVIEWED_CODE_FIELDS",
    "ConsoleResponse",
    "CsrfResponse",
    "ErrorResponse",
    "HealthResponse",
    "MeResponse",
    "RequestModel",
    "all_response_models",
    "app_model_problems",
    "forbidden_field_reason",
    "model_problems",
    "raw_words",
    "router_problems",
]
