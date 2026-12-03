"""Test helpers for F02: review worlds, predictions with bound inputs, and a simulated operator.

- `world(tmp_path_factory, case, dest)`: a private copy of the case's trained fixture project
  (`testing.kits.feedback.project`: the G03 template for anomaly, `testing.m3.shared_trained` for the
  others, built once per session), one token per actor (three reviewers, the agent, a service, a
  model operator, a data owner; tokens exist only in memory) and a settable clock.
- `seed(world, rows, ...)`: predictions of train/dev rows through the real serving app (S01) with
  prediction records (S02) on a virtual clock before the world's now, each bound to its source row by
  F01 (`FeedbackLedger.bind_input`, checked against the keyed input digest) unless `bind=False`.
- `Operator`: a *simulated* operator. It reads the pages of the operations app, finds the forms in
  the HTML (`forms`), fills only fields the form offers (a radio or select value must be one of its
  options), puts its token into the form's password field and posts the form like a same-origin
  browser. It is a test client, not a person: no real human operation is performed by it.

The data are synthetic fixtures (structure checks, never performance evidence). Nothing here prints
an input or a label.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from mlops_factory.contracts.base import Role
from mlops_factory.paths import FactoryPaths

T0 = datetime(2026, 11, 16, 9, 0, tzinfo=UTC)
REPO = Path(__file__).resolve().parents[4]  # src layout: the repository root
ACTORS: dict[str, Role] = {
    "rev1": Role.reviewer,
    "rev2": Role.reviewer,
    "rev3": Role.reviewer,
    "claude": Role.agent,
    "svc": Role.service,
    "operator": Role.model_operator,
    "dataown": Role.data_owner,
}
SAME_ORIGIN = {"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"}


class Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t

    def advance(self, **kw: float) -> datetime:
        self.t += timedelta(**kw)
        return self.t


@dataclass
class ReviewWorld:
    case: str
    paths: FactoryPaths
    candidate: str
    tokens: dict[str, str]
    clock: Clock = field(default_factory=lambda: Clock(T0))

    def hashes(self) -> dict[str, tuple[str, Role]]:
        from mlops_factory.approval.tokens import load_token_hashes

        return load_token_hashes(self.paths)

    def policy(self) -> Any:
        from mlops_factory.policy.decide import load_policy

        return load_policy(REPO)  # the repository's operation policy (fixture projects have none)

    def permit_desk(self) -> Any:
        from mlops_factory.approval.permits import PermitDesk

        def no_card(candidate: str, report: Any) -> str:
            raise RuntimeError("no Model Card in a review test")

        return PermitDesk(
            self.paths,
            tokens=self.hashes(),
            current_release=lambda case: None,
            model_card=no_card,
            clock=self.clock,
            policy=self.policy(),
        )

    def review_desk(self, design: Any = None) -> Any:
        from mlops_factory.labeling.desk import ReviewDesk

        return ReviewDesk(
            self.paths, tokens=self.hashes(), policy=self.policy(), clock=self.clock, design=design
        )

    def queue(self, design: Any = None, *, nonce: str | None = None) -> Any:
        """The queue on the world's clock; `nonce` fixes the audit nonce (a reproducible test run)."""
        from mlops_factory.labeling.store import open_queue

        source = None if nonce is None else (lambda: nonce)
        return open_queue(self.paths, clock=self.clock, design=design, nonce_source=source)

    @contextmanager
    def client(self) -> Generator[Any]:
        """The operations app (`approval/app.py`) in process, on 127.0.0.1."""
        from starlette.testclient import TestClient

        from mlops_factory.approval.app import create_app

        with self.permit_desk() as desk, TestClient(create_app(desk), base_url="http://127.0.0.1") as c:
            yield c


def world(tmp_path_factory: Any, case: str, dest: Path) -> ReviewWorld:
    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.testing.kits import feedback as feedback_kit

    p = feedback_kit.project(tmp_path_factory, case, dest)
    tokens = {actor: register_actor(p.paths, actor, role) for actor, role in ACTORS.items()}
    return ReviewWorld(case, p.paths, p.candidate, tokens)


def rows(w: ReviewWorld, n: int | None, *, split: str = "dev") -> tuple[Any, list[Any]]:
    """(the replay source, its rows): `n` train/dev rows of the case spread over its time order."""
    from mlops_factory.feedback.sources import replay_source

    source = replay_source(w.paths, w.case, n=n, split=split)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    return source, list(source.rows)


def seed(
    w: ReviewWorld,
    source: Any,
    picked: list[Any],
    *,
    start: datetime | None = None,
    step: timedelta = timedelta(seconds=10),
    bind: bool = True,
    tag: str = "s",
) -> list[str]:
    """Predict `picked` rows (ok predictions through the serving app on a virtual clock that ends
    before the world's now) and bind each to its source row; the prediction ids, in order."""
    from mlops_factory.feedback.ledger import FeedbackLedger
    from mlops_factory.feedback.replay import VirtualClock, serve_candidate

    begin = start or (w.clock() - timedelta(hours=2))
    vclock = VirtualClock(begin)
    pids: list[str] = []
    with (
        FeedbackLedger.open(w.paths, clock=vclock.now) as ledger,
        serve_candidate(w.paths, w.candidate, vclock) as predict,
    ):
        for i, row in enumerate(picked):
            vclock.set(begin + i * step)
            pid = predict(row.record, f"f02-{tag}-{w.case}-{row.tag}")
            if bind:
                ledger.bind_input(
                    pid,
                    split=row.split,
                    row_id=row.row_id,
                    split_manifest=source.split_manifest,
                    record=row.record,
                    bound_by="replay-driver",
                    now=vclock.now(),
                )
            pids.append(pid)
    return pids


# ----------------------------------------------------------------------------- forms


@dataclass
class Form:
    action: str
    method: str
    hidden: dict[str, str] = field(default_factory=dict)
    texts: list[str] = field(default_factory=list)  # text inputs and textareas
    passwords: list[str] = field(default_factory=list)
    radios: dict[str, list[str]] = field(default_factory=dict)
    selects: dict[str, list[str]] = field(default_factory=dict)
    button: str = ""

    def fields(self) -> set[str]:
        return {*self.hidden, *self.texts, *self.passwords, *self.radios, *self.selects}


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.forms: list[Form] = []
        self._form: Form | None = None
        self._select: str | None = None
        self._button = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag == "form":
            self._form = Form(a.get("action", ""), a.get("method", "get").lower())
            return
        f = self._form
        if f is None:
            return
        name = a.get("name", "")
        if tag == "input":
            kind = a.get("type", "text").lower()
            if kind == "hidden":
                f.hidden[name] = a.get("value", "")
            elif kind == "password":
                f.passwords.append(name)
            elif kind == "radio":
                f.radios.setdefault(name, []).append(a.get("value", ""))
            elif kind not in ("submit", "button"):
                f.texts.append(name)
        elif tag == "textarea":
            f.texts.append(name)
        elif tag == "select":
            self._select = name
            f.selects.setdefault(name, [])
        elif tag == "option" and self._select is not None:
            f.selects[self._select].append(a.get("value", ""))
        elif tag == "button":
            self._button = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "form" and self._form is not None:
            self.forms.append(self._form)
            self._form = None
        elif tag == "select":
            self._select = None
        elif tag == "button":
            self._button = False

    def handle_data(self, data: str) -> None:
        if self._button and self._form is not None:
            self._form.button += data


def forms(page: str) -> list[Form]:
    p = _Parser()
    p.feed(page)
    p.close()
    return p.forms


class FormMissing(AssertionError):
    pass


class Operator:
    """A simulated operator (a test client): pages in, filled forms out, with its own token."""

    def __init__(self, client: Any, token: str) -> None:
        self.client = client
        self.token = token

    def page(self, path: str = "/labeling") -> Any:
        return self.client.get(path)

    def form(self, page: str, *, action_suffix: str, fields: tuple[str, ...] = ()) -> Form:
        """The first form of `page` whose action ends with `action_suffix` and that has `fields`."""
        for f in forms(page):
            if f.action.endswith(action_suffix) and all(x in f.fields() for x in fields):
                return f
        raise FormMissing(f"no form posting to ...{action_suffix} with fields {fields}")

    def submit(self, form: Form, **values: str) -> Any:
        """Fill the form as a person would (only offered values) and post it like a browser."""
        body = dict(form.hidden)
        for name in form.passwords:
            body[name] = self.token
        for name, options in form.selects.items():
            if name not in values and options:
                body[name] = options[0]  # a select always sends its first option by default
        for name, value in values.items():
            if name in form.radios:
                if value not in form.radios[name]:
                    raise FormMissing(f"the form offers no such choice for {name}")
            elif name in form.selects:
                if value not in form.selects[name]:
                    raise FormMissing(f"the form offers no such option for {name}")
            elif name not in form.texts:
                raise FormMissing(f"the form has no field {name}")
            body[name] = value
        assert form.method == "post"
        return self.client.post(form.action, data=body, headers=SAME_ORIGIN)
