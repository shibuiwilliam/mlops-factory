"""F02-S4: who may see a review item's input, and where an input may never appear.

The nlp case (SMS texts: personal data possible) on a private copy of its trained fixture project.
Inputs appear only in the item page answered to an authenticated reviewer (`no-store`, a CSP without
scripts or external resources); missing or unknown tokens, other roles (the agent among them),
cross-origin / cross-site posts, a forged Host, the kill switch and oversize bodies are refused, and
nothing of the input reaches the overview, error bodies, the ledger tables, the review audit, the
label dataset export or the logs (records hold positions and digests only).

The operator is simulated (a test client with real tokens), not a person. Texts and labels are never
printed: checks are booleans over the responses, tables and files.
"""

from __future__ import annotations

import html
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.approval.app import REVIEW_CSP
from mlops_factory.labeling.models import DecisionRequest, ReviewRefused
from mlops_factory.testing.kits import labeling as kit

MARKER = "FREE-PRIZE-f02-marker <b>call</b> 0800 now"  # SMS-like text a client may send


def dump_db(paths: Any) -> str:
    conn = sqlite3.connect(paths.control_db)
    try:
        out = []
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for row in conn.execute(f'SELECT * FROM "{name}"').fetchall():
                out.extend(str(v) for v in row)
        return "\n".join(out)
    finally:
        conn.close()


def count(paths: Any, sql: str) -> int:
    conn = sqlite3.connect(paths.control_db)
    try:
        return int(conn.execute(sql).fetchone()[0])
    finally:
        conn.close()


def test_inputs_reach_only_authenticated_reviewers(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    w = kit.world(tmp_path_factory, "nlp_demo", tmp_path)
    source, picked = kit.rows(w, 8)
    chosen = picked[:4]
    pids = kit.seed(w, source, chosen)
    texts = [r.record["text"] for r in chosen]
    with w.queue() as q:
        from mlops_factory.interfaces.labeling import ReviewRequest

        assert (
            q.request(
                ReviewRequest("nlp_demo", "random_audit", tuple(pids), "label_shortage", "ops-loop")
            ).enqueued
            == 4
        )
        item_ids = [it.item_id for it in q.items("nlp_demo")]
    target = item_ids[0]

    def leaks(text: str) -> bool:
        return any(t in text or html.escape(t, quote=True) in text for t in texts)

    seen: list[str] = []
    with w.client() as c:

        def post(path: str, **kw: Any) -> Any:
            r = c.post(path, **kw)
            seen.append(r.text)
            return r

        # the overview needs no token and carries no input
        page = c.get("/labeling")
        assert page.status_code == 200 and not leaks(page.text)
        assert (
            page.headers["cache-control"] == "no-store"
            and page.headers["content-security-policy"] == REVIEW_CSP
        )

        presented0 = count(w.paths, "SELECT COUNT(*) FROM review_audit WHERE kind='item_presented'")
        # no token / an unknown token / a Basic header: 401 without the input
        for headers, data in (
            ({}, {"item_id": target}),
            ({}, {"item_id": target, "token": "fct_not-a-token"}),
            ({"Authorization": "Basic " + w.tokens["rev1"]}, {"item_id": target}),
        ):
            r = post("/labeling/item", data=data, headers=headers | kit.SAME_ORIGIN)
            assert r.status_code == 401 and not leaks(r.text)
        r = c.get(f"/labeling/items/{target}")
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer" and not leaks(r.text)
        # every role but reviewer is refused before the item is looked up (the agent first of all)
        for actor in ("claude", "svc", "operator", "dataown"):
            r = post(
                "/labeling/item", data={"item_id": target, "token": w.tokens[actor]}, headers=kit.SAME_ORIGIN
            )
            assert (r.status_code, r.json()["error"]) == (403, "forbidden") and not leaks(r.text)
            r = c.get(f"/labeling/items/{target}", headers={"Authorization": f"Bearer {w.tokens[actor]}"})
            assert r.status_code == 403 and not leaks(r.text)
            r = post(
                "/labeling/next", data={"case": "nlp_demo", "token": w.tokens[actor]}, headers=kit.SAME_ORIGIN
            )
            assert r.status_code == 403 and not leaks(r.text)
        # cross-origin, cross-site and a forged Host are refused (CSRF / DNS rebinding)
        form = {"item_id": target, "token": w.tokens["rev1"]}
        r = post("/labeling/item", data=form, headers={"Origin": "http://evil.example"})
        assert (r.status_code, r.json()["error"]) == (403, "cross_origin") and not leaks(r.text)
        r = post("/labeling/item", data=form, headers={"Sec-Fetch-Site": "cross-site"})
        assert (r.status_code, r.json()["error"]) == (403, "cross_site")
        r = c.post("/labeling/item", data=form, headers={"Host": "evil.example"})
        assert r.status_code == 400 and not leaks(r.text)
        assert count(w.paths, "SELECT COUNT(*) FROM review_audit WHERE kind='item_presented'") == presented0

        # the reviewer sees the input in a no-store page with a strict CSP and no external resource
        op = kit.Operator(c, w.tokens["rev1"])
        shown = op.submit(op.form(op.page().text, action_suffix="/labeling/item", fields=("item_id",)))
        assert shown.status_code == 200 and any(html.escape(t, quote=True) in shown.text for t in texts)
        h = shown.headers
        assert h["cache-control"] == "no-store" and h["content-security-policy"] == REVIEW_CSP
        assert h["x-frame-options"] == "DENY" and h["x-content-type-options"] == "nosniff"
        assert "script-src" not in REVIEW_CSP and "default-src 'none'" in REVIEW_CSP
        assert "<script" not in shown.text and "http://" not in shown.text and "https://" not in shown.text
        bearer = c.get(f"/labeling/items/{target}", headers={"Authorization": f"Bearer {w.tokens['rev2']}"})
        assert bearer.status_code == 200 and bearer.headers["cache-control"] == "no-store"
        item_id = op.form(shown.text, action_suffix="/decision").action.split("/")[3]
        decision = op.form(shown.text, action_suffix="/decision", fields=("label",))

        # a decision posted from another site is refused and records nothing
        n_dec = count(w.paths, "SELECT COUNT(*) FROM review_decisions")
        body = dict(decision.hidden) | {"label": "ham", "token": w.tokens["rev1"]}
        r = post(decision.action, data=body, headers={"Origin": "http://evil.example"})
        assert r.status_code == 403
        r = post(decision.action, data=body, headers={"Sec-Fetch-Site": "same-site"})
        assert r.status_code == 403
        # a value or a field carrying an SMS-like text is refused without echoing it
        for bad in (body | {"label": MARKER}, body | {MARKER: "1"}, body | {"reason": MARKER}):
            r = post(decision.action, data=bad, headers=kit.SAME_ORIGIN)
            assert r.status_code == 422 and MARKER not in r.text and "FREE-PRIZE" not in r.text
        r = post(
            decision.action,
            json={"decision_key": "dk-json-1", "expected_revision": 0, "action": "label", "label": MARKER},
            headers={"Authorization": f"Bearer {w.tokens['rev1']}"},
        )
        assert r.status_code == 422 and "FREE-PRIZE" not in r.text
        # oversize and repeated fields
        r = post(
            decision.action,
            content=b"label=" + b"x" * 70_000,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert r.status_code == 413
        r = post(
            decision.action,
            content=b"label=ham&label=spam",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert r.status_code == 400
        assert count(w.paths, "SELECT COUNT(*) FROM review_decisions") == n_dec
        # the reviewer's own form, same origin: recorded
        r = op.submit(decision, label="ham")
        assert r.status_code == 201

        # the kill switch stops reviewing (the policy re-checks every request)
        conn = sqlite3.connect(w.paths.control_db)
        with conn:
            conn.execute(
                "INSERT INTO flags(name, value, set_by, reason, updated_at)"
                " VALUES ('stop', '1', 'test', 'f02', 'now')"
            )
        conn.close()
        r = c.get(f"/labeling/items/{item_ids[1]}", headers={"Authorization": f"Bearer {w.tokens['rev1']}"})
        assert (r.status_code, r.json()["error"]) == (403, "forbidden") and not leaks(r.text)

    # the label dataset: positions and digests, never the text; no export while the kill switch is on
    with w.review_desk() as desk:
        with pytest.raises(ReviewRefused) as stopped:
            desk.export(w.tokens["dataown"], "nlp_demo", channel="library")
        assert stopped.value.status == 403
        conn = sqlite3.connect(w.paths.control_db)
        with conn:
            conn.execute("UPDATE flags SET value='0' WHERE name='stop'")
        conn.close()
        out = desk.export(w.tokens["dataown"], "nlp_demo", channel="library")
        assert out["rows"] == 1
        # an unauthenticated decision through the library is refused like the page's
        with pytest.raises(ReviewRefused) as info:
            desk.decide(
                None,
                item_id,
                DecisionRequest(decision_key="dk-x", expected_revision=0, action="hold", reason="unsure"),
            )
        assert info.value.status == 401
    export_bytes = (w.paths.root / out["path"]).read_bytes()
    everything = "\n".join(seen) + dump_db(w.paths) + caplog.text
    assert not leaks(everything) and not any(t.encode() in export_bytes for t in texts)
    assert "FREE-PRIZE" not in everything
    assert all(tok not in everything for tok in w.tokens.values())
    import pyarrow.parquet as pq

    columns = set(pq.read_schema(w.paths.root / out["path"]).names)
    assert {"split", "row_id", "input_digest"} <= columns and not ({"text", "record", "input"} & columns)


def test_vision_images_only_inline_for_reviewers(
    tmp_path_factory: pytest.TempPathFactory, tmp_path: Path
) -> None:
    """An image is shown inline (`data:`) to a reviewer only; records keep its digest, not its pixels."""
    w = kit.world(tmp_path_factory, "vision_demo", tmp_path)
    source, picked = kit.rows(w, 4)
    pids = kit.seed(w, source, picked[:2])
    images = [r.record["image_png"] for r in picked[:2]]
    from mlops_factory.interfaces.labeling import ReviewRequest

    with w.queue() as q:
        assert (
            q.request(
                ReviewRequest("vision_demo", "random_audit", tuple(pids), "label_shortage", "ops-loop")
            ).enqueued
            == 2
        )
        target = q.items("vision_demo")[0].item_id
    with w.client() as c:
        denied = c.get(f"/labeling/items/{target}", headers={"Authorization": f"Bearer {w.tokens['claude']}"})
        assert denied.status_code == 403 and not any(i in denied.text for i in images)
        r = c.get(f"/labeling/items/{target}", headers={"Authorization": f"Bearer {w.tokens['rev1']}"})
        assert r.status_code == 200 and any(f'src="data:image/png;base64,{i}"' in r.text for i in images)
        assert r.headers["content-security-policy"] == REVIEW_CSP and "img-src data:" in REVIEW_CSP
    db = dump_db(w.paths)
    assert not any(i in db for i in images)
