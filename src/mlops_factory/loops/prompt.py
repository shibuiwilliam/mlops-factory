"""Prompt and structured-output contract of the development loop (H04).

The prompt carries identifiers only: the task's id, title, allowed paths and scenario ids and
check node ids from `tasks/<ID>.yaml`, the remaining budget, and the previous attempt's failure
*items* computed by the harness (check names, exit codes, scenario ids, failing node ids, lint
rule codes, out-of-scope paths). It never carries command output, test logs, data, labels or
Claude's own earlier text: Claude re-runs the named checks itself inside its sandboxed session.
Every dynamic string is secret-redacted (`obs.log.redact`), restricted to a path/node-id alphabet
and length-capped before it enters the prompt or the ledger. The parameter part of a pytest node
id (`test_x[...]`) can carry data (an SMS text as a parametrize id), so it is replaced by the first
12 hex digits of its SHA-256 (`safe_node`, H04 review fix #6).

The template is a protected prompt (`loops.protected`): the project's copy is used when present
(the file the loop pins is the file it renders), else the running package's copy.
"""

from __future__ import annotations

import re
from pathlib import Path
from string import Template
from typing import Any

from mlops_factory.canonical import digest_file, sha256_hex
from mlops_factory.contracts.tasks import TaskSpec
from mlops_factory.layout import PLAN_DIR
from mlops_factory.obs.log import redact

TEMPLATE_REL = "src/mlops_factory/loops/prompts/dev_task.md"
TEMPLATE_VERSION = "factory.dev-loop-prompt/v2"
CLAIMS = ("done", "needs_human")
OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "summary"],
    "properties": {
        "status": {"type": "string", "enum": list(CLAIMS)},
        "summary": {"type": "string", "maxLength": 1000},
        "changed_paths": {"type": "array", "items": {"type": "string", "maxLength": 300}, "maxItems": 200},
        "checks_claimed": {"type": "array", "items": {"type": "string", "maxLength": 300}, "maxItems": 50},
        "question": {"type": "string", "maxLength": 1000},
    },
}
_UNSAFE = re.compile(r"[^A-Za-z0-9_./:\[\]\-*#=+,@ ]")
MAX_FEEDBACK_LINES = 30


def template_path(root: Path) -> Path:
    own = root / TEMPLATE_REL
    return own if own.is_file() else Path(__file__).resolve().parent / "prompts" / "dev_task.md"


def load_template(root: Path) -> tuple[str, str]:
    """(template text, its SHA-256 digest)."""
    p = template_path(root)
    text = p.read_text(encoding="utf-8")
    if TEMPLATE_VERSION not in text.splitlines()[0]:
        raise ValueError(f"{p.name} is not a {TEMPLATE_VERSION} template")
    return text, digest_file(p)


def safe(value: object, limit: int = 200) -> str:
    """An identifier-like string: redacted, restricted alphabet, capped."""
    s = _UNSAFE.sub("?", str(redact(str(value))))
    return s if len(s) <= limit else s[: limit - 1] + "~"


def safe_node(node: object, limit: int = 200) -> str:
    """A pytest node id (or check prefix) whose `[...]` parameter part is a digest prefix."""
    n = str(node)
    sep = n.find("::")
    if sep >= 0 and (j := n.find("[", sep)) >= 0:
        n = n[:j] + "[" + sha256_hex(n[j:].encode())[:12] + "]"
    return safe(n, limit)


def plain(value: object, limit: int = 300) -> str:
    """One line of reviewed task-definition text: redacted, no newlines, capped."""
    s = " ".join(str(redact(str(value))).split())
    return s if len(s) <= limit else s[: limit - 1] + "~"


def plan_ref(spec: TaskSpec) -> str:
    return f"{PLAN_DIR}/m{spec.milestone[1:]}.md#{spec.id}"


def feedback_lines(
    failure: dict[str, Any] | None,
    *,
    claimed: str | None,
    question_asked: bool,
    human_resumed: bool,
    human_rebaselined: bool = False,
) -> list[str]:
    lines: list[str] = []
    if human_rebaselined:  # never nudge Claude to undo what the human decided
        lines.append("A human reviewed and re-pinned changes to protected files; keep them as they are.")
    if question_asked:
        lines += [
            "The previous attempt asked for a human decision. A human resumed the loop; re-read",
            "the task definition and the plan entry before continuing.",
        ]
    elif failure:
        lines.append(f"The previous attempt did not pass the harness ({safe(failure.get('kind'), 40)} step):")
        items = list(failure.get("items") or [])
        lines += [f"- {safe(i)}" for i in items[:MAX_FEEDBACK_LINES]]
        if len(items) > MAX_FEEDBACK_LINES:
            lines.append(f"- ... and {len(items) - MAX_FEEDBACK_LINES} more")
        if claimed == "done":
            lines.append("Your previous report claimed the task was done; the harness's checks disagreed.")
        if human_resumed:
            lines.append("A human reviewed this failure and resumed the loop; re-read the task definition.")
        lines.append("Re-run the named checks yourself to see their output, then fix the cause.")
    return lines


def render(
    template: str,
    spec: TaskSpec,
    *,
    attempt: int,
    max_attempts: int,
    budget: dict[str, float],
    feedback: list[str],
) -> str:
    scen = []
    for s in spec.acceptance_scenarios:
        scen.append(f"- {safe(s.id, 20)}: {plain(s.description, 300)}")
        scen += [f"    {safe_node(c)}" for c in s.checks[:20]]
    label = "initial implementation" if attempt == 0 else f"fix {attempt}"
    budget_text = (
        f"{budget['minutes']:.1f} minutes, {int(budget['fixes'])} fix(es) after this attempt, "
        f"{budget['usd']:.2f} USD estimated (this call is capped at {budget['call_usd']:.2f} USD)"
    )
    return Template(template.split("\n", 1)[1]).substitute(
        task_id=safe(spec.id, 8),
        title=plain(spec.title, 200),
        plan_ref=plan_ref(spec),
        attempt_label=f"{label} (attempt {attempt + 1} of at most {max_attempts})",
        allowed_paths="\n".join(f"- {safe(p)}" for p in spec.allowed_paths[:50]),
        scenarios="\n".join(scen),
        budget=budget_text,
        feedback=("\n" + "\n".join(feedback) + "\n") if feedback else "",
    )
