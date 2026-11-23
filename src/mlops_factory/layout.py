"""Where the user-facing and the development-facing materials live (ADR-0066). Stdlib-only.

Paths are project-relative POSIX strings. The code that reads or writes these places takes them from
here, so a move is one change and `tests/unit/test_docs_layout.py` can check every constant.

- `docs/user/` : how to run and use the factory (guides, runbooks, the Data Cards the factory writes).
- `docs/dev/`  : how the factory is built and verified (plan, ADRs, hand-offs, verification report).
- `docs/design/`: the specification both sides refer to (shared).
"""

from __future__ import annotations

DOCS = "docs"
DOCS_USER = "docs/user"
DOCS_DEV = "docs/dev"
DOCS_DESIGN = "docs/design"

# development
PLAN_INDEX = "docs/dev/PLAN.md"
PLAN_DIR = "docs/dev/plan"
STATUS_DOC = "docs/dev/plan/status.md"
TRACEABILITY_DOC = "docs/dev/plan/traceability.md"
ADR_DIR = "docs/dev/adr"
HANDOFF_DIR = "docs/dev/handoff"
REPORT_DIR = "docs/dev/report"
REPORT_CARDS_DIR = "docs/dev/report/cards"
VERIFICATION_REPORT = "docs/dev/report/verification-report.md"
RESEARCH_REPORT = "docs/dev/research/REPORT.md"

# use
USER_GUIDES_DIR = "docs/user/guides"
USER_RUNBOOKS_DIR = "docs/user/runbooks"
DATA_CARDS_DIR = "docs/user/cards/data"
# written by the person who acts in the acceptance walkthrough (a use-side record the report reads)
HUMAN_DECISIONS = "docs/user/human_decisions.yaml"

# files that are bookkeeping, not code: a change to them is not a change to the code under test
# (ADR-0064). Kept next to the layout because it names the same places.
BOOKKEEPING: tuple[str, ...] = ("tasks/**", STATUS_DOC, f"{HANDOFF_DIR}/**", f"{REPORT_DIR}/**")
