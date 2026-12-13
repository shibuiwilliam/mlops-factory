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

# The layers of the code (design 19 §1-§2, ADR-0079, P02). Data only; nothing in the factory reads it at run
# time. Names are dotted and relative to the `mlops_factory` package ("" is the package root itself, which
# covers no submodule); they are not written as full module names, so that this table is not read as imports.
# `tests/unit/test_p02_layer_boundaries.py` places every module of src/mlops_factory with it (the longest
# matching prefix wins) and fails an import against LAYER_MAY_IMPORT that is not on its reason-annotated
# allow-list. The development layer is the materials map's `dev` (ADR-0066); product code importing it is
# checked by `tests/unit/test_architecture_boundaries.py`.
LAYER_KERNEL = "kernel"
LAYER_PORTS = "ports"
LAYER_DOMAIN = "domain"
LAYER_ML = "ml"
LAYER_APPLICATION = "application"
LAYER_PERIPHERY = "periphery"
LAYER_ADAPTERS = "adapters"
LAYER_DEV = "dev"

LAYERS: tuple[tuple[str, str], ...] = (
    # kernel: contracts and normalisation; imports nothing else of the factory
    ("", LAYER_KERNEL),  # the package root itself (its __init__ installs the psutil shim only)
    ("contracts", LAYER_KERNEL),
    ("canonical", LAYER_KERNEL),
    ("caseids", LAYER_KERNEL),  # not in design 19's table: stdlib-only case id table (M20, ADR-0086)
    (
        "caseargs",
        LAYER_KERNEL,
    ),  # not in design 19's table: the `--case` argument check on top of caseids (M20)
    ("layout", LAYER_KERNEL),  # not in design 19's table: stdlib-only constants
    ("pathrules", LAYER_KERNEL),  # not in design 19's table: stdlib-only path matching
    ("profiles", LAYER_KERNEL),  # not in design 19's table: stdlib-only resource profiles
    ("_psutil_compat", LAYER_KERNEL),  # not in design 19's table: stdlib-only shim
    # ports: the interfaces to the outside (design 19 §2-§3); they depend on the kernel only
    ("ports", LAYER_PORTS),
    # domain: ledger meaning, budget, approval decisions, evaluation, lineage
    ("control", LAYER_DOMAIN),
    ("policy", LAYER_DOMAIN),
    ("evaluation", LAYER_DOMAIN),
    ("lineage", LAYER_DOMAIN),
    ("objects", LAYER_DOMAIN),
    ("snapshot", LAYER_DOMAIN),
    ("paths", LAYER_DOMAIN),
    # not in design 19's table: the shared Protocols (orchestrator-owned, ADR-0014) that cases and the
    # application meet at; they need `paths` (domain), so they cannot be kernel
    ("interfaces", LAYER_DOMAIN),
    # ML: cases and inference backends
    ("cases", LAYER_ML),
    ("backends", LAYER_ML),
    ("tabular", LAYER_ML),
    ("data", LAYER_ML),
    ("skops_io", LAYER_ML),
    # application: assembling the steps
    ("pipelines", LAYER_APPLICATION),
    ("orchestration", LAYER_APPLICATION),
    ("tuning", LAYER_APPLICATION),
    ("release", LAYER_APPLICATION),
    ("runtime", LAYER_APPLICATION),
    ("serving", LAYER_APPLICATION),
    ("batch", LAYER_APPLICATION),
    ("abtest", LAYER_APPLICATION),
    ("approval", LAYER_APPLICATION),
    ("feedback", LAYER_APPLICATION),
    ("labeling", LAYER_APPLICATION),
    ("monitoring", LAYER_APPLICATION),
    ("explain", LAYER_APPLICATION),
    ("lifecycle", LAYER_APPLICATION),
    # not in design 19's table: the product parts of `loops` (materials map: shared or not dev) are the
    # experiment and operations loops, which assemble steps like the rest of the application layer
    ("loops", LAYER_APPLICATION),
    ("loops.experiment", LAYER_APPLICATION),
    ("loops.operations", LAYER_APPLICATION),
    ("loops.refusals", LAYER_APPLICATION),
    # not in design 19's table: shared (materials map); the product experiment loop starts Claude with it,
    # it is the current implementation behind the planned AgentProvider port (design 19 §3)
    ("harness.claude_adapter", LAYER_APPLICATION),
    # not in design 19's table: the agent-neutral guard, adapters, supervisor, broker and render (M15,
    # ADR-0080); shared (materials map) like claude_adapter, which the product experiment loop uses through
    # them
    ("agents", LAYER_APPLICATION),
    # adapters: the implementations of the ports (design 19 §2, P04); only the composition root imports them
    ("adapters", LAYER_ADAPTERS),
    ("plugins", LAYER_ADAPTERS),  # the plugin host (design 19 §2: ports <- adapters / plugins)
    # periphery: entry points, display, reports, diagnosis, quick checks, the MLflow adapter
    ("composition", LAYER_PERIPHERY),  # the composition root: the one periphery module that imports adapters
    ("console", LAYER_PERIPHERY),
    ("quick", LAYER_PERIPHERY),
    ("discovery", LAYER_PERIPHERY),  # M22 (ADR-0088): goal and target-free profile; dev-only, beside quick
    ("report", LAYER_PERIPHERY),
    ("obs", LAYER_PERIPHERY),
    ("bench", LAYER_PERIPHERY),
    ("isolation", LAYER_PERIPHERY),
    ("cli", LAYER_PERIPHERY),
    ("tracking", LAYER_PERIPHERY),
    ("doctor", LAYER_PERIPHERY),
    # development only (the product does not import it, ADR-0066)
    ("harness", LAYER_DEV),
    ("testing", LAYER_DEV),
    ("spike", LAYER_DEV),
    ("loops.checks", LAYER_DEV),
    ("loops.dev", LAYER_DEV),
    ("loops.prompt", LAYER_DEV),
    ("loops.protected", LAYER_DEV),
    ("loops.scripted_claude", LAYER_DEV),
    ("loops.store", LAYER_DEV),
    ("loops.factory", LAYER_DEV),
)

# which layers a module of each layer may import (its own layer included). The development layer may import
# anything; nothing in the product may import it. Design 19 §2: `kernel <- domain <- application -> ports <-
# adapters / plugins`; the ML layer (cases, backends) is where adapters and plugins of ML libraries live, so
# it may import the ports; the domain does not. Adapters implement ports and may use the inner layers; of the
# periphery only the composition root may import them (a rule of the test: the table cannot express it).
_ALL_PRODUCT = (
    LAYER_KERNEL,
    LAYER_PORTS,
    LAYER_DOMAIN,
    LAYER_ML,
    LAYER_APPLICATION,
    LAYER_ADAPTERS,
    LAYER_PERIPHERY,
)
LAYER_MAY_IMPORT: tuple[tuple[str, tuple[str, ...]], ...] = (
    (LAYER_KERNEL, (LAYER_KERNEL,)),
    (LAYER_PORTS, (LAYER_KERNEL, LAYER_PORTS)),
    (LAYER_DOMAIN, (LAYER_KERNEL, LAYER_DOMAIN)),
    (LAYER_ML, (LAYER_KERNEL, LAYER_PORTS, LAYER_DOMAIN, LAYER_ML)),
    (LAYER_APPLICATION, (LAYER_KERNEL, LAYER_PORTS, LAYER_DOMAIN, LAYER_ML, LAYER_APPLICATION)),
    (LAYER_ADAPTERS, (LAYER_KERNEL, LAYER_PORTS, LAYER_DOMAIN, LAYER_ML, LAYER_APPLICATION, LAYER_ADAPTERS)),
    (LAYER_PERIPHERY, _ALL_PRODUCT),
    (LAYER_DEV, (*_ALL_PRODUCT, LAYER_DEV)),
)
