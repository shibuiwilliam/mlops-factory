# Thin wrappers around `uv run factory ...` (H01). Exit codes propagate.
PROFILE ?= lite
CASE ?= anomaly_demo
TASK ?=
WORKERS ?= auto
UV ?= uv
RUN = $(UV) run --frozen factory
SHELL := /bin/bash
.DEFAULT_GOAL := help
.PHONY: help setup doctor check preflight test test-changed test-all fetch smoke demo verify done loop stop acceptance status fixtures console-setup console-check console-build console-audit console-browser console-e2e

help:
	@echo "利用（利用者）  PROFILE=$(PROFILE) CASE=$(CASE)"
	@echo "  make doctor | setup | fetch | smoke | demo | acceptance | stop"
	@echo "開発（開発者）  TASK=<ID> WORKERS=$(WORKERS)"
	@echo "  make check | test | verify | done | status | loop"
	@echo "  make preflight   (static checks + document tests before a long verify; not a verification, no evidence)"
	@echo "  make test-changed [BASE=<rev>] [DIRECT=1]   (only the tests the changed files affect; not a verification, no evidence)"
	@echo "  make console-setup | console-check | console-e2e | console-build | console-audit   (frontend; Node is installed by a human)"

setup:  ## network: PyPI (uv sync from the lock only)
	@echo "setup uses the network to install the locked dependencies (uv.lock)"
	$(UV) sync --frozen
	$(RUN) setup --profile $(PROFILE)

doctor:  ## works before setup (stdlib only)
	@PYTHONPATH=src $(UV) run --no-project --python 3.12 python -m mlops_factory.doctor --profile $(PROFILE)

check:
	$(RUN) check --workers $(WORKERS)

preflight:  ## no network: factory check --static, then the document tests; NOT a verification, writes no evidence
	$(UV) run --frozen python scripts/dev/preflight.py --workers $(WORKERS)

test:  ## all offline tiers in parallel (no real network, no real Claude)
	FACTORY_NO_NETWORK=1 $(UV) run --frozen pytest -q -n $(WORKERS) -m "not network and not real_claude and not real_codex and not real_opencode and not isolated" tests

test-changed:  ## no network: the tests that the changed files affect; NOT a verification, writes no evidence
	$(UV) run --frozen python scripts/dev/affected.py --workers $(WORKERS) $(if $(BASE),--base $(BASE)) $(if $(filter 1,$(DIRECT)),--direct)

fetch:
	$(RUN) fetch --case $(CASE)

smoke:
	$(RUN) smoke --case $(CASE) --profile $(PROFILE)

demo:
	$(RUN) demo --case $(CASE) --profile $(PROFILE)

verify:
	@test -n "$(TASK)" || { echo "TASK=<ID> is required" >&2; exit 64; }
	$(RUN) verify $(TASK)

done:
	@test -n "$(TASK)" || { echo "TASK=<ID> is required" >&2; exit 64; }
	$(RUN) task done $(TASK)

status:
	$(RUN) task status --write >/dev/null && echo "docs/dev/plan/status.md regenerated"

loop:
	@test -n "$(TASK)" || { echo "TASK=<ID> is required" >&2; exit 64; }
	$(RUN) loop $(TASK)

stop:
	$(RUN) stop

acceptance:
	$(RUN) acceptance --case $(CASE) --candidate $(CANDIDATE) --request-id $(REQUEST) $(if $(BASELINE),--baseline $(BASELINE))

console-setup:  ## network: npm registry (installs the locked frontend dependencies; no lifecycle script runs)
	@echo "console-setup uses the network to install console/package-lock.json (npm ci --ignore-scripts)"
	cd console && npm ci --ignore-scripts

console-check:  ## no network: typecheck, lint, tests, build and API drift of console/
	$(RUN) console-check

console-browser:  ## network, once: fetch the chromium that Playwright pins (a human runs it; console-e2e never downloads)
	@test -d console/node_modules || { echo "console_deps_missing: run make console-setup" >&2; exit 13; }
	@echo "console-browser uses the network once to fetch chromium into Playwright's browser cache"
	cd console && npx playwright install chromium

console-e2e:  ## no network: the console in a real browser (Playwright chromium from the local cache) over a fixture project
	$(RUN) console-e2e

console-build:  ## no network: build console/dist (needs console-setup)
	@test -d console/node_modules || { echo "console_deps_missing: run make console-setup" >&2; exit 13; }
	cd console && npm run build

console-audit:  ## network: npm audit; writes console/AUDIT.md (command, date, versions, counts)
	@test -d console/node_modules || { echo "console_deps_missing: run make console-setup" >&2; exit 13; }
	cd console && npm run audit
