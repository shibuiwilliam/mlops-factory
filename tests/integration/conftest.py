"""Integration fixtures shared by the console tests (I02, ADR-0078): one console-check and one bundle per
pytest session, across xdist workers (defined in `tests/support/shared_build.py`).

* `shared_console_build`: the lazy handle. Y03/Y04/Y09 take `check_copy(dest)` (their own copy of the console
  after the one shared `console-check`, and its report); Y12/Y13 take `bundle(dest)`.
* `shared_e2e_bundle` (autouse, module): `console.e2echeck.build_dist` copies the shared bundle for the
  repository's console, so every `prepare_stack` of the browser checks uses the bundle built once.
* `pytest_runtest_protocol`: the one test per module and worker that sets up a fixture waiting for the
  shared check or bundle gets a pytest-timeout above that wait (`shared_build.wait_timeout`).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_shared_build() -> ModuleType:
    name = "factory_tests_support_shared_build"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "support" / "shared_build.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


shared_build = _load_shared_build()
shared_console_build = shared_build.shared_console_build
shared_e2e_bundle = shared_build.shared_e2e_bundle

pytest_runtest_protocol = shared_build.pytest_runtest_protocol
