"""Security fixtures of the console browser checks (I02, ADR-0078): the console bundle is built once per
pytest session across xdist workers (`tests/support/shared_build.py`); `e2echeck.prepare_stack` copies it."""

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
