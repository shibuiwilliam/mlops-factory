"""Import `skops.io` without importing PyTorch (a start-up cost fix, 2026-11-15).

At import, skops computes its trusted-type lists by walking every scikit-learn submodule. Walking
imports `sklearn.externals.array_api_compat.torch`, which imports torch: about 15 s of a 36 s import
on a loaded Mac, in every process that loads an skops model (training, freeze, serving, acceptance),
although none of the sklearn paths uses torch.

If torch is not loaded yet, it is hidden only while `skops.io` is imported. The trusted-type lists
are identical with and without torch (`tests/integration/test_skops_io.py`). The models' own
allowlists (`ModelArtifact.trusted_types`) are unaffected. A later explicit `import torch` works
normally: a failed import leaves nothing behind in `sys.modules`.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
import threading
from collections.abc import Sequence
from types import ModuleType

_LOCK = threading.Lock()


class _HideTorch(importlib.abc.MetaPathFinder):
    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError(
                f"No module named {fullname!r} (hidden while importing skops)", name=fullname
            )
        return None


def skops_io() -> ModuleType:
    """The `skops.io` module, imported without pulling in torch when torch is not already loaded."""
    with _LOCK:
        loaded = sys.modules.get("skops.io")
        if loaded is not None:
            return loaded
        if "torch" in sys.modules:
            return importlib.import_module("skops.io")
        hide = _HideTorch()
        sys.meta_path.insert(0, hide)
        try:
            return importlib.import_module("skops.io")
        finally:
            sys.meta_path.remove(hide)
