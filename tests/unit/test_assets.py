"""B02: pinned models, audit exceptions and the lock stay well-formed."""

from __future__ import annotations

import re
import subprocess
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PICKLE_LIKE = (".bin", ".pt", ".pth", ".pkl", ".onnx", ".h5", ".msgpack", ".ot", ".py")


def test_model_revisions_are_immutable_and_safetensors_only() -> None:
    models = yaml.safe_load((ROOT / "assets/models.yaml").read_text())["models"]
    assert set(models) == {"mobilenetv3_small_100", "all-MiniLM-L6-v2"}
    for spec in models.values():
        assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"]), spec["revision"]
        assert "model.safetensors" in spec["allow_patterns"]
        assert not any(p.endswith(PICKLE_LIKE) for p in spec["allow_patterns"])
        assert spec["license"] == "apache-2.0"


def test_audit_exceptions_have_reason_and_unexpired_deadline() -> None:
    doc = yaml.safe_load((ROOT / "assets/audit-exceptions.yaml").read_text())
    today = datetime.now(UTC).date()
    for exc in doc["exceptions"]:
        assert exc["reason"].strip() and exc["accepted_by"]
        expires = (
            exc["expires_at"]
            if isinstance(exc["expires_at"], date)
            else date.fromisoformat(exc["expires_at"])
        )
        assert expires > today, f"audit exception {exc['id']} expired on {expires}: re-review"


def test_dependency_groups_and_environments() -> None:
    py = tomllib.loads((ROOT / "pyproject.toml").read_text())
    groups = {"dev", "vision", "nlp", "reports", "tabular", "onnx"}  # tabular, onnx: M7 (ADR-0070)
    assert set(py["dependency-groups"]) == groups
    assert set(py["tool"]["uv"]["default-groups"]) == groups
    assert py["project"]["requires-python"] == ">=3.12,<3.13"
    assert any("pandas" in d and "<3" in d for d in py["project"]["dependencies"])
    for dep in py["dependency-groups"]["vision"] + py["dependency-groups"]["nlp"]:
        assert "platform_machine == 'arm64'" in dep
    # onnxruntime has no x86_64 macOS wheel after 1.23.2 (docs/dev/report/m7-spike.md S2-05): arm64 only
    assert all("platform_machine == 'arm64'" in d for d in py["dependency-groups"]["onnx"])
    assert {d.split(">")[0].strip() for d in py["dependency-groups"]["tabular"]} == {"xgboost", "lightgbm"}


def test_lock_is_current_with_pyproject() -> None:
    out = subprocess.run(
        ["uv", "lock", "--check", "--offline"], cwd=ROOT, capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr[-2000:]
