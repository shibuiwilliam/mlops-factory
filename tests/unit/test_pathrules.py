"""Review fix: one case-folded glob semantics for policy, hooks and snapshot."""

from __future__ import annotations

import pytest

from mlops_factory.pathrules import is_secret, match, normalize_rel


@pytest.mark.parametrize(
    ("rel", "pattern", "expected"),
    [
        ("server.key", "**/*.key", True),
        ("a/b/server.key", "**/*.key", True),
        ("src", "src/**", True),
        ("src/a/b.py", "src/**", True),
        ("srcx/a", "src/**", False),
        ("tests/a/x.py", "tests/*.py", False),
        (".FACTORY/evidence/x", ".factory/**", True),  # macOS filesystems ignore case
        ("src/mlops_factory/Evaluation/m.py", "src/mlops_factory/evaluation/**", True),
    ],
)
def test_glob_semantics(rel: str, pattern: str, expected: bool) -> None:
    assert match(rel, pattern) is expected


@pytest.mark.parametrize(
    "rel",
    [
        ".env",
        "config/.env",
        ".ENV",
        "src/x/.env.local",
        ".envrc",
        ".netrc",
        ".pypirc",
        "certs/a.p12",
        "deploy/secrets/token",
        "aws/credentials",
        "k.pem",
    ],
)
def test_secret_coverage(rel: str) -> None:
    assert is_secret(rel)


@pytest.mark.parametrize("rel", ["src/mlops_factory/credentials.py", "docs/env.md", "keyboard.py"])
def test_source_files_are_not_secrets(rel: str) -> None:
    assert not is_secret(rel)


def test_normalize_rejects_escapes() -> None:
    assert normalize_rel("../x") is None and normalize_rel("/etc/x") is None and normalize_rel("~/x") is None
    assert normalize_rel("a/./b") == "a/b"
