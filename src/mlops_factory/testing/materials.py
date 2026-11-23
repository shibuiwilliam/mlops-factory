"""The materials map: which file is for using the factory, for building it, or for both (K03, ADR-0066).

`docs/dev/materials.yaml` is the single source. This module loads it, classifies a path (first matching
rule wins) and renders the human-readable table `docs/dev/materials.md`. The architecture test uses the
same map to decide which modules are development modules, so there is one definition of "development".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from mlops_factory.pathrules import match

MAP_PATH = "docs/dev/materials.yaml"
TABLE_PATH = "docs/dev/materials.md"
SCHEMA = "factory.materials/v1"
CATEGORY_ORDER = ("user", "dev", "shared", "runtime", "personal")
CATEGORY_TITLE = {
    "user": "利用（user）",
    "dev": "開発（dev）",
    "shared": "共有（shared）",
    "runtime": "実行時（runtime）",
    "personal": "個人（personal）",
}


class MaterialsError(ValueError):
    pass


@dataclass(frozen=True)
class Rule:
    path: str
    category: str
    note: str
    optional: bool = False


@dataclass(frozen=True)
class Materials:
    categories: dict[str, str]
    rules: tuple[Rule, ...]

    def classify(self, rel: str) -> Rule | None:
        for rule in self.rules:
            if match(rel, rule.path):
                return rule
        return None

    def category_of(self, rel: str) -> str | None:
        rule = self.classify(rel)
        return rule.category if rule else None


def load(root: Path) -> Materials:
    doc = yaml.safe_load((root / MAP_PATH).read_text(encoding="utf-8"))
    if doc.get("schema_version") != SCHEMA:
        raise MaterialsError(f"{MAP_PATH}: schema_version must be {SCHEMA}")
    categories = dict(doc["categories"])
    if set(categories) != set(CATEGORY_ORDER):
        raise MaterialsError(f"categories must be exactly {sorted(CATEGORY_ORDER)}, got {sorted(categories)}")
    rules = []
    for raw in doc["rules"]:
        extra = set(raw) - {"path", "category", "note", "optional"}
        if extra:
            raise MaterialsError(f"rule {raw.get('path')!r}: unknown keys {sorted(extra)}")
        if raw["category"] not in categories:
            raise MaterialsError(f"rule {raw['path']!r}: unknown category {raw['category']!r}")
        rules.append(Rule(raw["path"], raw["category"], str(raw["note"]), bool(raw.get("optional", False))))
    paths = [r.path for r in rules]
    if len(paths) != len(set(paths)):
        raise MaterialsError("a path appears in two rules")
    return Materials(categories, tuple(rules))


def module_path(root: Path, module: str) -> str | None:
    """The project-relative file of a dotted module under src/ (a package maps to its __init__.py)."""
    base = Path("src") / module.replace(".", "/")
    if (root / base).with_suffix(".py").is_file():
        return base.with_suffix(".py").as_posix()
    if (root / base / "__init__.py").is_file():
        return (base / "__init__.py").as_posix()
    return None


def render_markdown(materials: Materials) -> str:
    lines = [
        "# 資料の分類表（開発用と利用用）",
        "",
        "> 生成物。`docs/dev/materials.yaml`から`uv run python scripts/dev/render_materials.py`が生成する。"
        "手で編集しない。決定と理由は[ADR-0066](adr/0066-separate-dev-and-user-materials.md)、"
        "配置は[layout.md](plan/layout.md)。",
        "",
        "リポジトリの全ファイルは、次の規則のどれかに当たる（上から順に最初に当たった規則が決める）。"
        "未分類のファイルがあると`tests/unit/test_materials.py`が失敗する。"
        "製品のモジュールは、分類が「開発」のモジュールをimportしない（`tests/unit/test_architecture_boundaries.py`）。",
        "",
        "| 分類 | 意味 |",
        "|---|---|",
    ]
    for cat in CATEGORY_ORDER:
        lines.append(f"| {CATEGORY_TITLE[cat]} | {materials.categories[cat]} |")
    for cat in CATEGORY_ORDER:
        rows = [r for r in materials.rules if r.category == cat]
        lines += ["", f"## {CATEGORY_TITLE[cat]}", "", "| パス | 説明 |", "|---|---|"]
        lines += [f"| `{r.path}` | {r.note} |" for r in rows]
    return "\n".join(lines) + "\n"
