"""I01-S1 and I01-S2: Vitest's on-disk module cache and its worker cap (ADR-0078, cause 5).

Vitest keys its module cache (`<workspace root>/node_modules/.vitest-cache`) by the project root and the
module id and never evicts it. Tests copy `console/` into temp dirs and symlink `node_modules` to the real
one, so every copy used to add keys to the real cache (125 GB, then 13 GB). `console/vite.config.ts` now
turns the cache off for a project whose `node_modules` is a symlink and bounds the worker count.

S1 (cache): the config is loaded on sandbox copies of `console/` in `tmp_path`: a "primary" (a real
`node_modules` directory whose children are symlinks to the real packages) and a "secondary"
(`node_modules` is a symlink to the primary's, as in every test that copies the console). One tiny
`vitest run` of a blank test, which exists only in the sandboxes, shows that the secondary writes nothing
into the primary's cache while the primary (the control) does. The real
`console/node_modules/.vitest-cache` is never read, measured or written.

Vitest's results cache (`node_modules/.vite/vitest/<hash>/results.json`) is kept apart in the same way: a
linked copy writes it inside the copy (`cacheDir`), and the primary's `node_modules/.vite` is untouched.

S2 (cap and unchanged check): `maxWorkers` is bounded, and the steps of `console-check` and the `test`
script are pinned. The test selection is read from the loaded config (no source regex) and the files it
selects must be exactly the `src/**/*.test.{ts,tsx}` files that exist (no number is pinned), so the change
cannot hide or drop a check and a new screen's tests need no edit here.

Without Node or `console/node_modules` these tests FAIL with that message (never skip).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.console.webcheck import NPM_STEPS

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"

# 4 = the `-n 4` of the pytest runs that start Vitest next to each other; the default (CPUs - 1) is 17 on the
# 18-core development Mac. The test accepts anything between 1 and this cap.
WORKER_CAP = 4
# directories under node_modules that are caches of the tools, not packages: never linked into a sandbox
CACHE_DIRS = {".vitest-cache", ".vite", ".vite-temp"}

LOAD_CONFIG = """
import { loadConfigFromFile } from "vite";
const loaded = await loadConfigFromFile({ command: "serve", mode: "test" }, "vite.config.ts");
const t = loaded.config.test;
console.log(JSON.stringify({ ...t, cacheDir: loaded.config.cacheDir ?? null }));
"""

BLANK_TEST = """
import { expect, test } from "vitest";

test("blank %s", () => {
  expect(1 + 1).toBe(2);
});
"""


def require_toolchain() -> str:
    node = shutil.which("node")
    problems: list[str] = []
    if node is None:
        problems.append("node is not on PATH")
    if not (CONSOLE / "node_modules" / "vitest" / "vitest.mjs").is_file():
        problems.append("console/node_modules is missing (make console-setup)")
    if problems:
        pytest.fail("; ".join(problems))
    assert node is not None
    return node


def copy_sources(dest: Path) -> None:
    """`console/` without node_modules, dist, e2e and every test file (the only test is the blank one)."""
    shutil.copytree(
        CONSOLE,
        dest,
        ignore=shutil.ignore_patterns("node_modules", "dist", "e2e", "*.test.ts", "*.test.tsx"),
    )


@pytest.fixture(scope="module")
def sandboxes(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    require_toolchain()
    base = tmp_path_factory.mktemp("i01")
    primary = base / "primary"
    secondary = base / "secondary"
    copy_sources(primary)
    modules = primary / "node_modules"
    modules.mkdir()
    for child in (CONSOLE / "node_modules").iterdir():
        if child.name not in CACHE_DIRS:
            (modules / child.name).symlink_to(child, target_is_directory=child.is_dir())
    copy_sources(secondary)
    (secondary / "node_modules").symlink_to(modules, target_is_directory=True)
    assert not (modules / ".vitest-cache").exists()
    return primary, secondary


def load_config(project: Path) -> dict[str, Any]:
    done = subprocess.run(
        [require_toolchain(), "--input-type=module", "-e", LOAD_CONFIG],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def run_blank(project: Path, tag: str) -> None:
    (project / "src" / "blank.test.ts").write_text(BLANK_TEST % tag, encoding="utf-8")
    done = subprocess.run(
        [require_toolchain(), str(project / "node_modules" / "vitest" / "vitest.mjs"), "run"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
    assert "1 passed" in done.stdout, done.stdout[-1500:]


def vite_state(primary: Path) -> dict[str, float]:
    """name -> mtime of everything under `node_modules/.vite` (empty when the directory does not exist)."""
    vite = primary / "node_modules" / ".vite"
    return {str(p.relative_to(vite)): p.stat().st_mtime_ns for p in vite.rglob("*")} if vite.exists() else {}


def cache_listing(primary: Path) -> list[str]:
    cache = primary / "node_modules" / ".vitest-cache"
    return sorted(p.name for p in cache.rglob("*")) if cache.exists() else []


# --------------------------------------------------------------------------------------------- S1


def test_s1_the_cache_is_on_for_a_real_node_modules_and_off_for_a_symlinked_one(
    sandboxes: tuple[Path, Path],
) -> None:
    primary, secondary = sandboxes
    assert not (primary / "node_modules").is_symlink()
    assert (secondary / "node_modules").is_symlink()
    assert load_config(primary)["fsModuleCache"] is True
    assert load_config(secondary)["fsModuleCache"] is False


def test_s1_a_copy_keeps_the_results_cache_inside_itself_and_the_real_console_keeps_the_default(
    sandboxes: tuple[Path, Path],
) -> None:
    primary, secondary = sandboxes
    assert load_config(primary)["cacheDir"] is None  # vite's default: node_modules/.vite
    cache_dir = Path(load_config(secondary)["cacheDir"])
    assert cache_dir.resolve().is_relative_to(secondary.resolve())
    assert not cache_dir.resolve().is_relative_to((primary / "node_modules").resolve())


def test_s1_a_copied_console_adds_nothing_to_the_cache_of_the_console_it_links_to(
    sandboxes: tuple[Path, Path],
) -> None:
    primary, secondary = sandboxes
    assert cache_listing(primary) == [] and vite_state(primary) == {}
    run_blank(secondary, "first")
    assert cache_listing(primary) == [], "a copy with a symlinked node_modules wrote into the linked cache"
    assert vite_state(primary) == {}, "a copy with a symlinked node_modules wrote the results cache into it"
    # control: the same run in the project that owns node_modules does write a cache, so the check can fail
    run_blank(primary, "control")
    written = cache_listing(primary)
    assert written, "the control run wrote no cache: the test could not detect a leak"
    own = vite_state(primary)
    assert any(name.endswith("results.json") for name in own), "the primary does not use its own .vite"
    # a second copy run, with a different test source (new module ids), still adds nothing
    run_blank(secondary, "second")
    assert cache_listing(primary) == written
    assert vite_state(primary) == own, "a copy changed the results cache of the project it links to"


# --------------------------------------------------------------------------------------------- S2


def test_s2_the_worker_count_has_an_upper_bound(sandboxes: tuple[Path, Path]) -> None:
    primary, secondary = sandboxes
    for project in (primary, secondary):
        workers = load_config(project)["maxWorkers"]
        assert isinstance(workers, int) and not isinstance(workers, bool)
        assert 1 <= workers <= WORKER_CAP, workers


def test_s2_the_console_check_steps_and_the_test_script_are_unchanged() -> None:
    assert NPM_STEPS == ("typecheck", "lint", "test", "build", "check:api")
    scripts = json.loads((CONSOLE / "package.json").read_text(encoding="utf-8"))["scripts"]
    assert scripts["test"] == "vitest run"


def test_s2_the_test_selection_is_unchanged_and_selects_every_test_file_that_exists(
    tmp_path: Path, sandboxes: tuple[Path, Path]
) -> None:
    primary, _ = sandboxes
    config = load_config(primary)
    assert config["include"] == ["src/**/*.test.{ts,tsx}"]
    assert config["exclude"] == ["e2e/**", "node_modules/**", "dist/**"]
    assert config["setupFiles"] == ["src/setup.ts"]
    assert config["testTimeout"] == 60_000
    assert config["restoreMocks"] is True
    assert "isolate" not in config, "--no-isolate is evaluated separately (I01 notes)"
    # the files Vitest selects (its own glob engine; a copy with all test files and e2e specs) are exactly
    # the test files that exist: nothing is dropped or added by the config. No number is pinned.
    listing = tmp_path / "listing"
    shutil.copytree(CONSOLE, listing, ignore=shutil.ignore_patterns("node_modules", "dist", ".vite-cache"))
    (listing / "node_modules").symlink_to(primary / "node_modules", target_is_directory=True)
    done = subprocess.run(
        [require_toolchain(), str(listing / "node_modules" / "vitest" / "vitest.mjs"), "list", "--filesOnly"],
        cwd=listing,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
    selected = {
        line.strip().removeprefix("./")
        for line in done.stdout.splitlines()
        if re.search(r"\.test\.tsx?$", line.strip())
    }
    existing = {
        p.relative_to(CONSOLE).as_posix()
        for pattern in ("*.test.ts", "*.test.tsx")
        for p in (CONSOLE / "src").rglob(pattern)
    }
    assert existing, "no test file found under console/src"
    assert selected == existing, sorted(selected ^ existing)
    assert not any(name.startswith("e2e/") for name in selected)
