"""Z01: the M7 measurement report is well formed and honest about what it measured.

Offline. This does not re-run the measurements (they need the network, Temporal, Node and a
browser); it checks that `docs/dev/report/m7-spike.md` is a record whose claims have the form of
facts: every `measured` row names a command and an integer exit code, every `not_measured` or
`failed` row says why, no unmeasured row carries a version, a recommendation only cites measured
rows, and each of the five spikes (Z01-S1..S5) covers what the task asked for.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mlops_factory.spike import (
    M7_REPORT_STATES,
    SpikeReport,
    SpikeRow,
    parse_m7_report,
    validate_m7_report,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/dev/report/m7-spike.md"

pytestmark = pytest.mark.timeout(60)


@pytest.fixture(scope="module")
def report() -> SpikeReport:
    return parse_m7_report(REPORT.read_text(encoding="utf-8"))


def _items(report: SpikeReport, section: str) -> str:
    return "\n".join(r.item for r in report.rows_in(section))


def _row_with(report: SpikeReport, section: str, *needles: str) -> list[SpikeRow]:
    return [r for r in report.rows_in(section) if all(n in r.item for n in needles)]


# ---------------------------------------------------------------- the real report ------------


def test_report_has_all_sections_and_no_rule_violations(report: SpikeReport) -> None:
    problems = validate_m7_report(report)
    assert problems == [], "\n".join(problems)
    text = REPORT.read_text(encoding="utf-8")
    for heading in (
        "## S1 Temporal",
        "## S2 Optuna・XGBoost・LightGBM・onnxruntime",
        "## S3 Node・TypeScript・browser",
        "## S4 推論ライブラリ（モデル族別）",
        "## S5 lockの解決",
        "## 採用の見立て",
    ):
        assert heading in text.splitlines(), heading


def test_every_state_is_one_of_the_three_and_each_spike_has_measured_rows(report: SpikeReport) -> None:
    assert report.rows, "no rows parsed"
    assert {r.state for r in report.rows} <= set(M7_REPORT_STATES)
    for section in ("S1", "S2", "S3", "S4", "S5"):
        measured = [r for r in report.rows_in(section) if r.state == "measured"]
        assert measured, f"{section} has no measured row"
    # an honest report has things it could not do; all-measured would be suspicious here
    assert any(r.state == "not_measured" for r in report.rows)
    assert any(r.state == "failed" for r in report.rows)


def test_measured_rows_have_value_command_and_integer_exit_code(report: SpikeReport) -> None:
    for r in (r for r in report.rows if r.state == "measured"):
        assert r.value.strip() not in {"", "-"}, r.row_id
        assert r.command.strip() not in {"", "-"}, r.row_id
        assert re.fullmatch(r"\d+", r.exit_code), (r.row_id, r.exit_code)
        # the command is an executable invocation, not a prose description
        assert re.match(r"^[\w$./=\-]+", r.command), (r.row_id, r.command)


def test_unmeasured_rows_give_a_reason_and_carry_no_version(report: SpikeReport) -> None:
    unmeasured = [r for r in report.rows if r.state != "measured"]
    assert unmeasured
    for r in unmeasured:
        assert len(r.note.strip()) >= 8, (r.row_id, "reason missing or too short")
        assert not re.search(r"\d+\.\d+\.\d+", r.value), (r.row_id, r.value)
        if r.state == "not_measured":
            assert r.command in {"", "-"} and r.exit_code in {"", "-"}, (
                r.row_id,
                "a not_measured row must not claim a command or an exit code",
            )


def test_failure_claims_agree_with_exit_codes(report: SpikeReport) -> None:
    # a row whose value says the process crashed cannot have exited 0
    for r in report.rows:
        if r.state == "measured" and re.search(r"SIGSEGV|落ちる|import失敗", r.value):
            assert r.exit_code != "0", (r.row_id, r.value)
    crash = _row_with(report, "S2", "torch", "xgboost")
    assert crash and all(r.exit_code == "139" for r in crash[:1])


def test_recommendations_cite_only_known_rows_and_at_least_one_measured(report: SpikeReport) -> None:
    known = {r.row_id: r for r in report.rows}
    assert len(report.decisions) >= 10
    for d in report.decisions:
        cited = d.cited_ids
        assert cited, d.decision
        assert all(c in known for c in cited), (d.decision, [c for c in cited if c not in known])
        assert any(known[c].state == "measured" for c in cited), d.decision
        assert d.stop_condition.strip(), d.decision
    topics = " ".join(d.decision for d in report.decisions)
    for needle in ("Temporal", "Optuna", "tabular", "libomp", "Playwright", "停止条件"):
        assert needle in topics, needle
    # ONNX vs native is decided per model family, not once
    families = [d for d in report.decisions if "ONNX対native" in d.decision]
    assert len(families) >= 6


def test_no_secrets_or_raw_data_in_report() -> None:
    text = REPORT.read_text(encoding="utf-8")
    assert not re.search(r"sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}", text)
    assert not re.search(r"(?i)(password|api[_-]?key|secret)\s*[:=]\s*\S", text)


# ------------------------------------------------ Z01-S1 .. S5: coverage of what was asked ------


def test_s1_covers_temporal_acquisition_lifecycle_and_resources(report: SpikeReport) -> None:
    items = _items(report, "S1")
    for needle in (
        "取得方法",
        "license",
        "checksum",
        "起動時間",
        "loopback",
        "idle",
        "負荷",
        "graceful停止",
        "kill -9",
        "sandbox",
        "RSS",
    ):
        assert needle in items, f"S1 has no row about {needle}"
    # checksum: the recorded digest is a full sha256 and the downloaded file matched it
    sums = _row_with(report, "S1", "tarballのchecksum")
    assert sums and sums[0].state == "measured"
    downloaded = re.findall(r"\b[0-9a-f]{64}\b", sums[0].value)
    asset = _row_with(report, "S1", "GitHub releaseのasset")[0]
    published = re.findall(r"sha256:([0-9a-f]{64})", asset.value)
    assert len(downloaded) == 1 and len(published) == 1 and downloaded == published
    assert "一致" in sums[0].value
    # loopback: every listener is on 127.0.0.1
    lo = _row_with(report, "S1", "loopback")[0]
    assert lo.state == "measured" and "127.0.0.1" in lo.value
    # the persistence check and the kill -9 check were run against restarted servers
    assert all(r.state == "measured" for r in _row_with(report, "S1", "graceful停止")[:1])
    kill = _row_with(report, "S1", "kill -9の後の状態")
    assert kill and kill[0].state == "measured" and "RUNNING" in kill[0].value


def test_s1_resource_judgement_is_stated_with_numbers_against_the_lite_target(report: SpikeReport) -> None:
    rows = _row_with(report, "S1", "合計RSS")
    assert rows and rows[0].state == "measured"
    row = rows[0]
    assert "2 GiB" in row.item
    mib = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*MiB", row.value)]
    assert len(mib) >= 2 and all(0 < m < 2048 for m in mib), row.value
    # idle and loaded server RSS are separate measured rows
    idle = _row_with(report, "S1", "idle")
    loaded = _row_with(report, "S1", "負荷後")
    assert idle and loaded and idle[0].state == loaded[0].state == "measured"


def test_s2_covers_wheels_libomp_threads_formats_and_determinism(report: SpikeReport) -> None:
    items = _items(report, "S2")
    for needle in (
        "wheel",
        "x86_64",
        "libomp",
        "スレッド",
        "往復",
        "pickle",
        "再現",
        "import",
        "Optuna",
        "storage",
    ):
        assert needle in items, f"S2 has no row about {needle}"
    wheels = _row_with(report, "S2", "PyPIのmacOS wheel")[0]
    assert wheels.state == "measured"
    for lib in ("xgboost", "lightgbm", "optuna", "temporalio", "onnxruntime"):
        assert lib in wheels.value
    assert "x86_64" in wheels.value and "arm64" in wheels.value
    # libomp: both the link evidence and the behaviour without it are recorded
    broken = [r for r in _row_with(report, "S2", "libompが無いとき") if r.state == "measured"]
    assert {"xgboost", "lightgbm"} <= {n for r in broken for n in ("xgboost", "lightgbm") if n in r.item}
    assert all(r.exit_code != "0" for r in broken if "xgboost" in r.item or "lightgbm" in r.item)
    ok = [r for r in _row_with(report, "S2", "同：") if r.state == "measured"]
    assert ok and all(r.exit_code == "0" for r in ok)
    # Optuna: the trial sequences of two runs were identical and the storage has no pickle
    det = _row_with(report, "S2", "Optunaの再現")[0]
    assert det.state == "measured" and "完全一致" in det.value
    store = _row_with(report, "S2", "storageの中身")[0]
    assert store.state == "measured" and "0件" in store.value


def test_s2_formats_are_native_and_pickle_is_not_involved(report: SpikeReport) -> None:
    for needle in ("UBJSON", "JSONの往復", "textの往復"):
        rows = _row_with(report, "S2", needle)
        assert rows and rows[0].state == "measured", needle
        assert "完全一致" in rows[0].value or "最大差0.0" in rows[0].value, needle
    rejected = _row_with(report, "S2", "pickleのファイルを渡したとき")[0]
    assert rejected.state == "measured" and "拒否" in rejected.value


def test_s3_covers_node_toolchain_playwright_and_the_jsdom_alternative(report: SpikeReport) -> None:
    items = _items(report, "S3")
    for needle in (
        "node・npm",
        "npm ci",
        "tsc",
        "vitest",
        "vite build",
        "openapi-typescript",
        "npm audit",
        "Playwright",
        "jsdom",
        "node_modules",
    ):
        assert needle in items, f"S3 has no row about {needle}"
    download = _row_with(report, "S3", "Playwright chromiumの取得")[0]
    assert download.state == "measured"
    sizes = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*MiB", download.value)]
    assert len(sizes) >= 3 and max(sizes) < 1024
    disk = _row_with(report, "S3", "browserのdisk")[0]
    assert disk.state == "measured" and "KiB" in disk.value
    smoke = _row_with(report, "S3", "headless")[0]
    assert smoke.state == "measured" and smoke.exit_code == "0"
    alt = _row_with(report, "S3", "jsdomだけの代替")[0]
    assert alt.state == "measured" and "代替であり同等ではない" in alt.note
    # what was not measured is said, not implied
    assert any(r.state == "not_measured" for r in report.rows_in("S3"))


def test_s4_has_every_model_family_with_latency_rss_and_agreement(report: SpikeReport) -> None:
    families = {
        "LogisticRegression": 2,
        "HistGradientBoosting": 1,
        "IsolationForest": 2,
        "XGBoost": 3,
        "LightGBM": 2,
        "推薦": 2,
        "CNN": 2,
        "MiniLM": 2,
    }
    bench = [r for r in report.rows_in("S4") if r.state == "measured" and "bench" in r.command]
    assert bench
    # a row titled "ditto: <backend>" (in Japanese, checked below) belongs to the family of the row above it
    family_of: dict[str, str] = {}
    current = ""
    for r in report.rows_in("S4"):
        hit = next((f for f in families if f in r.item), None)
        current = hit or current
        if r.state in {"measured", "failed"} and (hit or "同：" in r.item):
            family_of[r.row_id] = current
    for fam, minimum in families.items():
        n = sum(1 for f in family_of.values() if f == fam)
        assert n >= minimum, (fam, n)
    for r in bench:
        assert re.search(r"p50 [\d.]+ ms", r.value), (r.row_id, "no batch-1 p50")
        assert re.search(r"p95 [\d.]+ ms", r.value), (r.row_id, "no batch-1 p95")
        assert re.search(r"RSS \d+ MiB", r.value), (r.row_id, "no RSS")
        assert re.search(r"最大差 [\d.]+(e-\d+)?", r.value) or "score最大差" in r.value, (
            r.row_id,
            "no agreement",
        )
        assert "OMP_NUM_THREADS=2" in r.command, (r.row_id, "thread setting not recorded")
    # an ONNX conversion that failed is reported as failed, not as a number
    hgb_onnx = [r for r in report.rows_in("S4") if "HistGradientBoosting" in r.item and "ONNX" in r.item]
    assert hgb_onnx and all(r.state == "failed" for r in hgb_onnx)
    # the project's own predictors were not measured and the row says so
    own = _row_with(report, "S4", "実際のPredictor")
    assert own and own[0].state == "not_measured"
    versions = _row_with(report, "S4", "使った版と設定")[0]
    assert "sklearn" in versions.value and re.search(r"スレッド\s*2", versions.value)


def test_s4_agreement_numbers_are_small_and_agreeing(report: SpikeReport) -> None:
    for r in report.rows_in("S4"):
        if r.state != "measured" or "bench" not in r.command:
            continue
        for m in re.findall(r"最大差 ([\d.]+(?:e-\d+)?)", r.value):
            assert float(m) < 1e-3, (r.row_id, m)
        if "完全一致率" in r.value:
            assert re.search(r"完全一致率 1\.0", r.value), r.row_id


def test_s5_covers_both_environments_and_does_not_touch_the_real_lock(report: SpikeReport) -> None:
    rows = report.rows_in("S5")
    text = " ".join(f"{r.item} {r.value} {r.command}" for r in rows)
    assert "x86_64" in text and "arm64" in text
    locks = [r for r in rows if r.state == "measured" and r.command.rstrip().endswith("uv lock")]
    assert len(locks) >= 3 and all(r.exit_code == "0" for r in locks)
    # the lock resolved, yet one variant is reported as not installable on x86_64 (not hidden)
    broken = [r for r in rows if r.state == "measured" and r.exit_code == "1" and "x86_64" in r.command]
    assert broken and "onnxruntime" in broken[0].value
    pinned = _row_with(report, "S5", "uv.lock", "不変")[0]
    assert pinned.state == "measured" and pinned.exit_code == "0"
    assert re.search(r"\b[0-9a-f]{64}\b", pinned.value)
    # the groups that already exist keep their resolved torch
    # the dependency group `vision` (not the case id: the report is a record of M7 and is not renamed)
    coexist = _row_with(report, "S5", "vision")[0]
    assert coexist.state == "measured" and "torch" in coexist.value


def test_environment_rows_record_machine_os_ram_python_uv_node(report: SpikeReport) -> None:
    env = {r.row_id: r for r in report.rows if r.section == "E"}
    items = " ".join(r.item for r in env.values())
    for needle in ("machine", "macOS", "RAM", "Python", "uv", "node", "npm", "load average"):
        assert needle in items, needle
    assert all(r.state == "measured" for r in env.values())
    assert any("Apple" in r.value for r in env.values())


# ------------------------------------------- reproducibility, the skops helper, independent review ---

SCRIPT_DIR = ROOT / "docs/dev/report/m7-spike"
# the report's commands name the scratch layout ($S/s1 ...); the repository copies live in these dirs
_SCRATCH_TO_REPO = {
    "s1": ("temporal",),
    "s2": ("deps",),
    "s3": ("node",),
    "s4": ("inference", "deps"),
}


def test_every_script_the_report_names_exists_in_the_repository() -> None:
    text = REPORT.read_text(encoding="utf-8")
    scratch_refs = set(re.findall(r"\$S/(s[1-4])/([\w.]+\.(?:py|sh|sb|ts))", text))
    assert len(scratch_refs) >= 20, "the report should name the scripts it used"
    for scratch_dir, name in sorted(scratch_refs):
        candidates = [SCRIPT_DIR / d / name for d in _SCRATCH_TO_REPO[scratch_dir]]
        assert any(c.is_file() for c in candidates), (
            f"{scratch_dir}/{name} is not in docs/dev/report/m7-spike/"
        )
    repo_refs = set(re.findall(r"m7-spike/((?:[\w-]+/)*[\w.-]+\.(?:py|sh|sb|ts|tsx|md|json))", text))
    assert repo_refs
    for ref in sorted(repo_refs):
        assert (SCRIPT_DIR / ref).is_file(), ref
    readme = (SCRIPT_DIR / "README.md").read_text(encoding="utf-8")
    for script in (
        "run_temporal.sh",
        "drive.py",
        "bench.py",
        "helper_check.py",
        "optuna_det.py",
        "package-lock.json",
    ):
        assert script in readme, f"README does not say how to run {script}"
    assert (SCRIPT_DIR / "node/package-lock.json").is_file()


def test_scripts_are_small_text_without_home_paths_or_secrets() -> None:
    files = [f for f in SCRIPT_DIR.rglob("*") if f.is_file()]
    assert len(files) >= 30
    for f in files:
        assert f.stat().st_size < 200_000, f"{f.name} is not small"
        body = f.read_text(encoding="utf-8")
        assert "/Users/" not in body and "/private/tmp" not in body, f"home or scratch path in {f.name}"
        assert not re.search(r"sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}", body), f.name
        assert not re.search(r"import (pickle|joblib)|pickle\.loads?\(|joblib\.(load|dump)", body), f.name


def test_report_has_the_independent_review_section_and_the_skops_helper_statement() -> None:
    text = REPORT.read_text(encoding="utf-8")
    assert "## 独立した再現（reviewer）" in text.splitlines()
    section = text.split("## 独立した再現（reviewer）", 1)[1].split("\n## ", 1)[0]
    for claim in (
        "139",
        "KMP_DUPLICATE_LIB_OK=TRUE",
        "1.23.2",
        "sandbox-exec",
        "TPESampler(seed=0)",
        "0.022 ms",
        "再実行していない",
    ):
        assert claim in section, claim
    for not_rerun in ("S1-25", "S4-16", "set_num_threads", "S1-08"):
        assert not_rerun in section, not_rerun
    # the helper statement: plain import crashes, the helper avoids it, torch-first is still unsafe
    assert "mlops_factory.skops_io.skops_io()" in text
    s35 = re.search(r"\| S2-35 [^\n]*", text)
    assert s35 is not None
    for part in ("(a)", "(b)", "(c)", "素の`import skops.io`", "torchを一度でもimportした後"):
        assert part in s35.group(0), part


def test_booster_crash_rows_are_consistent_with_the_import_order_they_describe(report: SpikeReport) -> None:
    rows = [r for r in report.rows_in("S2") if "helper_check.py" in r.command and r.state == "measured"]
    assert len(rows) >= 8
    for r in rows:
        steps = re.search(r"helper_check\.py\s+(\S+)", r.command)
        assert steps is not None
        seq = steps.group(1).split(",")
        first_fit = next(i for i, s in enumerate(seq) if s in {"xgbfit", "lgbfit"})
        before = seq[:first_fit]
        torch_loaded_first = any(s.startswith("torch") for s in before) or "plain_skops" in before
        if torch_loaded_first:
            assert r.exit_code == "139", (r.row_id, r.command, r.exit_code)
        elif "helper" in before:
            # helper first: safe unless torch is imported after the helper but before the fit
            assert r.exit_code == ("139" if any(s.startswith("torch") for s in before) else "0"), r.row_id
        else:
            assert r.exit_code == "0", (r.row_id, r.command)
    # the one fact that makes the helper insufficient: torch first, helper later, still crashes
    after_helper = [r for r in rows if r.command.endswith("helper_check.py torch,helper,xgbfit")]
    assert after_helper and after_helper[0].exit_code == "139"
    # booster first is the only order that survives torch, and the report says it is fragile
    first = [r for r in rows if r.command.endswith("helper_check.py xgbfit,torch,helper,xgbfit")]
    assert first and first[0].exit_code == "0" and "脆い" in first[0].note


def test_decisions_do_not_recommend_a_combined_torch_and_booster_process(report: SpikeReport) -> None:
    risky = [d for d in report.decisions if "torch" in d.decision and "booster" in d.decision]
    assert len(risky) == 1
    rec = risky[0].recommendation
    assert "torchを一度もimportしない" in rec and "推奨しない" in rec
    assert "helper" in rec and "素の`import skops.io`を使わない" in rec
    assert "先の版の推奨を狭めた" in risky[0].note  # says which recommendation this changed
    for d in report.decisions:
        if d is risky[0]:
            continue
        assert "同居" not in d.recommendation, d.decision


def test_sklearn_native_rss_is_measured_through_the_project_helper_with_the_plain_figure_kept(
    report: SpikeReport,
) -> None:
    by_family: dict[str, dict[str, SpikeRow]] = {}
    for r in report.rows_in("S4"):
        if r.state != "measured" or "SKOPS_IMPORT=" not in r.command:
            continue
        fam = next(f for f in ("logreg", "hgb", "iforest") if f" {f} native" in r.command)
        mode = re.search(r"SKOPS_IMPORT=(\w+)", r.command)
        assert mode is not None
        by_family.setdefault(fam, {})[mode.group(1)] = r
    assert set(by_family) == {"logreg", "hgb", "iforest"}
    for fam, modes in by_family.items():
        assert set(modes) == {"helper", "plain"}, fam
        rss = {m: int(re.search(r"RSS (\d+) MiB", modes[m].value).group(1)) for m in modes}  # type: ignore[union-attr]
        assert rss["plain"] - rss["helper"] > 100, (fam, rss)  # torch's weight, not a rounding difference
    onnx = report.row("S4-03")
    assert onnx is not None and "ONNX" in onnx.item
    helper_rss = int(re.search(r"RSS (\d+) MiB", by_family["logreg"]["helper"].value).group(1))  # type: ignore[union-attr]
    onnx_rss = int(re.search(r"RSS (\d+) MiB", onnx.value).group(1))  # type: ignore[union-attr]
    # the ONNX recommendation must not rest on the inflated ratio
    ratio = helper_rss / onnx_rss
    assert 2.5 < ratio < 4.5, ratio
    dec = next(d for d in report.decisions if "LogisticRegression" in d.decision)
    assert "S4-22" in dec.cited_ids and "直した" in dec.note


def test_second_logged_run_documents_the_spread_and_unrecorded_numbers_are_gone() -> None:
    text = REPORT.read_text(encoding="utf-8")
    assert "最大で約4倍" not in text and "1.43 ms" not in text
    assert "S4-25" in text
    assert "記録に残していない" in text


def test_lockfile_hash_is_recorded_with_its_date_but_not_compared_to_the_live_lock(
    report: SpikeReport,
) -> None:
    row = _row_with(report, "S5", "uv.lock", "不変")[0]
    assert re.search(r"\b[0-9a-f]{64}\b", row.value)
    assert "2026-11-20" in row.note and "将来" in row.note
    # deliberately no comparison with ROOT/uv.lock: later tasks change that file


def test_stop_condition_verdict_is_precise(report: SpikeReport) -> None:
    verdict = next(d for d in report.decisions if d.decision.startswith("停止条件のまとめ"))
    rec = verdict.recommendation
    for needle in (
        "該当しなかった",
        "未測定",
        "Q05",
        "onnxruntime",
        "1.23.2",
        "torch",
        "Playwright",
        "600 MiB",
        "人の決定",
    ):
        assert needle in rec, needle
    temporal = next(d for d in report.decisions if d.decision.startswith("Temporal dev server"))
    assert "server＋workerだけ" in temporal.recommendation and "未測定" in temporal.stop_condition
    for rid in ("S5-02", "S2-35", "S3-15"):
        assert rid in verdict.cited_ids


# ------------------------------------------------ the validator itself: it must reject lies ----

_HEADER = "| 項目 | 状態 | 値 | コマンド | 終了コード | 備考 |\n|---|---|---|---|---|---|\n"
_DECISION_HEADER = "| 判断 | 推奨 | 根拠 | 停止条件 | 備考 |\n|---|---|---|---|---|\n"
_GOOD_ROW = "| {id} item | measured | 12 ms | `echo hi` | 0 | |\n"


def _mini(
    rows_by_section: dict[str, str] | None = None,
    decision: str = "| d | use it | S1-01 | 該当なし | |\n",
    drop: str | None = None,
) -> str:
    rows = {k: _GOOD_ROW.format(id=f"{k}-01") for k in ("S1", "S2", "S3", "S4", "S5")}
    rows.update(rows_by_section or {})
    heads = {
        "S1": "S1 Temporal",
        "S2": "S2 Optuna・XGBoost・LightGBM・onnxruntime",
        "S3": "S3 Node・TypeScript・browser",
        "S4": "S4 推論ライブラリ（モデル族別）",
        "S5": "S5 lockの解決",
    }
    parts = [
        "# t\n",
        "## 環境\n\n" + _HEADER + "| E-01 machine | measured | Apple | `sysctl -n hw.ncpu` | 0 | |\n",
    ]
    for k, h in heads.items():
        if k != drop:
            parts.append(f"## {h}\n\n" + _HEADER + rows[k])
    parts.append("## 採用の見立て\n\n" + _DECISION_HEADER + decision)
    return "\n".join(parts)


def _problems(text: str) -> list[str]:
    return validate_m7_report(parse_m7_report(text))


def test_validator_accepts_a_minimal_honest_report() -> None:
    assert _problems(_mini()) == []


def test_validator_rejects_missing_section_and_missing_measured_rows() -> None:
    assert any("missing section S3" in p for p in _problems(_mini(drop="S3")))
    only_unmeasured = "| S2-01 item | not_measured | - | - | - | no Intel hardware here |\n"
    assert any("S2: no measured row" in p for p in _problems(_mini({"S2": only_unmeasured})))


def test_validator_rejects_bad_state_and_incomplete_measured_rows() -> None:
    bad_state = "| S1-01 x | done | 1 ms | `ls` | 0 | |\n"
    assert any("状態" in p for p in _problems(_mini({"S1": bad_state})))
    no_cmd = "| S1-01 x | measured | 1 ms | - | 0 | |\n"
    assert any("コマンド" in p for p in _problems(_mini({"S1": no_cmd})))
    no_value = "| S1-01 x | measured | - | `ls` | 0 | |\n"
    assert any("値" in p for p in _problems(_mini({"S1": no_value})))
    text_exit = "| S1-01 x | measured | 1 ms | `ls` | ok | |\n"
    assert any("終了コード" in p for p in _problems(_mini({"S1": text_exit})))
    empty_exit = "| S1-01 x | measured | 1 ms | `ls` |  | |\n"
    assert any("終了コード" in p for p in _problems(_mini({"S1": empty_exit})))


def test_validator_rejects_unmeasured_rows_without_reason_or_with_a_version() -> None:
    no_reason = _GOOD_ROW.format(id="S1-01") + "| S1-02 y | not_measured | - | - | - | |\n"
    assert any("reason" in p for p in _problems(_mini({"S1": no_reason})))
    failed_no_reason = _GOOD_ROW.format(id="S1-01") + "| S1-02 y | failed | - | `x` | 1 | |\n"
    assert any("reason" in p for p in _problems(_mini({"S1": failed_no_reason})))
    invented = _GOOD_ROW.format(id="S1-01") + "| S1-02 y | not_measured | 1.2.3 | - | - | not run |\n"
    assert any("version-like" in p for p in _problems(_mini({"S1": invented})))
    # a version inside a measured value is fine, and so is a dotted number that is not a version
    fine = (
        "| S1-01 x | measured | tool 1.2.3 | `x --version` | 0 | |\n"
        "| S1-02 y | not_measured | 0.5 s | - | - | would need an Intel Mac |\n"
    )
    assert _problems(_mini({"S1": fine})) == []


def test_validator_rejects_recommendations_without_measured_evidence() -> None:
    mixed = _GOOD_ROW.format(id="S1-01") + "| S1-02 y | not_measured | - | - | - | not run here |\n"
    unknown = "| d | use it | S1-99 | 該当なし | |\n"
    assert any("unknown row S1-99" in p for p in _problems(_mini(decision=unknown)))
    only_unmeasured = "| d | use it | S1-02 | 該当なし | |\n"
    assert any("no measured row" in p for p in _problems(_mini({"S1": mixed}, decision=only_unmeasured)))
    no_cite = "| d | use it | because I say so | 該当なし | |\n"
    assert any("cites no row" in p for p in _problems(_mini(decision=no_cite)))
    no_stop = "| d | use it | S1-01 | - | |\n"
    assert any("停止条件" in p for p in _problems(_mini(decision=no_stop)))


def test_validator_rejects_duplicate_ids_and_rows_in_the_wrong_section() -> None:
    dup = _GOOD_ROW.format(id="S1-01") * 2
    assert any("duplicate" in p for p in _problems(_mini({"S1": dup})))
    wrong = "| S2-01 x | measured | 1 ms | `ls` | 0 | |\n"
    assert any("does not belong" in p for p in _problems(_mini({"S1": wrong})))
    no_id = "| item without an id | measured | 1 ms | `ls` | 0 | |\n"
    assert any("id prefix" in p for p in _problems(_mini({"S1": no_id})))


def test_parser_handles_escaped_pipes_in_commands_and_rejects_wrong_headers() -> None:
    piped = '| S1-01 x | measured | 1 | `bash -c "a \\| b"` | 0 | |\n'
    rep = parse_m7_report(_mini({"S1": piped}))
    row = rep.row("S1-01")
    assert row is not None and row.command == 'bash -c "a | b"' and row.exit_code == "0"
    bad_header = _mini().replace(
        "| 項目 | 状態 | 値 | コマンド | 終了コード | 備考 |", "| 項目 | 状態 | 値 |", 1
    )
    assert any("table header" in p for p in _problems(bad_header))
