"""I03-S1 and I03-S2: the console mutation tests live in their own files, and none was lost (ADR-0078 decision 2).

A mutation test copies the console (`node_modules` linked, not copied), breaks one source of the copy and runs a
console tool on it (Vitest, the type check, lint or the console check), which must then fail. They are slow, so
I03 moved each of them verbatim into `tests/<tier>/test_y<NN>_<topic>_mutations.py` next to the file it came
from: a feature verify runs them when its task owns that file, and the regression runs them all.

S1 (nothing lost, nothing left behind): a `pytest --collect-only` subprocess over tests/unit, tests/integration and
tests/security. The ids collected from the mutation files (function and parameter id, the file part mapped back
to the file the tests came from) are exactly `BASELINE`, which was captured from the files before the split (git
HEAD 0735158 and the working tree had the same 270 ids). None of those ids is still collected in the file it
came from. Every top-level definition of the mutation files (tests, parametrize data, copied helpers) has the
SHA-256 its text had at HEAD (`DIGESTS`), so a weakened test fails even under the same id. A structural scan
(below) finds no copy-and-break test outside the mutation files, except the listed ones in files other tasks
own (`NOT_SPLIT`; the scan must still find each of them); the scan finds every test of the mutation files (it
is not blind) and does not flag the tests that copy the console without breaking it (it is not over-broad).

S2 (each mutation file names what it guards): `MUTATION_MAP` lists, for every mutation file, the sources a broken
copy of which its tests prove the checks catch. Its keys are exactly the mutation files on disk, each next to the
file it came from; every listed source exists and is named in the mutation file; every console source the file
names (the `rel` parameter data and the paths in its bodies) is listed.

The scan: a test is a mutation test when the module-level functions and fixtures it reaches (by name or as a
fixture argument) copy the console (`shutil.copytree` that leaves out `node_modules`, or the shared checked copy
of I02), write into a path into its `src` (`<copy> / "src"`, `<copy> / "src/..."` or `<copy>.joinpath("src",
...)`), and run a console tool (npm, npx, node, Vitest, tsc, eslint, vite or the console check). Words such as "mutate" or "broken"
in a name are not used (the theme test's `mutate` edits CSS text and runs no tool).

No npm, network or console tool runs here: the scan reads the test sources, the collection imports them.
"""

# ruff: noqa: E501  (BASELINE quotes the collected ids, which hold lines of TypeScript source, as they are)

from __future__ import annotations

import ast
import hashlib
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONSOLE_SRC = ROOT / "console" / "src"
COLLECTED_TIERS = ("tests/unit", "tests/integration", "tests/security")
SCANNED_TIERS = ("unit", "integration", "security", "property", "scenarios")
MUTATION_GLOB = "tests/*/test_*_mutations.py"
MUTATION_NAME = re.compile(r"^tests/(unit|integration|security)/(test_y\d\d_\w+)_mutations\.py$")

# mutation file -> the sources it guards: the copy of each is broken by a test of that file and the checks must fail
MUTATION_MAP: dict[str, list[str]] = {
    "tests/integration/test_y03_web_build_mutations.py": [
        # a type error added to the copy: the console check must stop at the type check and run no later step
        "src/mlops_factory/console/webcheck.py",
    ],
    "tests/integration/test_y12_theme_mutations.py": [
        "console/src/components/FreshnessBar.tsx",
        "console/src/components/RowsTable.tsx",
        "console/src/components/measure.ts",
        "console/src/format/Time.tsx",
        "console/src/format/number.ts",
    ],
    "tests/integration/test_y24_i18n_select_mutations.py": [
        "console/src/api/client.ts",
        "console/src/i18n/I18nProvider.tsx",
        "console/src/scope/scope.ts",
    ],
    "tests/integration/test_y25_part_texts_mutations.py": [
        "console/src/components/DigestText.tsx",
        "console/src/components/ErrorPanel.tsx",
        "console/src/components/OperationsBar.tsx",
        "console/src/components/Pager.tsx",
        "console/src/components/StatusBadge.tsx",
    ],
    "tests/integration/test_y26_view_texts_mutations.py": [
        "console/src/views/Cases.tsx",
        "console/src/views/JobDetail.tsx",
        "console/src/views/Ledger.tsx",
    ],
    "tests/integration/test_y29_view_texts_mutations.py": [
        "console/src/i18n/messages/en/views/Pipelines.ts",
        "console/src/i18n/messages/ja/views/AsyncJobs.ts",
        "console/src/i18n/messages/ja/views/Operations.ts",
        "console/src/i18n/messages/ja/views/Placeholder.ts",
        "console/src/views/AsyncJobs.tsx",
        "console/src/views/Operations.tsx",
        "console/src/views/Pipelines.tsx",
        "console/src/views/Search.tsx",
        "console/src/views/WorkflowDetail.tsx",
    ],
    "tests/integration/test_y30_chart_texts_mutations.py": [
        "console/src/charts/StageFlow.tsx",
        "console/src/i18n/messages/ja/charts.ts",
    ],
    "tests/unit/test_y09_open_read_ui_mutations.py": [
        "console/src/App.tsx",
        "console/src/views/Operations.tsx",
    ],
    "tests/unit/test_y12_formatting_mutations.py": [
        "console/src/format/datetime.ts",
        "console/src/format/number.ts",
    ],
    "tests/unit/test_y13_info_chips_mutations.py": [
        "console/src/components/ActionPanel.tsx",
        "console/src/components/Col.tsx",
        "console/src/components/Fact.tsx",
        "console/src/components/Heading.tsx",
        "console/src/components/InfoChip.tsx",
        "console/src/components/KillSwitchBanner.tsx",
        "console/src/components/MeasureValue.tsx",
        "console/src/components/Pager.tsx",
        "console/src/components/RowsTable.tsx",
        "console/src/components/StateBadge.tsx",
        "console/src/components/StatusBadge.tsx",
        "console/src/glossary/entries/metrics.json",
        "console/src/views/Candidates.tsx",
    ],
    "tests/unit/test_y15_project_selector_mutations.py": [
        "console/src/api/client.ts",
        "console/src/api/queries.ts",
        "console/src/components/FreshnessBar.tsx",
        "console/src/components/KillSwitchBanner.tsx",
        "console/src/scope/NotProjectScoped.tsx",
        "console/src/scope/ScopeBar.tsx",
        "console/src/scope/ScopeNote.tsx",
        "console/src/scope/scope.ts",
        "console/src/scope/useScope.ts",
    ],
    "tests/unit/test_y16_charts_mutations.py": [
        "console/src/charts/BarCompare.tsx",
        "console/src/charts/BlueGreenDiagram.tsx",
        "console/src/charts/ChartFrame.tsx",
        "console/src/charts/LineageGraph.tsx",
        "console/src/charts/Meter.tsx",
        "console/src/charts/StageFlow.tsx",
        "console/src/charts/StateTimeline.tsx",
        "console/src/charts/TrendLine.tsx",
        "console/src/charts/adapters.ts",
        "console/src/charts/geometry.ts",
        "console/src/charts/types.ts",
        "console/src/charts/ui.tsx",
    ],
    "tests/unit/test_y17_chart_placement_mutations.py": [
        "console/src/charts/adapters.ts",
        "console/src/charts/placed/Budget.tsx",
        "console/src/charts/placed/CasesChart.tsx",
        "console/src/charts/placed/Drift.tsx",
        "console/src/charts/placed/Inference.tsx",
        "console/src/charts/placed/JobStates.tsx",
        "console/src/charts/placed/Lineage.tsx",
        "console/src/charts/placed/Routes.tsx",
        "console/src/charts/placed/Search.tsx",
        "console/src/charts/placed/common.tsx",
        "console/src/views/CandidateDetail.tsx",
        "console/src/views/Cases.tsx",
    ],
    "tests/unit/test_y18_resource_links_mutations.py": [
        "console/src/links/DetailParts.tsx",
        "console/src/links/DetailScreen.tsx",
        "console/src/links/ResourceLink.tsx",
        "console/src/links/resources.ts",
        "console/src/routes.tsx",
        "console/src/scope/ScopeBar.tsx",
        "console/src/views/JobDetail.tsx",
        "console/src/views/ReleaseDetail.tsx",
    ],
    "tests/unit/test_y19_getting_started_mutations.py": [
        "console/src/gettingStarted/FirstVisitBanner.tsx",
        "console/src/gettingStarted/GlossaryLookup.tsx",
        "console/src/gettingStarted/ScreenLink.tsx",
        "console/src/gettingStarted/ScreenMap.tsx",
        "console/src/gettingStarted/content.ts",
        "console/src/gettingStarted/firstVisit.ts",
        "console/src/i18n/messages/ja/gettingStarted.ts",
        "console/src/nav.ts",
        "console/src/views/GettingStarted.tsx",
    ],
    "tests/unit/test_y22_console_open_ui_mutations.py": [
        "console/src/components/ActionPanel.tsx",
        "console/src/components/OperationsBar.tsx",
        "console/src/views/Operations.tsx",
    ],
    "tests/unit/test_y24_i18n_foundation_mutations.py": [
        "console/src/App.tsx",
        "console/src/api/client.ts",
        "console/src/components/ViewBoundary.tsx",
        "console/src/i18n/I18nProvider.tsx",
        "console/src/i18n/locale.ts",
        "console/src/i18n/messages/en/links.ts",
        "console/src/i18n/messages/en/shell.ts",
        "console/src/i18n/messages/ja/shell.ts",
        "console/src/i18n/scan.ts",
        "console/src/i18n/translate.ts",
        "console/src/links/DetailParts.tsx",
        "console/src/links/resources.ts",
        "console/src/scope/scope.ts",
    ],
    "tests/unit/test_y25_part_texts_mutations.py": [
        "console/src/components/FreshnessBar.tsx",
        "console/src/components/Pager.tsx",
        "console/src/i18n/messages/ja/components.ts",
        "console/src/i18n/messages/ja/links.ts",
        "console/src/scope/ScopeBar.tsx",
    ],
    "tests/unit/test_y26_view_texts_mutations.py": [
        "console/src/i18n/messages/en/views/JobDetail.ts",
        "console/src/i18n/messages/ja/views/CaseDetail.ts",
        "console/src/i18n/messages/ja/views/Ledger.ts",
        "console/src/views/Candidates.tsx",
        "console/src/views/CaseDetail.tsx",
        "console/src/views/Inference.tsx",
        "console/src/views/JobDetail.tsx",
        "console/src/views/Overview.tsx",
    ],
    "tests/unit/test_y27_getting_started_i18n_mutations.py": [
        "console/src/components/InfoChip.tsx",
        "console/src/gettingStarted/GlossaryLookup.tsx",
        "console/src/glossary/entries/en/metrics.json",
        "console/src/glossary/entries/en/words.json",
        "console/src/glossary/index.ts",
        "console/src/i18n/messages/en/chip.ts",
        "console/src/i18n/messages/en/gettingStarted.ts",
        "console/src/i18n/messages/ja/chip.ts",
        "console/src/i18n/messages/ja/gettingStarted.ts",
        "console/src/views/GettingStarted.tsx",
    ],
    "tests/unit/test_y29_view_texts_mutations.py": [
        "console/src/i18n/messages/en/views/AsyncJobs.ts",
        "console/src/i18n/messages/ja/views/Operations.ts",
        "console/src/i18n/messages/ja/views/Search.ts",
        "console/src/views/AsyncJobs.tsx",
        "console/src/views/Operations.tsx",
        "console/src/views/Pipelines.tsx",
        "console/src/views/Search.tsx",
    ],
    "tests/unit/test_y30_chart_texts_mutations.py": [
        "console/src/charts/ChartFrame.tsx",
        "console/src/charts/placed/Budget.tsx",
        "console/src/i18n/messages/ja/charts.ts",
    ],
}

# copy-and-break tests the scan finds outside the mutation files, in files I03 does not own (each with the reason)
NOT_SPLIT: dict[str, str] = {
    "tests/unit/test_y03_web_scaffold.py::test_vitest_does_not_pick_up_playwright_specs": "I04's file (ADR-0078 decision 2: it batches the lint fragments and the double Vitest run there)",
    "tests/unit/test_y03_web_scaffold.py::test_the_client_uses_only_routes_the_schema_has": "I04's file (ADR-0078 decision 2: it batches the lint fragments and the double Vitest run there)",
    "tests/unit/test_y03_web_scaffold.py::test_lint_forbids_what_the_csp_and_the_token_rule_forbid": "I04's file (ADR-0078 decision 2: it batches the lint fragments and the double Vitest run there)",
    "tests/unit/test_y03_web_scaffold.py::test_a_hand_edited_generated_file_fails_the_drift_check": "I04's file (ADR-0078 decision 2: it batches the lint fragments and the double Vitest run there)",
    "tests/unit/test_y03_web_scaffold.py::test_changing_the_api_schema_fails_the_type_check_after_regeneration": "I04's file (ADR-0078 decision 2: it batches the lint fragments and the double Vitest run there)",
    "tests/unit/test_i01_vitest_cache.py::test_s1_a_copied_console_adds_nothing_to_the_cache_of_the_console_it_links_to": "I01's cache check: it writes a blank test into the copy to measure the Vitest cache, it breaks no console source",
}

# tests that copy the console and run a tool on it without breaking a source of the copy: the scan must not flag them
COPY_WITHOUT_BREAKING = (
    # a fake npm on PATH (written outside the copy)
    "tests/integration/test_y03_web_build.py::test_no_npm_is_npm_missing",
    # a changed OpenAPI document written outside the copy, fed to the drift script
    "tests/integration/test_y09_open_read_ui.py::test_the_drift_check_fails_when_the_spec_changes_and_passes_on_the_committed_one",
    # tampered recorded answers (outside the copy) replayed by Vitest on the shared checked copy
    "tests/integration/test_y04_views.py::test_the_live_check_fails_on_a_measure_that_claims_a_value_it_does_not_have",
)

# the mutation test ids before the split, by the file they were in (git HEAD 0735158; the working tree agreed)
BASELINE: dict[str, list[str]] = {
    "tests/integration/test_y03_web_build.py": [
        "test_a_failing_step_fails_the_check_and_the_later_steps_are_not_run",
    ],
    "tests/integration/test_y12_theme.py": [
        'test_the_screen_scan_fails_when_a_screen_shows_the_raw_value[the number display returns the raw value-format/number.ts-const text = result.zeroed ? (parts.negative ? ">-0.001" : "<0.001") : result.rounded;-const text = raw;]',
        "test_the_screen_scan_fails_when_a_screen_shows_the_raw_value[the time component shows the raw text-format/Time.tsx-  const shown = describeDateTime(value, { t });-  const shown = { ...describeDateTime(value, { t }), text: String(value) };]",
        'test_the_screen_scan_fails_when_a_screen_shows_the_raw_value[a measure of the unit time skips the formatter-components/measure.ts-export const TIME_UNIT = "time";-export const TIME_UNIT = "no-such-unit";]',
        "test_the_screen_scan_fails_when_a_screen_shows_the_raw_value[a row dimension is printed raw (the time-valued ones included)-components/RowsTable.tsx-isTimeDimension(name, value) ? (-false ? (]",
        "test_the_screen_scan_fails_when_a_screen_shows_the_raw_value[the search screen rounds tiny parameters to <0.001 again-format/number.ts-if (Number.isFinite(value) && value !== 0 && Math.abs(value) < 0.001) {-if (false) {]",
        'test_the_screen_scan_fails_when_a_screen_shows_the_raw_value[the freshness bar shows the raw ISO text of the answer-components/FreshnessBar.tsx-{t("components.freshness.generated")} <Time value={data.generated_at} />-{t("components.freshness.generated")} {data.generated_at}]',
    ],
    "tests/integration/test_y24_i18n_select.py": [
        "test_the_live_run_fails_when_the_language_handling_is_broken[a link loses the language (carriedSearch drops it)]",
        "test_the_live_run_fails_when_the_language_handling_is_broken[a request carries the language (the scope params gain a lang)]",
        "test_the_live_run_fails_when_the_language_handling_is_broken[the select does not write the address]",
        "test_the_live_run_fails_when_the_language_handling_is_broken[<html lang> does not follow the language]",
    ],
    "tests/integration/test_y25_part_texts.py": [
        "test_s2_the_checks_fail_on_a_broken_copy[the operations bar says its reason in English whatever the language]",
        "test_s2_the_checks_fail_on_a_broken_copy[a state name is translated]",
        "test_s2_the_checks_fail_on_a_broken_copy[English shows Japanese]",
        "test_s2_the_checks_fail_on_a_broken_copy[a digest is cut differently]",
        "test_s2_the_checks_fail_on_a_broken_copy[the error panel drops the status]",
    ],
    "tests/integration/test_y26_view_texts.py": [
        "test_s2_the_checks_fail_on_a_broken_copy[an English text is written into a view (it shows in Japanese)]",
        "test_s2_the_checks_fail_on_a_broken_copy[a view uses another message than its own (both languages show the wrong text)]",
        "test_s2_the_checks_fail_on_a_broken_copy[a Japanese message is left in English]",
        "test_s2_the_checks_fail_on_a_broken_copy[an English message is reworded (the older English tests catch it)]",
        "test_s2_the_checks_fail_on_a_broken_copy[an identifier is replaced by a translated label]",
    ],
    "tests/integration/test_y29_view_texts.py": [
        "test_the_checks_fail_when_a_view_is_broken[AsyncJobs: a hard-coded English caption]",
        "test_the_checks_fail_when_a_view_is_broken[Operations: the introduction is always English]",
        "test_the_checks_fail_when_a_view_is_broken[Operations: the confirmation drops the id element]",
        "test_the_checks_fail_when_a_view_is_broken[Operations: the operations notice loses its meaning in Japanese]",
        "test_the_checks_fail_when_a_view_is_broken[Operations: the problem of the reason is always English]",
        "test_the_checks_fail_when_a_view_is_broken[Pipelines: the stage notes are always English]",
        "test_the_checks_fail_when_a_view_is_broken[Search: the notice about optimistic values is English in Japanese]",
        "test_the_checks_fail_when_a_view_is_broken[Search: a value is translated (the stop reason)]",
        "test_the_checks_fail_when_a_view_is_broken[WorkflowDetail: the unreadable notice is English]",
        "test_the_checks_fail_when_a_view_is_broken[AsyncJobs: a Japanese message left in English (the whole screen)]",
        "test_the_checks_fail_when_a_view_is_broken[Pipelines: the English text changed (the existing test sees it)]",
        "test_the_checks_fail_when_a_view_is_broken[Placeholder: the task is dropped from the Japanese sentence]",
    ],
    "tests/integration/test_y30_chart_texts.py": [
        "test_a_japanese_message_left_in_english_fails_the_japanese_render",
        "test_a_chart_that_writes_its_english_again_fails_the_japanese_render",
        "test_a_not_measured_that_reads_as_zero_fails",
    ],
    "tests/unit/test_y09_open_read_ui.py": [
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-wall-that-waits-for-the-identity-check]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[operations-open-without-an-actor]",
    ],
    "tests/unit/test_y12_formatting.py": [
        'test_the_tests_fail_when_the_formatting_is_broken[a tie rounds down (half down instead of half away from zero)-number.ts-if (next !== "" && next >= "5")-if (next !== "" && next > "5")-failing0]',
        'test_the_tests_fail_when_the_formatting_is_broken[a tiny value shows as 0 (the non-zero value is hidden)-number.ts-const text = result.zeroed ? (parts.negative ? ">-0.001" : "<0.001") : result.rounded;-const text = result.rounded;-failing1]',
        'test_the_tests_fail_when_the_formatting_is_broken[a string with an exponent (an id such as 12e5) is rounded like a number-number.ts-if (typeof value === "string" && !PLAIN_DECIMAL.test(value))-if (false)-failing2]',
        "test_the_tests_fail_when_the_formatting_is_broken[tiny parameters collapse to <0.001 again-number.ts-if (Number.isFinite(value) && value !== 0 && Math.abs(value) < 0.001) {-if (false) {-failing3]",
        "test_the_tests_fail_when_the_formatting_is_broken[a numeric 0 is shown as 1970-datetime.ts-const MIN_EPOCH = 1_000_000_000;-const MIN_EPOCH = 0;-failing4]",
        "test_the_tests_fail_when_the_formatting_is_broken[the zone is always an offset (no JST/EST)-datetime.ts-return abbreviation(seconds, timeZone) ?? offsetLabel(offsetMinutes);-return offsetLabel(offsetMinutes);-failing5]",
        'test_the_tests_fail_when_the_formatting_is_broken[a date gets a made-up midnight-datetime.ts-return { text: parsed.date, raw, kind: "date", iso: null };-return { text: `${parsed.date} 00:00:00 (UTC)`, raw, kind: "date", iso: null };-failing6]',
        'test_the_tests_fail_when_the_formatting_is_broken[an unreadable value is shown as nothing-datetime.ts-text: t("format.time.invalid", { raw: shown })-text: ""-failing7]',
    ],
    "tests/unit/test_y13_info_chips.py": [
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[escape-ignored]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[focus-not-returned]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[no-aria-describedby]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[opens-on-hover]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[outside-press-ignored]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[no-source-line]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[column-without-a-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[badge-without-a-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[heading-without-a-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[fact-without-a-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[metric-name-without-a-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[confirmation-without-an-operation-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[kill-switch-banner-without-a-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[pager-label-without-a-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[filter-label-without-a-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[dimension-label-unmarked-in-a-table]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[state-badge-without-a-chip]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[state-badge-unmarked-in-a-table]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[focus-moving-away-ignored]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[legend-chip-missing]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-chip-in-every-cell-again]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[nothing-announced]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[legend-lists-nothing]",
        "test_the_screens_check_fails_when_an_entry_the_screens_use_is_deleted",
    ],
    "tests/unit/test_y15_project_selector.py": [
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-model-of-any-project-is-accepted]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-selection-is-left-out-of-a-query-key]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-selection-is-not-sent]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-global-answer-is-shown-as-filtered]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-selection-replaces-the-history-entry]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-ignored-value-is-not-explained]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-browsers-storage-is-read]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-scope-note-is-not-shown]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-page-offset-survives-a-new-selection]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-contradicting-answer-is-not-warned]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-address-is-compared-instead-of-what-was-sent]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-project-says-nothing-of-the-targets-of-an-operation]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-banner-has-no-global-note]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[an-overridden-case-comes-back-with-all-projects]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[every-repeated-value-is-listed]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-bidi-character-is-shown-as-itself]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-notice-is-not-in-a-status-region]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-whole-read-is-not-labelled]",
    ],
    "tests/unit/test_y16_charts.py": [
        "test_the_tests_fail_when_the_charts_are_broken[a gap is drawn as a point at 0]",
        "test_the_tests_fail_when_the_charts_are_broken[a value that is not finite is drawn as a point]",
        "test_the_tests_fail_when_the_charts_are_broken[the chart has no description]",
        "test_the_tests_fail_when_the_charts_are_broken[the table shows other numbers than the picture]",
        "test_the_tests_fail_when_the_charts_are_broken[the optimistic mark is gone]",
        "test_the_tests_fail_when_the_charts_are_broken[two statuses share a word]",
        "test_the_tests_fail_when_the_charts_are_broken[a number is printed raw]",
        "test_the_tests_fail_when_the_charts_are_broken[the line runs through a gap]",
        "test_the_tests_fail_when_the_charts_are_broken[a thinned line passes over a gap]",
        "test_the_tests_fail_when_the_charts_are_broken[a long label is not cut]",
        "test_the_tests_fail_when_the_charts_are_broken[CJK text is measured like Latin text]",
        "test_the_tests_fail_when_the_charts_are_broken[a weight outside 0..100 is drawn as a bar]",
        "test_the_tests_fail_when_the_charts_are_broken[a link may leave the console]",
        "test_the_tests_fail_when_the_charts_are_broken[the lineage links are lost (no list under the picture)]",
        "test_the_tests_fail_when_the_charts_are_broken[the table of a node says another reference than the picture]",
        "test_the_tests_fail_when_the_charts_are_broken[a used value that was not measured gets a fill]",
        "test_the_tests_fail_when_the_charts_are_broken[a meter ignores a unit conflict]",
        "test_the_tests_fail_when_the_charts_are_broken[A/B is drawn inside the Blue-Green slots (one state)]",
        "test_the_tests_fail_when_the_charts_are_broken[an event with no time gets a time]",
        "test_the_tests_fail_when_the_charts_are_broken[a stage with no duration says nothing]",
        "test_the_tests_fail_when_the_charts_are_broken[the adapter turns a refused measure into a number]",
        "test_the_tests_fail_when_the_charts_are_broken[a trial that did not complete is drawn from its measure]",
        "test_the_tests_fail_when_the_charts_are_broken[values in different units share an axis]",
        "test_the_tests_fail_when_the_charts_are_broken[the tick labels are always the 3-decimal display]",
        "test_the_tests_fail_when_the_charts_are_broken[the ticks may run away on an ulp-wide range]",
        "test_the_tests_fail_when_the_charts_are_broken[the ticks stop covering the data]",
        "test_the_tests_fail_when_the_charts_are_broken[the whisker is drawn at the wrong place]",
        "test_the_tests_fail_when_the_charts_are_broken[an invalid interval is accepted]",
        "test_the_tests_fail_when_the_charts_are_broken[an invalid interval is dropped without a word in the picture]",
        "test_the_tests_fail_when_the_charts_are_broken[the direction words are swapped]",
        "test_the_tests_fail_when_the_charts_are_broken[the table toggle does nothing]",
        "test_the_tests_fail_when_the_charts_are_broken[every chart has the same ids]",
        "test_the_tests_fail_when_the_charts_are_broken[the value column has a fixed width]",
        "test_the_tests_fail_when_the_charts_are_broken[a measured value that does not fit is not squeezed]",
        "test_the_tests_fail_when_the_charts_are_broken[a gap marker is drawn at zero even at the plot's edge]",
        "test_the_tests_fail_when_the_charts_are_broken[an axis is invented when nothing is measured]",
        "test_the_tests_fail_when_the_charts_are_broken[a very long series is not thinned]",
    ],
    "tests/unit/test_y17_chart_placement.py": [
        "test_the_tests_fail_when_the_placement_is_broken[a chart is fed from another field than the table (the candidates of a case from its route generation)]",
        "test_the_tests_fail_when_the_placement_is_broken[the budget meter draws the held amount as the used one]",
        "test_the_tests_fail_when_the_placement_is_broken[a gap is drawn as a zero (a metric the row lacks becomes a measured 0)]",
        "test_the_tests_fail_when_the_placement_is_broken[a measure that was not measured is drawn as a measured zero]",
        "test_the_tests_fail_when_the_placement_is_broken[a trend is drawn from one point]",
        "test_the_tests_fail_when_the_placement_is_broken[the optimistic marker is missing on the tuning values]",
        "test_the_tests_fail_when_the_placement_is_broken[a dev metric is made up for the candidate (a bar of a made-up value on the candidate page)]",
        "test_the_tests_fail_when_the_placement_is_broken[a route weight is invented (the current slot gets a measured 100%)]",
        "test_the_tests_fail_when_the_placement_is_broken[the wrong slot: Blue and Green are swapped]",
        "test_the_tests_fail_when_the_placement_is_broken[the cap on the charts of a long list is not said]",
        "test_the_tests_fail_when_the_placement_is_broken[a screen loses its chart (the cases chart is not placed)]",
        "test_the_tests_fail_when_the_placement_is_broken[the timeline of a release is reversed (not the order of the table)]",
        "test_the_tests_fail_when_the_placement_is_broken[held is ignored: the meter counts the committed amount alone against the limit]",
        "test_the_tests_fail_when_the_placement_is_broken[a derived 'jobs not in these bars' figure is brought back (the total less the states)]",
        "test_the_tests_fail_when_the_placement_is_broken[a retained-only route is said to be 'no route is published' (the route check looks at the current row only)]",
        "test_the_tests_fail_when_the_placement_is_broken[a screen loses the sentence that says it has no series (Cases)]",
        "test_the_tests_fail_when_the_placement_is_broken[a digest is printed in full in a chart title]",
        "test_the_tests_fail_when_the_placement_is_broken[an unreadable route document is shown as 'no route is published']",
        "test_the_tests_fail_when_the_placement_is_broken[the page's own count is given as the answer's total]",
        "test_the_tests_fail_when_the_placement_is_broken[the latency chart does not say it covers answered requests only]",
        "test_the_tests_fail_when_the_placement_is_broken[a permit node loses its status (a revoked permit looks live)]",
        "test_the_tests_fail_when_the_placement_is_broken[two releases on one port are said to be on another port]",
        "test_the_tests_fail_when_the_placement_is_broken[a signal with no window size is drawn as a gap column]",
        "test_the_tests_fail_when_the_placement_is_broken[the meters have no cap]",
        "test_the_tests_fail_when_the_placement_is_broken[a drift row with no report is neither drawn nor counted]",
        "test_the_tests_fail_when_the_placement_is_broken[the tables of the charts are not checked against the screen's table (the chart reads a different row of the tuning answer)]",
    ],
    "tests/unit/test_y18_resource_links.py": [
        "test_a_broken_copy_of_the_source_fails_the_named_tests[links/resources.ts-old_new0-src/links/resources.test.ts-a model needs the case it belongs to, and must be a model of it]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[links/resources.ts-old_new1-src/links/resources.test.ts-a link to a detail keeps the Project and the Model]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[links/resources.ts-old_new2-src/links/resources.test.ts-has no shape: text with a reason]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[links/ResourceLink.tsx-old_new3-src/links/ResourceLink.test.tsx-a value without the shape is text with the reason in words, not a link]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[links/crawl.test.tsx-old_new4-src/links/crawl.test.tsx-the address /nowhere]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[links/DetailScreen.tsx-old_new5-src/views/CaseDetail.test.tsx-an id that is not a case is refused before any request]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[routes.tsx-old_new6-src/links/crawl.test.tsx-follows every link of every screen and each one leads to a screen that exists and answers]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[links/DetailParts.tsx-old_new7-src/views/ReleaseDetail.test.tsx-a store that could not be read is said so, not shown as none]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[views/ReleaseDetail.tsx-old_new8-src/views/ReleaseDetail.test.tsx-a route document that could not be read leaves the slot unknown]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[views/JobDetail.tsx-old_new9-src/views/JobDetail.test.tsx-the path back of]",
        "test_a_broken_copy_of_the_source_fails_the_named_tests[scope/ScopeBar.tsx-old_new10-src/views/CaseDetail.test.tsx-says it is addressed by its id and not filtered by Project]",
    ],
    "tests/unit/test_y19_getting_started.py": [
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[an-operation-the-registry-does-not-have]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[an-operation-left-out]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-permit-the-console-can-issue]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-permit-claim-in-the-cannot-list]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-login-is-offered]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-open-operations-called-safe]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-broken-link-in-the-walkthrough]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-project-is-dropped-from-the-links]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-project-is-dropped-from-the-map-links]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-banner-link-drops-the-project]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-role-sentence-is-removed]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-old-no-protection-sentence-is-back]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-role-the-policy-does-not-give]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-bare-factory-permit-command]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-subject-changed-refusal-is-not-named]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-walkthrough-step-with-another-name]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-focus-is-lost-when-the-banner-closes]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-lookup-count-is-a-live-region]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-page-is-not-first-in-the-navigation]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-screen-missing-from-the-map]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-examples-shown-raw]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-case-sensitive-glossary-search]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[storage-errors-are-not-caught]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-value-that-is-not-the-mark-is-stored]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-banner-does-not-close]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-banner-on-the-page-it-points-to]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[the-closed-mark-is-ignored-on-the-next-visit]",
    ],
    "tests/unit/test_y22_console_open_ui.py": [
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-token-field]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-send-without-the-confirmation]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-closable-bar]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-confirm-button-armed-at-once]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[an-outcome-that-is-not-kept]",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way[a-permit-control]",
    ],
    "tests/unit/test_y24_i18n_foundation.py": [
        "test_s1_the_key_match_is_a_compile_error",
        "test_s1_a_placeholder_must_be_given_and_an_unknown_key_does_not_compile",
        "test_the_tests_fail_when_the_language_handling_is_broken[a repeated lang is accepted (the first one is used)]",
        "test_the_tests_fail_when_the_language_handling_is_broken[an unknown value is accepted as a language]",
        "test_the_tests_fail_when_the_language_handling_is_broken[withLang drops the other parameters]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a language that only starts with ja is Japanese]",
        "test_the_tests_fail_when_the_language_handling_is_broken[an unknown key is answered with the key]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a missing parameter is answered with nothing]",
        "test_the_tests_fail_when_the_language_handling_is_broken[Japanese is answered with the English text]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the scanner does not read JSX text]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the scanner does not read attributes]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the scanner passes every word (anything is an identifier)]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a directive without a reason allows the line]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a list link loses the language]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a model link loses the language]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the navigation links lose the language]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the provider ignores the address (always English)]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the select does not write the address]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the select pushes a new history entry that drops the other parameters]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the page language does not follow]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the document title does not follow]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a request carries the language]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the language is written to storage]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the scanner does not read a concatenation]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the scanner does not read call arguments]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the scanner does not read what an arrow function returns]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the scanner does not read object fields]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the scanner reads only a list of prop names again]",
        "test_the_tests_fail_when_the_language_handling_is_broken[letters joined by a slash or a dot are an identifier]",
        "test_the_tests_fail_when_the_language_handling_is_broken[any sentence that starts with factory is a command]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a directive reaches the next line too]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the words of a JSX text can be a directive]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a directive finds no next line of code]",
        "test_the_tests_fail_when_the_language_handling_is_broken[the error boundary says its text in English only]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a parameter the message does not use is ignored]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a Japanese navigation label is left in English]",
        "test_the_tests_fail_when_the_language_handling_is_broken[a Japanese message loses a placeholder]",
        "test_the_scan_of_the_shell_fails_on_a_text_written_into_app_tsx",
    ],
    "tests/unit/test_y25_part_texts.py": [
        "test_s1_the_checks_fail_on_a_broken_copy[a literal is written back into the pager]",
        "test_s1_the_checks_fail_on_a_broken_copy[a sentence is written back into the scope bar]",
        "test_s1_the_checks_fail_on_a_broken_copy[a Japanese message is left in English]",
        "test_s1_the_checks_fail_on_a_broken_copy[a Japanese key is missing]",
        "test_s1_the_checks_fail_on_a_broken_copy[the freshness bar shows English whatever the language]",
    ],
    "tests/unit/test_y26_view_texts.py": [
        "test_s1_the_key_match_of_a_view_is_a_compile_error",
        "test_s1_the_scan_fails_when_a_text_is_written_back_into_a_view",
    ],
    "tests/unit/test_y27_getting_started_i18n.py": [
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[an English heading written into the page]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[a Japanese heading written into the page]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[a Japanese message left in English]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[an English message in Japanese]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[a glossary that falls back to the Japanese entries]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[a chip that ignores the language of the screen]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[a lookup that searches the wrong glossary]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[a chip that does not close on Escape]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[an English glossary entry with a Japanese sentence]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[an English glossary entry that is missing]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[a chip label that is English in Japanese]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[a source heading shown with no note that it is Japanese]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[an announcer that does not mark the term as an identifier]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[a footer that advises]",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken[an explanation that gives a cause]",
    ],
    "tests/unit/test_y29_view_texts.py": [
        "test_s1_the_key_match_is_a_compile_error",
        "test_the_scan_fails_when_a_text_is_written_back_into_the_view[AsyncJobs: Inference jobs]",
        "test_the_scan_fails_when_a_text_is_written_back_into_the_view[AsyncJobs: <caption>Jobs, newest first</cap]",
        "test_the_scan_fails_when_a_text_is_written_back_into_the_view[Operations: Operations]",
        'test_the_scan_fails_when_a_text_is_written_back_into_the_view[Operations: label: "Job id",]',
        'test_the_scan_fails_when_a_text_is_written_back_into_the_view[Operations: title="Stop"]',
        "test_the_scan_fails_when_a_text_is_written_back_into_the_view[Pipelines: Pipelines]",
        'test_the_scan_fails_when_a_text_is_written_back_into_the_view[Pipelines: term="field.stage">Stage]',
        "test_the_scan_fails_when_a_text_is_written_back_into_the_view[Search: Parameter search]",
        'test_the_scan_fails_when_a_text_is_written_back_into_the_view[Search: "not stopped"]',
        'test_the_scan_fails_when_a_text_is_written_back_into_the_view[WorkflowDetail: title="Pipeline workflow"]',
        "test_the_scan_fails_when_a_text_is_written_back_into_the_view[Placeholder: Not implemented yet: this view i]",
        "test_the_key_check_fails_when_a_key_is_missing_from_japanese_at_run_time",
    ],
    "tests/unit/test_y30_chart_texts.py": [
        "test_an_english_text_put_back_into_a_chart_fails_the_scan",
        "test_a_key_missing_from_the_japanese_catalog_or_a_dropped_placeholder_is_caught",
    ],
}

# SHA-256 of each top-level definition of the mutation files, from the text it had at git HEAD 0735158 in the file
# it came from (the moved tests, their parametrize data and the helpers copied with them)
DIGESTS: dict[str, dict[str, str]] = {
    "tests/integration/test_y03_web_build_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "require_toolchain": "b924d650b0d5d9b012c1bf548fa4655ad2b4a76dc9749838403e45325aa2e5b6",
        "sources_copy": "9886c44d0257b71c403cfde92de24df646dc471aed47abf2c1acc7bba31f7710",
        "no_registry_env": "ebb0931e7efe52c47c0b918c2f312e4a2a2d5501e3742a2a50d3672ddff7ff4b",
        "test_a_failing_step_fails_the_check_and_the_later_steps_are_not_run": "4d861e68ce14c30a31c0d3b0f5666e3700f87baba280a3f30c5a8be2d7188d5f",
    },
    "tests/integration/test_y12_theme_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "SCREENS_FILE": "d34b94fb145114fb9312678eb08ed4cbc0f9b10fce361005ff171cdc8a027048",
        "require_toolchain": "7fddd40761d9e509b6e6a11dfeafb760aae3279f2f2fa8735784fd46ae5f671d",
        "no_registry_env": "9e88eed5820baddf191b55173f33ea90a98ce037f2427baef72be6627f762cbb",
        "run_vitest": "ac080846d47e5354d699a5d0befc1517191dc0f831adda9c64031352a7604552",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "test_the_screen_scan_fails_when_a_screen_shows_the_raw_value": "fdee35895e627085891f246560ee1f3f7db59bb713b1694e560c3d7cab068f4e",
    },
    "tests/integration/test_y24_i18n_select_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "PORT": "ff79c7394be9ba62bbcd0813470738446be43ffa8b124ff6f9cafd37cddf8849",
        "BASE": "40fe9b2880390344d2037442e81ccfae1155a71ffeb05121ea2d354f95b496e5",
        "PAGE": "79513ad00d2c081f5f370896d4ca4575d6f6fc09f3805befb7d6b1325d7715b8",
        "LIVE": "74064721701a2d459f683e4bd5acaf2ed4e6d1cc7fa0602111b2afccd1632763",
        "NO_SELECTION_SENT": "bb272fc21c28cea77c7cfe26638fe2f7cc5641b3850d35bf0d8ab9a15e5812a3",
        "require_toolchain": "e6537cb71977d730835579ad3361808f49dfc64b0d43c4d5d3cdeea5c19ba321",
        "offline": "9689b0c39203b2e363946d3b9d14ea5f6ec588396ff2a2e1a2616d668500af29",
        "Recorder": "5a8f8daf4190dd82df9036eb468028fc8725009eb8a00f4bd564242415d0d6a0",
        "project": "9e619596ab6c3963b288ee33df4836c91d317df6f41125e11f4924d5b8e78f34",
        "client": "fcad49f7f349013457a91aac32c9443ebb300e4c82b8023b7bd8ec4d405bda64",
        "frontend_get_paths": "5d3750d87270991a45c8c36415b3e9e5beca1ac8dba53143f9c3c319a5fd64d2",
        "takes_page": "6d17b9228de55f9e5613c924bdf1aeea83b78e49b3ffa5980dfc173d74d65c73",
        "key_of": "62dce865b2ae50c0d0b4e9c9c66b37655462cc4a89836ff8d5fe72ff8a0a921e",
        "record": "b7fa2e50462b8ec11a87f5ce02680b4cc842da789dfef510adfe90fd1d366de1",
        "recording": "70acf05598bcd62f17c83eb5a30455da267387add7cc7020e662de36e1ed4ac6",
        "run_live": "44e566bc9260245456362359a5e0767582b4de4b5b428aa5277e6a18d3c9e19b",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "BREAKS": "8c548ef87d74c2dbebe9c370df86e98dfc678bd2bac2cbcbe8b560492af0ae57",
        "test_the_live_run_fails_when_the_language_handling_is_broken": "1b4a3c13e675c57aaf34d3eec85fff52c959b043e1668bbced2cdd5b4f5f38e5",
    },
    "tests/integration/test_y25_part_texts_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "PARTS_TEST": "271ab9f42a157959da814460390cae1428189970af35d31bddd62e5b7e202454",
        "EN": "8d10719790ac6a0f832130d426d18e840722d8644d76a3035c8efb41de75c89e",
        "JA": "b5ff05d8a5bfa72107ee9d86ed193f3dc8f00038e74033eeef08509b459cf3ae",
        "require_toolchain": "356e3dc6faa296562658169863d0a88de4bcc484b6fd46d3ba32430282222805",
        "run_vitest": "f1e47849fe245f06dd47395e47d2c502bce2675924eeddf5326a0e20c26829ae",
        "named": "36d8f73377de12e28e55ca0f729c5cc1bc14c9e575056795e73b4b135573f3d5",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "BREAKS": "a3b2d60641aff6afde1241e0175104c4e8d5c51eead572bf2fa463d8d6eeb8c7",
        "test_s2_the_checks_fail_on_a_broken_copy": "6408418d331b5e5e363bc527313aed67d059f0d4974f284483696867df28450c",
    },
    "tests/integration/test_y26_view_texts_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "EN": "533e5a7fe1abf3aca2c2c65978515b83c12fae77e0b357cab937f92b0c21e0c1",
        "JA": "282ce25e6dcadace1b748490b70800c8175116a86a0643382687a8e3eb42c2b2",
        "SAME": "8ece50b85ae6728a145a1b54d325c63dd3c5bb027b624fe7a49483f84e74571a",
        "require_toolchain": "6e4b08a62eeef6837b587c1f911714ddf1c8d4dff2b592e396e346ac70061278",
        "run_vitest": "55d960dae4a7c6898535b0ba3d44fb0cbf51179eb727b34fc069ebcf69aaa8ad",
        "named": "bde29a104cb711fb9d2eb20f66d82a778b279021937a90de0847ee99884383e1",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "set_catalog_value": "0591f83ec8f3125e3efeec2719016c436d4f19509a136029569f2b3967f0b8c7",
        "MUTATIONS": "09f2aa13155540544e8ede3a3e0a50454931e5f668df55ec6f3f931d4d4cd17d",
        "test_s2_the_checks_fail_on_a_broken_copy": "fc6c247f0305ff10611f578e2ab4f28e778084a99c9487ef49b69dddc7698b13",
    },
    "tests/integration/test_y29_view_texts_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "WHOLE_SCREEN": "22c5a179f0d51ffd28f90815fc5b557728128dbff2bf215689054badbff26de6",
        "require_toolchain": "b152472dfff547228b23ef692a9c20fd0708ab3c0950e3de8ed8c053557f6625",
        "run_vitest": "972d6ef908d911341ac433e6e879e3dde75396d2508ba6ad571cc0563c6d9edb",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "BREAKS": "29fef2834b9ef183892d71cf172d12b71cb18495e4b2cf279ebdade59a395f0d",
        "test_the_checks_fail_when_a_view_is_broken": "240e6b5c0e406ec546e2ca24ad304bf0ee473970a594d957bef5c27974b573e5",
    },
    "tests/integration/test_y30_chart_texts_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "RENDER": "be3b86a54470a15c63565d94b0f1c42c4fb4085fdea10e8cc6bbddf1e2c65147",
        "require_toolchain": "09c7bbfe8d89dea3b962b44480a9822b190ba0f0d7f866842c21c73280b1976d",
        "run_vitest": "8af8bfd046de4de2f5962cc39dfe3c87052e892c4abff1e88b0e8e5af6e830b0",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "failed_in_render": "f29dc8eae7d066eb6fa2d568396e54f50418ab3b9b998d1cd2eb33161d3760f0",
        "test_a_japanese_message_left_in_english_fails_the_japanese_render": "64c45f5fc08ccb7baed3f711d0e433af0cb0e41eaa0bba569ca0ae0bcf650abf",
        "test_a_chart_that_writes_its_english_again_fails_the_japanese_render": "88d575e22cab1b2b6dbe21518f79c05ed66aae3ee66785b3eb123c9834f06d19",
        "test_a_not_measured_that_reads_as_zero_fails": "8ef43e203d2e6b0307a9f6ac326b9cfa8b009459af8e919d7c04faf588466457",
    },
    "tests/unit/test_y09_open_read_ui_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "require_toolchain": "11884a42eab4c1c7c56e81f43c5f43ebe5235eecc22fec7848050ae9998de4a5",
        "run_vitest": "146fd1ae76e908f57041b942316a42b42aa5d2b9998666dc6e85ea51fede900f",
        "_copy_console": "07ae131d26a3acaa93372abf3537894c954bd7787aefd6f891869b225a03b9b1",
        "WALL": "3bcf75c0125eb97a8d79b4a8eac76fd24944b4fa2729eb33d97d46f013c83056",
        "STAY_OPEN": "fdb8f3a7be39ed5bb23715d238316b52d76909d1a79fbb731f29b0d75ff25208",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way": "a9abc9ad0bd6aaf1370c079057fb37c6a60fe20d52acdd9eeac4f1455b33d45c",
    },
    "tests/unit/test_y12_formatting_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "FILES": "f8f34463bf07bfc60f4a514a05f86612dcdd013c7561859f61b0695981e18523",
        "require_toolchain": "7fddd40761d9e509b6e6a11dfeafb760aae3279f2f2fa8735784fd46ae5f671d",
        "run_vitest": "134ac247c127d6178c0c89dd0dd66fb622421ce95f13bd92202aa4ac761b0f49",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "break_source": "8b39738ed7ee619a4a9e5f081680351cc42d53e4970862f11c6f8de890c43270",
        "test_the_tests_fail_when_the_formatting_is_broken": "17c2201257391dd519c380863a1378e09d5744cd6049ae02d36888da47adaae0",
    },
    "tests/unit/test_y13_info_chips_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "COVERAGE_FILE": "6a1d65fe66df3f298e2704c8aced0f1eb846cb5ac06b910a950bc3dc81b0d3e3",
        "CHIP_FILE": "d26d536b41dd3d75c03a428286c571271f14861e0015c7fa28d1f1960e6b5a09",
        "require_toolchain": "336ac2f6cde02aecc2dfad143adef463b03ce97eb5577f44b3ab41cba608eb1e",
        "run_vitest": "f3f376db8f17f4037964494c624eaeab8f10e27b5027d27a6d2c45d1101fd2ef",
        "_copy_console": "07ae131d26a3acaa93372abf3537894c954bd7787aefd6f891869b225a03b9b1",
        "ESCAPE_IGNORED": "a60301a87840a5f598b68cc6891b06a3b3c7b475bb66215492d3e6e46d0d431d",
        "NO_DESCRIBEDBY": "272157681e36abc5ccfe5f66bb06180e96cf1e386638bea4a9988bffc66859cb",
        "OPENS_ON_HOVER": "cdd90a0d308dca51098eeda5e47920e3506abb7d6c02ea0331a7c3b85852c4f7",
        "OUTSIDE_IGNORED": "1d1ff59f09117bf1c33b704c512226a982d62f72a7cd0c16ae345f20c9f2025e",
        "NO_SOURCE_LINE": "59f509cf4349a16851745c3dea28bd994a85c9ebd72de7a28231fc10c98bdf2f",
        "NO_FOCUS_RETURN": "2e6740d2d284c68bb86fb46367883ff989a0c19c8e5e6dacb6bb2a186beb0741",
        "COLUMN_WITHOUT_CHIP": "542587596b5c4c2a686ff92dbd5b2d3646991acb5e821192fc6c227ef1c920e8",
        "BADGE_WITHOUT_CHIP": "6f9a62dfe9afc972a8b26a2291a365b20d8097a957fed58b91d6083b0a0c7cc5",
        "HEADING_WITHOUT_CHIP": "207a73eb6e052cc022f51bf06e61d14f7bc2fb2e40a5211bfe021c30c6dee606",
        "FACT_WITHOUT_CHIP": "6fd3c864e1374b5b1ddf19d524da5f3eecc7b81db3b87f1d5b154aaf3a3075fe",
        "METRIC_WITHOUT_CHIP": "9e8c402a25640baf535f55026e6176fffe5bf5640105aeb451829f21ebdf5dfd",
        "CONFIRM_WITHOUT_CHIP": "dffce91d3f00702a738e684e7001c6d01a0cfaf718e410881ec62b21e413a5d0",
        "KILL_BANNER_WITHOUT_CHIP": "5bb52f2f09c6839f94fd4a8e59f47d9bd346e74170d6b4157d99d74cdd6ae412",
        "PAGER_WITHOUT_CHIP": "da4800ff1d94ee4a733a05d354bbe7a0496ad0917a1466fbaad56f2b98755daf",
        "FILTER_LABEL_WITHOUT_CHIP": "319bee0013e4ac31bac12fae2fbdc04c66b84ea8898e7c3c2cd5d84ee0d671cc",
        "DIMENSION_LABEL_UNMARKED": "1c6fd38664f904fef0af3fa268a3cd6501546b3a599d2b33ed8cde253dc8048d",
        "STATE_BADGE_WITHOUT_CHIP": "ad6310d86d315371b4282c74351a156a6839311c3e7ba18a9a71fd03ba7e258a",
        "STATE_BADGE_UNMARKED": "d7eefdc2fe5c0dafa5d5d1ef0ff3ed71e70cb411d759f732d25dfc8e2956c856",
        "FOCUS_AWAY_IGNORED": "7dc2ee0c388c42180dddaed9396c19006c78f921300c8c32ae2552d4248a81a3",
        "LEGEND_CHIP_MISSING": "b406e4f54a8175b2008a059ca72d788dd43ffb8c14eecc22c392cbdf723209b8",
        "CELL_CHIPS_BACK": "e0077e049bb6362ea2312b00f294e3c0732b2e894a59ba7f77f11e3df7008c39",
        "NOTHING_ANNOUNCED": "d65f9b17c1d3046e939a2649e0307115188cdb2c4f378948e2517addadf05620",
        "LEGEND_LISTS_NOTHING": "f4e28f5609f9e4cde9b3a3c82eb6b0623d879be8ba09d10c45cdaf1292576595",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way": "6feffb545225de5617f9a96e8251eb94110488fda7cc2d79057309289a942a0d",
        "test_the_screens_check_fails_when_an_entry_the_screens_use_is_deleted": "a3518812bdfce04ed0bf229583f506c103e1e6a3c56897b40bd9a015cd7cbaca",
    },
    "tests/unit/test_y15_project_selector_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "require_toolchain": "075e6239689877c2288946f0ffb8f29c87ad9566cb0405159d98b025b86865f6",
        "run_vitest": "c9f77ef9dca4fffd015b37bbafab4bd1bad4c09b10065681f12330e7b2b3cca5",
        "_copy_console": "07ae131d26a3acaa93372abf3537894c954bd7787aefd6f891869b225a03b9b1",
        "ANY_MODEL": "5bc7d8c17b57c8b927b8b417f6b5c8de44dc76dc7bcd8f83ebe8026fb6fb762c",
        "KEY_WITHOUT_SELECTION": "8aa1937f6524ce02e8c433193805a0b749046e71acec7cdb5e2d42b46817120d",
        "SELECTION_NOT_SENT": "40d943f7c198ed289d77a88a836425fa08093722518913d4171d72e4d0ac6272",
        "GLOBAL_AS_FILTERED": "e6fee1310fbfea1df30f9c971d600e046c900c6089941ed11d9e4d282600f11a",
        "HISTORY_REPLACED": "5e637dca19407c589af600222cfc0b246b3fc8880a416eca7dfe6f75a7f6d290",
        "NO_NOTICE": "4d620194104afeaa9d3611d73889103c68fca5b85a3f1c21ce4daedacd124f3e",
        "STORAGE_READ": "71fa049266d3765323aec0ff76269eb04b9c5a77aec1c8699cf2ae33c25eefd5",
        "NOTE_NOT_SHOWN": "202f51dafd347ab75b82aca4d51af2642424b8b4e3422860fe122022aafdbf9f",
        "NO_MISMATCH": "6de928de32244c54f15f87c11dbc4b2885034d65822ee2e1609d5cfc71a0a7d2",
        "ADDRESS_NOT_SENT": "df7955b9fa15f8eb1cf7454cd3a2487c58c5144809a9cf619be2be7a34a70a1e",
        "NOT_PROJECT_SCOPED_SILENT": "310274b0e4c6a6c45324eb764f48dad9e4d1df95bf95f433f8fa04f141d7fc59",
        "BANNER_WITHOUT_NOTE": "56c8807d308a6cef53138108bbef5eee9e4afd7f03985331886dff84558f06ab",
        "CASE_COMES_BACK": "e6bcda59a535a47894272a44a30368cb3ab7013225b7b95b7d2e0d283e767463",
        "ALL_VALUES_LISTED": "0ce51be0b94e4e32eecd1f12b50fc75293071544b4b02014b7395ffcfba8ad6a",
        "BIDI_SHOWN_AS_ITSELF": "5c3fc7c7526ee3d1bdb5b50f2128ae9d438c22ec8eb8c7403d349f7093cda3ec",
        "NOT_ANNOUNCED": "c8257aff4afead1afdced4d5bcceffc3d252afe7c796785bd90a40683ab0ab2c",
        "WHOLE_READ_UNLABELLED": "917086b5f6937686da4ec2981dacea827996dc0c195930cb5cb2344161da8f27",
        "MODEL_KEPT": "fdabf44b168ff000bf9446f7869e4afa01814911c0122d9dd288cfac11644c76",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way": "85a1d581daf8a85d37d1fc2f0c4cf5abf0f6628507c8724bcfb62b3b5cc958ea",
    },
    "tests/unit/test_y16_charts_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "CHARTS": "13e41e6914c11d18179d00d67e81a3953695bc1e17649a8c3867cbae27b99d65",
        "CONTRACT": "34074d9699483454d1b7ff2b829bd5c423fc3d1e373017281c89187fdba28648",
        "TEST_FILES": "13aac57f078c4107a49f31d9477ebf1587d34df314c97f69c15128df9f4385a0",
        "require_toolchain": "a73b5b9a28e0aae7327bf7e957828579572c223ccfe8b979a2651da3b0204c6f",
        "run_vitest": "e8d7ccfced02fe95f4ad71e5700ca7932e3e960184317de816ce2b0e50cf0c5f",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "break_source": "bad5eb1aa347ca823cac58818956714473a44d3afaf8580a6f80d07081545a71",
        "Named": "03098b7df099ef81a4a0ac63731084b0e692193df713899ff487d5b4c7e6007c",
        "MUTATIONS": "efa3803e89819e8478eed3b25675be8ca074e89038f6e2f6d9dd72173ed25de8",
        "test_the_tests_fail_when_the_charts_are_broken": "620cb64e2c4bf97d9e6b44b4abb409dd0da11f5b4f14edbd5b7adc13457c806f",
    },
    "tests/unit/test_y17_chart_placement_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "TESTS": "f259efc972c29b13b5e0e9ac29a55ebee551a0efccc02a97562be961bec6c3fe",
        "PLACED_TEST": "6cfa29b60d111df418df6045e8e90e00f02a7c82fd60f09da50c78175bc716db",
        "PLACEMENT_TEST": "02dbfc0cc557972016f3a942edcdd50868f3456c871d9efa827901e3c0e556f9",
        "REVIEW_TEST": "40565e73e90183080cf2ff577a999446569cc65a0f581e151f2b695ee40f3f15",
        "require_toolchain": "74888ca19ea7e45d0792332c0204cb6168ace2c408273e9e4963109b3b782727",
        "run_vitest": "96776b6d2b4a5763e83b1641f336c5293bf6375d1f3d0217e9fc82484975a39d",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "break_source": "eb11011d5e2b6c26a9c97273b3d28461763236ac2b7f4bb31e1f964db0040f01",
        "Named": "03098b7df099ef81a4a0ac63731084b0e692193df713899ff487d5b4c7e6007c",
        "MUTATIONS": "0caf239cfbec26f96d3aeae7f4b9248b9e49f784ce00e9375d83e29fe926119a",
        "test_the_tests_fail_when_the_placement_is_broken": "cfdd932b21dcc49b2690cb4747cf1fabbe70070ad07d8f2b5b91492a0d58ab92",
    },
    "tests/unit/test_y18_resource_links_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "require_toolchain": "4a898d2331d78e2f1a0d0b7da98991adc5996e352e0328448a526ce5d17cc7b4",
        "run_vitest": "4bd29e3d154a2eba1dc0d397a00d1e994ac8a0ac259611d2062491bf58e3623c",
        "_copy_console": "07ae131d26a3acaa93372abf3537894c954bd7787aefd6f891869b225a03b9b1",
        "ANY_MODEL": "9e42923adb00612783645f0a26c0376cc58027cc6907249e86e27a2e3d914798",
        "SELECTION_DROPPED": "35c4620f2802feb78bc15764d46e0df1672559a1401b18040d06e0c2dba02cd4",
        "ANY_RELEASE_SHAPE": "a6f20827053493b0667376a63b7d2effb97ac986920867f8b4f58effafc48fd6",
        "NO_REASON": "013d97e9c23b2505589812e2dd917f3b4e0383e0b526af822509273e84814b75",
        "ANY_ADDRESS": "95dbb7a9df46793001768335d2aec26f35d29e7ee410685f6789e077e3583d93",
        "ID_NOT_CHECKED": "95a412a1116f063452d26b9ac01c64f55e1af4e849d70953bbcdd765f17ed034",
        "ROUTE_MISSING": "309bec894d92f989367cb6fc750bdbb61f3937a2aaf1db89300888b4e16f41da",
        "NONE_FOR_UNREADABLE": "1acd267e9f85cb8b4f884d51f7761a6512e31eb83aa89c7f482a84524c6e4ef3",
        "LEDGER_JOB_ON_THE_JOBS_LIST": "c1bd0cb5336bb49b8ec991cefd6aa78d7b951770113a906bddf4bef348117901",
        "RELEASE_SLOT_FROM_ROUTE_ONLY": "5e5ff0d6e509dd6b4e59cc6db48024b8797a6d671d0da7f1f92c850a2c1c58b2",
        "DETAIL_NOTE_ONLY_FOR_CANDIDATES": "ac74c079a3e8c35dac4d062e5b092d1771f147fc1398a3baa3a8295ef008d736",
        "test_a_broken_copy_of_the_source_fails_the_named_tests": "0d85a8be4e933640a23ad0980b2bb8723aceea46037216af863c6db2a140a408",
    },
    "tests/unit/test_y19_getting_started_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "PAGE": "95cfd320173084ec6184dfce9f01005af6d2738b526a3673eab4ef8c890783e7",
        "BANNER": "b9bc5a187453deb69250762a6fbb24bef7c6a6fb0bbebe4cfd3eec966f7fab17",
        "TEST_PATHS": "53c8ed78a3376cddf14fff35df4c6f6fcc7359cd1c186ea384c5b32afae24cc0",
        "require_toolchain": "1287c580da3e2e4a49cf02e5cbf6c33a5ddf97adfc93b2f5affc08f47fe3e674",
        "run_vitest": "a221287f362ae93940bf62f2cabd39b0e592d58ac453d2f9b4a5d8acee7bf29f",
        "_copy_console": "07ae131d26a3acaa93372abf3537894c954bd7787aefd6f891869b225a03b9b1",
        "replace": "d524daec735d275c4896a204a39d2c07a99b9a272fdcdd8469ac099dc8ae9b21",
        "nav_last": "9d699035c6ffc4d33a1ac2033bc6294490114a68baafb956a0bd859e5a1e313d",
        "MUTATIONS": "3eea5f4911302cc10d7c2469e001e7fb3ccef77fd2d23b3e82a0b908498a873c",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way": "f281a09f525fe5a5a97bfa773fc064a504ada754c15c3817abc9ab5ad275aa02",
    },
    "tests/unit/test_y22_console_open_ui_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "require_toolchain": "4e8f408077b30014214de3661bf125f893bbf74b74133a2a0e74dc178473fc91",
        "run_vitest": "42786b81a4d8f93fb8db395f5ad247300b121d414e993039b0f0a6dc5a3ca231",
        "_copy_console": "07ae131d26a3acaa93372abf3537894c954bd7787aefd6f891869b225a03b9b1",
        "TOKEN_FIELD": "d42bcf6e3c328916480cc52ffa761c45dba2bd3a2ef5ba9b3ee0283f92d2d20f",
        "SEND_WITHOUT_CONFIRMATION": "a83106fd2bbf63fb03c546e951fce4c7a495334e61301a4aca96a891744ffc11",
        "CLOSABLE_BAR": "f5302ee9eb0e56c75ce2ad5e9151b62e219a46404f07650476551c97f43c9861",
        "ARMED_AT_ONCE": "f3b582064cdf6190d9cb515bda6ac3a3d9d2c7a72370519eca79c9b25a66eae7",
        "OUTCOME_NOT_KEPT": "6cdbd6b5e927550d289baa23d2a32e5e90dfd5bbbf8c2017a1a37aae0deca888",
        "PERMIT_BUTTON": "19c272609c17ee7e9042394d72aba2b2b1c919a74f91d1eb5a56edd4d1be03da",
        "test_the_vitest_checks_fail_on_a_source_broken_in_that_way": "6ff383680902ddc02475654ece429308b5db040c95c9e28e133e57a9b7e321af",
    },
    "tests/unit/test_y24_i18n_foundation_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "FILES": "7a3351aa317e35b86cf4d210facc9b1ee88511af8084c940c1ff16eb60e3c45b",
        "require_toolchain": "e6537cb71977d730835579ad3361808f49dfc64b0d43c4d5d3cdeea5c19ba321",
        "run_vitest": "42981393b830f11b927ada714d5e7d7fcb90b2ea3facd483448ef89a0ce1b251",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "tsc": "d81185a041a825579378e151964aa9facf0abb2733f353b8ff6f962831d25d35",
        "test_s1_the_key_match_is_a_compile_error": "2fcbb395d3279a221c5a5aaf1f839e2e425f649814653c49478e195896d6da32",
        "test_s1_a_placeholder_must_be_given_and_an_unknown_key_does_not_compile": "1d4d8aa57115bacb8b6fc63d77819ef6e507dcebe998b7ec831cbf32aebac13d",
        "BREAKS": "ff2e61740697fd1ed94ef22aae7f1bb04e2a68321b1272bf859c47fc538c609d",
        "test_the_tests_fail_when_the_language_handling_is_broken": "2c034332e762ba98734145816d660f1c05c420953c6e899a0b9462f2a7d29c60",
        "test_the_scan_of_the_shell_fails_on_a_text_written_into_app_tsx": "e1d0a0f4de63e019938cf9ae4b4a87c19a2ea5583e3edfb68f852430cc390f1d",
    },
    "tests/unit/test_y25_part_texts_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "PARTS_TEST": "271ab9f42a157959da814460390cae1428189970af35d31bddd62e5b7e202454",
        "require_toolchain": "356e3dc6faa296562658169863d0a88de4bcc484b6fd46d3ba32430282222805",
        "run_vitest": "179c99644fc24278719eb9701956b995cf017a422199196a21c5df01f6002a6d",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "BREAKS": "53e0faa9d5ca8225fd55a29a974eab50297e3384ab4ace8f118d68a680796e8f",
        "test_s1_the_checks_fail_on_a_broken_copy": "c82fc8c83cd2b43e6fddd871593e537b4e507f0bca47dbde8f0d2b608c408cb4",
    },
    "tests/unit/test_y26_view_texts_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "VIEWS": "5c4b45bbc5c74df16cb2ecf8763b175b6b748545a45c3b3376220a1d676c450d",
        "SCAN_TEST": "13a9f66e886fa3796ec04a2ba6a6120b7bff9703c432b643235c8cc648d867ca",
        "require_toolchain": "6e4b08a62eeef6837b587c1f911714ddf1c8d4dff2b592e396e346ac70061278",
        "vitest_env": "1324076de073c900cfa6a891545991264901b2bd6648bb99bc91cca928381df3",
        "run_vitest": "cbe725b19b99c5d73381c5f29ef2df8d0072ab86c52f10a595151188a4ef151f",
        "view_test_files": "a7476eb208986d4e6bb4c785708da4d41548125774e4c7f8057e023a5a588e0d",
        "scan_result": "3fb96bb87abc4a159f67a7ded04caf36e14d35a4121e9f4dfcc64faf7d0c2089",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "tsc": "f28831351b0fcc9cd6ff0f8f812e2edd9d35301617cf25ecb38c64f0d541bf79",
        "test_s1_the_key_match_of_a_view_is_a_compile_error": "d5438529d2eca79c49ac36962725ce07b8b439ff7f5bf29c3ab480f5f93d07e3",
        "WRITTEN_BACK": "9ba7a27642f04972e348291cf96d2a8248cd98c0e70076223aa3ec7b6d4e178b",
        "test_s1_the_scan_fails_when_a_text_is_written_back_into_a_view": "d39088075d8ab184167e5f2eb050c322448bf03d5689d082952f6f98b2628f23",
    },
    "tests/unit/test_y27_getting_started_i18n_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "FILES": "c37cd1c62394d05f3b262241bc6d390ba3e82f5f669cd9a8e04bebc011b1bc90",
        "I18N": "06f4ad743b2afbac05e40f12e04af8f21fb6a7caed8272f9ff7d5f7402f54326",
        "require_toolchain": "60f15499dd63ad811eea493e4b4fd6de4fcaf14376afee02c8484a8d0cd9d693",
        "run_vitest": "a3b64719bb941ab89b5cced3d6264efc25c9c34bb393ecfce0cd15f8c9c7b04c",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "BREAKS": "e85d1de7111edb55bb4b0e9af27c25ad0cd7468addec8472d927a7a5f8807389",
        "test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken": "70c1a4e3fa4ac90f49f1122fce3de53c1d5d579412a8da1e53c888f6c6d6b4d1",
    },
    "tests/unit/test_y29_view_texts_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "VIEWS": "f877ab8af2d5fcc9842aed2574189a9285c132c7436c7534255799a9302dc0fe",
        "require_toolchain": "b152472dfff547228b23ef692a9c20fd0708ab3c0950e3de8ed8c053557f6625",
        "run_vitest": "c12cde69b146cc408042d528c8fc2389347ce0d692b69b24af3d67fe7cb70758",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "tsc_errors": "e8954bf1bfae9b45d2d058ff73440f8c355aa6ea0e6c1014a0e71b421ebf95de",
        "test_s1_the_key_match_is_a_compile_error": "09cefb68a258d45c1cf6776ff3919d971323957f39d97dbb13de44f11604363d",
        "WRITTEN_BACK": "e249c6f5a3c984840d08d7ca4d479dd130f6e961f31ae672988f59ea6b204750",
        "test_the_scan_fails_when_a_text_is_written_back_into_the_view": "1b7e51e19c7fb9c6ab4b2bd6a4f5225ab4e27929d122fd9c2c25a6d80ef6e958",
        "test_the_key_check_fails_when_a_key_is_missing_from_japanese_at_run_time": "70fa5221f6761396165ea9061f5eb6fa72cab8d52c6bf876505d388a311f6f79",
    },
    "tests/unit/test_y30_chart_texts_mutations.py": {
        "ROOT": "73372fd447b30aade264ee8dba8a4340f1b63ed144ea01dc1a1a2953c8cfabe1",
        "CONSOLE": "52e3254f11268cece8a5e3edecaecb544c995948ae8b640f8688a61aebb34c12",
        "FILE": "955cc9b4782f8be973af248a341da107d01223d00d7a12743fbe7c0fd4b48af9",
        "require_toolchain": "09c7bbfe8d89dea3b962b44480a9822b190ba0f0d7f866842c21c73280b1976d",
        "run_vitest": "0ace0f36ab74459c6eb0d3b11076684b16dd9bcc892499874b4574be504d7cee",
        "copy_console": "8a1bb45d8d5eb688dc779ce42fe7e4d524dc88124dde53d590f0b08bbc7902e9",
        "edit": "ce35c155c41546c4fff22263f706d4e857a44b3a119ee85ef216dd3cb70593ab",
        "failed_names": "15e79d991aba68e708d077d7c5fd3863cfb265cdba18f55602986b2190f9227f",
        "test_an_english_text_put_back_into_a_chart_fails_the_scan": "a2c451a1f9c52c80a07f68ca8efbe4f07a413fc7c66c1e3d4b05aa9ce053c386",
        "test_a_key_missing_from_the_japanese_catalog_or_a_dropped_placeholder_is_caught": "1886286c7169047d25bcbae410581bb0d3f3e179f51215a9b963d6bb83ef815f",
    },
}


# ----------------------------------------------------------------------------- the structural scan

TOOLS = frozenset({"vitest", "npm", "npx", "node", "tsc", "eslint", "vite"})
RUNNERS = frozenset({"run_console_check", "run_in_group"})  # mlops_factory.console.webcheck
WRITES = frozenset({"write_text", "write_bytes", "unlink"})


def _name(call: ast.Call) -> str:
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _strings(node: ast.AST) -> set[str]:
    return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def _is_src(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and (node.value == "src" or node.value.startswith("src/"))
    )


def _into_src(node: ast.AST) -> bool:
    """`<path> / "src"`, `<path> / "src/App.tsx"` or `<path>.joinpath("src", ...)`."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _is_src(node.right)
    if isinstance(node, ast.Call) and _name(node) == "joinpath" and node.args:
        return _is_src(node.args[0])
    return False


def own_marks(fn: ast.AST) -> set[str]:
    """What one function does itself: `copy` (the console without its node_modules, or I02's shared checked
    copy), `run` (a console tool), `src_write` (a write in a function that builds a path into `src`: see `_into_src`)."""
    marks: set[str] = set()
    writes = False
    for n in ast.walk(fn):
        if not isinstance(n, ast.Call):
            continue
        name = _name(n)
        if (name == "copytree" and "node_modules" in _strings(n)) or name == "check_copy":
            marks.add("copy")
        if name in RUNNERS or _strings(n) & TOOLS:
            marks.add("run")
        writes = writes or name in WRITES
    if writes and any(_into_src(n) for n in ast.walk(fn)):
        marks.add("src_write")
    return marks


def mutation_tests(source: str) -> set[str]:
    """The test functions of a module that reach a console copy, a write into its `src` and a console tool."""
    tree = ast.parse(source)
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    def reached(fn: ast.FunctionDef) -> set[str]:
        names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        names |= {a.arg for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) for a in n.args.args}
        return (names & defs.keys()) - {fn.name}

    found: set[str] = set()
    for name in defs:
        if not name.startswith("test"):
            continue
        seen: set[str] = set()
        todo, marks = [name], set()
        while todo:
            current = todo.pop()
            if current in seen:
                continue
            seen.add(current)
            marks |= own_marks(defs[current])
            todo.extend(reached(defs[current]))
        if {"copy", "run", "src_write"} <= marks:
            found.add(name)
    return found


def scanned_files() -> list[Path]:
    return sorted(f for tier in SCANNED_TIERS for f in (ROOT / "tests" / tier).glob("test_*.py"))


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def mutation_files() -> set[str]:
    return {rel(p) for p in ROOT.glob(MUTATION_GLOB)}


def origin(mutation_file: str) -> str:
    return mutation_file.removesuffix("_mutations.py") + ".py"


# ----------------------------------------------------------------------------- the scan itself

SYNTHETIC = """
import shutil, subprocess
from pathlib import Path

CONSOLE = Path("console")

def copy_console(dest):
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    return dest

def break_source(copy, rel):
    path = copy / "src" / rel
    path.write_text("broken", encoding="utf-8")

def run_vitest(cwd):
    return subprocess.run(["npx", "--no-install", "vitest", "run"], cwd=cwd)

@pytest.fixture
def console_copy(tmp_path):
    return copy_console(tmp_path / "console")

def test_helpers(tmp_path):
    copy = copy_console(tmp_path / "console")
    break_source(copy, "App.tsx")
    run_vitest(copy)

def test_fixture_and_inline(console_copy):
    (console_copy / "src" / "App.tsx").unlink()
    subprocess.run(["npm", "run", "lint"], cwd=console_copy)

def test_no_break(tmp_path):
    run_vitest(copy_console(tmp_path / "console"))

def test_writes_outside_the_copy(tmp_path):
    copy = copy_console(tmp_path / "console")
    (tmp_path / "spec.json").write_text("{}", encoding="utf-8")
    run_vitest(copy)

def test_no_tool(tmp_path):
    break_source(copy_console(tmp_path / "console"), "App.tsx")

def test_no_copy(tmp_path):
    break_source(tmp_path, "App.tsx")
    run_vitest(tmp_path)

def test_a_copy_of_something_else(tmp_path):
    shutil.copytree(Path("project"), tmp_path / "p")
    break_source(tmp_path / "p", "x.ts")
    run_vitest(tmp_path / "p")

def test_a_path_with_src_in_one_string(console_copy):
    (console_copy / "src/api/generated/schema.ts").write_text("broken", encoding="utf-8")
    subprocess.run(["node", "scripts/api.mjs", "check"], cwd=console_copy)

def test_joinpath(console_copy):
    console_copy.joinpath("src", "App.tsx").write_text("broken", encoding="utf-8")
    subprocess.run(["npx", "tsc", "--noEmit"], cwd=console_copy)

def test_a_name_that_only_starts_like_src(console_copy):
    (console_copy / "srcset.json").write_text("{}", encoding="utf-8")
    console_copy.joinpath("source", "App.tsx").write_text("x", encoding="utf-8")
    run_vitest(console_copy)
"""


def test_s1_the_scan_needs_a_console_copy_a_write_into_its_src_and_a_tool() -> None:
    assert mutation_tests(SYNTHETIC) == {
        "test_helpers",
        "test_fixture_and_inline",
        "test_a_path_with_src_in_one_string",
        "test_joinpath",
    }


def test_s1_the_scan_finds_every_test_of_the_mutation_files_and_not_the_copies_that_break_nothing() -> None:
    for mutation_file in sorted(mutation_files()):
        source = (ROOT / mutation_file).read_text(encoding="utf-8")
        tests = {
            n.name
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test")
        }
        assert tests, f"{mutation_file} has no test"
        assert mutation_tests(source) == tests, (
            f"{mutation_file}: not a mutation test: {tests - mutation_tests(source)}"
        )
    for node_id in COPY_WITHOUT_BREAKING:
        path, name = node_id.split("::")
        source = (ROOT / path).read_text(encoding="utf-8")
        tree = ast.parse(source)
        assert name in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}, f"{node_id} is gone"
        assert name not in mutation_tests(source), f"{node_id} breaks no source of the copy"


def test_s1_no_copy_and_break_test_is_left_outside_the_mutation_files() -> None:
    mutation = mutation_files()
    outside = {
        f"{rel(path)}::{name}"
        for path in scanned_files()
        if rel(path) not in mutation and path.name != Path(__file__).name
        for name in mutation_tests(path.read_text(encoding="utf-8"))
    }
    left = sorted(outside - NOT_SPLIT.keys())
    assert not left, f"move these into the mutation file next to their file (I03): {left}"
    stale = sorted(NOT_SPLIT.keys() - outside)
    assert not stale, f"NOT_SPLIT names tests the scan no longer finds there (remove them): {stale}"


def definition_digests(source: str) -> dict[str, str]:
    """SHA-256 of the source text of each top-level definition (function with its decorators, class,
    assignment), keyed by its name: a dropped assertion or changed parametrize data changes it."""
    lines = source.splitlines()
    out: dict[str, str] = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign):
            name = ",".join(ast.unparse(t) for t in node.targets)
        elif isinstance(node, ast.AnnAssign):
            name = ast.unparse(node.target)
        else:
            continue
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
        text = "\n".join(lines[start - 1 : node.end_lineno])
        out[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return out


def test_s1_every_definition_of_the_mutation_files_is_the_one_at_head() -> None:
    assert set(DIGESTS) == mutation_files()
    for mutation_file, expected in DIGESTS.items():
        got = definition_digests((ROOT / mutation_file).read_text(encoding="utf-8"))
        changed = sorted(k for k in expected.keys() & got.keys() if expected[k] != got[k])
        assert not changed, f"{mutation_file}: changed since the split: {changed}"
        assert got.keys() == expected.keys(), (
            f"{mutation_file}: added {sorted(got.keys() - expected.keys())}, "
            f"removed {sorted(expected.keys() - got.keys())}"
        )


def test_s1_the_digest_check_is_not_blind() -> None:
    mutation_file = "tests/unit/test_y13_info_chips_mutations.py"
    source = (ROOT / mutation_file).read_text(encoding="utf-8")
    assert definition_digests(source) == DIGESTS[mutation_file]
    weakened = source.replace('    assert report["exit_code"] != 0\n', "", 1)
    assert weakened != source
    other_data = source.replace('"closes on Escape and puts the focus back on its button"', '"closes"', 1)
    assert other_data != source
    for changed in (weakened, other_data):
        got = definition_digests(changed)
        assert [k for k in got if got[k] != DIGESTS[mutation_file][k]], "a weakened test kept its digest"


# ----------------------------------------------------------------------------- S1: the same tests run


def _without_xdist_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_XDIST", "PYTEST_CURRENT_TEST"))}
    env["FACTORY_NO_NETWORK"] = "1"
    return env


@pytest.fixture(scope="module")
def collected() -> list[str]:
    """Every node id `pytest --collect-only -q` lists for the three tiers (a fresh process, no workers)."""
    run = subprocess.run(
        # no `-p no:xdist`: xdist registers the `xdist_group` mark, which --strict-markers then refuses
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *COLLECTED_TIERS],
        cwd=ROOT,
        env=_without_xdist_env(),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert run.returncode == 0, (run.stdout[-2000:], run.stderr[-2000:])
    ids = [line.strip() for line in run.stdout.splitlines() if ".py::" in line]
    assert ids, run.stdout[-2000:]
    return ids


def by_file(ids: Iterable[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for node_id in ids:
        path, test = node_id.split("::", 1)
        out.setdefault(path, []).append(test)
    return out


def test_s1_the_mutation_files_collect_exactly_the_tests_that_were_split(collected: list[str]) -> None:
    files = by_file(collected)
    mutation = mutation_files()
    assert mutation, "no mutation file"
    assert mutation <= files.keys(), f"not collected: {sorted(mutation - files.keys())}"
    now = Counter((origin(path), test) for path in mutation for test in files[path])
    before = Counter((path, test) for path, tests in BASELINE.items() for test in tests)
    assert sum(before.values()) == 270
    assert now == before, {
        "lost": sorted((before - now).elements()),
        "new": sorted((now - before).elements()),
    }


def test_s1_no_split_test_is_still_collected_where_it_came_from(collected: list[str]) -> None:
    files = by_file(collected)
    for path, tests in BASELINE.items():
        assert path in files, f"{path} is no longer collected"
        doubled = sorted(set(tests) & set(files[path]))
        assert not doubled, f"{path} still has {doubled}"


# ----------------------------------------------------------------------------- S2: the map

SOURCE_NAME = re.compile(r"^[\w./@-]+\.(?:tsx?|css|json|mjs)$")


def console_sources() -> list[str]:
    return sorted(rel(p) for p in CONSOLE_SRC.rglob("*") if p.is_file())


def named_sources(source: str, sources: list[str]) -> list[set[str]]:
    """For each string of the file that names a console source that is not a test (`views/Cases.tsx`, `number.ts`
    of the format directory, a `rel` parameter), the console files it can mean."""
    out: list[set[str]] = []
    for text in sorted(_strings(ast.parse(source))):
        if not SOURCE_NAME.match(text) or ".test." in text or text.startswith("src/"):
            continue
        meant = {s for s in sources if s.endswith("/" + text.lstrip("./"))}
        if meant:
            out.append(meant)
    return out


def is_named_in(path: str, source: str) -> bool:
    if path.endswith(".py"):
        return path.removeprefix("src/").removesuffix(".py").replace("/", ".") in source
    p = Path(path)
    constants = _strings(ast.parse(source))
    return path.removeprefix("console/src/") in source or p.name in constants or p.stem in constants


def test_s2_every_mutation_file_is_in_the_map_and_sits_next_to_the_file_it_came_from() -> None:
    assert set(MUTATION_MAP) == mutation_files()
    for mutation_file, guarded in MUTATION_MAP.items():
        assert MUTATION_NAME.match(mutation_file), mutation_file
        assert (ROOT / origin(mutation_file)).is_file(), f"{mutation_file}: {origin(mutation_file)} is gone"
        assert guarded and len(set(guarded)) == len(guarded), mutation_file
    assert {origin(f) for f in MUTATION_MAP} == set(BASELINE), (
        "a split file without a mutation file, or the reverse"
    )


def test_s2_every_guarded_source_exists_and_is_named_by_its_mutation_file() -> None:
    for mutation_file, guarded in MUTATION_MAP.items():
        source = (ROOT / mutation_file).read_text(encoding="utf-8")
        for path in guarded:
            assert (ROOT / path).is_file(), f"{mutation_file}: {path} does not exist"
            assert is_named_in(path, source), f"{mutation_file} does not name {path}"


def test_s2_every_console_source_a_mutation_file_names_is_in_the_map() -> None:
    sources = console_sources()
    for mutation_file, guarded in MUTATION_MAP.items():
        source = (ROOT / mutation_file).read_text(encoding="utf-8")
        missing = [sorted(meant) for meant in named_sources(source, sources) if not meant & set(guarded)]
        assert not missing, f"{mutation_file} breaks sources MUTATION_MAP does not list: {missing}"


def test_s2_the_map_check_is_not_blind() -> None:
    sources = console_sources()
    probe = 'BREAKS = [("views/Cases.tsx", "a", "b"), ("i18n/messages/ja/charts.ts", "c", "d")]\nRUN = ["src/views/Cases.test.tsx"]\n'
    assert named_sources(probe, sources) == [
        {"console/src/i18n/messages/ja/charts.ts"},
        {"console/src/views/Cases.tsx"},
    ]
    assert is_named_in("console/src/views/Cases.tsx", probe)
    assert not is_named_in("console/src/views/Ledger.tsx", probe)
    assert is_named_in("console/src/views/Search.tsx", 'WRITTEN_BACK = [("Search", "a", "b")]\n')
    assert is_named_in(
        "src/mlops_factory/console/webcheck.py", "from mlops_factory.console.webcheck import x\n"
    )
