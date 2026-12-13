/**
 * Y30-S2: every chart, rendered in English and in Japanese (ADR-0074 decision 2).
 *
 * Each scenario is a chart (or a placed chart) with data that reaches the texts of the chart: its title, legend, accessible
 * description (`<desc>`, `<title>`, `aria-label`), the toggle to the table, the table, and the notes of a gap. It is
 * rendered in both languages, the picture and the table (after the toggle), and:
 *  - `en` shows the English that the charts always showed (a golden list, written here from the tests that existed before
 *    the texts moved to the catalog) and no Japanese;
 *  - `ja` shows Japanese, holds no English sentence (three ASCII words in a row) outside a value or an identifier, and the
 *    states, digests and numbers read exactly as in `en`;
 *  - a value that was not measured is a gap in the words of its language (never a 0, never blank);
 *  - every message of the `charts` area is asked for in `ja` and in `en` by some scenario (or is named below with its reason),
 *    so a message that nothing renders, or that its caller fills wrongly, fails here.
 * The explanation chips are the glossary's (Y27), not the charts': they are left out of what is looked at.
 */
import { cleanup, fireEvent } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterAll, describe, expect, it, vi } from "vitest";
import type { Row, Scope } from "../api/client";
import { en } from "../i18n/messages/en";
import { consoleTexts, englishSentences, japaneseTexts } from "../i18n/mixed";
import type { Locale } from "../i18n/locale";
import { renderUi } from "../testing";
import {
  DIGEST_A,
  REL_A,
  REL_B,
  candidate,
  candidateItem,
  cases,
  inferenceGroup,
  loopItem,
  measured,
  notMeasured,
  permitRow,
  refused,
  releaseRow,
  row,
  search,
  stage,
  workflow,
} from "../testFixtures";
import { BarCompare, BlueGreenDiagram, LineageGraph, Meter, StageFlow, StateTimeline, TrendLine, MAX_DRAWN, OPTIMISTIC_TAG, OPTIMISTIC_TEXT, type BarItem, type TrendPoint } from "./index";
import { ChartFrame } from "./ChartFrame";
import { CapNote, MAX_CHARTS, MAX_METERS, NotChartedNote, PageNote } from "./placed/common";
import { BudgetMeter } from "./placed/Budget";
import { CasesChart } from "./placed/CasesChart";
import { DriftEvidence } from "./placed/Drift";
import { InferenceGroupLatency, InferenceLatency } from "./placed/Inference";
import { AsyncStatusBars, JobStateBars } from "./placed/JobStates";
import { CandidateLineage } from "./placed/Lineage";
import { LoopCounters } from "./placed/Loops";
import { ReleaseTimeline, RouteDiagrams } from "./placed/Routes";
import { LoopsTimeline, TrialsTrend } from "./placed/Search";
import { StageFlowOf } from "./placed/Stages";
import { budgetRows, driftRows, inferenceRows, operationRows, queueRows, routeRows, searchItems } from "./placed/placedFixtures";
import { NO_CHART_FOR, NOT_CHARTED } from "./placement";

// every message the charts ask for, with its language (the catalog function is the one the provider calls)
const asked = vi.hoisted(() => new Set<string>());
vi.mock("../i18n/translate", async (importOriginal) => {
  const real = await importOriginal<typeof import("../i18n/translate")>();
  return {
    ...real,
    translate: (locale: Locale, key: string, params?: Readonly<Record<string, string | number>>) => {
      asked.add(`${locale}:${key}`);
      return real.translate(locale, key as never, params);
    },
  };
});

const JAPANESE = /[぀-ヿ㐀-鿿]/;
const squash = (text: string) => text.replace(/\s+/g, " ").trim();

interface Shot {
  readonly chart: HTMLElement;
  readonly table: HTMLElement;
}

/** The chart as drawn, and the same chart after every toggle is pressed (the table), without the glossary's chips. */
function shoot(ui: ReactNode, locale: Locale): Shot {
  cleanup();
  const { container } = renderUi(ui, { locale });
  const grab = (): HTMLElement => {
    const copy = container.cloneNode(true) as HTMLElement;
    for (const skip of copy.querySelectorAll("[data-info-chip-wrap], [data-testid='location']")) skip.remove();
    return copy;
  };
  const chart = grab();
  for (const toggle of container.querySelectorAll<HTMLButtonElement>(".chart-toggle")) fireEvent.click(toggle);
  return { chart, table: grab() };
}

/** All the text of a chart as one string (its text nodes run together, as a screen reader's "all text" reads them), plus its `title`, `alt` and `aria-label`. */
const joined = (root: Element): string => [squash(root.textContent), ...consoleTexts(root)].join(" | ");

/** What a number, a digest or a state looks like on the page: the same in every language (a state is read from its attribute, which holds the ledger's own word). */
function values(root: Element): string[] {
  const shownOf = (el: Element): string => {
    const copy = el.cloneNode(true) as Element; // a mark carries its `<title>` (console text): the value is what is drawn
    for (const title of copy.querySelectorAll("title")) title.remove();
    return squash(copy.textContent);
  };
  const numbers = [...root.querySelectorAll("[data-chart-value], [data-table-value], code")].map(
    (el) => `${el.getAttribute("data-chart-value") ?? el.getAttribute("data-table-value") ?? "code"}=${shownOf(el)}`,
  );
  const states = [...root.querySelectorAll("[data-stage-status], [data-condition], [data-recorded], [data-receives]")].map((el) =>
    ["data-stage-status", "data-condition", "data-recorded", "data-receives"].map((name) => el.getAttribute(name)).join("/"),
  );
  return [...numbers, ...states];
}

interface Scenario {
  readonly name: string;
  readonly ui: (locale: Locale) => ReactNode;
  /** English the page must show (the picture, the notes or the table), exactly as it always read. */
  readonly english: readonly string[];
  /** Japanese the page must show. */
  readonly japanese: readonly string[];
  /** A ledger value of three words that sits in the sentence (it is a value, not console text): not counted as an English sentence. */
  readonly ignore?: RegExp;
}

const m = (amount: number, low?: number, high?: number): BarItem["datum"] => ({
  kind: "measured",
  amount,
  ...(low === undefined || high === undefined ? {} : { interval: { low, high } }),
});

const bars: BarItem[] = [
  { id: "a", label: "A", datum: m(0.8, 0.7, 0.9), role: "candidate" },
  { id: "b", label: "B", datum: m(0.7), role: "baseline" },
  { id: "c", label: "C", datum: { kind: "not_measured", reason: "not_arrived" }, role: "other" },
  { id: "d", label: "D", datum: { kind: "refused", reason: "integrity_mismatch" } },
  { id: "e", label: "E", datum: m(0.5, 0.6, 0.9) },
  { id: "f", label: "F", datum: { kind: "not_numeric" } },
  { id: "g", label: "G", datum: { kind: "measured", amount: Number.NaN } },
  { id: "h", label: "H", datum: { kind: "not_measured" } },
];

const w = (amount: number) => ({ kind: "measured", amount }) as const;
const SLOT_B = { slot: "blue", status: "active", version: 7, digest: `sha256:${"ab".repeat(32)}`, weight: w(100) } as const;
const SLOT_G = { slot: "green", status: "green_ready", version: "v8", digest: `sha256:${"cd".repeat(32)}`, weight: w(0) } as const;

const points = (n: number, make: (i: number) => TrendPoint["datum"], kept: (i: number) => boolean = () => false): TrendPoint[] =>
  Array.from({ length: n }, (_, i) => ({ id: `p${String(i)}`, x: i + 1, datum: make(i), kept: kept(i) }));

const trendProps = { title: "Dev", term: "concept.search" as const, xKind: "trial" as const, xName: "trial", axisName: "dev", direction: "higher_is_better" as const };

const modelScope: Scope = { applied: "filtered", project: "anomaly_demo", model: "iforest", unfiltered_sections: [] };
const route = (name: string, role: string, upstream: string, extra: Partial<Row["dimensions"]> = {}): Row =>
  row(`row-r-${name}-${role}`, { section: "routes", family: "release", dimensions: { case: name, role, release_id: REL_B, candidate: DIGEST_A, upstream, ...extra }, values: [measured("route_generation", 2, "generation")] });

const SCENARIOS: Scenario[] = [
  {
    name: "BarCompare, horizontal: roles, gaps, an interval that is not valid, a reference, a direction and the optimistic note",
    ui: () => (
      <BarCompare title="Score" term="concept.search" direction="higher_is_better" axisName="ap" unit="ratio" items={bars} reference={{ label: "Base", amount: 0.6 }} optimistic />
    ),
    english: [
      "Horizontal bar chart of ap, in ratio: 8 items, 3 measured.",
      "The axis runs from",
      "Higher is better.",
      "Optimistic: dev values picked as the best of many trials look better than they are.",
      "optimistic dev values (best of many trials)",
      "Show as table",
      "interval not valid",
      "95% CI",
      "Reference line: Base at 0.6.",
      "solid bar: candidate; outlined dashed bar: baseline; grey bar: other; whisker: 95% interval",
      "C: not measured, not arrived (drawn as a hatched marker, never as 0)",
      "D: refused, integrity mismatch (drawn as a hatched marker, never as 0)",
      "F: not numeric, the value is not a number (drawn as a hatched marker, never as 0)",
      "G: not numeric, not a finite number",
      "H: not measured, no reason given",
      "E: the 95% interval does not contain the value, so it is not drawn",
      "Value (ap, ratio)",
      "Base (reference line)",
      "not applicable",
      "95% CI low",
      "Show as chart",
    ],
    japanese: [
      "ap（単位: ratio）の横棒グラフ: 8項目、うち3件が測定済みです。",
      "値が大きいほど良い。",
      "楽観的:",
      "区間が無効",
      "95%区間",
      "基準線: Base、値は0.6です。",
      "実線の棒: 候補",
      "C: 未測定、not_arrived (斜線の印で表示。0としては表示しません)",
      "D: 拒否、integrity_mismatch",
      "F: 数値ではない、値が数ではありません",
      "G: 数値ではない、有限の数ではありません",
      "H: 未測定、理由の記載なし",
      "E: 95%区間が値を含まないため、描画していません",
      "値 (ap、ratio)",
      "Base (基準線)",
      "対象外",
      "図で表示",
    ],
  },
  {
    name: "BarCompare, vertical, and a vertical chart with too many bars that falls back to horizontal",
    ui: () => (
      <>
        <BarCompare title="V4" term="concept.search" direction="lower_is_better" axisName="ms" orientation="vertical" items={bars.slice(0, 5)} />
        <BarCompare title="V8" term="concept.search" direction={null} axisName="ms" orientation="vertical" items={bars} />
      </>
    ),
    english: ["Vertical bar chart of ms: 5 items, 3 measured.", "Lower is better.", "CI invalid", "Drawn horizontally because there are too many bars to stand side by side.", "Horizontal bar chart of ms: 8 items"],
    japanese: ["msの縦棒グラフ: 5項目、うち3件が測定済みです。", "値が小さいほど良い。", "区間無効", "棒が多く縦に並べられないため、横向きで描画しています。", "msの横棒グラフ: 8項目"],
  },
  {
    name: "BarCompare with one item, and with nothing measured",
    ui: () => (
      <>
        <BarCompare title="One" term="concept.search" direction={null} axisName="n" items={[{ id: "a", label: "A", datum: m(3) }]} />
        <BarCompare title="Gaps" term="concept.search" direction={null} axisName="n" items={[bars[2] ?? bars[0] ?? { id: "x", label: "X", datum: m(0) }]} />
      </>
    ),
    english: ["Horizontal bar chart of n: 1 item, 1 measured.", "No axis is drawn: nothing is measured.", "Nothing to draw as bars: no value is measured, so no axis is drawn.", "1 not drawn as a bar because it has no value (not measured, refused or not numeric)."],
    japanese: ["nの横棒グラフ: 1項目、うち1件が測定済みです。", "測定された値がないため、軸は描画していません。", "棒として描画するものがありません: 測定された値がないため、軸も描画していません。", "1件は値がない (未測定・拒否・数値ではない) ため、棒としては描画していません。"],
  },
  {
    name: "ChartFrame: no data (with and without a text) and not drawn",
    ui: () => (
      <>
        <BarCompare title="Empty" term="concept.search" direction={null} axisName="n" items={[]} emptyText="Nothing here" />
        <BarCompare title="Blank" term="concept.search" direction={null} axisName="n" items={[]} />
        <BarCompare title="Mixed" term="concept.search" direction={null} axisName="n" items={[{ id: "a", label: "A", datum: m(1) }]} notDrawn="Because" />
        <ChartFrame kind="x" title="Frame" term="concept.search" desc="d" empty height={10} table={null}>
          {null}
        </ChartFrame>
      </>
    ),
    english: ["Empty: no data. Nothing here", "No data: Nothing here", "Blank: no data. Nothing is recorded to draw.", "No data: nothing is recorded to draw.", "Mixed: not drawn. Because", "Not drawn: Because", "Not drawn"],
    japanese: ["Empty: データなし。Nothing here", "データなし: Nothing here", "Blank: データなし。描画する記録がありません。", "データなし: 描画する記録がありません。", "Mixed: 描画しません。Because", "描画しません: Because"],
  },
  {
    name: "Meter: every condition, a held amount, gaps, a unit conflict, no unit",
    ui: () => (
      <>
        <Meter
          title="Budget"
          term="concept.search"
          items={[
            { id: "w", label: "Within", used: m(3), held: m(1), limit: m(10), unit: "USD" },
            { id: "n", label: "Near", used: m(8), held: m(1), limit: m(10), unit: "USD" },
            { id: "o", label: "Over", used: m(12), held: m(0), limit: m(10) },
            { id: "z", label: "Zero", used: m(1), held: m(0), limit: m(0) },
            { id: "u", label: "NoUsed", used: { kind: "not_measured", reason: "not_arrived" }, held: { kind: "refused", reason: "unreadable" }, limit: m(5) },
            { id: "l", label: "NoLimit", used: m(1), held: m(0), limit: { kind: "not_measured", reason: "not_recorded" } },
            { id: "c", label: "Units", used: m(1), held: m(0), limit: m(2), unitConflict: "used and limit are in different units" },
          ]}
        />
        <Meter title="Plain" term="concept.search" items={[{ id: "p", label: "Plain", used: m(1), limit: m(4) }]} />
      </>
    ),
    english: [
      "Meters of used against a limit: 7 meters.",
      "Within: within the limit, 40% of the limit.",
      "Near: near the limit",
      "Over: over the limit",
      "Zero: no share of the limit",
      "NoUsed: not computed, a value is missing.",
      "Units: not computed, used and limit are in different units.",
      "Track: the limit. Fill: the used part. Dashed outline: the held part (reserved, not yet settled); the condition counts used plus held, as the ledger's check does.",
      "Triangle: near the limit (from 80% of it).",
      "NoUsed, used: not measured: not arrived (hatched, never 0)",
      "NoUsed, held: refused: unreadable (hatched, never 0)",
      "NoLimit, limit: not measured: not recorded (hatched, never 0)",
      "no condition: a value is missing",
      "no condition: used and limit are in different units",
      "used 3 + held 1 of 10 USD (40%)",
      "used: not measured; held: refused; limit 5",
      "Share of the limit, used + held (%)",
      "no unit",
      "unknown (a value is missing)",
      "unknown (used and limit are in different units)",
      "not computed",
      "Budget: used and held against the limit",
      "Plain: used against the limit",
      "Share of the limit (%)",
    ],
    japanese: [
      "上限に対する使用量のメーター: 7個。",
      "Within: 上限内、上限の40%。",
      "Near: 上限に近い",
      "Over: 上限超過",
      "Zero: 上限に対する割合なし",
      "NoUsed: 算出なし、値が欠けています。",
      "Units: 算出なし、used and limit are in different units。",
      "トラック: 上限。塗り: 使用分。破線の枠: 保留分",
      "三角: 上限に近い (上限の80%から)",
      "NoUsed、使用: 未測定: not_arrived (斜線で表示。0とは表示しません)",
      "NoUsed、保留: 拒否: unreadable",
      "NoLimit、上限: 未測定: 記録なし",
      "判定なし: 値が欠けています",
      "使用 3 + 保留 1 / 上限 10 USD (40%)",
      "使用: 未測定; 保留: 拒否; 上限 5",
      "上限に対する割合、使用+保留 (%)",
      "単位なし",
      "不明 (値が欠けています)",
      "算出なし",
      "Plain: 上限に対する使用量",
    ],
    ignore: /used and limit a/,
  },
  {
    name: "StageFlow: every status, a duration that is a gap, one with no duration at all",
    ui: () => (
      <StageFlow
        title="Stages"
        term="concept.search"
        stages={[
          { id: "s1", label: "validate", status: "succeeded", seconds: m(1.5) },
          { id: "s2", label: "split", status: "ran", seconds: m(2) },
          { id: "s3", label: "features", status: "cache_hit", seconds: { kind: "not_measured", reason: "not_applicable" } },
          { id: "s4", label: "train", status: "failed", seconds: { kind: "refused", reason: "unreadable" } },
          { id: "s5", label: "predict", status: "running", seconds: null },
          { id: "s6", label: "evaluate", status: "pending" },
          { id: "s7", label: "report", status: "cancelled", seconds: { kind: "not_numeric", reason: { key: "charts.reason.not_seconds", params: { unit: "mib" } } } },
          { id: "s8", label: "deploy", status: "unknown", seconds: { kind: "not_measured", reason: "not_recorded" } },
        ]}
      />
    ),
    english: [
      "Pipeline of 8 stages, in order:",
      "validate (succeeded), split (ran), features (cache hit)",
      "deploy (not recorded)",
      "1.5 s",
      "time not recorded",
      "Check: succeeded or ran. Two squares: cache hit. Cross: failed. Triangle: running. Empty circle: pending. Slash: cancelled. Question mark: not recorded.",
      "features: duration not measured: not applicable (shown as words, never 0)",
      "report: duration not numeric: the unit is mib, not seconds (shown as words, never 0)",
      "Duration (s)",
      "Stages: the stages",
    ],
    japanese: [
      "パイプラインは8個のstageで、順に:",
      "features (キャッシュヒット)",
      "deploy (記録なし)",
      "1.5 秒",
      "所要時間の記録なし",
      "チェックマーク: succeeded または ran。重なった二つの四角: キャッシュヒット。",
      "斜めの線: cancelled",
      "features: 所要時間 未測定: not_applicable (文字で表示。0とは表示しません)",
      "report: 所要時間 数値ではない: 単位がmibで、秒ではありません",
      "所要時間 (秒)",
      "Stages: 各stage",
    ],
  },
  {
    name: "StateTimeline: with and without a time, the current state, a note",
    ui: () => (
      <StateTimeline
        title="Ops"
        term="concept.search"
        events={[
          { id: "e1", status: "Exploring", at: "2026-11-20T10:00:00Z", note: "deploy" },
          { id: "e2", status: "green_ready", at: null },
          { id: "e3", status: "completed", at: "2026-11-21T09:30:00Z", current: true },
        ]}
      />
    ),
    english: [
      "State timeline with 3 transitions in recorded order:",
      "completed (",
      "), current",
      "Solid ring: a time was recorded. Dashed ring: time not recorded. Double ring: the current state.",
      "green_ready: time not recorded (shown as words, not as a time)",
      "completed (current)",
      "no note",
      "Ops: the transitions",
    ],
    japanese: ["状態の時系列は3件の遷移を記録順に並べたものです:", "、現在の状態", "実線の輪: 時刻の記録あり。破線の輪: 時刻の記録なし。二重の輪: 現在の状態。", "green_ready: 時刻の記録なし (時刻ではなく文字で表示)", "completed (現在)", "備考なし", "Ops: 各遷移"],
  },
  {
    name: "LineageGraph: kinds, a node that is not recorded, a node named only by an edge, statuses, links, a cycle",
    ui: () => (
      <LineageGraph
        title="Lineage"
        term="concept.search"
        nodes={[
          { id: "a", label: "Data", kind: "data", ref: "sha256:aaaa", to: "/models/x" },
          { id: "b", label: "Split", kind: "split", recorded: false },
          { id: "c", label: "Cand", kind: "candidate", ref: DIGEST_A, status: "integrity verified" },
          { id: "d", label: "Perm", kind: "permit", ref: "permit-1", status: null },
          { id: "f", label: "Rel", kind: "release", status: "record_current" },
          { id: "g", label: "Odd", kind: "oddity", ref: null },
        ]}
        edges={[
          { from: "a", to: "b", label: "made" },
          { from: "b", to: "c" },
          { from: "c", to: "d" },
          { from: "d", to: "f" },
          { from: "f", to: "c" },
          { from: "g", to: "ghost" },
        ]}
      />
    ),
    english: [
      "Lineage graph with 7 nodes and 6 edges, drawn top to bottom.",
      "Data to Split (made)",
      "2 nodes are not recorded, drawn dashed.",
      "Status as recorded: Cand integrity verified; Perm status not recorded; Rel record current",
      "The edges contain a cycle: the order of the boxes is a best effort.",
      "Solid box: recorded. Dashed box: not recorded. Arrow: from what was used to what was made.",
      "The recorded edges contain a cycle, so the boxes are not in a clean order.",
      "Open a node",
      "Data (data)",
      "no reference",
      "no status for this kind",
      "status not recorded",
      "no label",
      "Lineage: the nodes",
      "Lineage: the edges",
      "Reference",
    ],
    japanese: [
      "系譜の図はノード7個と矢印6本で、上から下へ描いています。",
      "DataからSplitへ",
      "2個のノードは記録がなく、破線で描いています。",
      "記録された状態: Cand integrity verified; Perm 状態の記録なし; Rel record_current",
      "矢印に循環があるため、箱の順序は可能な範囲の並びです。",
      "実線の箱: 記録あり。破線の箱: 記録なし。矢印: 使われたものから作られたものへ。",
      "記録された矢印に循環があるため、箱は整った順序では並んでいません。",
      "ノードを開く",
      "Data (データ)",
      "参照なし",
      "この種類に状態はありません",
      "ラベルなし",
      "Lineage: ノード",
      "Lineage: 矢印",
      "参照",
    ],
    ignore: /integrity verified|record current/,
  },
  {
    name: "TrendLine: kept points, gaps, an interval that is not valid, the optimistic note, one point, and the lists cut at 20",
    ui: (locale) => (
      <>
        <TrendLine
          {...trendProps}
          keptWord={locale === "en" ? "adopted or kept" : "採用または保持"}
          optimistic
          unit="ratio"
          points={[
            { id: "a", x: 1, datum: m(1, 0.5, 1.5), kept: true },
            { id: "b", x: 2, datum: { kind: "not_measured", reason: "trial pruned" } },
            { id: "c", x: 3, datum: m(2, 2.5, 3) },
            { id: "d", x: 4, datum: m(3) },
          ]}
        />
        <TrendLine {...trendProps} title="Single" points={points(1, () => m(1))} />
        <TrendLine {...trendProps} title="Many" points={points(50, (i) => (i % 2 === 0 ? { kind: "not_measured", reason: "x" } : m(i)), (i) => i % 2 === 1)} />
        <TrendLine {...trendProps} title="Time" xKind="time" xName="time" points={[{ id: "t1", x: "2026-11-20T10:00:00Z", datum: m(1) }, { id: "t2", x: "2026-11-21T10:00:00Z", datum: m(2), keptUnknown: true }]} />
        <TrendLine {...trendProps} title="Gaps" direction={null} points={points(2, () => ({ kind: "refused", reason: "unreadable" }))} />
      </>
    ),
    english: [
      "Line chart of dev, in ratio over trial: 4 points in recorded order, 3 with a value.",
      "Line chart of dev over trial: 1 point in recorded order, 1 with a value.",
      "The value axis runs from",
      "1 adopted or kept point is marked with a diamond.",
      "1 with no value (not measured, refused or not numeric): the line is broken there and nothing is drawn as 0.",
      "1 95% interval is not drawn because it does not contain the value.",
      "Optimistic: dev values picked as the best of many trials",
      "Dot: a value. Diamond: adopted or kept. Shaded band: 95% interval. No band or whisker where the interval is not valid (listed below). Hatched column: no value.",
      "adopted or kept: trial 1 = 1",
      "trial 2: not measured: trial pruned (a hatched column, never 0)",
      "trial 3: the 95% interval does not contain the value, so it is not drawn",
      "and 5 more: see the table",
      "Nothing to draw as a line: no point has a value, so no axis is drawn.",
      "No axis is drawn: no point has a value.",
      "time (evenly spaced, in recorded order)",
      "Dev: the values of the points",
      "95% CI high",
      "not known",
    ],
    japanese: [
      "dev（単位: ratio）のtrialごとの折れ線グラフ: 記録順に4点、うち3点が値を持ちます。",
      "devのtrialごとの折れ線グラフ: 記録順に1点、うち1点が値を持ちます。",
      "値の軸は",
      "採用または保持の点1個を菱形で示しています。",
      "1点は値がありません (未測定・拒否・数値ではない)。線はそこで途切れ、0としては描画しません。",
      "95%区間1件は、値を含まないため描画していません。",
      "楽観的:",
      "点: 値。 菱形: 採用または保持。 網掛けの帯: 95%区間。 区間が無効なものは帯もひげもありません (下に一覧)。 斜線の列: 値なし。",
      "trial 2: 未測定: trial pruned (斜線の列で表示。0とは表示しません)",
      "trial 3: 95%区間が値を含まないため、描画していません",
      "ほか5件: 表を参照",
      "線として描画するものがありません: 値を持つ点がないため、軸も描画していません。",
      "値を持つ点がないため、軸は描画していません。",
      "time (記録順に等間隔)",
      "Dev: 各点の値",
      "95%区間の上端",
      "不明",
    ],
  },
  {
    name: "TrendLine thinned: more points than the picture draws (with and without the missing ones)",
    ui: () => (
      <>
        <TrendLine {...trendProps} title="Long" points={points(MAX_DRAWN + 40, (i) => m(i % 7))} />
        <TrendLine {...trendProps} title="Longest" points={points(2 * MAX_DRAWN + 100, (i) => (i % 2 === 0 ? { kind: "not_measured", reason: "x" } : m(i % 7)))} />
      </>
    ),
    english: [
      `points (evenly sampled, plus the first, the last and every kept and missing point). The table has all ${String(MAX_DRAWN + 40)}.`,
      `points (evenly sampled, plus the first, the last and every kept point). The table has all ${String(2 * MAX_DRAWN + 100)}.`,
    ],
    japanese: [`表には${String(MAX_DRAWN + 40)}点すべてがあります。`, "最初の点、最後の点、すべての保持の点と値なしの点を加えたもの", "最初の点、最後の点、すべての保持の点を加えたもの"],
  },
  {
    name: "BlueGreenDiagram: both slots, the A/B experiment with its arms, a weight that is out of range",
    ui: () => (
      <BlueGreenDiagram
        title="Route"
        term="concept.search"
        routeGeneration={12}
        slots={[SLOT_B, SLOT_G]}
        ab={{ experimentId: "ab-1", status: "running", arms: [{ id: "c", label: "control", role: "control", weight: w(50) }, { id: "t", label: "treatment", role: null, weight: w(150) }] }}
      />
    ),
    english: [
      "Router with route generation 12, sending traffic to the Blue and Green slots.",
      "Blue slot: state active, route weight 100%.",
      "Green slot: state green_ready, route weight 0%.",
      "A/B experiment, a separate element from Blue-Green: control 50%, treatment not measured: outside 0 to 100.",
      "receives traffic",
      "no traffic",
      "route generation 12",
      "state: active",
      "version 7",
      "version v8",
      "A/B experiment (separate from Blue-Green)",
      "Square: Blue slot. Circle: Green slot. Thick border: the slot receives traffic.",
      "A/B arm treatment allocation: not measured: outside 0 to 100 (hatched, never 0)",
      "Route: the Blue and Green slots",
      "Route: the A/B experiment ab-1, state running (separate from Blue-Green)",
      "Route generation:",
      "Route weight (%)",
      "Receives traffic",
      "Allocation (%)",
    ],
    japanese: [
      "ルーターはルートの世代12で、トラフィックをBlueスロットとGreenスロットへ送ります。",
      "Blueスロット: 状態 active、ルートの重み 100%。",
      "A/B実験 (Blue/Greenとは別の要素): control 50%, treatment 未測定: 0〜100の範囲外。",
      "トラフィックを受ける",
      "トラフィックなし",
      "ルートの世代 12",
      "状態: active",
      "版 7",
      "A/B実験 (Blue/Greenとは別)",
      "四角: Blueスロット。丸: Greenスロット。太い枠: そのスロットがトラフィックを受けます。",
      "A/Bの群 treatment の割り当て: 未測定: 0〜100の範囲外",
      "Route: BlueスロットとGreenスロット",
      "Route: A/B実験 ab-1、状態 running (Blue/Greenとは別)",
      "ルートの世代:",
      "ルートの重み (%)",
      "トラフィックを受けるか",
      "割り当て (%)",
    ],
  },
  {
    name: "BlueGreenDiagram: nothing recorded (no generation, one slot, no weight, no digest, no A/B), and an A/B with no arms",
    ui: () => (
      <>
        <BlueGreenDiagram title="Bare" term="concept.search" slots={[{ slot: "blue" }]} ab={null} />
        <BlueGreenDiagram title="NoArms" term="concept.search" slots={[SLOT_B]} routeGeneration={null} ab={{ arms: [] }} />
      </>
    ),
    english: [
      "Router with route generation not recorded, sending traffic to the Blue and Green slots.",
      "Blue slot: state not recorded, route weight not recorded.",
      "Green slot: not recorded.",
      "A/B experiment, a separate element: not recorded.",
      "route generation not recorded",
      "state: not recorded",
      "version not recorded",
      "digest not recorded",
      "weight not recorded",
      "traffic not known",
      "A/B experiment: not recorded.",
      "no arms recorded",
      "not known",
    ],
    japanese: [
      "ルーターはルートの世代の記録がなく、トラフィックをBlueスロットとGreenスロットへ送ります。",
      "Blueスロット: 状態 記録なし、ルートの重み 記録なし。",
      "Greenスロット: 記録なし。",
      "A/B実験 (別の要素): 記録なし。",
      "ルートの世代の記録なし",
      "版の記録なし",
      "digestの記録なし",
      "重みの記録なし",
      "トラフィック不明",
      "A/B実験: 記録なし。",
      "群の記録なし",
      "不明",
    ],
  },
  {
    name: "placed: the budget (ledger and overview), with a held amount, an estimate, a cap and rows that are not meters",
    ui: () => {
      const many = Array.from({ length: MAX_METERS + 2 }, (_, i) => row(`row-bm${String(i)}`, { section: "budget", family: "budget", dimensions: { scope: `s${String(i)}`, dimension: "trials" }, values: [measured("limit", 10, "trials"), measured("committed", 1, "trials"), measured("held", 0, "trials")] }));
      return (
        <>
          <BudgetMeter rows={[...budgetRows().slice(0, 1), ...many]} where="ledger" />
          <BudgetMeter rows={many} where="overview" />
          <BudgetMeter rows={budgetRows().slice(4)} where="overview" />
          <BudgetMeter rows={[row("row-none", { section: "budget", dimensions: {}, values: [measured("committed", 1, "trials")] })]} where="ledger" />
        </>
      );
    },
    english: [
      "Budget: committed and held against its limit",
      "The ledger holds no limit with a committed amount to draw.",
      "Held is reserved and not yet settled: the ledger counts it against the limit, so the meter does too (remaining = limit - committed - held).",
      "Meters: the first 8 of 11 limits are drawn; the table above lists all of them.",
      "Meters: the first 8 of 10 limits are drawn; the Ledger screen lists all of them.",
      "1 other row of the budget answer has no committed amount (the Claude cost, the kill switch) and is not drawn as a meter.",
      "claude · llm usd estimated (estimated)",
      "no scope · no dimension",
    ],
    japanese: [
      "予算: 上限に対する確定分と保留分",
      "台帳に、確定額を持つ上限がないため、描画するものがありません。",
      "保留分は確保済みで未精算です。",
      "メーター: 上限11件のうち最初の8件を描画しています。上の表にすべてを一覧します。",
      "メーター: 上限10件のうち最初の8件を描画しています。台帳の画面にすべてを一覧します。",
      "予算の応答のほかの1行は確定額がなく (Claudeの費用、kill switch)、メーターとしては描画していません。",
      "claude · llm_usd_estimated (推定)",
      "範囲なし · 次元なし",
    ],
    ignore: /llm usd estimated/,
  },
  {
    name: "placed: jobs by state (a queue, a cap, the asynchronous store in each state) and the candidates of each case",
    ui: () => (
      <>
        <JobStateBars rows={[...queueRows(), ...queueRows(), ...queueRows(), ...queueRows()]} />
        <AsyncStatusBars counts={[{ status: "failed", count: measured("count", 2) }, { status: "succeeded", count: measured("count", 5) }]} store="present" />
        <AsyncStatusBars counts={[]} store="present" caseFilter="anomaly_demo" />
        <AsyncStatusBars counts={null} store="absent" />
        <AsyncStatusBars counts={null} store="unreadable" />
        <CasesChart items={cases().items} />
        <CasesChart items={[]} />
      </>
    ),
    english: [
      "Jobs by state: operation train",
      "all jobs",
      "The bars are the counts the queue reports: \"all jobs\" is the queue's own total, and the states are counted separately (waiting at the dashboard's time, the others by the jobs' recorded state), so the five states need not add up to it. No figure is derived from them here.",
      `Charts: the first ${String(MAX_CHARTS)} of the 8 queue rows of this answer are drawn; the table lists all of them.`,
      "Inference jobs by status (all cases)",
      "Inference jobs by status (case anomaly_demo)",
      "The job store returned no count.",
      "The job store does not exist: the job API was not used here, so there is no count to draw (this is not an empty list).",
      "The job store cannot be read, so no count is drawn.",
      "Candidates per case",
      "The API listed no case.",
      "Value (candidates)",
    ],
    japanese: [
      "状態ごとのジョブ: 操作 train",
      "すべてのジョブ",
      "棒はキューが報告する件数です。「すべてのジョブ」はキュー自身の総数で",
      "図: この応答のキューの行8件のうち、最初の6件を描画しています。",
      "状態ごとの推論ジョブ (すべてのケース)",
      "状態ごとの推論ジョブ (ケース anomaly_demo)",
      "ジョブの保存先が件数を返しませんでした。",
      "ジョブの保存先がありません。",
      "ジョブの保存先を読み取れないため、件数は描画していません。",
      "ケースごとの候補数",
      "APIがケースを返していません。",
      "値 (候補)",
    ],
    ignore: /operation train/,
  },
  {
    name: "placed: drift evidence, latency and the loop counters, each with the note of what it covers",
    ui: () => (
      <>
        <DriftEvidence rows={driftRows()} total={9} />
        <DriftEvidence rows={[]} total={null} />
        <DriftEvidence rows={[...driftRows(), ...driftRows(), ...driftRows(), ...driftRows(), ...driftRows(), ...driftRows(), ...driftRows()].map((r, i) => ({ ...r, id: `${r.id}-${String(i)}` }))} total={20} />
        <InferenceLatency rows={inferenceRows()} total={5} />
        <InferenceLatency rows={[]} total={null} />
        <LoopCounters loops={[loopItem(), loopItem({ loop_id: "devloop-Y17-1", kind: "development", case: null, trials: notMeasured("trials", "not_applicable"), fixes: measured("fixes", 2) })]} total={4} />
        <LoopCounters loops={[]} total={null} />
      </>
    ),
    english: [
      "Window rows behind each drift signal",
      "Window rows behind each drift signal: case anomaly_demo, target unattributed, config status default",
      "rows in the window (n)",
      "Not drawn for case anomaly_demo, target unattributed, config status default: quality signal: ok (the report records no window size for it).",
      "1 row has no drift report and is not drawn.",
      "No drift report on this page records the rows of a window, so no signal is drawn.",
      "This chart covers this page only: 2 rows of 9 in all. The other pages are not drawn.",
      "This chart covers this page only: 0 rows of an unmeasured total in all. The other pages are not drawn.",
      "Charts: the first 6 of the 7 drift reports of this page are drawn; the table lists the whole page.",
      "Latency of answered requests",
      "Latency of answered requests: case anomaly_demo",
      "latency of answered requests",
      "Latency is of the requests that were answered (status ok) only: errors, timeouts and rejections are not timed here, so this chart does not show them; see the error rate in the table.",
      "No row of this page carries a latency, so nothing is drawn.",
      "p50 (n=10)",
      "Trials per experiment loop",
      "Fixes per development loop",
      "No development loop is on this page.",
      "No experiment loop is on this page.",
      "This chart covers this page only: 2 loops of 4 in all.",
      "Lower is better.",
      "rows in the window (n)",
    ],
    japanese: [
      "各drift信号の根拠となる窓の行数",
      "各drift信号の根拠となる窓の行数: ケース anomaly_demo, 対象 unattributed, 設定の状態 default",
      "窓の行数 (n)",
      "ケース anomaly_demo, 対象 unattributed, 設定の状態 defaultは描画なし: quality_signal: ok (報告に窓の大きさの記録がありません)。",
      "1行にdrift報告がなく、描画していません。",
      "このページのdrift報告に窓の行数の記録がないため、信号は描画していません。",
      "この図はこのページだけを対象とします: 全9件のうち、行2件。ほかのページは描画していません。",
      "総数は測定されていないため、このページの行0件のみです。ほかのページは描画していません。",
      "図: このページのdrift報告7件のうち、最初の6件を描画しています。表にはページ全体を一覧します。",
      "応答した要求の遅延",
      "応答した要求の遅延: ケース anomaly_demo",
      "遅延は応答した要求 (statusがok) だけのものです。",
      "このページに遅延を持つ行がないため、描画するものがありません。",
      "実験ループごとの試行数",
      "開発ループごとの修正数",
      "このページに開発ループはありません。",
      "このページに実験ループはありません。",
      "全4件のうち、ループ2件",
      "値が小さいほど良い。",
    ],
    ignore: /case anomaly_demo|target unattributed|config status/,
  },
  {
    name: "placed: the trials of a search (optimistic, one trial, none, cut), the loops of a request and the stages of a run",
    ui: () => {
      const [usual, single, none] = searchItems();
      return (
        <>
          {usual === undefined ? null : <TrialsTrend search={{ ...usual, trials_truncated: true }} />}
          {single === undefined ? null : <TrialsTrend search={single} />}
          {none === undefined ? null : <TrialsTrend search={none} />}
          {usual === undefined ? null : <TrialsTrend search={search({ trials: usual.trials.map((t, i) => (i === 0 ? { ...t, study_trial: null } : t)) })} />}
          {usual === undefined ? null : <TrialsTrend search={search({ trials: usual.trials.map((t) => ({ ...t, status: "failed" })) })} />}
          {usual === undefined ? null : (
            <TrialsTrend
              search={search({
                trials: usual.trials.map((t, i) => (i === 1 ? { ...t, status: "complete", dev_value: measured("dev_objective_value", 3, "seconds") } : t)),
              })}
            />
          )}
          <LoopsTimeline loops={[loopItem({ stop_reason: "budget" }), loopItem({ loop_id: "exploop-req-two-1", stop_reason: null })]} />
          <LoopsTimeline loops={[]} />
          <StageFlowOf workflow={workflow()} />
          <StageFlowOf workflow={workflow({ stages: [] })} title="Mine" />
          <StageFlowOf workflow={workflow({ stages: [stage("train", "ran", { wall_seconds: measured("wall_seconds", 12, "mib") })] })} />
        </>
      );
    },
    english: [
      "Dev value of the trials",
      "dev value",
      "study trial",
      "Only the trials listed are drawn: the search has more.",
      "Only one trial has a dev value: one point is not a trend, so no line is drawn. The trials are in the table below.",
      "No trial has a dev value: one point is not a trend, so no line is drawn. The trials are in the table below.",
      "No trial was recorded, so there is no series.",
      "proposal",
      "the values have different units (",
      "so they are not drawn on one axis. See the table or draw one chart per unit.",
      "Loops of this request, oldest first",
      "stopped: budget",
      "No experiment loop is on record for this request.",
      "Stages of this run",
      "The workflow recorded no stage.",
      "Mine: no data.",
      "the unit is mib, not seconds",
    ],
    japanese: [
      "試行のdev値",
      "dev値",
      "studyの試行",
      "一覧にある試行だけを描画しています: この探索にはさらに試行があります。",
      "dev値を持つ試行は1件だけです: 1点では傾向とは言えないため、線は描画していません。試行は下の表にあります。",
      "dev値を持つ試行がありません: 1点では傾向とは言えないため、線は描画していません。試行は下の表にあります。",
      "試行の記録がないため、系列がありません。",
      "提案",
      "値の単位が異なる (",
      "1本の軸には描画しません。表を見るか、単位ごとに別の図にしてください。",
      "この要求のループ (古い順)",
      "停止: budget",
      "この要求に記録された実験ループはありません。",
      "この実行のstage",
      "workflowにstageの記録がありません。",
      "Mine: データなし。",
      "単位がmibで、秒ではありません",
    ],
    ignore: /max trials|the unit is/,
  },
  {
    name: "placed: the routes (current and retained, not placed, shared port, unreadable, absent, under a model) and the operations of a release",
    ui: () => (
      <>
        <RouteDiagrams rows={routeRows()} />
        <RouteDiagrams rows={[route("anomaly_demo", "retained", "http://127.0.0.1:8102")]} scope={modelScope} />
        <RouteDiagrams rows={[route("anomaly_demo", "retained", "http://127.0.0.1:8102"), route("anomaly_demo", "retained", "http://127.0.0.1:8102", { release_id: REL_A }), route("anomaly_demo", "retained", "http://127.0.0.1:9999", { release_id: REL_A })]} />
        <RouteDiagrams rows={[route("anomaly_demo", "retained", "http://127.0.0.1:8102"), route("fraud_demo", "retained", "http://127.0.0.1:8102")]} />
        <RouteDiagrams rows={[route("anomaly_demo", "retained", "http://127.0.0.1:8101", { release_id: REL_A }), route("anomaly_demo", "retained", "http://127.0.0.1:8102")]} />
        <RouteDiagrams rows={[route("anomaly_demo", "retained", "http://127.0.0.1:8101", { release_id: REL_A }), route("anomaly_demo", "retained", "http://127.0.0.1:8102")]} scope={modelScope} />
        <RouteDiagrams rows={[]} scope={modelScope} />
        <RouteDiagrams rows={[]} scope={{ applied: "partial", project: "anomaly_demo", model: "iforest", unfiltered_sections: ["candidate_scan"] }} />
        <RouteDiagrams rows={[route("anomaly_demo", "retained", "http://127.0.0.1:8102")]} scope={{ applied: "partial", project: "anomaly_demo", model: "iforest", unfiltered_sections: ["candidate_scan"] }} />
        <RouteDiagrams rows={[route("anomaly_demo", "retained", "http://127.0.0.1:8101", { release_id: REL_A }), route("anomaly_demo", "retained", "http://127.0.0.1:8102")]} scope={{ applied: "partial", project: "anomaly_demo", model: "iforest", unfiltered_sections: ["candidate_scan"] }} />
        <RouteDiagrams rows={[]} scope={{ applied: "filtered", project: null, model: "iforest", unfiltered_sections: [] }} />
        <RouteDiagrams rows={[row("r", { section: "routes", dimensions: { case: "forecast_demo", role: "retained" }, values: [] }), row("r2", { section: "routes", dimensions: { case: "nlp_demo", role: "retained" }, values: [] })]} scope={modelScope} />
        <RouteDiagrams rows={[row("r", { section: "routes", dimensions: { case: "forecast_demo", role: "retained" }, values: [] })]} />
        <RouteDiagrams rows={[row("r", { section: "routes", dimensions: { case: "forecast_demo", role: "current" }, values: [] })]} />
        <RouteDiagrams rows={[row("r", { section: "routes", dimensions: { case: "vision_demo", role: "current" }, values: [refused("route_generation", "unreadable", "generation")] })]} />
        <RouteDiagrams rows={[row("r", { section: "routes", dimensions: { case: "vision_demo", role: "current" }, values: [refused("route_generation", "unreadable", "generation")] }), row("r2", { section: "routes", dimensions: { case: "nlp_demo", role: "current" }, values: [refused("route_generation", "unreadable", "generation")] })]} />
        <RouteDiagrams rows={[route("fraud_demo", "current", "http://127.0.0.1:9999"), route("fraud_demo", "current", "http://127.0.0.1:9998", { release_id: REL_A }), route("nlp_demo", "current", "http://127.0.0.1:8101")]} />
        <ReleaseTimeline operations={operationRows()} />
        <ReleaseTimeline operations={null} />
        <ReleaseTimeline operations={[]} />
        <ReleaseTimeline operations={Array.from({ length: 12 }, (_, i) => row(`row-op${String(i)}`, { dimensions: { op_id: `op-${String(i)}`, kind: "deploy" }, values: [] }))} />
      </>
    ),
    english: [
      "Route: Blue and Green slots",
      "Route of anomaly_demo",
      "The current release of this route is not in this response: it is not for the selected model, so only the retained release is drawn (the route generation is not recorded here).",
      "The current release of this route is not in this response, so only the retained releases are drawn (the route generation is not recorded here).",
      "The current release of this route is not in this response, so only the retained release is drawn (the route generation is not recorded here).",
      "1 release of this route is not placed: the slot is told by the default ports (Blue 8101, Green 8102) and the route names another port.",
      "1 release of this route shares its port with the release already placed, and the route document records no slot to tell them apart: it is not placed (see the table).",
      "No route for the selected model is in this response (anomaly_demo / iforest), so there is no slot to draw.",
      "No route for the selected model is in this response (the project / iforest), so there is no slot to draw.",
      "No case has a published route, so there is no slot to draw.",
      "No route could be drawn: a route document could not be read (see below), and no other case has a published route.",
      "The route's upstream is not a default Blue or Green port, so the slot cannot be told.",
      "The route document of vision_demo could not be read: no diagram can be drawn for it (this is not \"no route is published\").",
      "The route document of vision_demo, nlp_demo could not be read: no diagram can be drawn for them (this is not \"no route is published\").",
      "This response has no current route row for forecast_demo, nlp_demo under the selected model: no diagram is drawn for them, and this does not say that no route is published.",
      "This response has no current route row for forecast_demo: no diagram is drawn for it, and this does not say that no route is published.",
      "No route is published for forecast_demo: no diagram is drawn for it.",
      "Operations that name this release",
      "The operations could not be read, so nothing is said about them.",
      "No operation names this release.",
      "Charts: the first 10 of the 12 operations (newest first) of this answer are drawn; the table lists all of them.",
      "not recorded",
    ],
    japanese: [
      "ルート: BlueスロットとGreenスロット",
      "anomaly_demoのルート",
      "このルートの現在のreleaseはこの応答にありません: 選択したモデルのものではないため、保持されたreleaseだけを描画しています",
      "このルートの現在のreleaseはこの応答にないため、保持されたreleaseだけを描画しています",
      "このルートの1件のreleaseは配置していません: スロットは既定のポート (Blue 8101、Green 8102) で判別しますが、ルートは別のポートを指しています。",
      "このルートの1件のreleaseは、配置済みのreleaseとポートが同じで",
      "選択したモデルのルートがこの応答にないため (anomaly_demo / iforest)、描画するスロットがありません。",
      "選択したモデルのルートがこの応答にないため (プロジェクト / iforest)、描画するスロットがありません。",
      "公開されたルートを持つケースがないため、描画するスロットがありません。",
      "描画できるルートがありません: ルートの文書を読み取れず (下を参照)、ほかのケースにも公開されたルートがありません。",
      "ルートの転送先が既定のBlueまたはGreenのポートではないため、スロットを判別できません。",
      "vision_demoのルートの文書を読み取れなかったため、図を描画できません (「ルートが公開されていない」という意味ではありません)。",
      "vision_demo, nlp_demoのルートの文書を読み取れなかったため、図を描画できません",
      "この応答には、選択したモデルでのforecast_demo, nlp_demoの現在のルートの行がないため、図を描画していません。ルートが公開されていないという意味ではありません。",
      "forecast_demoにはルートが公開されていないため、図を描画していません。",
      "このreleaseを指す操作",
      "操作を読み取れなかったため、操作については何も示しません。",
      "このreleaseを指す操作はありません。",
      "図: この応答の新しい順の操作12件のうち、最初の10件を描画しています。表にはすべてを一覧します。",
      "記録なし",
    ],
  },
  {
    name: "placed: the lineage of a candidate (permits, releases, unreadable lists, a cap) and the notes of a screen with no chart",
    ui: () => {
      const releases = Array.from({ length: 7 }, (_, i) => releaseRow(`rel-${String(i).repeat(64)}`, { current: i === 0 ? "yes" : i === 1 ? "no" : "" }));
      return (
        <>
          <CandidateLineage data={candidate(candidateItem({ model_id: "iforest" }), { releases: [releaseRow(REL_A), releaseRow(REL_B, { current: "no", permit_id: "permit-zzzzzzzzzzzzzzzz" })], permits: [permitRow()] })} />
          <CandidateLineage data={candidate(candidateItem({ model_id: null }), { releases: releases, releases_more: true, permits: [permitRow(), row("p", { dimensions: { permit_id: "permit-1111111111111111", status: "" } })] })} />
          <CandidateLineage data={candidate(candidateItem(), { releases: null, permits: null })} />
          <CandidateLineage data={candidate(candidateItem(), { releases: [releaseRow()], permits: null })} />
          <CandidateLineage data={candidate(candidateItem(), { releases: null, permits: [permitRow()] })} />
          <CandidateLineage data={candidate(candidateItem({ case: null, model_id: null }), { releases: [], permits: [] })} />
          {[...Object.keys(NOT_CHARTED), ...Object.keys(NO_CHART_FOR)].map((key) => (
            <NotChartedNote key={key} of={key}>
              <a href="/search">link</a>
            </NotChartedNote>
          ))}
          <CapNote shown={3} total={3} what="x" />
          <PageNote onPage={2} total={5} what="things" />
        </>
      );
    },
    english: [
      "Lineage of this candidate",
      "Case",
      "Candidate",
      "integrity verified",
      "record: current release",
      "record: not current",
      "Unreadable: the permits and the release records could not be read, so none of them is drawn (this is not \"none\").",
      "Unreadable: the release records could not be read, so none of them is drawn (this is not \"none\").",
      "Unreadable: the permits could not be read, so none of them is drawn (this is not \"none\").",
      "Only the newest permits and release records are drawn (at most 5 of each); the lists below name the rest.",
      "No chart here: a list of frozen candidates with no numeric series: counting the page would be a second aggregation.",
      "No chart here: operations and single values: nothing to compare.",
      "No chart here: one permit with one validity: nothing to compare.",
      "No chart here: one job: its counts are in its table.",
      "No chart here: the API gives the comparison models of a case as names with no value per model",
      "No chart here: the kill switch is one state, set or clear, with no series, so it is shown as a fact and not as a chart.",
      "No chart here: this screen charts the trials of each experiment loop and the fixes of each development loop",
      "No chart here: a candidate record carries no dev metric and no confidence interval, and names no experiment",
      "This chart covers this page only: 2 things of 5 in all. The other pages are not drawn.",
    ],
    japanese: [
      "この候補の系譜",
      "ケース",
      "候補",
      "整合性 verified",
      "記録: 現在のrelease",
      "記録: 現在ではない",
      "読み取れません: permitとreleaseの記録を読み取れなかったため、どちらも描画していません",
      "読み取れません: releaseの記録を読み取れなかったため、描画していません",
      "読み取れません: permitを読み取れなかったため、描画していません",
      "新しいpermitとreleaseの記録だけを描画しています (それぞれ最大5件)。残りは下の一覧に示します。",
      "ここには図がありません: 固定された候補の一覧には数値の系列がありません。",
      "ここには図がありません: 操作と単独の値: 比べるものがありません。",
      "ここには図がありません: 一つのpermitと一つの有効性: 比べるものがありません。",
      "ここには図がありません: 一つのジョブ: 件数はその表にあります。",
      "ここには図がありません: APIはケースの比較モデルを値のない名前として返すため",
      "ここには図がありません: kill switchは設定済みか解除済みかの一つの状態で",
      "ここには図がありません: この画面は、ループの表から各実験ループの試行数と各開発ループの修正数を図にしています。",
      "ここには図がありません: 候補の記録にはdev指標も信頼区間もなく",
      "この図はこのページだけを対象とします: 全5件のうち、things2件。ほかのページは描画していません。",
    ],
    ignore: /things|integrity verified|link/,
  },
  {
    name: "the plural and the rare forms: two intervals that are not valid, one transition, one edge, one release that shares a port, and the like",
    ui: () => (
      <>
        <BarCompare
          title="Bad"
          term="concept.search"
          direction={null}
          axisName="n"
          items={[
            { id: "a", label: "A", datum: m(0.5, 0.6, 0.9) },
            { id: "b", label: "B", datum: m(0.5, 0.1, 0.2) },
          ]}
        />
        <StateTimeline title="One" term="concept.search" events={[{ id: "e1", status: "Exploring", at: "2026-11-20T10:00:00Z" }]} />
        <LineageGraph
          title="Small"
          term="concept.search"
          nodes={[
            { id: "t", label: "Train", kind: "train", ref: "run-1" },
            { id: "v", label: "Eval", kind: "evaluation", recorded: false },
          ]}
          edges={[{ from: "t", to: "v" }]}
        />
        <BlueGreenDiagram title="Weights" term="concept.search" slots={[{ slot: "blue", status: "active", weight: { kind: "not_measured", reason: "not_arrived" } }]} ab={null} />
        <BudgetMeter
          where="ledger"
          rows={[
            row("row-u1", { section: "budget", dimensions: { scope: "claude", dimension: "minutes" }, values: [measured("committed", 3, "usd"), measured("limit", 5, "mib"), measured("held", 0, "usd")] }),
            row("row-u2", { section: "budget", dimensions: {}, values: [] }),
            row("row-u3", { section: "budget", dimensions: {}, values: [] }),
          ]}
        />
        <DriftEvidence
          total={3}
          rows={[
            row("row-d1", {
              section: "drift",
              dimensions: { case: "anomaly_demo" },
              values: [measured("verdict", "drift", "verdict", { n: 10 }), measured("quality_signal", "ok", "verdict"), measured("concept_signal", "ok", "verdict"), measured("input_signal", 5, "count", { n: 3 })],
            }),
          ]}
        />
        <RouteDiagrams
          rows={[
            route("anomaly_demo", "retained", "http://127.0.0.1:8102"),
            route("anomaly_demo", "retained", "http://127.0.0.1:8102", { release_id: REL_A }),
            route("anomaly_demo", "retained", "http://127.0.0.1:8102", { release_id: `rel-${"c".repeat(64)}` }),
            row("f1", { section: "routes", dimensions: { case: "forecast_demo", role: "retained" }, values: [] }),
            row("n1", { section: "routes", dimensions: { case: "nlp_demo", role: "retained" }, values: [] }),
            row("v1", { section: "routes", dimensions: { case: "vision_demo", role: "current" }, values: [] }),
            row("r1", { section: "routes", dimensions: { case: "recommendation_demo", role: "current" }, values: [] }),
          ]}
        />
        <RouteDiagrams rows={[row("f1", { section: "routes", dimensions: { case: "forecast_demo", role: "retained" }, values: [] })]} scope={modelScope} />
      </>
    ),
    english: [
      "2 95% intervals are not drawn because they do not contain the value.",
      "State timeline with 1 transition in recorded order:",
      "Lineage graph with 2 nodes and 1 edge, drawn top to bottom.",
      "1 node is not recorded, drawn dashed.",
      "train",
      "evaluation",
      "Blue slot route weight: not measured: not arrived (hatched, never 0)",
      "weight not measured: not arrived",
      "used and limit are in different units",
      "2 other rows of the budget answer have no committed amount (the Claude cost, the kill switch) and are not drawn as a meter.",
      "Not drawn for case anomaly_demo: quality signal: ok; concept signal: ok (the report records no window size for them).",
      "input signal: measured",
      "2 releases of this route share their port with the release already placed, and the route document records no slot to tell them apart: they are not placed (see the table).",
      "This response has no current route row for forecast_demo, nlp_demo: no diagram is drawn for them, and this does not say that no route is published.",
      "No route is published for recommendation_demo, vision_demo: no diagram is drawn for them.",
      "This response has no current route row for forecast_demo under the selected model: no diagram is drawn for it, and this does not say that no route is published.",
    ],
    japanese: [
      "95%区間2件は、値を含まないため描画していません。",
      "状態の時系列は1件の遷移を記録順に並べたものです:",
      "系譜の図はノード2個と矢印1本で、上から下へ描いています。",
      "1個のノードは記録がなく、破線で描いています。",
      "学習",
      "評価",
      "Blueスロットのルートの重み: 未測定: not_arrived (斜線で表示。0とは表示しません)",
      "重み 未測定: not_arrived",
      "使用と上限の単位が異なります",
      "予算の応答のほかの2行は確定額がなく (Claudeの費用、kill switch)、メーターとしては描画していません。",
      "ケース anomaly_demoは描画なし: quality_signal: ok; concept_signal: ok (報告に窓の大きさの記録がありません)。",
      "input_signal: 測定済み",
      "このルートの2件のreleaseは、配置済みのreleaseとポートが同じで",
      "この応答にはforecast_demo, nlp_demoの現在のルートの行がないため、図を描画していません。",
      "recommendation_demo, vision_demoにはルートが公開されていないため、図を描画していません。",
      "この応答には、選択したモデルでのforecast_demoの現在のルートの行がないため、図を描画していません。",
    ],
    ignore: /case anomaly_demo|used and limit a|quality signal|concept signal|input signal/,
  },
  {
    name: "a page note with an unmeasured total, and a time that is not a date",
    ui: () => (
      <>
        <PageNote onPage={8} total={null} what="rows" />
        <PageNote onPage={8} total={1200} what="rows" />
        <StateTimeline title="Bad" term="concept.search" events={[{ id: "g1", status: "Exploring", at: "garbage" }]} />
      </>
    ),
    english: [
      "This chart covers this page only: 8 rows of an unmeasured total in all. The other pages are not drawn.",
      "This chart covers this page only: 8 rows of 1200 in all. The other pages are not drawn.",
    ],
    japanese: [
      "この図はこのページだけを対象とします: 総数は測定されていないため、このページのrows8件のみです。ほかのページは描画していません。",
      "この図はこのページだけを対象とします: 全1200件のうち、rows8件。ほかのページは描画していません。",
    ],
    ignore: /garbage/,
  },
  {
    name: "identifiers stay raw in Japanese and the names of dimensions are the console's words (a latency title, a budget label)",
    ui: () => (
      <>
        <InferenceLatency
          total={1}
          rows={[
            row("row-lat", {
              section: "latency",
              dimensions: { case: "anomaly_demo", release_id: REL_A, candidate: DIGEST_A, layer: "worker", operation: "predict", scope: "session:claude", dimension: "cpu_hours", kind: "deploy", role: "current", state: "running", status: "used", arm: "control", provenance: "live", evidence: "online", family: "release", odd_name: "x" },
              values: [measured("inference_latency_p50", 4.2, "ms", { n: 10 })],
            }),
          ]}
        />
        <BudgetMeter where="ledger" rows={[row("row-b", { section: "budget", dimensions: { scope: "session:claude", dimension: "llm_usd_estimated" }, values: [measured("limit", 10, "llm_usd_estimated", { estimated: true }), measured("committed", 1, "llm_usd_estimated", { estimated: true }), measured("held", 0, "llm_usd_estimated")] })]} />
      </>
    ),
    english: [
      `Latency of answered requests: case anomaly_demo, release id ${REL_A.slice(0, 12)}`,
      "layer worker, operation predict, scope session:claude, dimension cpu_hours, kind deploy, role current, state running, status used, arm control, provenance live, evidence online, family release, odd name x",
      "session:claude · llm usd estimated (estimated)",
      "of 10 llm usd estimated",
    ],
    japanese: [
      `応答した要求の遅延: ケース anomaly_demo, release の ID ${REL_A.slice(0, 12)}`,
      "層 worker, 操作 predict, 範囲 session:claude, 次元 cpu_hours, 種類 deploy, 役割 current, 状態 running, 状態 used, 群 control, 由来 live, 証拠 online, 区分 release, odd_name x",
      "session:claude · llm_usd_estimated (推定)",
      "/ 上限 10 llm_usd_estimated",
    ],
    ignore: /ケース anomaly_demo|候補 sha256|層 worker|範囲 session/,
  },
  {
    name: "placed: the latency of the successful responses of each inference group (a cap, a page), and no data",
    ui: () => (
      <>
        <InferenceGroupLatency
          total={30}
          groups={Array.from({ length: MAX_CHARTS + 1 }, (_, i) => inferenceGroup({ id: `row-00000000a${String(i)}0` }))}
        />
        <InferenceGroupLatency total={null} groups={[inferenceGroup({ latency_p50: notMeasured("inference_latency_p50", "unavailable", "ms"), latency_p95: notMeasured("inference_latency_p95", "unavailable", "ms") })]} />
        <InferenceGroupLatency total={0} groups={[]} />
        <InferenceGroupLatency total={2} groups={[inferenceGroup(), inferenceGroup({ id: "row-00000000a990", latency_p50: notMeasured("inference_latency_p50", "unavailable", "ms"), latency_p95: notMeasured("inference_latency_p95", "unavailable", "ms") })]} />
      </>
    ),
    english: [
      "Latency of successful responses",
      `Latency of successful responses: anomaly_demo / live / sha256:${DIGEST_A.slice(7, 19)}`,
      "Successful responses of this group:",
      "Groups of this page with no measured latency, not drawn (the table says why):",
      "No data: no group of this page has a successful response, so nothing is drawn.",
      "Not drawn: the latency of the groups of this page is not measured; the table says why.",
      `Charts: the first ${String(MAX_CHARTS)} of the ${String(MAX_CHARTS + 1)} groups with a latency of this page are drawn; the table lists the whole page.`,
      "This chart covers this page only: 7 groups of 30 in all.",
    ],
    japanese: [
      "正常応答の遅延",
      `正常応答の遅延: anomaly_demo / live / sha256:${DIGEST_A.slice(7, 19)}`,
      "このグループの正常応答の件数:",
      "このページの遅延を測定していないグループ（描画しません。理由は表にあります）:",
      "このページに正常応答のあるグループがないため、描画しません。データが無い状態です。",
      "このページのグループの遅延は測定されていません。理由は表にあります。",
      `図: このページの遅延を持つグループ${String(MAX_CHARTS + 1)}件のうち、最初の${String(MAX_CHARTS)}件を描画しています。`,
      "この図はこのページだけを対象とします: 全30件のうち、グループ7件。ほかのページは描画していません。",
    ],
    ignore: /anomaly_demo \/ live/,
  },
];

/** Messages that no scenario can ask for, each with the reason. */
const NOT_ASKED: Readonly<Record<string, string>> = {
  "charts.lineage.empty": "the candidate itself is always a node of its lineage, so the graph is never empty",
  "charts.routes.the_model": "the sentence is only chosen when the answer names a model, so the fallback word never shows",
};

describe("Y30: every chart in English and in Japanese", () => {
  for (const scenario of SCENARIOS) {
    describe(scenario.name, () => {
      it("en: shows the English the charts always showed, and no Japanese", () => {
        const { chart, table } = shoot(scenario.ui("en"), "en");
        const page = `${joined(chart)} | ${joined(table)}`;
        const lines = [...consoleTexts(chart), ...consoleTexts(table)];
        for (const piece of scenario.english) {
          expect(page.includes(squash(piece)) || lines.some((l) => l.includes(squash(piece))), `missing in en: ${piece}\nnear: ${page.split(" | ").filter((l) => l.includes(squash(piece).slice(0, 12))).join("\n").slice(0, 1500)}`).toBe(true);
        }
        expect(japaneseTexts(chart)).toEqual([]);
        expect(japaneseTexts(table)).toEqual([]);
      });

      it("ja: shows Japanese, no English sentence outside a value or an identifier, and the values are those of en", () => {
        const jaShot = shoot(scenario.ui("ja"), "ja");
        const enShot = shoot(scenario.ui("en"), "en");
        const page = `${joined(jaShot.chart)} | ${joined(jaShot.table)}`;
        for (const piece of scenario.japanese) {
          expect(page.includes(squash(piece)), `missing in ja: ${piece}\nnear: ${page.split(" | ").filter((l) => l.includes(squash(piece).slice(0, 12))).join("\n").slice(0, 1500)}`).toBe(true);
        }
        const leftover = (root: HTMLElement) => englishSentences(root).filter((text) => scenario.ignore === undefined || !scenario.ignore.test(text));
        expect(leftover(jaShot.chart)).toEqual([]);
        expect(leftover(jaShot.table)).toEqual([]);
        expect(consoleTexts(jaShot.chart).some((text) => JAPANESE.test(text))).toBe(true);
        expect(values(jaShot.chart)).toEqual(values(enShot.chart));
        expect(values(jaShot.table)).toEqual(values(enShot.table));
      });
    });
  }

  it("a value that was not measured is a gap in the words of the language, never a 0 and never blank", () => {
    const ui = () => (
      <>
        <BarCompare title="Gap" term="concept.search" direction={null} axisName="n" items={[{ id: "a", label: "A", datum: m(2) }, { id: "b", label: "B", datum: { kind: "not_measured", reason: "not_arrived" } }]} />
        <Meter title="Meter" term="concept.search" items={[{ id: "u", label: "U", used: { kind: "not_measured", reason: "not_arrived" }, limit: m(5) }]} />
      </>
    );
    for (const locale of ["en", "ja"] as const) {
      const { chart, table } = shoot(ui(), locale);
      for (const root of [chart, table]) {
        expect(root.querySelector("[data-bar='b']"), "a gap has no bar").toBeNull();
        expect(root.querySelector("[data-meter-fill='u']"), "a gap has no fill").toBeNull();
      }
      const word = locale === "en" ? "not measured" : "未測定";
      expect(joined(chart)).toContain(word);
      expect(table.querySelector("[data-table-gap='b']")?.textContent).toContain(word);
      expect(table.querySelector("[data-table-gap='u:used']")?.textContent).toContain(word);
      expect(table.querySelector("[data-table-value='b']")).toBeNull();
      expect([...chart.querySelectorAll("[data-gap-word]")].map((el) => squash(el.textContent)).every((text) => text !== "" && text !== "0")).toBe(true);
    }
  });

  it("the optimistic note and tag are the catalog's, in both languages", () => {
    for (const locale of ["en", "ja"] as const) {
      const { chart } = shoot(<BarCompare title="O" term="concept.search" direction={null} axisName="n" optimistic items={[{ id: "a", label: "A", datum: m(1) }]} />, locale);
      expect(chart.querySelector("[data-optimistic='true']")?.textContent).toContain(squash(en[OPTIMISTIC_TEXT].slice(0, 12)).slice(0, locale === "en" ? 12 : 0));
      expect(chart.querySelector("[data-optimistic-tag]")?.textContent).toBe(locale === "en" ? en[OPTIMISTIC_TAG] : "楽観的なdev値 (多数の試行の最良)");
    }
  });

  it("the toggle swaps the picture for the table in both languages, with the label of its language", () => {
    for (const [locale, show, back] of [["en", "Show as table", "Show as chart"], ["ja", "表で表示", "図で表示"]] as const) {
      cleanup();
      const { container } = renderUi(<BarCompare title="T" term="concept.search" direction={null} axisName="n" items={[{ id: "a", label: "A", datum: m(1) }]} />, { locale });
      const button = container.querySelector<HTMLButtonElement>(".chart-toggle");
      expect(button?.textContent).toBe(show);
      expect(container.querySelector("svg")).not.toBeNull();
      fireEvent.click(button as HTMLButtonElement);
      expect(container.querySelector("table")).not.toBeNull();
      expect(container.querySelector(".chart-toggle")?.textContent).toBe(back);
    }
  });

  it("a time that is not a date is told in the language of the screen, in the description, the picture and the table", () => {
    const ui = () => <StateTimeline title="Bad" term="concept.search" events={[{ id: "g1", status: "Exploring", at: "garbage" }]} />;
    const enShot = shoot(ui(), "en");
    const jaShot = shoot(ui(), "ja");
    const where = (shot: { chart: HTMLElement; table: HTMLElement }) => ({
      desc: shot.chart.querySelector("desc")?.textContent ?? "",
      picture: shot.chart.querySelector("[data-chart-time='g1']")?.textContent ?? "",
      table: shot.table.querySelector("[data-table-time='g1']")?.textContent ?? "",
    });
    const english = where(enShot);
    const japanese = where(jaShot);
    for (const text of Object.values(japanese)) {
      expect(text, "the raw text is kept").toContain("garbage");
      expect(JAPANESE.test(text), text).toBe(true);
    }
    for (const text of Object.values(english)) {
      expect(text).toContain("garbage");
      expect(JAPANESE.test(text), text).toBe(false);
    }
    expect(japanese.picture).not.toBe(english.picture);
  });

  it("every message of the charts area is asked for in English and in Japanese by a scenario above (or is named with a reason)", () => {
    const keys = Object.keys(en).filter((key) => key.startsWith("charts."));
    const named = Object.keys(NOT_ASKED);
    expect(keys.length).toBeGreaterThan(300);
    for (const locale of ["en", "ja"]) {
      expect(keys.filter((key) => !asked.has(`${locale}:${key}`) && !named.includes(key)), `not asked in ${locale}`).toEqual([]);
    }
    expect(named.filter((key) => !keys.includes(key))).toEqual([]);
    for (const reason of Object.values(NOT_ASKED)) expect(reason.split(/\s+/).length).toBeGreaterThanOrEqual(3);
  });

  afterAll(() => {
    cleanup();
  });
});
