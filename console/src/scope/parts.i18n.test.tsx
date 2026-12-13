/**
 * Y25: the shared parts (components, links, scope) in both languages (ADR-0074 decision 2).
 *
 * `the scan` : no human text is written into the sources of the parts (the scanner of Y24 finds nothing), the
 * English messages equal the English the parts always showed, and the Japanese catalogs hold Japanese.
 * `each part`: every part is rendered in English and in Japanese. English shows the English it always showed and no
 * Japanese; Japanese shows Japanese for the console's own text and no English sentence outside an identifier; the
 * values of the ledger (digests, ids, state names, the reason codes, the numbers) read the same in both.
 */
/// <reference types="node" />
import { readdirSync } from "node:fs";
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/errors";
import type { ActionResult } from "../api/operations";
import { reasonProblem } from "../api/operations";
import { ActionPanel, ResultSummary } from "../components/ActionPanel";
import { CandidateFacts } from "../components/CandidateFacts";
import { CaseFacts, ContractsTable } from "../components/CaseParts";
import { DigestText } from "../components/DigestText";
import { Num } from "../format/Num";
import { Time } from "../format/Time";
import { ErrorNotice } from "../components/ErrorNotice";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { KillSwitchBanner } from "../components/KillSwitchBanner";
import { LastOperation } from "../components/LastOperation";
import { MeasureList, MeasureValue } from "../components/MeasureValue";
import { OperationsBar } from "../components/OperationsBar";
import { PagedRowsPanel, type PageLike } from "../components/PagedRowsPanel";
import { Pager } from "../components/Pager";
import { RowsTable } from "../components/RowsTable";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge } from "../components/StatusBadge";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { en } from "../i18n/messages/en";
import { ja } from "../i18n/messages/ja";
import { englishSentences, japaneseTexts } from "../i18n/mixed";
import { describeFindings, scanFiles } from "../i18n/scan";
import type { Locale } from "../i18n/locale";
import { Breadcrumbs } from "../links/Breadcrumbs";
import { CandidatesTable, LoopsTable, Part, Related, WorkflowsTable } from "../links/DetailParts";
import { DetailScreen, NotFoundPanel } from "../links/DetailScreen";
import { ResourceLink } from "../links/ResourceLink";
import { KillSwitchScope, NotProjectScoped } from "./NotProjectScoped";
import { ScopeBar } from "./ScopeBar";
import { ScopeNote } from "./ScopeNote";
import {
  DIGEST_A,
  DIGEST_B,
  NOW,
  WORKFLOW_ID,
  candidateItem,
  cases,
  killSwitch,
  loopItem,
  measured,
  notMeasured,
  refused,
  row,
  workflow,
} from "../testFixtures";
import { ME, ME_AUTO, NO_ACTOR, createApiClient, json, renderUi, scriptedFetch, settle } from "../testing";

afterEach(cleanup);

// ----------------------------------------------------------------------------- the scan

/** Every source file of the parts: components (but InfoChip and ViewBoundary, which other tasks own), links, scope and format. */
function sourcesOfTheParts(): string[] {
  const files: string[] = [];
  for (const dir of ["components", "links", "scope", "format"]) {
    for (const name of readdirSync(`src/${dir}`)) {
      if (!/\.tsx?$/.test(name) || name.includes(".test.") || name.includes(".fixture.")) continue;
      if (dir === "components" && (name.startsWith("InfoChip") || name.startsWith("ViewBoundary"))) continue;
      files.push(`src/${dir}/${name}`);
    }
  }
  return files.sort();
}

describe("the scan: no text is written into the sources of the parts", () => {
  it("finds nothing in components, links, scope and format", () => {
    const files = sourcesOfTheParts();
    expect(files.length).toBeGreaterThan(30);
    expect(files).toContain("src/components/ActionPanel.tsx");
    expect(files).toContain("src/links/DetailParts.tsx");
    expect(files).toContain("src/scope/ScopeBar.tsx");
    expect(files).toContain("src/format/Time.tsx");
    expect(files).toContain("src/format/datetime.ts");
    expect(describeFindings(scanFiles(files))).toBe("");
  });
});

describe("the catalogs of the parts", () => {
  const keys = (area: string) => Object.keys(en).filter((key) => key.startsWith(`${area}.`));

  it("are filled in both languages with the same keys, and each Japanese message holds Japanese", () => {
    for (const area of ["components", "links", "scope"]) {
      expect(keys(area).length, area).toBeGreaterThan(20);
      expect(Object.keys(ja).filter((k) => k.startsWith(`${area}.`)).sort(), area).toEqual(keys(area).sort());
    }
    const english = en as Record<string, string>;
    const japanese = ja as Record<string, string>;
    // a loanword that stays in English as it is (CLAUDE.md terms): the Japanese differs only by its case
    const loanwords = new Set(["components.kill.aria", "links.workflows.col_workflow", "links.kind.permit"]);
    for (const key of ["components", "links", "scope"].flatMap(keys).filter((k) => !loanwords.has(k))) {
      if (/[A-Za-z]{4,}/.test((english[key] ?? "").replace(/\{[a-z_]+\}/g, ""))) expect(japanese[key], key).toMatch(/[぀-ヿ一-鿿]/);
    }
  });

  it("the format area holds the words of the time and number display, in both languages", () => {
    expect(en["format.time.not_recorded"]).toBe("not recorded");
    expect(en["format.time.original"]).toBe("original: {raw}");
    expect(en["format.time.invalid"]).toBe("invalid date: {raw}");
    expect(en["format.num.exact"]).toBe("exact value: {raw}");
    for (const key of keys("format")) expect((ja as Record<string, string>)[key], key).toMatch(/[぀-ヿ一-鿿]/);
    expect(keys("format")).toHaveLength(5);
  });

  it("keep the English words the parts always showed", () => {
    expect(en["components.action.review"]).toBe("Review and confirm");
    expect(en["components.kill.set"]).toBe("Kill switch is SET");
    expect(en["components.pager.per_page"]).toBe("Rows per page");
    expect(en["components.error.title.conflict"]).toBe("Refused: the state is not what the request assumed");
    expect(en["scope.bar.project"]).toBe("Project");
    expect(en["scope.note.mismatch"]).toContain("do not trust it");
    expect(en["links.detail.not_found_title"]).toBe("Not found");
  });
});

// ----------------------------------------------------------------------------- each part, in both languages

interface Case {
  readonly name: string;
  readonly ui: () => ReactNode;
  readonly en: readonly (string | RegExp)[];
  readonly ja: readonly (string | RegExp)[];
  /** What is a value, the same in both languages (a digest, an id, a state name, a reason code). */
  readonly same?: readonly string[];
  readonly path?: string;
  readonly wait?: (root: HTMLElement) => Promise<void> | void;
}

/** The text of the screen only: the values are checked here, so a name in a chip's label cannot stand in for a value. */
const plain = (root: HTMLElement) => root.textContent.replace(/\s+/g, " ");

/** What a reader sees and hears: the text, and the `aria-label` and `title` attributes (a screen reader reads them). */
const words = (root: HTMLElement) =>
  `${root.textContent.replace(/\s+/g, " ")} ${[...root.querySelectorAll("[aria-label], [title]")]
    .flatMap((el) => [el.getAttribute("aria-label"), el.getAttribute("title")])
    .filter((v): v is string => v !== null)
    .join(" | ")}`;

async function show(c: Case, locale: Locale) {
  const { container } = renderUi(c.ui(), { locale, ...(c.path === undefined ? {} : { path: c.path }) });
  if (c.wait !== undefined) await c.wait(container);
  await settle(10);
  return container;
}

/**
 * The label of an explanation chip (the Japanese word of message `chip.explain`, then the term) is the chip's (InfoChip and the glossary, other tasks): it holds the
 * glossary's term, which may be an English phrase. It is not text of the parts under test.
 */
const withoutChipLabels = (texts: string[]): string[] => texts.filter((text) => !text.startsWith("説明："));

function expectAll(text: string, expected: readonly (string | RegExp)[], label: string) {
  for (const item of expected) {
    if (typeof item === "string") expect(text, `${label}: ${item}`).toContain(item);
    else expect(text, `${label}: ${String(item)}`).toMatch(item);
  }
}

function runCase(c: Case) {
  describe(c.name, () => {
    it("English shows the English it always showed, and no Japanese", async () => {
      const root = await show(c, "en");
      expectAll(words(root), c.en, "en");
      expectAll(plain(root), c.same ?? [], "en");
      expect(japaneseTexts(root)).toEqual([]);
    });

    it("Japanese shows Japanese for the console's text and no English sentence; the values are the same", async () => {
      const root = await show(c, "ja");
      expectAll(words(root), c.ja, "ja");
      expectAll(plain(root), c.same ?? [], "ja");
      expect(withoutChipLabels(englishSentences(root))).toEqual([]);
    });
  });
}

const DONE: ActionResult = { operation: "stop", outcome: "done", at: "2026-11-21T09:00:00Z", target: "kill-switch", result: "set", jobs_handled: 2 };

const SOURCE = {
  id: "src-000000000001",
  kind: "ledger_table",
  table: "jobs",
  where: { case_id: "anomaly_demo" },
  row_count: 3,
  present: true,
} as const;

function PagerHarness() {
  const page = usePageState();
  return (
    <>
      <Pager title="Things" total={measured("total", 120)} page={page} maxLimit={100} count={50} />
      {page.invalid === null ? null : <p>{page.invalid}</p>}
    </>
  );
}

const query = (over: object) => ({
  dataUpdatedAt: Date.UTC(2026, 10, 21, 7, 31, 0),
  isError: false,
  isPending: false,
  isFetching: false,
  error: null,
  refetch: vi.fn(),
  ...over,
});

describe("the time and number display", () => {
  runCase({
    name: "Time and Num: the original in the title, the exact digits in data-raw, a missing and an unreadable time",
    ui: () => (
      <>
        <Time value="2026-11-21T07:30:00Z" />
        <Time value={null} />
        <Time value="soon" />
        <Time value="" missing="n/a" />
        <Num value={0.16569} />
        <Num value="x" />
      </>
    ),
    en: ["2026-11-21 07:30:00 (UTC)", "original: 2026-11-21T07:30:00Z", "not recorded", "invalid date: soon", "exact value: 0.16569"],
    ja: ["2026-11-21 07:30:00 (UTC)", "元の値: 2026-11-21T07:30:00Z", "未記録", "不正な日時: soon", "正確な値: 0.16569"],
    same: ["0.166", "n/a"],
    wait: (root) => {
      // the machine values are the same in both languages
      expect(root.querySelector("time")?.getAttribute("data-raw")).toBe("2026-11-21T07:30:00Z");
      expect(root.querySelector(".num")?.getAttribute("data-raw")).toBe("0.16569");
    },
  });
});

describe("the parts that say why something failed or could not be read", () => {
  runCase({
    name: "ErrorPanel: a conflict with a hint and the console's own reasons",
    ui: () => <ErrorPanel error={new ApiError("conflict", 409, "stale_revision", ["item changed after it was shown to you"])} onRetry={() => undefined} />,
    en: ["Refused: the state is not what the request assumed", "HTTP 409 · stale_revision", "The request conflicts with the current state (HTTP 409).", "The item changed since you saw it.", "Try again"],
    ja: ["拒否されました: 状態が要求の前提と異なります", "HTTPステータス 409 · stale_revision", "見たときから項目が変わっています。", "再試行"],
    same: ["stale_revision", "item changed after it was shown to you"],
  });
  runCase({
    name: "ErrorPanel: no answer from the console",
    ui: () => <ErrorPanel error={new ApiError("network", null, "no_response", [])} />,
    en: ["The console cannot be reached", "no answer", "No answer from the console: it may be stopped"],
    ja: ["コンソールに接続できません", "応答なし", "コンソールから応答がありません"],
    same: ["no_response"],
  });
  runCase({
    name: "ErrorPanel and ErrorNotice: a failure that is not an ApiError",
    ui: () => (
      <>
        <ErrorPanel error={new Error("boom")} onRetry={() => undefined} />
        <ErrorNotice error={new Error("boom")} onRetry={() => undefined} />
      </>
    ),
    en: ["Unexpected failure", "The screen could not interpret the failure. Nothing is shown as a result.", "The screen could not interpret the failure.", "Try again"],
    ja: ["想定外の失敗", "画面は失敗の内容を解釈できませんでした。", "再試行"],
  });
  runCase({
    name: "ErrorNotice: a forbidden answer",
    ui: () => <ErrorNotice error={new ApiError("forbidden", 403, "no_operating_subject", ["no operating actor"])} />,
    en: ["Refused", "HTTP 403", "no_operating_subject"],
    ja: ["拒否されました", "HTTPステータス 403"],
    same: ["no_operating_subject"],
  });
  runCase({
    name: "UnreadablePanel",
    ui: () => <UnreadablePanel what="Jobs" reason={refused("total", "unreadable")} />,
    en: ["Unreadable: Jobs", "The list could not be read, so nothing is shown: this is not an empty list.", "Reason:"],
    ja: ["読み取れません: Jobs", "一覧を読み取れなかったため、何も表示していません。", "理由:"],
    same: ["unreadable"],
  });
  runCase({
    name: "NotFoundPanel and an id of the wrong shape in DetailScreen",
    ui: () => (
      <>
        <NotFoundPanel kind="permit" reasons={["no such permit in the ledger"]} />
        <DetailScreen
          kind="release"
          id="not-an-id"
          titleId="t"
          title="Release"
          term="concept.case"
          trail={() => [{ label: "Releases", path: "/release" }, { label: "x" }]}
          useRead={() => {
            throw new Error("must not be read");
          }}
        >
          {() => null}
        </DetailScreen>
      </>
    ),
    en: ["Not found", "The console has no permit with this id.", "The identifier in the address is not the shape of a release id, so nothing was requested.", "Breadcrumb"],
    ja: ["見つかりません", "コンソールには、このidのpermitがありません。", "アドレスのidがリリースのidの形ではないため、何も要求していません。", "パンくずリスト"],
    same: ["no such permit in the ledger"],
  });
});

describe("the failures the console finds itself are catalog messages; only the backend's reasons are left as they are", () => {
  const refused = (locale: Locale, call: (api: ReturnType<typeof createApiClient>) => Promise<unknown>) =>
    (async () => {
      const api = createApiClient(scriptedFetch({}).fetch);
      const error: unknown = await call(api).then(
        () => null,
        (cause: unknown) => cause,
      );
      expect(error).toBeInstanceOf(ApiError);
      const { container } = renderUi(<ErrorPanel error={error} />, { locale });
      return container;
    })();

  it.each([
    ["en", "the identifier is not a release id"],
    ["ja", "識別子がリリースのidの形ではありません"],
  ] as const)("%s: an id the client refuses to send is said in the language of the screen", async (locale, said) => {
    const container = await refused(locale, (api) => api.releaseDetail("not-an-id"));
    expect(container.textContent).toContain(said);
    expect(container.textContent).toContain("invalid_id");
    if (locale === "en") expect(japaneseTexts(container)).toEqual([]);
    else expect(englishSentences(container)).toEqual([]);
    // the console's own sentence is not hidden from the language check: it is not a backend reason
    expect(container.querySelector("[data-i18n-skip]")).toBeNull();
  });

  it("keeps the English of the same failure in `reasons` and the messages as data, and says a permit's kind in Japanese too", async () => {
    const api = createApiClient(scriptedFetch({}).fetch);
    const error: unknown = await api.permitDetail("nope").then(
      () => null,
      (cause: unknown) => cause,
    );
    expect(error).toBeInstanceOf(ApiError);
    const failure = error as ApiError;
    expect(failure.reasons).toEqual(["the identifier is not a permit id"]);
    expect(failure.messages).toEqual([{ key: "components.error.client.id_shape", params: { kind: { key: "links.kind.permit" } } }]);
  });

  it.each(["en", "ja"] as const)("%s: the reasons the backend answered with stay as they are, and only they are skipped", (locale) => {
    const { container } = renderUi(<ErrorPanel error={new ApiError("invalid", 422, "bad", ["the backend says so here"])} />, { locale });
    const skipped = [...container.querySelectorAll("[data-i18n-skip]")].map((el) => el.textContent);
    expect(skipped).toEqual(["the backend says so here"]);
    expect(container.textContent).toContain("the backend says so here");
  });

  it.each([
    ["en", "no answer within 15 seconds"],
    ["ja", "15秒以内に応答がありませんでした"],
  ] as const)("%s: a call with no answer says why, from the catalog", async (locale, said) => {
    const timeout = () => Promise.reject(new DOMException("t", "TimeoutError"));
    const api = createApiClient(timeout);
    const error: unknown = await api.health().then(
      () => null,
      (cause: unknown) => cause,
    );
    expect(error).toBeInstanceOf(ApiError);
    const { container } = renderUi(<ErrorPanel error={error} />, { locale });
    expect(container.textContent).toContain(said);
  });
});

describe("the parts of a list", () => {
  runCase({
    name: "Pager with an address the console would refuse",
    ui: () => <PagerHarness />,
    path: "/x?limit=500&offset=-1",
    en: ["limit must be a whole number from 1 to 100; offset must be a whole number from 0 to 1000000. The first page is shown instead.", "Rows 1-50.", "Total:", "Previous", "Next", "Rows per page", "Things pages"],
    ja: ["limit は 1 から 100 までの整数にしてください", "最初のページを表示しています。", "1-50 行目。", "合計:", "前へ", "次へ", "1ページの行数", "Things のページ"],
    same: ["120"],
  });
  runCase({
    name: "RowsTable: a row with no dimensions and no values, and a refused row",
    ui: () => (
      <RowsTable
        caption="Jobs"
        rows={[
          row("row-000000000001", { dimensions: {}, values: [] }),
          row("row-000000000002", { values: [refused("jobs"), notMeasured("jobs", "not_arrived")], dimensions: { case: "anomaly_demo", digest: DIGEST_A, note: "" } }),
        ]}
      />
    ),
    en: ["Row", "Dimensions", "Values", "no dimensions", "no values", "refused row", "not provided"],
    ja: ["行", "次元", "値", "次元なし", "値なし", "拒否された行", "未提供"],
    same: ["not arrived", "anomaly_demo", "jobs"],
  });
  runCase({
    name: "SourcesPanel: a source with its digest, one without, and none at all",
    ui: () => (
      <>
        <SourcesPanel sources={[SOURCE, { ...SOURCE, id: "src-000000000002", digest: DIGEST_B, row_count: null, present: false }]} />
        <SourcesPanel sources={[]} />
      </>
    ),
    en: ["Sources (2)", "Where the values on this screen come from", "Table or path", "Present", "no: looked for and not found", "yes", "unknown", "none", "The API named no source.", "Sources (0)"],
    ja: ["出所（2）", "この画面の値がどこから来たか", "テーブルまたはパス", "存在", "なし: 探したが見つかりませんでした", "あり", "不明", "APIは出所を示していません。", "出所（0）"],
    same: ["ledger table", "src-000000000001", "jobs"],
  });
  runCase({
    name: "PagedRowsPanel: loading, then an empty page with refused rows",
    ui: () => {
      const data: PageLike = {
        schema_version: "factory.console.read/v1",
        generated_at: NOW,
        sources: [SOURCE],
        items: [],
        total: measured("total", 0),
        offset: 0,
        limit: 50,
        max_limit: 100,
        refused: measured("refused", 2),
      } as unknown as PageLike;
      return (
        <>
          <PagedRowsPanel id="a" title="Jobs" term="concept.job" page={{ limit: 50, offset: 0, invalid: null, set: () => undefined }} query={query({ isPending: true, data: undefined }) as never} />
          <PagedRowsPanel id="b" title="Queue" term="concept.job" page={{ limit: 50, offset: 0, invalid: null, set: () => undefined }} query={query({ data }) as never} />
        </>
      );
    },
    en: ["Loading Jobs…", "Refused rows on this page:", "(stored rows that cannot be verified or read; they are listed as refused rows)", "No rows on this page."],
    ja: ["Jobs を読み込み中…", "このページの拒否された行:", "拒否された行として一覧に出ます", "このページに行はありません。"],
    same: ["Jobs", "Queue"],
  });
});

describe("the parts that say when an answer is from and what it is", () => {
  runCase({
    name: "FreshnessBar: a refresh that failed, a replay and a missing ledger",
    ui: () => (
      <FreshnessBar
        query={query({ isError: true, isFetching: true, error: new ApiError("unavailable", 503, "ledger_down", []) })}
        data={{ generated_at: NOW, problems: ["ledger_unreadable"], ledger: { present: false }, replay_project: true }}
      />
    ),
    en: ["as of 2026-11-21 07:30:00 (UTC)", "generated 2026-11-21 07:30:00 (UTC)", "fetched 2026-11-21 07:31:00 (UTC)", "refreshing…", "ledger: not present", "replay project (simulated data)", "The read model could not read: ledger unreadable.", "STALE: the last refresh failed.", "The values below are from 2026-11-21 07:31:00 (UTC); they may have changed."],
    ja: ["基準時点 2026-11-21 07:30:00 (UTC)", "生成 2026-11-21 07:30:00 (UTC)", "取得 2026-11-21 07:31:00 (UTC)", "更新中…", "台帳: なし", "再生用のプロジェクト（模擬データ）", "読み取りモデルが次を読み取れませんでした: ledger unreadable。", "STALE（古い値）: 直近の更新に失敗しました。"],
    same: ["ledger_down", "2026-11-21 07:31:00 (UTC)"],
  });
  runCase({
    name: "FreshnessBar: a time that was never fetched",
    ui: () => <FreshnessBar query={query({ dataUpdatedAt: 0 })} data={{ generated_at: NOW }} />,
    en: ["fetched never"],
    ja: ["取得 未取得"],
  });
  runCase({
    name: "MeasureValue: the flags, the sample size, the reason and the source",
    ui: () => (
      <>
        <MeasureValue measure={measured("latency_p95", 12.5, "ms", { simulated: true, estimated: true, n: 40, note: "from the replay of the day" })} />
        <MeasureValue measure={notMeasured("label_coverage", "not_arrived", "ratio")} />
        <MeasureValue measure={{ ...notMeasured("label_coverage", "not_arrived", "ratio"), reason: null }} />
        <MeasureList measures={[]} empty="(none)" />
      </>
    ),
    en: ["measured", "not measured", "12.5 ms", "(n=40)", "simulated", "estimated", "no reason given"],
    ja: ["測定済み", "未測定", "12.5 ms", "(n=40)", "シミュレーション", "推定", "理由の記載なし"],
    same: ["not arrived", "from the replay of the day"],
    wait: (root) => {
      // the words of the states and the flags are the console's and are translated; the API's value stays in the attribute
      expect([...root.querySelectorAll("[data-state]")].map((el) => el.getAttribute("data-state"))).toEqual(["measured", "not_measured", "not_measured"]);
      expect([...root.querySelectorAll("[data-state-badge]")].map((el) => el.getAttribute("data-state-badge"))).toEqual(["measured", "not_measured", "not_measured"]);
    },
  });
  runCase({
    name: "StatusBadge: a status and a missing one",
    ui: () => (
      <>
        <StatusBadge status="succeeded" />
        <StatusBadge status={null} />
      </>
    ),
    en: ["succeeded", "not recorded"],
    ja: ["未記録"],
    same: ["succeeded"],
  });
  runCase({
    name: "DigestText: the full digest in the title, the copy control in the language",
    ui: () => <DigestText digest={DIGEST_A} />,
    en: ["sha256:a1b2c3d4a1b2…", "copy"],
    ja: ["sha256:a1b2c3d4a1b2…", "コピー"],
    wait: () => {
      expect(screen.getByRole("button").getAttribute("aria-label")).toMatch(/digest/);
    },
  });
  runCase({
    name: "CandidateFacts and a legacy candidate",
    ui: () => <CandidateFacts item={candidateItem({ model_id: null, schema_version: null })} />,
    en: ["Digest", "Integrity", "verified: the stored bytes match the digest", "Model id", "not provided", "Schema version", "(legacy: frozen before backends were recorded; see schema version)", "Model Card (digest of the file)", "Explanation reports"],
    ja: ["digest値", "整合性", "verified: 保存されたバイト列がdigestと一致しています", "モデルid", "未提供", "スキーマ版", "（legacy: backendを記録する前に固定された候補です。schema versionを参照）", "Model Card（ファイルのdigest）", "説明の報告"],
    same: ["anomaly_demo", "anomaly-detector", "2026-11-21 07:30:00 (UTC)", "faithful"],
  });
  runCase({
    name: "CandidateFacts: a candidate whose bytes do not match",
    ui: () => <CandidateFacts item={candidateItem({ integrity: "digest_mismatch" })} />,
    en: ["refused: the stored bytes do not match the digest"],
    ja: ["refused: 保存されたバイト列がdigestと一致しません"],
  });
  runCase({
    name: "CaseFacts and ContractsTable",
    ui: () => {
      const item = cases().items[1];
      if (item === undefined) throw new Error("no case");
      return (
        <>
          <CaseFacts item={{ ...item, comparison_models: [] }} />
          <ContractsTable item={item} />
          <ContractsTable item={{ ...item, contracts: [] }} />
        </>
      );
    },
    en: ["Baseline model", "Comparison models", "The API listed no comparison model.", "Route generation", "Contracts of fraud_demo", "Contract", "Version", "none", "The API listed no contract for this case."],
    ja: ["ベースラインのモデル", "比較のモデル", "APIは比較のモデルを返していません。", "ルートの世代", "fraud_demo の契約", "契約", "版", "なし", "APIはこのケースの契約を返していません。"],
    same: ["fraud_demo-baseline", "data", "evaluation"],
  });
});

describe("the parts of an operation", () => {
  const fields = [
    { name: "item", label: "Item id", term: "field.job_id", kind: "text", pattern: /^job-[0-9a-f]{16}$/ },
    { name: "why", label: "Why", term: "field.reason_text", kind: "text", optional: true },
  ] as const;
  const panel = (lockedReason?: string) => (
    <ActionPanel id="p" title="Cancel it" term="operation.cancel_job" tag="job" intro="intro text" fields={fields} impact={(v) => <p>Will cancel {v.item}</p>} actionLabel="Cancel now" execute={() => Promise.resolve(DONE)} runsAs="alice (reviewer)" lockedReason={lockedReason} />
  );
  const type = (label: string, value: string) => {
    fireEvent.change(screen.getByLabelText(label), { target: { value } });
  };

  runCase({
    name: "ActionPanel: the edit step with a problem in a field",
    ui: () => panel(),
    wait: () => {
      type("Item id", "job-nope");
    },
    en: ["Item id: not in the expected form", "optional", "Review and confirm"],
    ja: ["Item id: 形式が正しくありません", "任意", "確認へ進む"],
    same: ["Cancel it", "Item id"],
  });
  runCase({
    name: "ActionPanel: a check that returns a catalog message is said in the language of the screen",
    ui: () => (
      <ActionPanel
        id="q"
        title="Stop it"
        term="operation.cancel_job"
        tag="stop"
        intro="intro text"
        fields={[{ name: "why", label: "Why", term: "field.reason_text", kind: "text", check: (value) => reasonProblem(value) }]}
        impact={() => <p>x</p>}
        actionLabel="Stop now"
        execute={() => Promise.resolve(DONE)}
      />
    ),
    wait: () => {
      type("Why", "ab");
    },
    en: ["Why: at least 3 characters"],
    ja: ["Why: 3文字以上で入力してください"],
    same: ["Stop it"],
  });
  runCase({
    name: "ActionPanel: the confirmation step",
    ui: () => panel(),
    wait: () => {
      type("Item id", "job-0123456789abcdef");
      fireEvent.click(screen.getByRole("button", { name: /^(Review and confirm|確認へ進む)$/ }));
    },
    en: ["It runs as alice (reviewer). Nothing is sent until you press \"Cancel now\".", "What this operation does, who can run it, whether it can be undone and what is audited:", "Back", "Confirm (ready in a moment)"],
    ja: ["alice (reviewer) として実行されます。「Cancel now」を押すまで何も送信されません。", "この操作の内容、実行できる人、元に戻せるか、監査に残るもの:", "戻る", "確認（まもなく押せます）"],
    same: ["Will cancel job-0123456789abcdef"],
  });
  runCase({
    name: "ActionPanel: locked with a reason",
    ui: () => panel("no-actor-registered"),
    en: ["Review and confirm"],
    ja: ["確認へ進む"],
    same: ["no-actor-registered"],
  });
  runCase({
    name: "ResultSummary: each outcome",
    ui: () => (
      <>
        <ResultSummary result={DONE} />
        <ResultSummary result={{ ...DONE, outcome: "already_done", target: null, result: null, jobs_handled: null }} />
        <ResultSummary result={{ ...DONE, outcome: "replayed" }} />
      </>
    ),
    en: ["Done.", "Already in that state: nothing was changed.", "This request was already carried out: nothing was done again.", "Active jobs handled", "Recorded in the audit log as an open-console operation"],
    ja: ["完了しました。", "すでにその状態です。何も変更していません。", "この要求はすでに実行済みです。", "処理した実行中のジョブ", "監査ログに記録されます"],
    same: ["2026-11-21 09:00:00 (UTC)", "kill-switch"],
  });
  runCase({
    name: "LastOperation: a failure that may have been applied",
    ui: () => (
      <>
        <LastOperation outcome={{ title: "Stop", error: new ApiError("timeout", null, "no_response", []) }} onDismiss={() => undefined} />
        <LastOperation outcome={{ title: "Stop", error: new ApiError("server", 500, "internal", []) }} onDismiss={() => undefined} />
      </>
    ),
    en: ["Last operation: Stop", "No answer was received, so the operation may nevertheless have been carried out.", "The console answered with a failure, but the operation may nevertheless have been carried out.", "The state may have changed: read the kill switch and the ledger before trying again.", "Dismiss"],
    ja: ["直前の操作: Stop", "応答がなかったため、操作は実行されている可能性があります。", "コンソールは失敗を返しましたが、操作は実行されている可能性があります。", "状態が変わっている可能性があります。", "閉じる"],
    same: ["no_response", "internal"],
  });
});

describe("the bars on every page", () => {
  const meQuery = (data: object | undefined, over: object = {}) => query({ data, ...over });
  runCase({
    name: "OperationsBar: open, the actor chosen by the console",
    ui: () => <OperationsBar me={meQuery(ME_AUTO) as never} />,
    en: ["Operations are open: they run as alice (reviewer). Anyone who can reach this port can operate.", "The console chose this actor itself, because it is the only registered human actor.", "pins it:", "factory console serve --as alice", "Operations status"],
    ja: ["操作は開放されています。alice（reviewer）として実行されます。", "登録された人の主体が1人だけなので、コンソールがこの主体を自動で選びました。", "で固定できます:", "操作の状態"],
    same: ["factory console serve --as alice", "--as"],
  });
  runCase({
    name: "OperationsBar: read-only with the commands that fix it",
    ui: () => <OperationsBar me={meQuery(NO_ACTOR) as never} />,
    en: ["Read-only.", "Operations are disabled: no actor is registered, so the console has nobody to run operations as.", "To fix it:", "factory permit actor-add, or factory console serve --as <actor-id>."],
    ja: ["閲覧のみ。", "操作は無効です: 操作の主体が1人も登録されておらず", "直すには:", "factory permit actor-add、またはfactory console serve --as <actor-id>。"],
    same: ["factory permit actor-add", "factory console serve --as <actor-id>"],
  });
  runCase({
    name: "OperationsBar: the answer could not be read, and a refresh that failed",
    ui: () => (
      <>
        <OperationsBar me={meQuery(undefined, { isError: true, error: new ApiError("network", null, "no_response", []) }) as never} />
        <OperationsBar me={meQuery(ME, { isError: true, error: new ApiError("server", 500, "internal", []) }) as never} />
        <OperationsBar me={meQuery(undefined, { isPending: true }) as never} />
      </>
    ),
    en: ["Who operations run as could not be read (no answer): operations are disabled until it can.", "The last refresh failed (HTTP 500): this may be out of date.", "Checking who operations run as…", "Try again"],
    ja: ["操作の主体を読み取れませんでした（応答なし）", "直近の更新に失敗しました（HTTPステータス 500）", "操作の主体を確認しています…", "再試行"],
  });
});

describe("the Project and Model of the console", () => {
  const scopeOf = (applied: "none" | "filtered" | "partial" | "global" | "x", over: object = {}) => ({ project: null, model: null, applied, unfiltered_sections: [], ...over }) as never;
  runCase({
    name: "ScopeBar: an address that names a Project and a Model that cannot be used, on a detail",
    ui: () => <ScopeBar />,
    path: "/cases/anomaly_demo?project=fraud_demo&model=iforest&project=anomaly_demo",
    en: ["Project and model", "Project", "All projects", "Part of the address was ignored; All projects is shown instead.", "project was given 2 times (\"fraud_demo\", \"anomaly_demo\"), so none of them was used.", "model \"iforest\" needs a valid project, and none is selected, so it was ignored."],
    ja: ["プロジェクトとモデル", "プロジェクト", "すべてのプロジェクト", "アドレスの一部を無視しました。代わりに すべてのプロジェクト を表示しています。", "project が 2 回指定されたため（\"fraud_demo\", \"anomaly_demo\"）、どれも使いませんでした。", "model \"iforest\" には有効な project が必要ですが"],
    same: ["anomaly_demo", "fraud_demo"],
  });
  runCase({
    name: "ScopeBar: a Project with its Model, and what is addressed by its id",
    ui: () => <ScopeBar />,
    path: "/cases/anomaly_demo?project=fraud_demo&model=xgboost",
    en: ["Model", "All models of fraud_demo", "This detail is addressed by its id and is not filtered by Project."],
    ja: ["モデル", "fraud_demo のすべてのモデル", "この詳細はidで指定されており、プロジェクトでは絞られません。"],
    same: ["xgboost", "lightgbm"],
  });
  runCase({
    name: "ScopeNote: filtered, partial and global",
    ui: () => (
      <>
        <ScopeNote scope={scopeOf("filtered", { project: "fraud_demo", model: "xgboost" })} sent={{ project: "fraud_demo", model: "xgboost" }} />
        <ScopeNote scope={scopeOf("partial", { project: "fraud_demo", unfiltered_sections: ["errors", "baseline_model"] })} sent={{ project: "fraud_demo" }} />
        <ScopeNote scope={scopeOf("global", { project: "fraud_demo" })} sent={{ project: "fraud_demo" }} />
      </>
    ),
    en: ["Filtered to fraud_demo / xgboost", "Filtered to fraud_demo, except:", "Global: not filtered by Project"],
    ja: ["fraud_demo / xgboost に絞り込み", "fraud_demo に絞り込み。ただし次を除く:", "全体の情報（プロジェクトで絞られません）"],
    same: ["errors", "baseline model"],
  });
  runCase({
    name: "ScopeNote: an answer that does not match the selection, and one that did not apply it",
    ui: () => (
      <>
        <ScopeNote scope={scopeOf("filtered", { project: "fraud_demo" })} sent={{ project: "anomaly_demo", model: "iforest" }} />
        <ScopeNote scope={scopeOf("filtered", { model: "xgboost" })} sent={{}} />
        <ScopeNote scope={scopeOf("none")} sent={{ project: "anomaly_demo" }} />
      </>
    ),
    en: ["The answer does not match your selection (asked: anomaly_demo / iforest, answered: fraud_demo (all models) [filtered]); do not trust it.", "(asked: all projects, answered: all projects / xgboost [filtered])", "Not filtered: this answer says no Project was applied, although anomaly_demo is selected."],
    ja: ["応答が選択と一致しません（要求: anomaly_demo / iforest、応答: fraud_demo（すべてのモデル） [filtered]）。信用しないでください。", "要求: すべてのプロジェクト、応答: すべてのプロジェクト / xgboost", "絞り込みなし: anomaly_demo が選ばれていますが"],
    same: ["filtered"],
  });
  runCase({
    name: "NotProjectScoped: what is not limited by the Project",
    ui: () => <NotProjectScoped what={(project) => `target-of-${project}`} />,
    path: "/operations?project=fraud_demo",
    en: ["Global: not filtered by Project.", "target-of-fraud"],
    ja: ["全体の情報（プロジェクトで絞られません）。"],
    same: ["target-of-fraud"],
  });
  runCase({
    name: "KillSwitchScope",
    ui: () => <KillSwitchScope />,
    path: "/?project=nlp_demo",
    en: ["Global: the kill switch is not filtered by Project (nlp_demo is selected; it applies to every project)."],
    ja: ["全体の情報: kill switchはプロジェクトで絞られません（nlp_demo を選択中ですが"],
    same: ["nlp_demo"],
  });
});

describe("the links and the detail parts", () => {
  runCase({
    name: "ResourceLink: a link with its title, and the values that are not links with the reason",
    ui: () => (
      <>
        <ResourceLink kind="release" id={`rel-${"b".repeat(64)}`} />
        <ResourceLink kind="job" id="job-xyz" />
        <ResourceLink kind="model" id="iforest" owner="fraud_demo" />
        <ResourceLink kind="candidate" id="text-sha256:0123456789abcdef" />
        <ResourceLink kind="permit" id="" />
        <ResourceLink kind="case" id="anomaly_demo" unreadable="case-could-not-be-read" />
      </>
    ),
    en: ["(no detail screen opens: not shaped like a job id, so there is nothing to open)", "(no detail screen opens: iforest is not a model of fraud_demo)", "(no detail screen opens: the console shows only a marker here: the value is not shaped like a candidate id)", "(no detail screen opens: no permit id was recorded)"],
    ja: ["（開ける詳細画面はありません: ジョブのidの形ではないため、開く先がありません）", "iforest は fraud_demo のモデルではありません", "コンソールはここにマーカーだけを表示しています", "permitのidが記録されていません"],
    same: ["job-xyz", "iforest", "text-sha256:0123456789ab…", "case-could-not-be-read"],
    wait: () => {
      const link = document.querySelector("a[data-resource-kind='release']");
      expect(link?.getAttribute("title")).toMatch(/release|リリース/);
    },
  });
  runCase({
    name: "Breadcrumbs, Related and Part",
    ui: () => (
      <>
        <Breadcrumbs trail={[{ label: "Cases", path: "/cases" }, { label: "anomaly_demo" }]} />
        <Related id="rel">
          <p>x</p>
        </Related>
        <Part id="pt" term="concept.candidate" title="Candidates" empty={null} unreadable>
          <p>y</p>
        </Part>
        <Part id="pe" term="concept.candidate" title="Releases" empty="No release.">
          <p>z</p>
        </Part>
      </>
    ),
    en: ["Breadcrumb", "Related resources", "Unreadable: candidates could not be read, so nothing is said about them (this is not \"none\")."],
    ja: ["パンくずリスト", "関連するリソース", "読み取れません: candidatesを読み取れなかったため"],
    same: ["anomaly_demo", "No release."],
  });
  runCase({
    name: "CandidatesTable, WorkflowsTable and LoopsTable",
    ui: () => (
      <>
        <CandidatesTable caption="candidates-of-anomaly" items={[candidateItem({ model_id: null })]} />
        <WorkflowsTable caption="Workflows" items={[workflow({ workflow_id: WORKFLOW_ID })]} />
        <LoopsTable caption="Loops" items={[loopItem({ stop_reason: null })]} />
      </>
    ),
    en: ["Frozen at", "not provided", "New trainings", "Cache hits", "Started", "Last recorded state", "Stopped because", "not stopped", "Trials"],
    ja: ["固定日時", "未提供", "新規の学習", "キャッシュヒット", "開始", "最後に記録された状態", "停止の理由", "停止していません", "試行"],
    same: [WORKFLOW_ID],
  });
});

// the KillSwitchBanner reads the API: a scripted answer for it
describe("KillSwitchBanner in both languages, with a scripted kill switch", () => {
  for (const locale of ["en", "ja"] as const) {
    it(`${locale}: says the state as the screen's own words and keeps the values`, async () => {
      const { fetch } = scriptedFetch({ "GET /api/kill-switch": () => json(200, killSwitch("set")) });
      const { container } = renderUi(<KillSwitchBanner />, { api: createApiClient(fetch), locale });
      await waitFor(() => {
        expect(container.querySelector("[data-kill-switch='set']")).not.toBeNull();
      });
      const text = words(container);
      if (locale === "en") {
        expect(text).toContain("Kill switch is SET.");
        expect(japaneseTexts(container)).toEqual([]);
      } else {
        expect(text).toContain("kill switch: SET（作動中）。");
        expect(text).toContain("設定者");
        expect(englishSentences(container)).toEqual([]);
      }
      expect(text).toContain("operator");
      expect(text).toContain("2026-11-21 07:30:00 (UTC)");
    });
    it(`${locale}: a failed first read says unknown, never clear`, async () => {
      const { fetch } = scriptedFetch({ "GET /api/kill-switch": () => json(503, { error: "ledger_down", reasons: [] }) });
      const { container } = renderUi(<KillSwitchBanner />, { api: createApiClient(fetch), locale });
      await waitFor(() => {
        expect(container.querySelector("[data-kill-switch='unread']")).not.toBeNull();
        expect(container.textContent).toContain("ledger_down");
      });
      const text = words(container);
      expect(text).toContain(locale === "en" ? "Kill switch: unknown (it could not be read)." : "kill switch: 不明（読み取れませんでした）。");
      expect(locale === "en" ? japaneseTexts(container) : englishSentences(container)).toEqual([]);
    });
  }
});
