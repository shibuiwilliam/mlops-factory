import type { UseQueryResult } from "@tanstack/react-query";
import { useQuickRuns } from "../api/queries";
import { useT, type MessageKey, type Translate } from "../i18n";
import type { QuickRunItem } from "../api/client";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge } from "../components/StatusBadge";
import { Time } from "../format";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { Col } from "../components/Col";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "Quick";

/** The command that starts a run: shown as text, never run by the console (ADR-0077 decision 1). */
export const START_COMMAND = "uv run factory quick run --data <path-to-csv-or-parquet> --target <column>";

/** Why a value of a run is not measured, by what the run's record says (a run with no summary, or one that cannot be read). */
const WHY: Record<QuickRunItem["run_state"], MessageKey> = {
  running: "views.quick.why.running",
  succeeded: "views.quick.why.succeeded",
  failed: "views.quick.why.ended",
  stopped: "views.quick.why.ended",
  unreadable: "views.quick.why.unreadable",
};

/** The reason, in words, that a run's summary values are not there. */
export function whyNotMeasured(t: Translate, item: Pick<QuickRunItem, "run_state" | "summary_state">): string {
  return t(item.summary_state === "unreadable" ? "views.quick.why.unreadable" : WHY[item.run_state]);
}

/** A value that is not there, said as "not measured" with the reason (never a blank cell and never 0). */
export function NotMeasured({ item }: { item: Pick<QuickRunItem, "run_state" | "summary_state"> }) {
  const t = useT();
  return (
    <span className="none" data-not-measured="true">
      {t("views.quick.not_measured", { why: whyNotMeasured(t, item) })}
    </span>
  );
}

/** A verdict (one of four words) as a badge, or "not measured" with the reason when the run has none. */
export function Verdict({ verdict, item }: { verdict: string | null | undefined; item: Pick<QuickRunItem, "run_state" | "summary_state"> }) {
  return verdict === null || verdict === undefined ? <NotMeasured item={item} /> : <StatusBadge status={verdict} />;
}

/** A word of the run (the task, the metric) or "not measured" when the run has no summary to say it. */
export function Plain({ text, item }: { text: string | null | undefined; item: Pick<QuickRunItem, "run_state" | "summary_state"> }) {
  return text === null || text === undefined ? <NotMeasured item={item} /> : <code>{text}</code>;
}

/** The quick runs as a table: each run id is a link to the run's own screen (`self`: on that screen it is the page). */
export function QuickRunsTable({ items, self = false }: { items: readonly QuickRunItem[]; self?: boolean }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-quick-runs="true">
        <caption>{t("views.quick.table.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.quick_run_id">{t("views.quick.table.col_run")}</Col>
            <Col term="field.quick_state">{t("views.quick.table.col_state")}</Col>
            <Col term="field.quick_task">{t("views.quick.table.col_task")}</Col>
            <Col term="field.quick_metric">{t("views.quick.table.col_metric")}</Col>
            <Col term="field.quick_test_value">{t("views.quick.table.col_test_value")}</Col>
            <Col term="field.quick_verdict">{t("views.quick.table.col_vs_dummy")}</Col>
            <Col term="field.quick_verdict">{t("views.quick.table.col_vs_linear")}</Col>
            <Col term="dimension.created_at">{t("views.quick.table.col_created")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={item.run_id} data-run={item.run_id} data-run-state={item.run_state} data-integrity={item.integrity}>
              <th scope="row">{self ? <code>{item.run_id}</code> : <ResourceLink kind="quick" id={item.run_id} />}</th>
              <td>
                <StatusBadge status={item.run_state} />
                {item.reason === null || item.reason === undefined ? null : (
                  <span className="hint" data-i18n-skip="true">
                    {" "}
                    {item.reason.replaceAll("_", " ")}
                  </span>
                )}
              </td>
              <td>
                <Plain text={item.task} item={item} />
              </td>
              <td>
                <Plain text={item.primary_metric} item={item} />
              </td>
              <td>
                <MeasureValue measure={item.test_value} />
              </td>
              <td>
                <Verdict verdict={item.verdict_vs_dummy} item={item} />
              </td>
              <td>
                <Verdict verdict={item.verdict_vs_linear} item={item} />
              </td>
              <td>
                <Time value={item.created_at} missing={t("components.status.not_recorded")} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** The notices every Quick screen carries: a dev evaluation only, the test split is used once, searched values are optimistic. */
export function QuickNotices({ detail = false }: { detail?: boolean }) {
  const t = useT();
  return (
    <div className="notice notice-info" role="note" data-quick-notices="true">
      <p data-dev-only="true">
        <strong>{t("views.quick.notice.dev_only")}</strong>
        <InfoChip term="concept.quick_run" />
      </p>
      <p data-test-once="true">{t("views.quick.notice.test_once")}</p>
      <p data-optimistic-note="true">
        {t("views.quick.notice.optimistic")}
        <InfoChip term="concept.optimistic_dev_value" />
      </p>
      {detail ? null : <p data-small-sample-note="true">{t("views.quick.notice.small_sample")}</p>}
    </div>
  );
}

function Loading({ text, query }: { text: string; query: UseQueryResult }) {
  return (
    <>
      {query.isPending ? <p role="status">{text}</p> : null}
      {query.isError && query.data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
    </>
  );
}

/** Quick: the runs of quick modeling (a dev check of a table). Read-only: a run is started with the CLI, never here. */
export function Quick() {
  const t = useT();
  const page = usePageState();
  const query = useQuickRuns({ limit: page.limit, offset: page.offset });
  const data = query.data;
  return (
    <section aria-labelledby="quick-title">
      <Heading level={2} id="quick-title" term="screen.quick">
        {t("views.quick.title")}
      </Heading>
      <p className="hint">{t("views.quick.hint")}</p>
      <QuickNotices />
      <NotChartedNote of={SCREEN} />
      <p className="hint" data-start-command="true">
        {t("views.quick.start_command")} <code data-i18n-skip="true">{START_COMMAND}</code>
      </p>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      <Loading text={t("views.quick.loading")} query={query} />
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          {data.truncated ? (
            <p className="notice notice-warn" role="note" data-truncated="true">
              {t("views.quick.truncated")}
              {data.truncation_note === null || data.truncation_note === undefined ? null : (
                <span data-i18n-skip="true"> {data.truncation_note}</span>
              )}
            </p>
          ) : null}
          <p data-refused-count="true">
            {t("views.quick.refused")}
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what={t("views.quick.unreadable_what")} reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.quick.empty")}
            </p>
          ) : (
            <QuickRunsTable items={data.items} />
          )}
          <Pager
            title={t("views.quick.pager_title")}
            total={data.total}
            page={page}
            maxLimit={data.max_limit}
            count={data.items === null ? null : data.items.length}
          />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}
