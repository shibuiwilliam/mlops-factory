import type { ReactNode } from "react";
import type { UseQueryResult } from "@tanstack/react-query";
import type { ExplanationItem, ExplanationState, InferenceGroupBy, InferenceGroupItem, InferenceGroups, JobSummary, JobSummaryItem, Measure, PageQuery } from "../api/client";
import { useInference, useInferenceByBackend, useInferenceByCandidate, useInferenceByRelease, useInferenceExplanations, useInferenceJobSummary } from "../api/queries";
import { NotChartedNote } from "../charts/placed/common";
import { InferenceGroupLatency, InferenceLatency } from "../charts/placed/Inference";
import { totalOf } from "../charts/adapters";
import { Col } from "../components/Col";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar, type Stamped } from "../components/FreshnessBar";
import { Heading } from "../components/Heading";
import { LegendScope, NameChip, legendMark, useInLegend } from "../components/InfoChip";
import { measuredNumber } from "../components/measure";
import { MeasureValue } from "../components/MeasureValue";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { Pager } from "../components/Pager";
import { EmptyUnknown } from "../components/SelectionUnknown";
import { SourcesPanel } from "../components/SourcesPanel";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState, type PageState } from "../components/usePage";
import { Num } from "../format";
import type { MessageKey } from "../i18n";
import { useT } from "../i18n/I18nProvider";
import { termId, type TermId } from "../glossary";
import { ResourceLink } from "../links/ResourceLink";

/** The name of this screen in the inventory of charts (`NO_CHART_FOR`): a lookup key, not text. */
const SCREEN = "Inference";

type Store = InferenceGroups["store"];
type Problem = NonNullable<InferenceGroups["problem"]>;
type JobKind = JobSummaryItem["kind"];

const PROBLEMS: Readonly<Record<Problem, MessageKey>> = {
  symlink_in_path: "views.inference.problem.symlink_in_path",
  not_a_directory: "views.inference.problem.not_a_directory",
  not_a_file: "views.inference.problem.not_a_file",
  linked_file: "views.inference.problem.linked_file",
  unreadable: "views.inference.problem.unreadable",
  not_a_database: "views.inference.problem.not_a_database",
  missing_column: "views.inference.problem.missing_column",
  missing_table: "views.inference.problem.missing_table",
  locked: "views.inference.problem.locked",
  needs_recovery: "views.inference.problem.needs_recovery",
  changed_during_read: "views.inference.problem.changed_during_read",
  replay_marker: "views.inference.problem.replay_marker",
  too_many_records: "views.inference.problem.too_many_records",
  too_many_keys: "views.inference.problem.too_many_keys",
  too_large: "views.inference.problem.too_large",
};

const GROUP_TITLES: Readonly<Record<InferenceGroupBy, MessageKey>> = {
  candidate: "views.inference.by.candidate",
  release: "views.inference.by.release",
  backend: "views.inference.by.backend",
};
const JOB_KINDS: Readonly<Record<JobKind, MessageKey>> = {
  batch: "views.inference.jobs.kind_batch",
  async: "views.inference.jobs.kind_async",
};
const ATTRIBUTIONS: Readonly<Record<JobSummaryItem["attribution"], MessageKey>> = {
  not_applied: "views.inference.jobs.attribution_not_applied",
  of_model: "views.inference.jobs.attribution_of_model",
  no_candidate_yet: "views.inference.jobs.attribution_no_candidate_yet",
};
/** What is said under a candidate whose document is there and not usable (a missing one is said by its link). */
const FLAWED_DOCUMENTS: Readonly<Record<"digest_mismatch" | "unreadable", MessageKey>> = {
  digest_mismatch: "views.inference.document.digest_mismatch",
  unreadable: "views.inference.document.unreadable",
};
/** What is not recorded by the writers of these records: said on the screen, never filled in. */
const NOT_RECORDED: readonly MessageKey[] = [
  "views.inference.not_recorded.backend",
  "views.inference.not_recorded.refused_before",
  "views.inference.not_recorded.router",
  "views.inference.not_recorded.retention",
];

/** One state word of a record, with its chip (inside a table: listed by the table's legend). */
function StateWord({ word }: { word: string }) {
  const inLegend = useInLegend();
  return (
    <>
      <span className="badge" data-i18n-skip="true" {...legendMark(inLegend, termId("word", word))}>
        {word}
      </span>
      <NameChip kind="word" name={word} />
    </>
  );
}

/** A candidate by its digest: a link only when a document of it can be opened (a digest with no document has no screen). */
function CandidateName({ digest, document }: { digest: string; document: InferenceGroupItem["candidate_document"] }) {
  const t = useT();
  return (
    <div data-candidate-document={document ?? "unknown"}>
      {document === "not_found" || document === null ? (
        <ResourceLink kind="candidate" id={digest} unreadable={t("views.inference.link.no_document")} />
      ) : (
        <ResourceLink kind="candidate" id={digest} />
      )}
      {document === "digest_mismatch" || document === "unreadable" ? <p className="hint">{t(FLAWED_DOCUMENTS[document])}</p> : null}
    </div>
  );
}

function Named({ label, which, children }: { label: MessageKey; which: string; children: ReactNode }) {
  const t = useT();
  return (
    <div data-part={which}>
      <span className="hint">{t(label)}</span> {children}
    </div>
  );
}

/** The measures of one cell, each under its metric's name. */
function Cell({ measures }: { measures: readonly Measure[] }) {
  return (
    <ul className="plain">
      {measures.map((measure) => (
        <li key={measure.metric}>
          <MeasureValue measure={measure} showMetric />
        </li>
      ))}
    </ul>
  );
}

function GroupRow({ group, by }: { group: InferenceGroupItem; by: InferenceGroupBy }) {
  const t = useT();
  const candidate = group.candidate;
  const release = group.release_id;
  return (
    <tr data-group={group.id} data-group-case={group.case} data-provenance={group.provenance} data-complete={group.complete ? "true" : "false"}>
      <th scope="row">
        <Named label="views.inference.group.case" which="case">
          <ResourceLink kind="case" id={group.case} />
        </Named>
        <Named label="views.inference.group.provenance" which="provenance">
          <StateWord word={group.provenance} />
        </Named>
        {release === null ? null : (
          <Named label="views.inference.group.release" which="release">
            {group.release_page === "recorded" ? (
              <ResourceLink kind="release" id={release} />
            ) : (
              <ResourceLink kind="release" id={release} unreadable={t("views.inference.link.no_release_record")} />
            )}
          </Named>
        )}
        {candidate === null ? (
          by === "release" ? (
            <Named label="views.inference.group.candidate" which="candidate">
              <span className="none">{t("views.inference.group.no_one_candidate")}</span>
            </Named>
          ) : null
        ) : (
          <Named label="views.inference.group.candidate" which="candidate">
            <CandidateName digest={candidate} document={group.candidate_document} />
          </Named>
        )}
        {group.complete ? null : (
          <p className="notice notice-warn" role="note" data-group-incomplete="true">
            {t("views.inference.group.incomplete")}
          </p>
        )}
      </th>
      <td>
        <MeasureValue measure={group.backend} />
      </td>
      <td>
        <Cell measures={by === "candidate" ? [group.served_releases] : by === "release" ? [group.served_candidates] : [group.served_candidates, group.served_releases]} />
      </td>
      <td>
        <Cell measures={[group.attempts, group.ok_responses]} />
      </td>
      <td>
        <Cell measures={[group.inference_errors, group.timeouts, group.rejected, group.error_rate]} />
      </td>
      <td>
        <Cell measures={[group.latency_p50, group.latency_p95]} />
      </td>
    </tr>
  );
}

function GroupTable({ title, by, groups }: { title: string; by: InferenceGroupBy; groups: readonly InferenceGroupItem[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="inference-groups" data-inference-groups={by}>
        <caption>{title}</caption>
        <thead>
          <tr>
            <Col term="field.inference_group">{t("views.inference.col.group")}</Col>
            <Col term="metric.inference_backend">{t("views.inference.col.backend")}</Col>
            <Col term="field.inference_serving">{t("views.inference.col.serving")}</Col>
            <Col term="field.inference_responses">{t("views.inference.col.responses")}</Col>
            <Col term="field.inference_failures">{t("views.inference.col.failures")}</Col>
            <Col term="field.inference_latency">{t("views.inference.col.latency")}</Col>
          </tr>
        </thead>
        <tbody>
          {groups.map((group) => (
            <GroupRow key={group.id} group={group} by={by} />
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** Why a store gives nothing, in words: that it is not there (nothing was recorded) is never the words of one not read. */
function StoreNote({ store, problem, missing, subject }: { store: Store; problem: Problem | null | undefined; missing: MessageKey; subject: MessageKey }) {
  const t = useT();
  if (store === "present") return null;
  if (store === "missing")
    return (
      <p className="none" data-store="missing">
        {t(missing)}
      </p>
    );
  return (
    <div className="notice notice-unreadable" role="note" data-store={store}>
      <p>
        <strong>{t(subject)}</strong>
      </p>
      <p>{t(store === "refused" ? "views.inference.store.refused" : store === "over_bound" ? "views.inference.store.over_bound" : "views.inference.store.unreadable")}</p>
      <p data-problem={problem ?? "unreadable"}>{t(PROBLEMS[problem ?? "unreadable"])}</p>
    </div>
  );
}

/** The states every list of this screen has: loading, a failure named with retry, and when the answer is from. */
function Reading<T extends Stamped>({ id, title, term, query, children }: { id: string; title: string; term: TermId; query: UseQueryResult<T>; children: (data: T) => ReactNode }) {
  const t = useT();
  const data = query.data;
  return (
    <section aria-labelledby={`${id}-title`} className="panel" data-panel={id}>
      <Heading level={4} id={`${id}-title`} term={term}>
        {title}
      </Heading>
      {query.isPending ? <p role="status">{t("components.paged.loading", { title })}</p> : null}
      {query.isError && data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          {children(data)}
        </>
      )}
    </section>
  );
}

const GROUP_READS: Readonly<Record<InferenceGroupBy, (q: PageQuery) => UseQueryResult<InferenceGroups>>> = {
  candidate: useInferenceByCandidate,
  release: useInferenceByRelease,
  backend: useInferenceByBackend,
};

function Groups({ data, by, title, page }: { data: InferenceGroups; by: InferenceGroupBy; title: string; page: PageState }) {
  const t = useT();
  const items = data.items;
  // a list that is not computed is said so once, above: neither the panel nor the pager adds that it "could not be read"
  const notComputed = data.store === "over_bound";
  return (
    <>
      <StoreNote store={data.store} problem={data.problem} missing="views.inference.groups.missing" subject="views.inference.groups.subject" />
      {data.store === "over_bound" ? (
        <p data-over-bound="true">
          <MeasureValue measure={data.recorded_attempts} showMetric /> {t("views.inference.groups.bound")} <Num value={data.attempt_bound} />
        </p>
      ) : null}
      {data.store === "present" && !data.complete ? (
        <p className="notice notice-warn" role="note" data-incomplete="true">
          {t("views.inference.groups.incomplete")}
        </p>
      ) : null}
      {data.store === "present" ? (
        <div data-counts="true">
          <p>
            <MeasureValue measure={data.grouped_attempts} showMetric />
          </p>
          <p>
            <MeasureValue measure={data.unassigned_attempts} showMetric />
          </p>
        </div>
      ) : null}
      {items === null ? (
        <>
          <p className="hint" data-chart-withheld="true">
            {t("views.inference.groups.no_chart_unread")}
          </p>
          {notComputed ? null : <UnreadablePanel what={title} reason={data.total} />}
        </>
      ) : (
        <>
          {items.length > 0 || measuredNumber(data.total) === 0 || data.store === "missing" ? (
            <InferenceGroupLatency groups={items} total={totalOf(data.total)} level={4} />
          ) : null}
          {items.length > 0 ? (
            <GroupTable title={title} by={by} groups={items} />
          ) : data.store === "missing" ? null : measuredNumber(data.total) === 0 ? (
            <p className="none" data-empty="true">
              {t("views.inference.groups.none")}
            </p>
          ) : measuredNumber(data.total) === null ? (
            <EmptyUnknown total={data.total} />
          ) : (
            <p className="none" data-empty-page="true">
              {t("views.inference.page.empty")}
            </p>
          )}
        </>
      )}
      {notComputed ? null : <Pager title={title} total={data.total} page={page} maxLimit={data.max_limit} count={items === null ? null : items.length} />}
      <SourcesPanel sources={data.sources} />
    </>
  );
}

function GroupPanel({ by, prefix }: { by: InferenceGroupBy; prefix: string }) {
  const t = useT();
  const page = usePageState(prefix);
  const useRead = GROUP_READS[by];
  const query = useRead({ limit: page.limit, offset: page.offset });
  const title = t(GROUP_TITLES[by]);
  return (
    <Reading id={`inference-by-${by}`} title={title} term="concept.inference_groups" query={query}>
      {(data) => <Groups data={data} by={by} title={title} page={page} />}
    </Reading>
  );
}

function JobRow({ item }: { item: JobSummaryItem }) {
  const t = useT();
  return (
    <tr data-job-group={item.id} data-job-kind={item.kind} data-job-case={item.case} data-job-status={item.status ?? "unreadable"} data-attribution={item.attribution} data-complete={item.complete ? "true" : "false"}>
      <th scope="row">{t(JOB_KINDS[item.kind])}</th>
      <td>
        <ResourceLink kind="case" id={item.case} />
      </td>
      <td>
        {item.status === null ? (
          <span className="none" data-status-unreadable="true">
            {t("views.inference.jobs.status_unreadable")}
          </span>
        ) : (
          <StateWord word={item.status} />
        )}
      </td>
      <td>{t(ATTRIBUTIONS[item.attribution])}</td>
      <td>
        <MeasureValue measure={item.jobs} />
      </td>
      <td>
        <span className="hint">{t(item.kind === "batch" ? "views.inference.jobs.input_rows" : "views.inference.jobs.input_records")}</span>{" "}
        <MeasureValue measure={item.item_count} />
      </td>
      <td>
        <MeasureValue measure={item.failed_count} />
      </td>
    </tr>
  );
}

function Jobs({ data, title, page }: { data: JobSummary; title: string; page: PageState }) {
  const t = useT();
  const items = data.items;
  const absent = data.batch_store === "missing" && data.async_store === "missing";
  const total = measuredNumber(data.total);
  // no list because a store is not computed: the notices of the two stores say why each gives no row
  const notComputed = items === null && (data.batch_store === "over_bound" || data.async_store === "over_bound");
  return (
    <>
      <div data-job-store="batch">
        <StoreNote store={data.batch_store} problem={data.batch_problem} missing="views.inference.jobs.batch_missing" subject="views.inference.jobs.batch_subject" />
        {data.batch_store === "present" ? <MeasureValue measure={data.batch_unassigned} showMetric /> : null}
        {data.batch_store === "over_bound" ? (
          <p data-over-bound="batch">
            <MeasureValue measure={data.batch_recorded} showMetric /> {t("views.inference.jobs.bound")} <Num value={data.job_bound} />
          </p>
        ) : null}
      </div>
      <div data-job-store="async">
        <StoreNote store={data.async_store} problem={data.async_problem} missing="views.inference.jobs.async_missing" subject="views.inference.jobs.async_subject" />
        {data.async_store === "present" ? <MeasureValue measure={data.async_unassigned} showMetric /> : null}
        {data.async_store === "over_bound" ? (
          <p data-over-bound="async">
            <MeasureValue measure={data.async_recorded} showMetric /> {t("views.inference.jobs.bound")} <Num value={data.job_bound} />
          </p>
        ) : null}
      </div>
      {items === null ? (
        notComputed ? null : <UnreadablePanel what={title} reason={data.total} />
      ) : items.length > 0 ? (
        <LegendScope>
          <table className="inference-jobs" data-inference-jobs="true">
            <caption>{title}</caption>
            <thead>
              <tr>
                <Col term="field.inference_job_store">{t("views.inference.jobs.col_kind")}</Col>
                <Col term="field.case">{t("views.inference.jobs.col_case")}</Col>
                <Col term="field.inference_job_status">{t("views.inference.jobs.col_status")}</Col>
                <Col term="field.inference_attribution">{t("views.inference.jobs.col_attribution")}</Col>
                <Col term="metric.summary_jobs">{t("views.inference.jobs.col_jobs")}</Col>
                <Col term="metric.summary_items">{t("views.inference.jobs.col_items")}</Col>
                <Col term="metric.summary_failed">{t("views.inference.jobs.col_failed")}</Col>
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <JobRow key={item.id} item={item} />
              ))}
            </tbody>
          </table>
        </LegendScope>
      ) : absent ? null : total === 0 ? (
        <p className="none" data-empty="true">
          {t("views.inference.jobs.none")}
        </p>
      ) : total === null ? (
        <EmptyUnknown total={data.total} />
      ) : (
        <p className="none" data-empty-page="true">
          {t("views.inference.page.empty")}
        </p>
      )}
      {notComputed ? null : <Pager title={title} total={data.total} page={page} maxLimit={data.max_limit} count={items === null ? null : items.length} />}
      <SourcesPanel sources={data.sources} />
    </>
  );
}

function JobsPanel() {
  const t = useT();
  const page = usePageState("js_");
  const query = useInferenceJobSummary({ limit: page.limit, offset: page.offset });
  const title = t("views.inference.jobs.title");
  return (
    <Reading id="inference-job-summary" title={title} term="concept.inference_job_results" query={query}>
      {(data) => (
        <>
          <p className="hint">{t("views.inference.jobs.note")}</p>
          <Jobs data={data} title={title} page={page} />
        </>
      )}
    </Reading>
  );
}

function ExplanationRow({ item }: { item: ExplanationItem }) {
  const t = useT();
  return (
    <tr data-explanation={item.candidate} data-candidate-document={item.candidate_document}>
      <th scope="row">
        <CandidateName digest={item.candidate} document={item.candidate_document} />
      </th>
      <td>
        {item.case === null ? (
          <span className="none">{t("views.inference.explanations.no_case")}</span>
        ) : (
          <ResourceLink kind="case" id={item.case} />
        )}
      </td>
      <td>
        <Cell measures={[item.explanation, item.explanation_reports]} />
      </td>
      <td>
        <Cell measures={[item.online_requests, item.online_explanations, item.online_truncated]} />
      </td>
    </tr>
  );
}

const CANDIDATE_STORE: Readonly<Record<Exclude<ExplanationState["candidate_store"], "present">, MessageKey>> = {
  missing: "views.inference.explanations.candidates_missing",
  unreadable: "views.inference.explanations.candidates_unreadable",
};

function Explanations({ data, title, page }: { data: ExplanationState; title: string; page: PageState }) {
  const t = useT();
  const items = data.items;
  const total = measuredNumber(data.total);
  const absent = data.candidate_store === "missing" && data.online_store === "missing";
  return (
    <>
      {data.candidate_store === "present" ? null : (
        <p className={data.candidate_store === "missing" ? "none" : "notice notice-unreadable"} data-candidate-store={data.candidate_store}>
          {t(CANDIDATE_STORE[data.candidate_store])}
        </p>
      )}
      <div data-online-store={data.online_store}>
        <StoreNote store={data.online_store} problem={data.online_problem} missing="views.inference.explanations.log_missing" subject="views.inference.explanations.log_subject" />
        {data.online_store === "present" ? <Cell measures={[data.online_files, data.online_files_unread, data.online_unreadable_lines]} /> : null}
      </div>
      {items === null ? (
        <UnreadablePanel what={title} reason={data.total} />
      ) : items.length > 0 ? (
        <LegendScope>
          <table className="inference-explanations" data-inference-explanations="true">
            <caption>{title}</caption>
            <thead>
              <tr>
                <Col term="field.inference_candidate">{t("views.inference.explanations.col_candidate")}</Col>
                <Col term="field.case">{t("views.inference.explanations.col_case")}</Col>
                <Col term="field.inference_reports">{t("views.inference.explanations.col_reports")}</Col>
                <Col term="field.inference_online">{t("views.inference.explanations.col_online")}</Col>
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <ExplanationRow key={item.id} item={item} />
              ))}
            </tbody>
          </table>
        </LegendScope>
      ) : absent && total === null ? (
        <p className="none" data-empty="true">
          {t("views.inference.explanations.nothing_recorded")}
        </p>
      ) : total === 0 ? (
        <p className="none" data-empty="true">
          {t("views.inference.explanations.none")}
        </p>
      ) : total === null ? (
        <EmptyUnknown total={data.total} />
      ) : (
        <p className="none" data-empty-page="true">
          {t("views.inference.page.empty")}
        </p>
      )}
      <Pager title={title} total={data.total} page={page} maxLimit={data.max_limit} count={items === null ? null : items.length} />
      <SourcesPanel sources={data.sources} />
    </>
  );
}

function ExplanationsPanel() {
  const t = useT();
  const page = usePageState("ex_");
  const query = useInferenceExplanations({ limit: page.limit, offset: page.offset });
  const title = t("views.inference.explanations.title");
  return (
    <Reading id="inference-explanations" title={title} term="concept.inference_explanations" query={query}>
      {(data) => (
        <>
          <p className="hint" data-explanation-note="true">
            {t("views.inference.explanations.note")}
          </p>
          <p className="hint">{t("views.inference.explanations.log_note")}</p>
          <Explanations data={data} title={title} page={page} />
        </>
      )}
    </Reading>
  );
}

/** The three breakdowns, each with the prefix of its page in the address. */
const PANELS: readonly (readonly [InferenceGroupBy, string])[] = [
  ["candidate", "bc_"],
  ["release", "br_"],
  ["backend", "bb_"],
];

/** Request, error and latency aggregates of the inference service, as recorded in the ledger (the dashboard's rows). */
function Aggregates() {
  const t = useT();
  const page = usePageState();
  const query = useInference({ limit: page.limit, offset: page.offset });
  return (
    <PagedRowsPanel
      id="inference-rows"
      term="concept.inference_aggregates"
      title={t("views.inference.rows_title")}
      query={query}
      page={page}
      note={t("views.inference.note")}
      chart={(data) => <InferenceLatency rows={data.items} total={totalOf(data.total)} level={4} />}
    />
  );
}

/**
 * The inference service in aggregates: the dashboard's counts, latency and errors; the same answered attempts by
 * candidate, release and backend; the batch and asynchronous job results as counts and states; and the state of the
 * explanations (Y36). No request is listed.
 */
export function Inference() {
  const t = useT();
  return (
    <section aria-labelledby="inference-title">
      <Heading level={2} id="inference-title" term="screen.inference">
        {t("views.inference.title")}
      </Heading>
      <Aggregates />
      <section aria-labelledby="inference-breakdown-title" data-inference-breakdown="true">
        <Heading level={3} id="inference-breakdown-title" term="concept.inference_groups">
          {t("views.inference.breakdown.title")}
        </Heading>
        <p className="hint">{t("views.inference.breakdown.note")}</p>
        <ul className="hint" data-not-recorded="true">
          {NOT_RECORDED.map((key) => (
            <li key={key}>{t(key)}</li>
          ))}
        </ul>
        {PANELS.map(([by, prefix]) => (
          <GroupPanel key={by} by={by} prefix={prefix} />
        ))}
      </section>
      <section aria-labelledby="inference-results-title">
        <Heading level={3} id="inference-results-title" term="concept.inference_job_results">
          {t("views.inference.results.title")}
        </Heading>
        <NotChartedNote of={SCREEN} />
        <JobsPanel />
        <ExplanationsPanel />
      </section>
    </section>
  );
}
