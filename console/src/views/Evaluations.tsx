import type { ReactNode } from "react";
import { useEvaluationIntakes, useEvaluationReports } from "../api/queries";
import { useT, type MessageKey } from "../i18n";
import type { EvaluationIntakeItem, EvaluationMetricItem, EvaluationReportItem, Measure } from "../api/client";
import { Col } from "../components/Col";
import { DigestText, isDigestLike } from "../components/DigestText";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { Heading } from "../components/Heading";
import { InfoChip, LegendScope, NameChip, legendMark, useInLegend } from "../components/InfoChip";
import { measuredNumber } from "../components/measure";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge } from "../components/StatusBadge";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { Num, Time } from "../format";
import { termId } from "../glossary";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "Evaluations";

type Store = "present" | "missing" | "refused" | "unreadable";
type StoreProblem = "symlink_in_path" | "not_a_directory" | "not_a_file" | "unreadable";

const STORE_PROBLEMS: Readonly<Record<StoreProblem, MessageKey>> = {
  symlink_in_path: "views.evaluations.store_problem.symlink_in_path",
  not_a_directory: "views.evaluations.store_problem.not_a_directory",
  not_a_file: "views.evaluations.store_problem.not_a_file",
  unreadable: "views.evaluations.store_problem.unreadable",
};

const REPORT_PROBLEMS: Readonly<Record<NonNullable<EvaluationReportItem["problem"]>, MessageKey>> = {
  symlink_in_path: "views.evaluations.problem.symlink_in_path",
  not_a_file: "views.evaluations.problem.not_a_file",
  too_large: "views.evaluations.problem.too_large",
  unreadable: "views.evaluations.problem.unreadable",
  schema_mismatch: "views.evaluations.problem.schema_mismatch",
  digest_mismatch: "views.evaluations.problem.digest_mismatch",
  missing: "views.evaluations.problem.missing",
};

const CANDIDATE_STATES: Readonly<Record<NonNullable<EvaluationReportItem["candidate_state"]>, MessageKey>> = {
  verified: "views.evaluations.candidate.verified",
  digest_mismatch: "views.evaluations.candidate.digest_mismatch",
  unreadable: "views.evaluations.candidate.unreadable",
  not_found: "views.evaluations.candidate.not_found",
  not_read: "views.evaluations.candidate.not_read",
};

const MATCHES: Readonly<Record<NonNullable<EvaluationReportItem["ledger_match"]>, MessageKey>> = {
  matches: "views.evaluations.match.matches",
  differs: "views.evaluations.match.differs",
  not_named: "views.evaluations.match.not_named",
  unavailable: "views.evaluations.match.unavailable",
};

type Provenance = NonNullable<EvaluationReportItem["provenance"]>;

/** What stands behind a verified report, in words. Only a report the ledger backs is said to hold the evaluator's values. */
const PROVENANCE: Readonly<Record<Provenance, MessageKey>> = {
  ledger_backed: "views.evaluations.provenance.ledger_backed",
  not_backed: "views.evaluations.provenance.not_backed",
  test_hook: "views.evaluations.provenance.test_hook",
};

const ROLES: Readonly<Record<EvaluationMetricItem["metric_role"], MessageKey>> = {
  candidate: "views.evaluations.role.candidate",
  baseline: "views.evaluations.role.baseline",
  delta: "views.evaluations.role.delta",
};

/** What every Evaluations screen says: view only, who computed the values, and what is not checked here. */
export function EvaluationNotices() {
  const t = useT();
  return (
    <div className="notice notice-info" role="note" data-evaluation-notices="true">
      <p data-view-only="true">{t("views.evaluations.notice.view_only")}</p>
      <p data-acceptance-note="true">
        {t("views.evaluations.notice.acceptance")}
        <InfoChip term="concept.evaluation_acceptance_values" />
      </p>
      <p data-not-current-note="true">{t("views.evaluations.notice.not_current")}</p>
    </div>
  );
}

/** What the read of a store found, when it is not `present`: the report directory or the intake ledger. */
export function StoreNotice({ kind, store, problem }: { kind: "reports" | "ledger"; store: Store; problem: StoreProblem | null | undefined }) {
  const t = useT();
  if (store === "present") return null;
  const why = problem === null || problem === undefined ? t("views.evaluations.store_problem.unreadable") : t(STORE_PROBLEMS[problem]);
  const what = kind === "reports" ? t("views.evaluations.store.what_reports") : t("views.evaluations.store.what_ledger");
  return (
    <p className={store === "missing" ? "notice notice-info" : "notice notice-unreadable"} role="note" data-store={store} data-store-of={kind} data-problem={problem ?? "none"}>
      {store === "missing"
        ? t("views.evaluations.store.missing", { what })
        : store === "refused"
          ? t("views.evaluations.store.refused", { what, why })
          : t("views.evaluations.store.unreadable", { what, why })}
    </p>
  );
}

/** A word the records hold (a code of the evaluator), shown as it is, with the chip that explains it. */
export function RecordedWord({ word }: { word: string | null | undefined }) {
  const t = useT();
  const inLegend = useInLegend();
  if (word === null || word === undefined) return <span className="none">{t("components.status.not_recorded")}</span>;
  return (
    <>
      <code data-i18n-skip="true" {...legendMark(inLegend, termId("word", word))}>
        {word}
      </code>
      <NameChip kind="word" name={word} />
    </>
  );
}

/** The codes of a report's recorded reasons, each once, in the order they first occur. Their text is not shown. */
export function ReasonCodes({ codes }: { codes: EvaluationReportItem["reason_codes"] }) {
  const t = useT();
  if (codes === null || codes === undefined) return <span className="none">{t("views.evaluations.not_shown")}</span>;
  return (
    <ul className="plain" data-reason-codes="true">
      {codes.map((code) => (
        <li key={code} data-reason-code={code}>
          <RecordedWord word={code} />
        </li>
      ))}
    </ul>
  );
}

/** A digest of the records: cut with a copy control; a marker (or nothing) as it is. */
export function Digest({ text }: { text: string | null | undefined }) {
  const t = useT();
  if (text === null || text === undefined) return <span className="none">{t("components.status.not_recorded")}</span>;
  return isDigestLike(text) ? <DigestText digest={text} /> : <code data-i18n-skip="true">{text}</code>;
}

/** A candidate's digest as a link to its screen, or "not recorded". */
export function CandidateLink({ digest }: { digest: string | null | undefined }) {
  const t = useT();
  return digest === null || digest === undefined ? <span className="none">{t("components.status.not_recorded")}</span> : <ResourceLink kind="candidate" id={digest} />;
}

/** A value of the report with its interval: each bound is a measure of its own (never a 0 for one that is not held). */
export function Interval({ item }: { item: EvaluationMetricItem }) {
  const t = useT();
  return (
    <>
      <span data-bound="lower">
        {t("views.evaluations.lower")} <MeasureValue measure={item.lower_bound} />
      </span>{" "}
      <span data-bound="upper">
        {t("views.evaluations.upper")} <MeasureValue measure={item.upper_bound} />
      </span>
    </>
  );
}

function PrimaryMetric({ item }: { item: EvaluationReportItem }) {
  const t = useT();
  if (item.primary_metric === null || item.primary_metric === undefined) {
    return (
      <span className="none" data-primary="unknown">
        {t("views.evaluations.primary_unknown")}
      </span>
    );
  }
  const value = item.primary_value;
  return (
    <div data-primary={item.primary_metric}>
      <code data-i18n-skip="true">{item.primary_metric}</code>{" "}
      {value === null || value === undefined ? (
        <span className="none">{t("views.evaluations.primary_not_held")}</span>
      ) : (
        <>
          <span data-estimate="true">
            <MeasureValue measure={value.estimate} />
          </span>
          <br />
          <Interval item={value} />
        </>
      )}
    </div>
  );
}

function ReportRow({ item }: { item: EvaluationReportItem }) {
  const t = useT();
  const refused = item.integrity === "refused";
  const notShown = <span className="none">{t("views.evaluations.not_shown")}</span>;
  return (
    <tr data-report={item.report} data-integrity={item.integrity} data-verdict={item.verdict ?? "none"} data-problem={item.problem ?? "none"}>
      <th scope="row">
        <ResourceLink kind="evaluation" id={item.report} />
      </th>
      <td>
        {refused ? (
          notShown
        ) : (
          <>
            <CandidateLink digest={item.candidate} />
            {item.candidate_state === null || item.candidate_state === undefined || item.candidate_state === "verified" ? null : (
              <p className="hint" data-candidate-state={item.candidate_state}>
                {t(CANDIDATE_STATES[item.candidate_state])}
              </p>
            )}
          </>
        )}
      </td>
      <td>
        {refused ? (
          notShown
        ) : item.case === null || item.case === undefined ? (
          <span className="none">{t("components.status.not_recorded")}</span>
        ) : (
          <>
            <ResourceLink kind="case" id={item.case} />{" "}
            {item.model_id === null || item.model_id === undefined ? null : <ResourceLink kind="model" id={item.model_id} owner={item.case} />}
          </>
        )}
      </td>
      <td>{refused ? notShown : <StatusBadge status={item.verdict} />}</td>
      <td>
        <ReasonCodes codes={item.reason_codes} />
      </td>
      <td>{refused ? notShown : <PrimaryMetric item={item} />}</td>
      <td>{refused ? notShown : <RecordedWord word={item.isolation} />}</td>
      <td>
        {item.ledger_match === null || item.ledger_match === undefined ? (
          notShown
        ) : (
          <span data-ledger-match={item.ledger_match}>{t(MATCHES[item.ledger_match])}</span>
        )}
        <ProvenanceNote provenance={item.provenance} />
      </td>
      <td>{refused ? notShown : <Time value={item.created_at} missing={t("components.status.not_recorded")} />}</td>
      <td>
        <ReportIntegrity item={item} />
      </td>
    </tr>
  );
}

/**
 * What stands behind a verified report. Unless the ledger backs it, a warning is shown: a matching digest proves the
 * content of the file only, so anyone who can write the file can write a verdict into it.
 */
export function ProvenanceNote({ provenance }: { provenance: EvaluationReportItem["provenance"] }) {
  const t = useT();
  if (provenance === null || provenance === undefined) return null;
  return (
    <p className={provenance === "ledger_backed" ? "hint" : "notice notice-warn"} role="note" data-provenance={provenance}>
      {t(PROVENANCE[provenance])}
    </p>
  );
}

/** Whether a report verified, and if not why it is refused. */
export function ReportIntegrity({ item }: { item: EvaluationReportItem }) {
  const t = useT();
  if (item.integrity === "verified") return <span data-report-integrity="verified">{t("views.evaluations.integrity.verified")}</span>;
  const why = item.problem === null || item.problem === undefined ? t("views.evaluations.problem.unreadable") : t(REPORT_PROBLEMS[item.problem]);
  return (
    <span data-report-integrity="refused" data-problem={item.problem ?? "none"}>
      {t("views.evaluations.integrity.refused", { why })}
    </span>
  );
}

function ReportsTable({ items }: { items: readonly EvaluationReportItem[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-evaluation-reports="true">
        <caption>{t("views.evaluations.reports.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.evaluation_report">{t("views.evaluations.col.report")}</Col>
            <Col term="concept.candidate">{t("views.evaluations.col.candidate")}</Col>
            <Col term="field.case_and_model">{t("views.evaluations.col.case_and_model")}</Col>
            <Col term="field.evaluation_verdict">{t("views.evaluations.col.verdict")}</Col>
            <Col term="field.evaluation_reason_codes">{t("views.evaluations.col.reasons")}</Col>
            <Col term="field.evaluation_primary_metric">{t("views.evaluations.col.primary")}</Col>
            <Col term="metric.evaluation_isolation">{t("views.evaluations.col.isolation")}</Col>
            <Col term="field.evaluation_ledger_match">{t("views.evaluations.col.ledger")}</Col>
            <Col term="dimension.created_at">{t("views.evaluations.col.created")}</Col>
            <Col term="field.evaluation_integrity">{t("views.evaluations.col.integrity")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <ReportRow key={item.report} item={item} />
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** One value of an intake row: refused (named by the backend), not recorded, or what `children` draws of it. */
function IntakeValue({ item, field, children }: { item: EvaluationIntakeItem; field: EvaluationIntakeItem["refused_fields"][number]; children: ReactNode }) {
  const t = useT();
  if (item.refused_fields.includes(field)) {
    return (
      <span className="hint" data-refused-field={field}>
        {t("views.evaluations.refused_value")}
      </span>
    );
  }
  const stored = field === "case" ? item.case : item[field];
  if (stored === null || stored === undefined) return <span className="none">{t("components.status.not_recorded")}</span>;
  return <>{children}</>;
}

/** A stored ordinal or count of an intake row: refused, not recorded, or the number itself. */
function IntakeNumber({ item, field }: { item: EvaluationIntakeItem; field: "holdout_seq" | "request_seq" | "attempts" }) {
  const stored = item[field];
  return (
    <IntakeValue item={item} field={field}>
      {typeof stored === "number" ? <Num value={stored} /> : null}
    </IntakeValue>
  );
}

/** The intake rows of the ledger as a table. */
export function IntakesTable({ items, caption }: { items: readonly EvaluationIntakeItem[]; caption: string }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-evaluation-intakes="true">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <Col term="field.evaluation_intake">{t("views.evaluations.intake_col.intake")}</Col>
            <Col term="dimension.case">{t("views.evaluations.intake_col.case")}</Col>
            <Col term="concept.candidate">{t("views.evaluations.intake_col.candidate")}</Col>
            <Col term="field.evaluation_intake_state">{t("views.evaluations.intake_col.state")}</Col>
            <Col term="field.evaluation_verdict">{t("views.evaluations.intake_col.verdict")}</Col>
            <Col term="field.evaluation_refusal">{t("views.evaluations.intake_col.refusal")}</Col>
            <Col term="field.evaluation_report">{t("views.evaluations.intake_col.report")}</Col>
            <Col term="field.evaluation_holdout_seq">{t("views.evaluations.intake_col.holdout_seq")}</Col>
            <Col term="field.evaluation_request_seq">{t("views.evaluations.intake_col.request_seq")}</Col>
            <Col term="field.evaluation_attempts">{t("views.evaluations.intake_col.attempts")}</Col>
            <Col term="field.evaluation_admitted">{t("views.evaluations.intake_col.admitted")}</Col>
            <Col term="dimension.updated_at">{t("views.evaluations.intake_col.updated")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((item, index) => (
            <tr key={`${item.intake_id ?? "unreadable"}-${String(index)}`} data-intake={item.intake_id ?? "unreadable"} data-intake-state={item.intake_state ?? "none"}>
              <th scope="row">
                <IntakeValue item={item} field="intake_id">
                  <code data-i18n-skip="true">{item.intake_id}</code>
                </IntakeValue>
              </th>
              <td>
                <IntakeValue item={item} field="case">
                  {typeof item.case === "string" ? <ResourceLink kind="case" id={item.case} /> : null}
                </IntakeValue>
              </td>
              <td>
                <IntakeValue item={item} field="candidate">
                  <CandidateLink digest={item.candidate} />
                </IntakeValue>
              </td>
              <td>
                <IntakeValue item={item} field="intake_state">
                  {/* a word of the intake ledger, explained by the column's chip (the vocabulary's own chips are of other records) */}
                  <code data-i18n-skip="true" data-intake-state-word={item.intake_state}>
                    {item.intake_state}
                  </code>
                </IntakeValue>
              </td>
              <td>
                <IntakeValue item={item} field="verdict">
                  <StatusBadge status={item.verdict} />
                </IntakeValue>
              </td>
              <td>
                <IntakeValue item={item} field="refusal">
                  <code data-i18n-skip="true">{item.refusal}</code>
                </IntakeValue>
              </td>
              <td>
                <IntakeValue item={item} field="report">
                  {typeof item.report === "string" ? <ResourceLink kind="evaluation" id={item.report} /> : null}
                </IntakeValue>
              </td>
              <td>
                <IntakeNumber item={item} field="holdout_seq" />
              </td>
              <td>
                <IntakeNumber item={item} field="request_seq" />
              </td>
              <td>
                <IntakeNumber item={item} field="attempts" />
              </td>
              <td>
                <IntakeValue item={item} field="admitted_at">
                  <Time value={item.admitted_at} />
                </IntakeValue>
              </td>
              <td>
                <IntakeValue item={item} field="updated_at">
                  <Time value={item.updated_at} />
                </IntakeValue>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

/** How many stored items of this page could not be read. */
function Refused({ measure }: { measure: Measure }) {
  const t = useT();
  return (
    <p data-refused-count="true">
      {t("views.evaluations.refused")}
      <InfoChip term="metric.refused" /> <MeasureValue measure={measure} />
    </p>
  );
}

function Reports() {
  const t = useT();
  const page = usePageState();
  const query = useEvaluationReports({ limit: page.limit, offset: page.offset });
  const data = query.data;
  return (
    <section aria-labelledby="evaluation-reports-title" data-panel="evaluation-reports">
      <Heading level={3} id="evaluation-reports-title" term="concept.evaluation_reports">
        {t("views.evaluations.reports.title")}
      </Heading>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      {query.isPending ? <p role="status">{t("views.evaluations.reports.loading")}</p> : null}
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
          <StoreNotice kind="reports" store={data.store} problem={data.problem} />
          <p>
            {t("views.evaluations.scanned")}
            <InfoChip term="metric.scanned" /> <MeasureValue measure={data.scanned} />
          </p>
          <Refused measure={data.refused} />
          {data.truncated ? (
            <p className="notice notice-warn" role="note" data-truncated="true">
              {t("views.evaluations.truncated")}
              {data.not_listed === null || data.not_listed === undefined ? null : (
                <span data-not-listed="true">
                  {" "}
                  {t("views.evaluations.not_listed")} <Num value={data.not_listed} />
                </span>
              )}
              {data.truncation_note === null || data.truncation_note === undefined ? null : <span data-i18n-skip="true"> {data.truncation_note}</span>}
            </p>
          ) : null}
          {data.items === null ? (
            <UnreadablePanel what={t("views.evaluations.reports.unreadable_what")} reason={data.total} />
          ) : data.items.length > 0 ? (
            <ReportsTable items={data.items} />
          ) : data.beyond_window ? (
            <p className="notice notice-warn" role="note" data-beyond-window="true">
              {t("views.evaluations.reports.beyond_window")}
            </p>
          ) : data.truncated ? (
            <p className="notice notice-warn" role="note" data-none-in-window="true">
              {t("views.evaluations.reports.none_in_window")}
            </p>
          ) : (
            <p className="none" data-empty="true">
              {t("views.evaluations.reports.empty")}
            </p>
          )}
          <Pager title={t("views.evaluations.reports.pager_title")} total={data.total} page={page} maxLimit={data.max_limit} count={data.items === null ? null : data.items.length} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}

function Intakes() {
  const t = useT();
  const page = usePageState("intakes_");
  const query = useEvaluationIntakes({ limit: page.limit, offset: page.offset });
  const data = query.data;
  return (
    <section aria-labelledby="evaluation-intakes-title" data-panel="evaluation-intakes">
      <Heading level={3} id="evaluation-intakes-title" term="concept.evaluation_intakes">
        {t("views.evaluations.intakes.title")}
      </Heading>
      <p className="hint">{t("views.evaluations.intakes.hint")}</p>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      {query.isPending ? <p role="status">{t("views.evaluations.intakes.loading")}</p> : null}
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
          <StoreNotice kind="ledger" store={data.store} problem={data.problem} />
          <Refused measure={data.refused} />
          {data.items === null ? (
            <UnreadablePanel what={t("views.evaluations.intakes.unreadable_what")} reason={data.total} />
          ) : data.items.length > 0 ? (
            <IntakesTable items={data.items} caption={t("views.evaluations.intakes.caption")} />
          ) : measuredNumber(data.total) !== null ? (
            <p className="none" data-empty="true">
              {t("views.evaluations.intakes.empty")}
            </p>
          ) : (
            <p className="notice notice-warn" role="note" data-empty-unknown="true">
              {t("views.evaluations.intakes.empty_unknown")} <MeasureValue measure={data.total} />
            </p>
          )}
          <Pager title={t("views.evaluations.intakes.pager_title")} total={data.total} page={page} maxLimit={data.max_limit} count={data.items === null ? null : data.items.length} />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}

/** The role of a metric value in a report (the candidate, the baseline, or their difference), in words. */
export function Role({ role }: { role: EvaluationMetricItem["metric_role"] }) {
  const t = useT();
  return <span data-role-of={role}>{t(ROLES[role])}</span>;
}

/** Evaluations: the published evaluation reports and the acceptance intake rows of the ledger. View only. */
export function Evaluations() {
  const t = useT();
  return (
    <section aria-labelledby="evaluations-title">
      <Heading level={2} id="evaluations-title" term="screen.evaluations">
        {t("views.evaluations.title")}
      </Heading>
      <p className="hint">{t("views.evaluations.hint")}</p>
      <EvaluationNotices />
      <NotChartedNote of={SCREEN} />
      <Reports />
      <Intakes />
    </section>
  );
}
