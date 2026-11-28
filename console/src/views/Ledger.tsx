import { useBudget, useLedgerJobs } from "../api/queries";
import { useT } from "../i18n/I18nProvider";
import type { JobState } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { RowsTable } from "../components/RowsTable";
import { useFilter, usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { useCaseFilter } from "../scope/useScope";
import { InfoChip } from "../components/InfoChip";
import { ScopeNote } from "../scope/ScopeNote";
import { sentOf } from "../scope/sent";
import { BudgetMeter } from "../charts/placed/Budget";
import { JobStateBars } from "../charts/placed/JobStates";

const JOB_STATES: readonly JobState[] = ["planned", "reserved", "running", "succeeded", "failed", "cancelled", "lost"];

/** Ledger: jobs (id, operation, state: no payload) with queue aggregates, and the budget. */
export function Ledger() {
  const t = useT();
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const [stateFilter, setStateFilter] = useFilter("state", JOB_STATES);
  const jobs = useLedgerJobs({ limit: page.limit, offset: page.offset, case: caseForQuery, state: stateFilter });
  const budget = useBudget();
  const bd = budget.data;
  return (
    <section aria-labelledby="ledger-title">
      <Heading level={2} id="ledger-title" term="screen.ledger">
        {t("views.ledger.title")}
      </Heading>
      <section aria-labelledby="ledger-budget" className="panel">
        <Heading level={3} id="ledger-budget" term="concept.budget">
          {t("views.ledger.budget")}
        </Heading>
        {budget.isPending ? <p role="status">{t("views.ledger.loading_budget")}</p> : null}
        {budget.isError && bd === undefined ? (
          <ErrorPanel
            error={budget.error}
            onRetry={() => {
              void budget.refetch();
            }}
          />
        ) : null}
        {bd === undefined ? null : (
          <>
            <FreshnessBar query={budget} data={bd} />
            {bd.items.length === 0 ? (
              <p className="none" data-empty="true">
                {t("views.ledger.budget_none")}
              </p>
            ) : (
              <RowsTable caption={t("views.ledger.budget_caption")} rows={bd.items} />
            )}
            <BudgetMeter rows={bd.items} where="ledger" />
          </>
        )}
      </section>
      <div className="filters">
        <label>
          {t("views.ledger.case")}{" "}
          <select
            value={caseFilter ?? ""}
            disabled={caseLocked}
            onChange={(event) => {
              setCaseFilter(CASE_NAMES.find((c) => c === event.target.value));
            }}
          >
            <option value="">{t("views.ledger.all_cases")}</option>
            {CASE_NAMES.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <InfoChip term="control.case_filter" />{" "}
        <label>
          {t("views.ledger.state")}{" "}
          <select
            value={stateFilter ?? ""}
            onChange={(event) => {
              setStateFilter(JOB_STATES.find((s) => s === event.target.value));
            }}
          >
            <option value="">{t("views.ledger.all_states")}</option>
            {JOB_STATES.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <InfoChip term="control.state_filter" />
      </div>
      {jobs.data === undefined ? null : (
        <section aria-labelledby="ledger-aggregates" className="panel">
          <Heading level={3} id="ledger-aggregates" term="concept.queue_aggregates">
            {t("views.ledger.aggregates_title")}
          </Heading>
          <ScopeNote scope={jobs.data.scope} sent={sentOf(jobs.data)} />
          {jobs.data.aggregates.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.ledger.aggregates_none")}
            </p>
          ) : (
            <RowsTable caption={t("views.ledger.aggregates_caption")} rows={jobs.data.aggregates} />
          )}
          <JobStateBars rows={jobs.data.aggregates} />
        </section>
      )}
      <PagedRowsPanel
        id="ledger-jobs"
        term="concept.ledger_jobs"
        title={t("views.ledger.jobs_title")}
        query={jobs}
        page={page}
        note={t("views.ledger.jobs_note")}
      />
    </section>
  );
}
