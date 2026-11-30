import { useMe } from "../api/me";
import { useT } from "../i18n/I18nProvider";
import { useBudget, useKillSwitch, useOverview } from "../api/queries";
import { ErrorPanel } from "../components/ErrorPanel";
import { Fact } from "../components/Fact";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureList, MeasureValue } from "../components/MeasureValue";
import { RowsTable } from "../components/RowsTable";
import { SourcesPanel } from "../components/SourcesPanel";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { Heading } from "../components/Heading";
import { ScopeNote } from "../scope/ScopeNote";
import { BudgetMeter } from "../charts/placed/Budget";
import { JobStateBars } from "../charts/placed/JobStates";
import { NotChartedNote } from "../charts/placed/common";
import { RecentActivity } from "./RecentActivity";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "Overview";

/** State, budget, running jobs and the kill switch of the project, and who the operations run as. */
export function Overview() {
  const t = useT();
  const me = useMe();
  const overview = useOverview();
  const killSwitch = useKillSwitch();
  const budget = useBudget();
  const data = overview.data;
  const ks = killSwitch.data;
  return (
    <section aria-labelledby="overview-title">
      <Heading level={2} id="overview-title" term="screen.overview">
        {t("views.overview.title")}
      </Heading>
      <dl className="facts">
        <Fact label={t("views.overview.operating_actor")} term="concept.operating_actor">
          <span data-testid="actor">{me.data ? (me.data.actor_id ?? t("views.overview.none")) : t("views.overview.unknown")}</span>
        </Fact>
        <Fact label={t("views.overview.role")} term="field.role">
          <span data-testid="role">{me.data ? (me.data.role ?? t("views.overview.none")) : t("views.overview.unknown")}</span>
        </Fact>
        <Fact label={t("views.overview.operations")} term="field.operations_state">
          <span data-testid="access">
            {me.data
              ? me.data.can_operate
                ? t("views.overview.access_open")
                : t("views.overview.access_disabled")
              : t("views.overview.unknown")}
          </span>
        </Fact>
      </dl>
      {overview.isPending ? <p role="status">{t("views.overview.loading")}</p> : null}
      {overview.isError && data === undefined ? (
        <ErrorPanel
          error={overview.error}
          onRetry={() => {
            void overview.refetch();
          }}
        />
      ) : null}
      {data === undefined ? null : (
        <>
          <FreshnessBar query={overview} data={data} />
          <section aria-labelledby="overview-state" className="panel">
            <Heading level={3} id="overview-state" term="concept.overview_state">
              {t("views.overview.state")}
            </Heading>
            <dl className="facts">
              <Fact label={t("views.overview.profile")} term="metric.profile">
                <MeasureValue measure={data.profile} />
              </Fact>
              <Fact label={t("views.overview.kill_switch_here")} term="metric.kill_switch">
                <MeasureValue measure={data.kill_switch} />
              </Fact>
              <Fact label={t("views.overview.running_processes")} term="metric.running_total">
                <MeasureValue measure={data.running_total} />
              </Fact>
              <Fact label={t("views.overview.release_operations_active")} term="field.release_operations_active">
                <MeasureValue measure={data.release_operations_active_total} />
              </Fact>
            </dl>
          </section>
          <section aria-labelledby="overview-budget" className="panel">
            <Heading level={3} id="overview-budget" term="concept.budget">
              {t("views.overview.budget")}
            </Heading>
            <p className="hint">{t("views.overview.cost_hint")}</p>
            <MeasureList measures={data.claude_cost} empty={t("views.overview.cost_empty")} />
            {budget.isPending ? <p role="status">{t("views.overview.loading_budget")}</p> : null}
            {budget.isError && budget.data === undefined ? (
              <ErrorPanel
                error={budget.error}
                onRetry={() => {
                  void budget.refetch();
                }}
              />
            ) : null}
            {budget.data === undefined ? null : (
              <>
                <FreshnessBar query={budget} data={budget.data} />
                <BudgetMeter rows={budget.data.items} where="overview" />
              </>
            )}
          </section>
          <section aria-labelledby="overview-running" className="panel">
            <Heading level={3} id="overview-running" term="concept.running_processes">
              {t("views.overview.running_processes")}
            </Heading>
            {data.running === null ? (
              <UnreadablePanel what={t("views.overview.running_unreadable_what")} reason={data.running_total} />
            ) : data.running.length === 0 ? (
              <p className="none" data-empty="true">
                {t("views.overview.no_process")}
              </p>
            ) : (
              <RowsTable caption={t("views.overview.running_processes")} rows={data.running} />
            )}
          </section>
          <section aria-labelledby="overview-ops" className="panel">
            <Heading level={3} id="overview-ops" term="concept.release_operations_in_progress">
              {t("views.overview.release_operations")}
            </Heading>
            {data.release_operations_active === null ? (
              <UnreadablePanel
                what={t("views.overview.release_operations_unreadable_what")}
                reason={data.release_operations_active_total}
              />
            ) : data.release_operations_active.length === 0 ? (
              <p className="none" data-empty="true">
                {t("views.overview.no_release_operation")}
              </p>
            ) : (
              <RowsTable caption={t("views.overview.release_operations")} rows={data.release_operations_active} />
            )}
          </section>
          <section aria-labelledby="overview-jobs" className="panel">
            <Heading level={3} id="overview-jobs" term="concept.job_queue">
              {t("views.overview.job_queue")}
            </Heading>
            {data.jobs.length === 0 ? (
              <p className="none" data-empty="true">
                {t("views.overview.no_queue_aggregate")}
              </p>
            ) : (
              <>
                <RowsTable caption={t("views.overview.job_queue_caption")} rows={data.jobs} />
                <JobStateBars rows={data.jobs} />
              </>
            )}
          </section>
          <section aria-labelledby="overview-requests" className="panel">
            <Heading level={3} id="overview-requests" term="concept.requests">
              {t("views.overview.requests")}
            </Heading>
            {data.requests.length === 0 ? (
              <p className="none" data-empty="true">
                {t("views.overview.no_request_aggregate")}
              </p>
            ) : (
              <RowsTable caption={t("views.overview.requests_caption")} rows={data.requests} />
            )}
          </section>
          <SourcesPanel sources={data.sources} />
        </>
      )}
      <RecentActivity />
      <section aria-labelledby="overview-kill" className="panel">
        <Heading level={3} id="overview-kill" term="concept.kill_switch_read_now">
          {t("views.overview.kill_read_now")}
        </Heading>
        {ks === undefined ? (
          killSwitch.isError ? (
            <ErrorPanel error={killSwitch.error} />
          ) : (
            <p role="status">{t("views.overview.reading_kill")}</p>
          )
        ) : (
          <>
            {ks.full === null ? null : <ScopeNote scope={ks.full.scope} sent={{}} />}
            <dl className="facts">
              <Fact label={t("views.overview.kill_state")} term="field.kill_switch_state">
                <MeasureValue measure={ks.kill_switch} />
              </Fact>
              {ks.full === null ? null : (
                <>
                  <Fact label={t("views.overview.set_by")} term="metric.set_by">
                    <MeasureValue measure={ks.full.set_by} />
                  </Fact>
                  <Fact label={t("views.overview.since")} term="metric.since">
                    <MeasureValue measure={ks.full.since} />
                  </Fact>
                  <Fact label={t("views.overview.last_changed_by")} term="metric.last_changed_by">
                    <MeasureValue measure={ks.full.last_changed_by} />
                  </Fact>
                  <Fact label={t("views.overview.last_changed_at")} term="metric.last_changed_at">
                    <MeasureValue measure={ks.full.last_changed_at} />
                  </Fact>
                </>
              )}
            </dl>
            <NotChartedNote of={SCREEN} />
            {ks.full === null ? (
              <p className="notice notice-warn" role="note" data-details-unreadable="true">
                {t("views.overview.details_unreadable")}
              </p>
            ) : null}
          </>
        )}
      </section>
    </section>
  );
}
