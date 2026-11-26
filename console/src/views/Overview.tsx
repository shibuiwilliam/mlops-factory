import { useMe } from "../api/me";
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

/** State, budget, running jobs and the kill switch of the project, and who the operations run as. */
export function Overview() {
  const me = useMe();
  const overview = useOverview();
  const killSwitch = useKillSwitch();
  const budget = useBudget();
  const data = overview.data;
  const ks = killSwitch.data;
  return (
    <section aria-labelledby="overview-title">
      <Heading level={2} id="overview-title" term="screen.overview">
        Overview
      </Heading>
      <dl className="facts">
        <Fact label="Operating actor" term="concept.operating_actor">
          <span data-testid="actor">{me.data ? (me.data.actor_id ?? "none") : "unknown"}</span>
        </Fact>
        <Fact label="Role" term="field.role">
          <span data-testid="role">{me.data ? (me.data.role ?? "none") : "unknown"}</span>
        </Fact>
        <Fact label="Operations" term="field.operations_state">
          <span data-testid="access">
            {me.data
              ? me.data.can_operate
                ? "open: they run as this actor, and anyone who can reach this port can operate"
                : "disabled: the console is read-only (see Operations for why)"
              : "unknown"}
          </span>
        </Fact>
      </dl>
      {overview.isPending ? <p role="status">Loading the overview…</p> : null}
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
              State
            </Heading>
            <dl className="facts">
              <Fact label="Profile" term="metric.profile">
                <MeasureValue measure={data.profile} />
              </Fact>
              <Fact label="Kill switch (in this overview)" term="metric.kill_switch">
                <MeasureValue measure={data.kill_switch} />
              </Fact>
              <Fact label="Running processes" term="metric.running_total">
                <MeasureValue measure={data.running_total} />
              </Fact>
              <Fact label="Release operations active" term="field.release_operations_active">
                <MeasureValue measure={data.release_operations_active_total} />
              </Fact>
            </dl>
          </section>
          <section aria-labelledby="overview-budget" className="panel">
            <Heading level={3} id="overview-budget" term="concept.budget">
              Budget
            </Heading>
            <p className="hint">Claude cost is an estimate from the ledger, not an invoice.</p>
            <MeasureList measures={data.claude_cost} empty="No Claude cost measure was returned." />
            {budget.isPending ? <p role="status">Loading the budget…</p> : null}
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
              Running processes
            </Heading>
            {data.running === null ? (
              <UnreadablePanel what="running processes" reason={data.running_total} />
            ) : data.running.length === 0 ? (
              <p className="none" data-empty="true">
                No process is running now.
              </p>
            ) : (
              <RowsTable caption="Running processes" rows={data.running} />
            )}
          </section>
          <section aria-labelledby="overview-ops" className="panel">
            <Heading level={3} id="overview-ops" term="concept.release_operations_in_progress">
              Release operations in progress
            </Heading>
            {data.release_operations_active === null ? (
              <UnreadablePanel
                what="active release operations"
                reason={data.release_operations_active_total}
              />
            ) : data.release_operations_active.length === 0 ? (
              <p className="none" data-empty="true">
                No release operation is in progress.
              </p>
            ) : (
              <RowsTable caption="Release operations in progress" rows={data.release_operations_active} />
            )}
          </section>
          <section aria-labelledby="overview-jobs" className="panel">
            <Heading level={3} id="overview-jobs" term="concept.job_queue">
              Job queue
            </Heading>
            {data.jobs.length === 0 ? (
              <p className="none" data-empty="true">
                The dashboard returned no queue aggregate.
              </p>
            ) : (
              <>
                <RowsTable caption="Job queue aggregates" rows={data.jobs} />
                <JobStateBars rows={data.jobs} />
              </>
            )}
          </section>
          <section aria-labelledby="overview-requests" className="panel">
            <Heading level={3} id="overview-requests" term="concept.requests">
              Requests
            </Heading>
            {data.requests.length === 0 ? (
              <p className="none" data-empty="true">
                The dashboard returned no request aggregate.
              </p>
            ) : (
              <RowsTable caption="Request aggregates" rows={data.requests} />
            )}
          </section>
          <SourcesPanel sources={data.sources} />
        </>
      )}
      <section aria-labelledby="overview-kill" className="panel">
        <Heading level={3} id="overview-kill" term="concept.kill_switch_read_now">
          Kill switch, read now
        </Heading>
        {ks === undefined ? (
          killSwitch.isError ? (
            <ErrorPanel error={killSwitch.error} />
          ) : (
            <p role="status">Reading the kill switch…</p>
          )
        ) : (
          <>
            {ks.full === null ? null : <ScopeNote scope={ks.full.scope} sent={{}} />}
            <dl className="facts">
              <Fact label="State" term="field.kill_switch_state">
                <MeasureValue measure={ks.kill_switch} />
              </Fact>
              {ks.full === null ? null : (
                <>
                  <Fact label="Set by" term="metric.set_by">
                    <MeasureValue measure={ks.full.set_by} />
                  </Fact>
                  <Fact label="Since" term="metric.since">
                    <MeasureValue measure={ks.full.since} />
                  </Fact>
                  <Fact label="Last changed by" term="metric.last_changed_by">
                    <MeasureValue measure={ks.full.last_changed_by} />
                  </Fact>
                  <Fact label="Last changed at" term="metric.last_changed_at">
                    <MeasureValue measure={ks.full.last_changed_at} />
                  </Fact>
                </>
              )}
            </dl>
            <NotChartedNote of="Overview" />
            {ks.full === null ? (
              <p className="notice notice-warn" role="note" data-details-unreadable="true">
                Details unreadable: who set it and when cannot be shown, because the answer has fields this
                screen cannot validate. The state above was read separately.
              </p>
            ) : null}
          </>
        )}
      </section>
    </section>
  );
}
