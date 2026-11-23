import { useQuery } from "@tanstack/react-query";
import { useApi } from "../api/context";
import { useKillSwitch, useOverview } from "../api/queries";
import { ErrorPanel } from "../components/ErrorPanel";
import { Fact } from "../components/Fact";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureList, MeasureValue } from "../components/MeasureValue";
import { RowsTable } from "../components/RowsTable";
import { SourcesPanel } from "../components/SourcesPanel";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { ME_KEY } from "../queryClient";

/** State, budget, running jobs and the kill switch of the project, and who is signed in. */
export function Overview() {
  const api = useApi();
  const me = useQuery({ queryKey: ME_KEY, queryFn: () => api.me() });
  const overview = useOverview();
  const killSwitch = useKillSwitch();
  const data = overview.data;
  const ks = killSwitch.data;
  return (
    <section aria-labelledby="overview-title">
      <h2 id="overview-title">Overview</h2>
      <dl className="facts">
        <Fact label="Actor">
          <span data-testid="actor">{me.data ? me.data.actor_id : "unknown"}</span>
        </Fact>
        <Fact label="Role">
          <span data-testid="role">{me.data ? (me.data.role ?? "none (not signed in)") : "unknown"}</span>
        </Fact>
        <Fact label="Access">
          <span data-testid="access">
            {me.data
              ? !me.data.authenticated
                ? "read-only (not signed in: sign in to operate)"
                : me.data.read_only
                  ? "read-only"
                  : "can operate (policy decides each action)"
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
            <h3 id="overview-state">State</h3>
            <dl className="facts">
              <Fact label="Profile">
                <MeasureValue measure={data.profile} />
              </Fact>
              <Fact label="Kill switch (in this overview)">
                <MeasureValue measure={data.kill_switch} />
              </Fact>
              <Fact label="Running processes">
                <MeasureValue measure={data.running_total} />
              </Fact>
              <Fact label="Release operations active">
                <MeasureValue measure={data.release_operations_active_total} />
              </Fact>
            </dl>
          </section>
          <section aria-labelledby="overview-budget" className="panel">
            <h3 id="overview-budget">Budget</h3>
            <p className="hint">Claude cost is an estimate from the ledger, not an invoice.</p>
            <MeasureList measures={data.claude_cost} empty="No Claude cost measure was returned." />
          </section>
          <section aria-labelledby="overview-running" className="panel">
            <h3 id="overview-running">Running processes</h3>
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
            <h3 id="overview-ops">Release operations in progress</h3>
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
            <h3 id="overview-jobs">Job queue</h3>
            {data.jobs.length === 0 ? (
              <p className="none" data-empty="true">
                The dashboard returned no queue aggregate.
              </p>
            ) : (
              <RowsTable caption="Job queue aggregates" rows={data.jobs} />
            )}
          </section>
          <section aria-labelledby="overview-requests" className="panel">
            <h3 id="overview-requests">Requests</h3>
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
        <h3 id="overview-kill">Kill switch, read now</h3>
        {ks === undefined ? (
          killSwitch.isError ? (
            <ErrorPanel error={killSwitch.error} />
          ) : (
            <p role="status">Reading the kill switch…</p>
          )
        ) : (
          <>
            <dl className="facts">
              <Fact label="State">
                <MeasureValue measure={ks.kill_switch} />
              </Fact>
              {ks.full === null ? null : (
                <>
                  <Fact label="Set by">
                    <MeasureValue measure={ks.full.set_by} />
                  </Fact>
                  <Fact label="Since">
                    <MeasureValue measure={ks.full.since} />
                  </Fact>
                  <Fact label="Last changed by">
                    <MeasureValue measure={ks.full.last_changed_by} />
                  </Fact>
                  <Fact label="Last changed at">
                    <MeasureValue measure={ks.full.last_changed_at} />
                  </Fact>
                </>
              )}
            </dl>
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
