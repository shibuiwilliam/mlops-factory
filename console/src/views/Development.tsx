import { useLoops } from "../api/queries";
import type { LoopKind } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge, timeText } from "../components/StatusBadge";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { useFilter, usePageState } from "../components/usePage";

const KINDS: readonly LoopKind[] = ["experiment", "development"];

/** Development: experiment loops and development loops (state, counts, stop reason). Read-only. */
export function Development() {
  const page = usePageState();
  const [caseFilter, setCaseFilter] = useFilter("case", CASE_NAMES);
  const [kindFilter, setKindFilter] = useFilter("kind", KINDS);
  const query = useLoops({ limit: page.limit, offset: page.offset, case: caseFilter, kind: kindFilter });
  const data = query.data;
  return (
    <section aria-labelledby="development-title">
      <h2 id="development-title">Development loops</h2>
      <p className="hint">
        Experiment loops (hypotheses and trials, bounded by their budget) and development loops (implement, check,
        fix, at most three fixes). A counter that does not apply to a kind is not measured, not 0. Stopping a loop is
        done on the Operations screen.
      </p>
      <p className="hint" data-case-filter-note="true">
        A case filter shows experiment loops of that case only: development loops belong to a task, not to a case,
        and are hidden while a case is chosen.
      </p>
      <div className="filters">
        <label>
          Kind{" "}
          <select
            value={kindFilter ?? ""}
            onChange={(event) => {
              setKindFilter(KINDS.find((k) => k === event.target.value));
            }}
          >
            <option value="">all kinds</option>
            {KINDS.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </label>{" "}
        <label>
          Case{" "}
          <select
            value={caseFilter ?? ""}
            onChange={(event) => {
              setCaseFilter(CASE_NAMES.find((c) => c === event.target.value));
            }}
          >
            <option value="">all cases</option>
            {CASE_NAMES.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
      </div>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      {query.isPending ? <p role="status">Loading the loops…</p> : null}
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
          <p data-refused-count="true">
            Loops that could not be read: <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what="Loops" reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              No loop has been recorded.
            </p>
          ) : (
            <table className="rows" data-loops="true">
              <caption>Loops, newest first</caption>
              <thead>
                <tr>
                  <th scope="col">Loop</th>
                  <th scope="col">Last recorded state</th>
                  <th scope="col">Stopped because</th>
                  <th scope="col">Hypotheses</th>
                  <th scope="col">Trials</th>
                  <th scope="col">Attempts</th>
                  <th scope="col">Fixes</th>
                  <th scope="col">No-improvement streak</th>
                  <th scope="col">Resumes</th>
                  <th scope="col">Times</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((l) => (
                  <tr key={`${l.kind}-${l.loop_id}`} data-loop-kind={l.kind} data-integrity={l.integrity}>
                    <th scope="row">
                      <code>{l.loop_id}</code>
                      <br />
                      {l.kind}
                      {l.searched ? " with a parameter search" : ""} · case {l.case ?? "not recorded"}
                    </th>
                    <td>
                      <StatusBadge status={l.status} />
                    </td>
                    <td>{l.stop_reason === null || l.stop_reason === undefined ? "not stopped" : l.stop_reason.replaceAll("_", " ")}</td>
                    <td>
                      <MeasureValue measure={l.hypotheses} />
                    </td>
                    <td>
                      <MeasureValue measure={l.trials} />
                      {l.incumbent_trial === null || l.incumbent_trial === undefined ? null : (
                        <span className="hint"> incumbent: trial {String(l.incumbent_trial)}</span>
                      )}
                    </td>
                    <td>
                      <MeasureValue measure={l.attempts} />
                    </td>
                    <td>
                      <MeasureValue measure={l.fixes} />
                    </td>
                    <td>
                      <MeasureValue measure={l.stagnation} />
                    </td>
                    <td>
                      <MeasureValue measure={l.resumes} />
                    </td>
                    <td>
                      started {timeText(l.created_at)}
                      <br />
                      last event {timeText(l.updated_at)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <Pager
            title="Loops"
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
