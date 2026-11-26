import { useLoops } from "../api/queries";
import type { LoopKind } from "../api/client";
import { CASE_NAMES } from "../components/CaseList";
import { ErrorPanel } from "../components/ErrorPanel";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { StatusBadge } from "../components/StatusBadge";
import { Time } from "../format";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { useFilter, usePageState } from "../components/usePage";
import { Heading } from "../components/Heading";
import { useCaseFilter } from "../scope/useScope";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { Col } from "../components/Col";
import { LoopLink } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { LoopCounters } from "../charts/placed/Loops";
import { NotChartedNote } from "../charts/placed/common";
import { totalOf } from "../charts/adapters";

const KINDS: readonly LoopKind[] = ["experiment", "development"];

/** Development: experiment loops and development loops (state, counts, stop reason). Read-only. */
export function Development() {
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const [kindFilter, setKindFilter] = useFilter("kind", KINDS);
  const query = useLoops({ limit: page.limit, offset: page.offset, case: caseForQuery, kind: kindFilter });
  const data = query.data;
  return (
    <section aria-labelledby="development-title">
      <Heading level={2} id="development-title" term="screen.development">
        Development loops
      </Heading>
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
        </label>
        <InfoChip term="control.kind_filter" />{" "}
        <label>
          Case{" "}
          <select
            value={caseFilter ?? ""}
          disabled={caseLocked}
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
        <InfoChip term="control.case_filter" />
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
            Loops that could not be read:
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what="Loops" reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              No loop has been recorded.
            </p>
          ) : (
            <LegendScope>
              <table className="rows" data-loops="true">
                <caption>Loops, newest first</caption>
                <thead>
                  <tr>
                    <Col term="concept.loop">Loop</Col>
                    <Col term="field.last_recorded_state">Last recorded state</Col>
                    <Col term="field.stop_reason">Stopped because</Col>
                    <Col term="metric.hypotheses">Hypotheses</Col>
                    <Col term="metric.trials">Trials</Col>
                    <Col term="metric.attempts">Attempts</Col>
                    <Col term="metric.fixes">Fixes</Col>
                    <Col term="metric.stagnation">No-improvement streak</Col>
                    <Col term="metric.resumes">Resumes</Col>
                    <Col term="field.times">Times</Col>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((l) => (
                    <tr key={`${l.kind}-${l.loop_id}`} data-loop-kind={l.kind} data-integrity={l.integrity}>
                      <th scope="row">
                        <LoopLink loopId={l.loop_id} kind={l.kind} />
                        <br />
                        {l.kind}
                        {l.searched ? " with a parameter search" : ""} · case{" "}
                        {l.case === null || l.case === undefined ? "not recorded" : <ResourceLink kind="case" id={l.case} />}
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
                        started <Time value={l.created_at} />
                        <br />
                        last event <Time value={l.updated_at} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </LegendScope>
          )}
          {data.items === null ? null : <LoopCounters loops={data.items} total={totalOf(data.total)} />}
          <NotChartedNote of="Development" />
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
