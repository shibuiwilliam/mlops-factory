import { useLoops } from "../api/queries";
import { useT } from "../i18n/I18nProvider";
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
import { OwnLoopLink } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import { kindWord, requestOfLoop, type ResourceKind } from "../links/resources";
import { LoopCounters } from "../charts/placed/Loops";
import { NotChartedNote } from "../charts/placed/common";
import { totalOf } from "../charts/adapters";

const KINDS: readonly LoopKind[] = ["experiment", "development"];

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "Development";
/** The kind of resource a loop's request is (what `kindWord` and the link are asked by): a lookup key, not text. */
const REQUEST_KIND = "experiment" satisfies ResourceKind;

/** The state shown when a record cannot be read: a code of the API, not text. */
const UNREADABLE = "unreadable";

/** The improvement request an experiment loop belongs to, as a link to its screen (its searches and budget). */
function RequestOfLoop({ loopId, kind }: { loopId: string; kind: LoopKind }) {
  const t = useT();
  const request = kind === "experiment" ? requestOfLoop(loopId) : null;
  if (request === null) return null;
  return (
    <>
      <br />
      {kindWord(REQUEST_KIND, t)} <ResourceLink kind={REQUEST_KIND} id={request} />
    </>
  );
}

/** Development: experiment loops and development loops (state, counts, stop reason). Read-only. */
export function Development() {
  const t = useT();
  const page = usePageState();
  const { value: caseFilter, set: setCaseFilter, locked: caseLocked, forQuery: caseForQuery } = useCaseFilter();
  const [kindFilter, setKindFilter] = useFilter("kind", KINDS);
  const query = useLoops({ limit: page.limit, offset: page.offset, case: caseForQuery, kind: kindFilter });
  const data = query.data;
  return (
    <section aria-labelledby="development-title">
      <Heading level={2} id="development-title" term="screen.development">
        {t("views.development.title")}
      </Heading>
      <p className="hint">{t("views.development.hint")}</p>
      <p className="hint" data-case-filter-note="true">
        {t("views.development.case_filter_note")}
      </p>
      <div className="filters">
        <label>
          {t("views.development.kind")}{" "}
          <select
            value={kindFilter ?? ""}
            onChange={(event) => {
              setKindFilter(KINDS.find((k) => k === event.target.value));
            }}
          >
            <option value="">{t("views.development.all_kinds")}</option>
            {KINDS.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </label>
        <InfoChip term="control.kind_filter" />{" "}
        <label>
          {t("views.development.case")}{" "}
          <select
            value={caseFilter ?? ""}
          disabled={caseLocked}
            onChange={(event) => {
              setCaseFilter(CASE_NAMES.find((c) => c === event.target.value));
            }}
          >
            <option value="">{t("views.development.all_cases")}</option>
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
      {query.isPending ? <p role="status">{t("views.development.loading")}</p> : null}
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
            {t("views.development.refused")}
            <InfoChip term="metric.refused" /> <MeasureValue measure={data.refused} />
          </p>
          {data.items === null ? (
            <UnreadablePanel what={t("views.development.unreadable_what")} reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.development.none")}
            </p>
          ) : (
            <LegendScope>
              <table className="rows" data-loops="true">
                <caption>{t("views.development.caption")}</caption>
                <thead>
                  <tr>
                    <Col term="concept.loop">{t("views.development.col_loop")}</Col>
                    <Col term="field.last_recorded_state">{t("views.development.col_state")}</Col>
                    <Col term="field.stop_reason">{t("views.development.col_stop_reason")}</Col>
                    <Col term="metric.hypotheses">{t("views.development.col_hypotheses")}</Col>
                    <Col term="metric.trials">{t("views.development.col_trials")}</Col>
                    <Col term="metric.attempts">{t("views.development.col_attempts")}</Col>
                    <Col term="metric.fixes">{t("views.development.col_fixes")}</Col>
                    <Col term="metric.stagnation">{t("views.development.col_stagnation")}</Col>
                    <Col term="metric.resumes">{t("views.development.col_resumes")}</Col>
                    <Col term="field.times">{t("views.development.col_times")}</Col>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((l) => (
                    <tr key={`${l.kind}-${l.loop_id}`} data-loop-kind={l.kind} data-integrity={l.integrity}>
                      <th scope="row">
                        <OwnLoopLink loopId={l.loop_id} kind={l.kind} />
                        <RequestOfLoop loopId={l.loop_id} kind={l.kind} />
                        <br />
                        {l.kind}
                        {l.searched ? ` ${t("views.development.with_search")}` : ""} {t("views.development.case_prefix")}{" "}
                        {l.case === null || l.case === undefined ? (
                          t("views.development.not_recorded")
                        ) : (
                          <ResourceLink kind="case" id={l.case} />
                        )}
                        {l.searched === null ? (
                          <span className="hint" data-searched="unknown">
                            {" "}
                            {t("views.loop_detail.search.unknown")}
                          </span>
                        ) : null}
                      </th>
                      <td>
                        <StatusBadge status={l.status} />
                      </td>
                      <td data-stop-state={l.stop_state ?? "none"}>
                        {l.status === "unreadable" || l.stop_state === "unreadable" ? (
                          <StatusBadge status={UNREADABLE} />
                        ) : l.stop_state === "not_recorded" ? (
                          t("views.development.not_recorded")
                        ) : l.stop_reason === null || l.stop_reason === undefined ? (
                          t("views.development.not_stopped")
                        ) : (
                          l.stop_reason.replaceAll("_", " ")
                        )}
                      </td>
                      <td>
                        <MeasureValue measure={l.hypotheses} />
                      </td>
                      <td>
                        <MeasureValue measure={l.trials} />
                        {l.incumbent_unreadable ? (
                          <span className="hint" data-incumbent="unreadable">
                            {" "}
                            {t("views.loop_detail.values.incumbent_unreadable")} <StatusBadge status={UNREADABLE} />
                          </span>
                        ) : l.incumbent_trial === null || l.incumbent_trial === undefined ? null : (
                          <span className="hint">
                            {" "}
                            {t("views.development.incumbent", { trial: String(l.incumbent_trial) })}
                          </span>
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
                        {t("views.development.started")} <Time value={l.created_at} />
                        <br />
                        {t("views.development.last_event")} <Time value={l.updated_at} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </LegendScope>
          )}
          {data.items === null ? null : <LoopCounters loops={data.items} total={totalOf(data.total)} />}
          <NotChartedNote of={SCREEN} />
          <Pager
            title={t("views.development.pager")}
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
