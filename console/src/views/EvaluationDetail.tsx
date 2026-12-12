import type { ReactNode } from "react";
import { useParams } from "react-router";
import type { EvaluationMetricItem, EvaluationReportDetail } from "../api/client";
import { useEvaluationReport } from "../api/detailQueries";
import { useT, type MessageKey } from "../i18n";
import { Col } from "../components/Col";
import { Fact } from "../components/Fact";
import { LegendScope } from "../components/InfoChip";
import { MeasureValue } from "../components/MeasureValue";
import { StatusBadge } from "../components/StatusBadge";
import { Num, Time } from "../format";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { Part } from "../links/DetailParts";
import { Heading } from "../components/Heading";
import { CandidateMlflow } from "../links/CandidateMlflow";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";
import { CandidateLink, Digest, EvaluationNotices, IntakesTable, ProvenanceNote, ReasonCodes, RecordedWord, ReportIntegrity, Role } from "./Evaluations";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "EvaluationDetail";

const MATCHES: Readonly<Record<NonNullable<EvaluationReportDetail["item"]["ledger_match"]>, MessageKey>> = {
  matches: "views.evaluation_detail.match.matches",
  differs: "views.evaluation_detail.match.differs",
  not_named: "views.evaluation_detail.match.not_named",
  unavailable: "views.evaluation_detail.match.unavailable",
};

const CONTRACT_STATES: Readonly<Record<NonNullable<EvaluationReportDetail["item"]["contract_state"]>, MessageKey>> = {
  found: "views.evaluation_detail.contract.found",
  not_found: "views.evaluation_detail.contract.not_found",
  unreadable: "views.evaluation_detail.contract.unreadable",
};

function Recorded({ value }: { value: number | null | undefined }) {
  const t = useT();
  return value === null || value === undefined ? <span className="none">{t("components.status.not_recorded")}</span> : <Num value={value} />;
}

function Facts({ data }: { data: EvaluationReportDetail }) {
  const t = useT();
  const item = data.item;
  const contract = data.contract;
  return (
    <dl className="facts">
      <Fact label={t("views.evaluation_detail.report")} term="field.evaluation_report">
        <Digest text={item.report} />
      </Fact>
      <Fact label={t("views.evaluation_detail.integrity")} term="field.evaluation_integrity">
        <ReportIntegrity item={item} />
      </Fact>
      {item.integrity === "refused" ? null : (
        <>
          <Fact label={t("views.evaluation_detail.verdict")} term="field.evaluation_verdict">
            <StatusBadge status={item.verdict} />
          </Fact>
          <Fact label={t("views.evaluation_detail.candidate")} term="concept.candidate">
            <CandidateLink digest={item.candidate} />
          </Fact>
          <Fact label={t("views.evaluation_detail.case_and_model")} term="field.case_and_model">
            {item.case === null || item.case === undefined ? (
              <span className="none">{t("components.status.not_recorded")}</span>
            ) : (
              <>
                <ResourceLink kind="case" id={item.case} />{" "}
                {item.model_id === null || item.model_id === undefined ? null : <ResourceLink kind="model" id={item.model_id} owner={item.case} />}
              </>
            )}
          </Fact>
          <Fact label={t("views.evaluation_detail.baseline")} term="field.evaluation_baseline">
            {item.baseline === null || item.baseline === undefined ? (
              <span className="none" data-no-baseline="true">
                {t("views.evaluation_detail.no_baseline")}
              </span>
            ) : (
              <CandidateLink digest={item.baseline} />
            )}
          </Fact>
          <Fact label={t("views.evaluation_detail.isolation")} term="metric.evaluation_isolation">
            <RecordedWord word={item.isolation} />
          </Fact>
          <Fact label={t("views.evaluation_detail.created")} term="dimension.created_at">
            <Time value={item.created_at} missing={t("components.status.not_recorded")} />
          </Fact>
          <Fact label={t("views.evaluation_detail.ledger_match")} term="field.evaluation_ledger_match">
            {item.ledger_match === null || item.ledger_match === undefined ? (
              <span className="none">{t("components.status.not_recorded")}</span>
            ) : (
              <span data-ledger-match={item.ledger_match}>{t(MATCHES[item.ledger_match])}</span>
            )}
          </Fact>
          <Fact label={t("views.evaluation_detail.evaluator")} term="field.evaluation_evaluator">
            <Digest text={data.evaluator} />
          </Fact>
          <Fact label={t("views.evaluation_detail.data_manifest")} term="field.evaluation_data_manifest">
            <Digest text={data.data_manifest_digest} />
          </Fact>
        </>
      )}
      {contract === null || contract === undefined ? null : (
        <>
          <Fact label={t("views.evaluation_detail.contract_digest")} term="field.evaluation_contract">
            <Digest text={contract.contract_digest} />{" "}
            <span data-contract-state={contract.contract_state}>{t(CONTRACT_STATES[contract.contract_state])}</span>
          </Fact>
          <Fact label={t("views.evaluation_detail.contract_version")} term="field.evaluation_contract_version">
            <Recorded value={contract.contract_version} />
          </Fact>
          <Fact label={t("views.evaluation_detail.ci_method")} term="field.evaluation_ci_method">
            {contract.ci_method === null || contract.ci_method === undefined ? (
              <span className="none">{t("components.status.not_recorded")}</span>
            ) : (
              <code data-i18n-skip="true">{contract.ci_method}</code>
            )}
          </Fact>
          <Fact label={t("views.evaluation_detail.primary_metric")} term="field.evaluation_primary_metric">
            {contract.primary_metric === null || contract.primary_metric === undefined ? (
              <span className="none">{t("components.status.not_recorded")}</span>
            ) : (
              <code data-i18n-skip="true">{contract.primary_metric}</code>
            )}
          </Fact>
        </>
      )}
    </dl>
  );
}

function Primary({ primary }: { primary: boolean | null | undefined }) {
  const t = useT();
  if (primary === null || primary === undefined) return <span className="none">{t("views.evaluation_detail.primary_unknown")}</span>;
  return <>{primary ? t("views.evaluation_detail.primary_yes") : t("views.evaluation_detail.primary_no")}</>;
}

function MetricsTable({ metrics }: { metrics: readonly EvaluationMetricItem[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-evaluation-metrics="true">
        <caption>{t("views.evaluation_detail.metrics.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.evaluation_metric">{t("views.evaluation_detail.metrics.col_metric")}</Col>
            <Col term="field.evaluation_role">{t("views.evaluation_detail.metrics.col_role")}</Col>
            <Col term="field.evaluation_primary_metric">{t("views.evaluation_detail.metrics.col_primary")}</Col>
            <Col term="field.evaluation_estimate">{t("views.evaluation_detail.metrics.col_estimate")}</Col>
            <Col term="field.evaluation_lower">{t("views.evaluation_detail.metrics.col_lower")}</Col>
            <Col term="field.evaluation_upper">{t("views.evaluation_detail.metrics.col_upper")}</Col>
            <Col term="field.evaluation_sample_count">{t("views.evaluation_detail.metrics.col_count")}</Col>
          </tr>
        </thead>
        <tbody>
          {metrics.map((m, index) => (
            <tr key={`${m.metric_name}-${m.metric_role}-${String(index)}`} data-metric-name={m.metric_name} data-metric-role={m.metric_role}>
              <th scope="row">
                <code data-i18n-skip="true">{m.metric_name}</code>
              </th>
              <td>
                <Role role={m.metric_role} />
              </td>
              <td>
                <Primary primary={m.primary} />
              </td>
              <td data-cell="estimate">
                <MeasureValue measure={m.estimate} />
              </td>
              <td data-cell="lower">
                <MeasureValue measure={m.lower_bound} />
              </td>
              <td data-cell="upper">
                <MeasureValue measure={m.upper_bound} />
              </td>
              <td data-cell="count">
                <Recorded value={m.sample_count} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function More({ shown, text }: { shown: boolean; text: string }) {
  return shown ? (
    <p className="hint" data-more="true">
      {text}
    </p>
  ) : null;
}

function Contents({ data }: { data: EvaluationReportDetail }) {
  const t = useT();
  const metrics = data.metrics;
  const slices = data.slices;
  return (
    <>
      <Part id="evaluation-reasons" term="field.evaluation_reason_codes" title={t("views.evaluation_detail.reasons.title")} empty={null}>
        <p className="hint">{t("views.evaluation_detail.reasons.hint")}</p>
        <ReasonCodes codes={data.item.reason_codes} />
      </Part>

      {metrics === null || metrics === undefined ? null : (
        <Part
          id="evaluation-metrics"
          term="concept.evaluation_metrics"
          title={t("views.evaluation_detail.metrics.title")}
          empty={metrics.length === 0 ? t("views.evaluation_detail.metrics.empty") : null}
        >
          <MetricsTable metrics={metrics} />
          <More shown={data.metrics_more} text={t("views.evaluation_detail.metrics.more")} />
        </Part>
      )}

      {slices === null || slices === undefined ? null : (
        <Part
          id="evaluation-slices"
          term="concept.evaluation_slices"
          title={t("views.evaluation_detail.slices.title")}
          empty={slices.length === 0 ? t("views.evaluation_detail.slices.empty") : null}
        >
          <p className="hint">{t("views.evaluation_detail.slices.hint")}</p>
          <LegendScope>
            <table className="rows" data-evaluation-slices="true">
              <caption>{t("views.evaluation_detail.slices.caption")}</caption>
              <thead>
                <tr>
                  <Col term="field.evaluation_slice">{t("views.evaluation_detail.slices.col_name")}</Col>
                  <Col term="field.evaluation_verdict">{t("views.evaluation_detail.slices.col_verdict")}</Col>
                </tr>
              </thead>
              <tbody>
                {slices.map((s, index) => (
                  <tr key={`${s.slice_name}-${String(index)}`} data-slice={s.slice_name} data-verdict={s.verdict}>
                    <th scope="row">
                      <code data-i18n-skip="true">{s.slice_name}</code>
                    </th>
                    <td>
                      <StatusBadge status={s.verdict} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </LegendScope>
          <More shown={data.slices_more} text={t("views.evaluation_detail.slices.more")} />
        </Part>
      )}
    </>
  );
}

type Permit = NonNullable<EvaluationReportDetail["permits"]>[number];

/** One value of a permit row: refused (named by the backend), or what `children` draws of it. */
function PermitValue({ permit, field, children }: { permit: Permit; field: Permit["refused_fields"][number]; children: ReactNode }) {
  const t = useT();
  return permit.refused_fields.includes(field) ? (
    <span className="hint" data-refused-field={field}>
      {t("views.evaluation_detail.permits.refused_value")}
    </span>
  ) : (
    <>{children}</>
  );
}

function Named({ data }: { data: EvaluationReportDetail }) {
  const t = useT();
  const intakes = data.intakes;
  const permits = data.permits;
  return (
    <>
      <Part
        id="evaluation-intake-rows"
        term="concept.evaluation_intakes"
        title={t("views.evaluation_detail.intakes.title")}
        unreadable={intakes === null}
        empty={intakes !== null && intakes.length === 0 ? t("views.evaluation_detail.intakes.empty") : null}
      >
        <IntakesTable items={intakes ?? []} caption={t("views.evaluation_detail.intakes.caption")} />
        <More shown={data.intakes_more} text={t("views.evaluation_detail.intakes.more")} />
      </Part>
      <Part
        id="evaluation-permits"
        term="concept.permit"
        title={t("views.evaluation_detail.permits.title")}
        unreadable={permits === null}
        empty={permits !== null && permits.length === 0 ? t("views.evaluation_detail.permits.empty") : null}
      >
        <p className="hint" data-permits-view-only="true">
          {t("views.evaluation_detail.permits.hint")}
        </p>
        <LegendScope>
          <table className="rows" data-evaluation-permits="true">
            <caption>{t("views.evaluation_detail.permits.caption")}</caption>
            <thead>
              <tr>
                <Col term="concept.permit">{t("views.evaluation_detail.permits.col_permit")}</Col>
                <Col term="dimension.case">{t("views.evaluation_detail.permits.col_case")}</Col>
                <Col term="concept.candidate">{t("views.evaluation_detail.permits.col_candidate")}</Col>
                <Col term="dimension.issued_at">{t("views.evaluation_detail.permits.col_issued")}</Col>
              </tr>
            </thead>
            <tbody>
              {(permits ?? []).map((p, index) => (
                <tr key={`${p.permit_id}-${String(index)}`} data-permit={p.permit_id}>
                  <th scope="row">
                    <ResourceLink kind="permit" id={p.permit_id} />
                  </th>
                  <td>
                    <PermitValue permit={p} field="case">
                      {p.case === null || p.case === undefined ? <span className="none">{t("components.status.not_recorded")}</span> : <ResourceLink kind="case" id={p.case} />}
                    </PermitValue>
                  </td>
                  <td>
                    <PermitValue permit={p} field="candidate">
                      <CandidateLink digest={p.candidate} />
                    </PermitValue>
                  </td>
                  <td>
                    <PermitValue permit={p} field="issued_at">
                      <Time value={p.issued_at} missing={t("components.status.not_recorded")} />
                    </PermitValue>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </LegendScope>
        <More shown={data.permits_more} text={t("views.evaluation_detail.permits.more")} />
      </Part>
    </>
  );
}

/**
 * The candidate's own MLflow run and registry version (Y41, ADR-0085 decision 4), and where the acceptance record is:
 * not in MLflow. The evaluation report, the permit and the intake rows are the console's and the ledger's own, so a
 * link to MLflow leads to the candidate's training record only, never to an acceptance result.
 */
function Mlflow({ candidate }: { candidate: string }) {
  const t = useT();
  return (
    <section aria-labelledby="evaluation-mlflow" className="panel" data-panel="evaluation-mlflow">
      <Heading level={3} id="evaluation-mlflow" term="concept.tracking_registry">
        {t("views.evaluation_detail.mlflow_title")}
      </Heading>
      <p data-mlflow-not-acceptance="true">{t("views.evaluation_detail.mlflow_not_acceptance")}</p>
      <CandidateMlflow digest={candidate} />
    </section>
  );
}

function Body({ data }: { data: EvaluationReportDetail }) {
  const t = useT();
  return (
    <>
      <NotChartedNote of={SCREEN} />
      <EvaluationNotices />
      <ProvenanceNote provenance={data.item.provenance} />
      {data.item.integrity === "verified" ? null : (
        <p className="notice notice-unreadable" role="note" data-unreadable="true">
          {t("views.evaluation_detail.refused_report")}
        </p>
      )}
      <Facts data={data} />
      {data.item.integrity === "verified" && data.item.candidate !== null && data.item.candidate !== undefined ? <Mlflow candidate={data.item.candidate} /> : null}
      {data.item.integrity === "verified" ? <Contents data={data} /> : null}
      <Named data={data} />
    </>
  );
}

/** One evaluation report by its digest: what it records, the intake rows and the permits that name it. View only. */
export function EvaluationDetail() {
  const t = useT();
  const { report } = useParams();
  return (
    <DetailScreen
      kind="evaluation"
      id={report}
      titleId="evaluation-report-title"
      title={t("views.evaluation_detail.title")}
      term="screen.evaluation_detail"
      trail={(id) => [
        { label: t("views.evaluation_detail.trail_evaluations"), path: "/evaluations" },
        { label: id === "" ? t("views.evaluation_detail.not_a_report") : shortId(id) },
      ]}
      useRead={useEvaluationReport}
      invalid={t("views.evaluation_detail.invalid")}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
