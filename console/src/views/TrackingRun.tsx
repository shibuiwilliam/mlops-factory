import { useParams } from "react-router";
import type { TrackingMetricItem, TrackingRunDetail } from "../api/client";
import { useTrackingRunDetail } from "../api/detailQueries";
import { useT, type MessageKey } from "../i18n";
import { Col } from "../components/Col";
import { Fact } from "../components/Fact";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { MeasureValue } from "../components/MeasureValue";
import { StatusBadge } from "../components/StatusBadge";
import { Num } from "../format";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { Part } from "../links/DetailParts";
import { MlflowLinks } from "../links/MlflowLink";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";
import { QuickLink, Setting, Stored, TrackingNotices, VersionsTable, Word } from "./Tracking";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "TrackingRun";

/** How a value that is not a finite number was recorded, in words (a finite one needs no word). */
const RECORDED: Readonly<Record<Exclude<TrackingMetricItem["recorded"], "finite">, MessageKey>> = {
  nan: "views.tracking_run.recorded.nan",
  positive_infinity: "views.tracking_run.recorded.positive_infinity",
  negative_infinity: "views.tracking_run.recorded.negative_infinity",
  unreadable: "views.tracking_run.recorded.unreadable",
};

function Recorded({ recorded }: { recorded: TrackingMetricItem["recorded"] }) {
  const t = useT();
  if (recorded === "finite") return null;
  return (
    <span className="hint" data-recorded={recorded}>
      {" "}
      {t(RECORDED[recorded])}
    </span>
  );
}

function Optimistic({ optimistic }: { optimistic: boolean }) {
  const t = useT();
  return optimistic ? (
    <span className="flag" data-optimistic="true">
      {" "}
      {t("views.tracking_run.optimistic")}
    </span>
  ) : null;
}

/** The names that are stored but not on the allowlist are only counted. */
function Hidden({ measure, what }: { measure: TrackingRunDetail["hidden_params"]; what: string }) {
  const t = useT();
  return (
    <p className="hint" data-hidden={measure.metric}>
      {t("views.tracking_run.hidden", { what })}
      <InfoChip term="concept.tracking_hidden" /> <MeasureValue measure={measure} />
    </p>
  );
}

function More({ shown, text }: { shown: boolean; text: string }) {
  return shown ? (
    <p className="hint" data-more="true">
      {text}
    </p>
  ) : null;
}

/** The recorded points of one metric, in step order: listed only for two or more (one value is not a trend). */
function History({ metric }: { metric: TrackingMetricItem }) {
  const t = useT();
  return (
    <section className="panel" data-history={metric.metric_name} aria-label={metric.metric_name}>
      <LegendScope>
        <table className="rows">
          <caption>
            {t("views.tracking_run.history.caption")} <code data-i18n-skip="true">{metric.metric_name}</code>
            <Optimistic optimistic={metric.optimistic} />
          </caption>
          <thead>
            <tr>
              <Col term="field.tracking_step">{t("views.tracking_run.history.col_step")}</Col>
              <Col term="dimension.created_at">{t("views.tracking_run.history.col_time")}</Col>
              <Col term="field.tracking_metric_value">{t("views.tracking_run.history.col_value")}</Col>
            </tr>
          </thead>
          <tbody>
            {metric.points.map((point, index) => (
              <tr key={`${String(point.step)}-${String(index)}`} data-point={index}>
                <th scope="row">{point.step === null || point.step === undefined ? <span className="none">{t("components.status.not_recorded")}</span> : <Num value={point.step} />}</th>
                <td>
                  <Stored value={point.at} />
                </td>
                <td>
                  <MeasureValue measure={point.reading} />
                  <Recorded recorded={point.recorded} />{" "}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </LegendScope>
      <More shown={metric.points_more} text={t("views.tracking_run.history.more")} />
    </section>
  );
}

/** Why the recorded points of a metric are not listed, in words (a listed one has a table, one point none). */
const NO_POINTS: Readonly<Record<Extract<TrackingMetricItem["points_state"], "over_budget" | "unreadable">, MessageKey>> = {
  over_budget: "views.tracking_run.history.over_budget",
  unreadable: "views.tracking_run.history.unreadable",
};

/** The metrics whose recorded points are left out of the answer or cannot be read: each is named with its reason,
 *  so a series never disappears without a word. */
function NoHistories({ metrics }: { metrics: readonly TrackingMetricItem[] }) {
  const t = useT();
  const rows = metrics.flatMap((m) => (m.points_state === "over_budget" || m.points_state === "unreadable" ? [{ name: m.metric_name, why: m.points_state }] : []));
  if (rows.length === 0) return null;
  return (
    <section className="panel" data-histories-missing="true" aria-label={t("views.tracking_run.history.missing_title")}>
      <p>{t("views.tracking_run.history.missing_title")}</p>
      <ul>
        {rows.map((row) => (
          <li key={row.name} data-history={row.name} data-points-state={row.why}>
            <code data-i18n-skip="true">{row.name}</code> <span className="hint">{t(NO_POINTS[row.why])}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Metrics({ data }: { data: TrackingRunDetail }) {
  const t = useT();
  const metrics = data.metrics;
  const series = (metrics ?? []).filter((m) => m.points_state === "listed");
  return (
    <Part
      id="tracking-metrics"
      term="concept.tracking_metrics"
      title={t("views.tracking_run.metrics.title")}
      unreadable={metrics === null}
      empty={metrics !== null && metrics.length === 0 ? t("views.tracking_run.metrics.empty") : null}
    >
      <LegendScope>
        <table className="rows" data-tracking-metrics="true">
          <caption>{t("views.tracking_run.metrics.caption")}</caption>
          <thead>
            <tr>
              <Col term="field.tracking_metric_name">{t("views.tracking_run.metrics.col_name")}</Col>
              <Col term="field.tracking_metric_value">{t("views.tracking_run.metrics.col_latest")}</Col>
              <Col term="field.tracking_point_count">{t("views.tracking_run.metrics.col_points")}</Col>
            </tr>
          </thead>
          <tbody>
            {(metrics ?? []).map((m) => (
              <tr key={m.metric_name} data-metric-name={m.metric_name} data-recorded-as={m.recorded}>
                <th scope="row">
                  <code data-i18n-skip="true">{m.metric_name}</code>
                  <Optimistic optimistic={m.optimistic} />
                </th>
                <td>
                  <MeasureValue measure={m.latest} />
                  <Recorded recorded={m.recorded} />{" "}
                </td>
                <td>
                  <MeasureValue measure={m.point_count} />{" "}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </LegendScope>
      <More shown={data.metrics_more} text={t("views.tracking_run.metrics.more")} />
      {series.map((m) => (
        <History key={m.metric_name} metric={m} />
      ))}
      <NoHistories metrics={metrics ?? []} />
    </Part>
  );
}

function Pairs({ data }: { data: TrackingRunDetail }) {
  const t = useT();
  const params = data.params;
  const tags = data.tags;
  return (
    <>
      <Part
        id="tracking-params"
        term="concept.tracking_params"
        title={t("views.tracking_run.params.title")}
        unreadable={params === null}
        empty={params !== null && params.length === 0 ? t("views.tracking_run.params.empty") : null}
      >
        <LegendScope>
          <table className="rows" data-tracking-params="true">
            <caption>{t("views.tracking_run.params.caption")}</caption>
            <thead>
              <tr>
                <Col term="field.tracking_name">{t("views.tracking_run.col_name")}</Col>
                <Col term="field.tracking_setting">{t("views.tracking_run.col_value")}</Col>
                <Col term="field.tracking_value_kind">{t("views.tracking_run.col_kind")}</Col>
              </tr>
            </thead>
            <tbody>
              {(params ?? []).map((p) => (
                <tr key={p.param_name} data-param={p.param_name} data-value-kind={p.value_kind}>
                  <th scope="row">
                    <code data-i18n-skip="true">{p.param_name}</code>
                  </th>
                  <td>
                    <Setting text={p.setting} />
                  </td>
                  <td>
                    <Word text={p.value_kind} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </LegendScope>
        <More shown={data.params_more} text={t("views.tracking_run.params.more")} />
      </Part>
      <Hidden measure={data.hidden_params} what={t("views.tracking_run.params.title")} />

      <Part
        id="tracking-tags"
        term="concept.tracking_tags"
        title={t("views.tracking_run.tags.title")}
        unreadable={tags === null}
        empty={tags !== null && tags.length === 0 ? t("views.tracking_run.tags.empty") : null}
      >
        <LegendScope>
          <table className="rows" data-tracking-tags="true">
            <caption>{t("views.tracking_run.tags.caption")}</caption>
            <thead>
              <tr>
                <Col term="field.tracking_name">{t("views.tracking_run.col_name")}</Col>
                <Col term="field.tracking_setting">{t("views.tracking_run.col_value")}</Col>
                <Col term="field.tracking_value_kind">{t("views.tracking_run.col_kind")}</Col>
              </tr>
            </thead>
            <tbody>
              {(tags ?? []).map((tag) => (
                <tr key={tag.tag_name} data-tag={tag.tag_name} data-value-kind={tag.value_kind}>
                  <th scope="row">
                    <code data-i18n-skip="true">{tag.tag_name}</code>
                  </th>
                  <td>
                    <Setting text={tag.setting} />
                  </td>
                  <td>
                    <Word text={tag.value_kind} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </LegendScope>
        <More shown={data.tags_more} text={t("views.tracking_run.tags.more")} />
      </Part>
      <Hidden measure={data.hidden_tags} what={t("views.tracking_run.tags.title")} />
    </>
  );
}

function Body({ data }: { data: TrackingRunDetail }) {
  const t = useT();
  const item = data.item;
  const versions = data.versions;
  return (
    <>
      <NotChartedNote of={SCREEN} />
      <TrackingNotices />
      <MlflowLinks
        links={[
          { kind: "run", run: item.run_id, experiment: item.experiment_id },
          ...(item.experiment_id === null || item.experiment_id === undefined ? [] : [{ kind: "experiment" as const, experiment: item.experiment_id }]),
        ]}
      />
      {item.quick_run === null || item.quick_run === undefined ? null : (
        <p className="notice notice-info" role="note" data-quick-dev-only="true">
          {t("views.tracking_run.quick_dev_only")}
          <QuickLink run={item.quick_run} />
        </p>
      )}
      {item.integrity === "ok" ? null : (
        <p className="notice notice-unreadable" role="note" data-unreadable="true">
          {t("views.tracking_run.unreadable")}
        </p>
      )}
      <dl className="facts">
        <Fact label={t("views.tracking_run.run_id")} term="field.tracking_run">
          <code data-run-id={item.run_id}>{item.run_id}</code>
        </Fact>
        <Fact label={t("views.tracking_run.run_name")} term="field.tracking_run_name">
          <Word text={item.run_name} />
        </Fact>
        <Fact label={t("views.tracking_run.experiment")} term="field.tracking_experiment">
          {item.experiment_id === null || item.experiment_id === undefined ? (
            <span className="none">{t("components.status.not_recorded")}</span>
          ) : (
            <>
              <ResourceLink kind="tracking_experiment" id={item.experiment_id} />{" "}
              <Word text={data.experiment?.experiment_name ?? item.experiment_name} />
            </>
          )}
        </Fact>
        <Fact label={t("views.tracking_run.state")} term="field.tracking_run_state">
          <StatusBadge status={item.run_state} />
        </Fact>
        <Fact label={t("views.tracking_run.lifecycle")} term="field.tracking_lifecycle">
          <Word text={item.lifecycle} />
        </Fact>
        <Fact label={t("views.tracking_run.started")} term="dimension.started_at">
          <Stored value={item.started_at} />
        </Fact>
        <Fact label={t("views.tracking_run.ended")} term="dimension.ended_at">
          <Stored value={item.ended_at} />
        </Fact>
      </dl>

      <Metrics data={data} />
      <Hidden measure={data.hidden_metrics} what={t("views.tracking_run.metrics.title")} />
      <Pairs data={data} />

      <Part
        id="tracking-run-versions"
        term="concept.tracking_registry"
        title={t("views.tracking_run.versions.title")}
        unreadable={versions === null}
        empty={versions !== null && versions.length === 0 ? t("views.tracking_run.versions.empty") : null}
      >
        <VersionsTable versions={versions ?? []} caption={t("views.tracking_run.versions.caption")} />
        <More shown={data.versions_more} text={t("views.tracking_run.versions.more")} />
      </Part>
    </>
  );
}

/** One MLflow run by its id: its facts, metrics (and their recorded points), parameters, tags and registry versions. */
export function TrackingRun() {
  const t = useT();
  const { run } = useParams();
  return (
    <DetailScreen
      kind="tracking_run"
      id={run}
      titleId="tracking-run-title"
      title={t("views.tracking_run.title")}
      term="screen.tracking_run"
      trail={(id) => [
        { label: t("views.tracking_run.trail_tracking"), path: "/tracking" },
        { label: id === "" ? t("views.tracking_run.not_a_run") : shortId(id) },
      ]}
      useRead={useTrackingRunDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
