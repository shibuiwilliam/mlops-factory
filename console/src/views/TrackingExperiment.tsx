import { useParams } from "react-router";
import type { TrackingExperimentDetail } from "../api/client";
import { useTrackingExperimentDetail } from "../api/detailQueries";
import { useTrackingRuns } from "../api/queries";
import { useT } from "../i18n/I18nProvider";
import { Fact } from "../components/Fact";
import { FreshnessBar } from "../components/FreshnessBar";
import { MeasureValue } from "../components/MeasureValue";
import { Pager } from "../components/Pager";
import { SourcesPanel } from "../components/SourcesPanel";
import { UnreadablePanel } from "../components/UnreadablePanel";
import { usePageState } from "../components/usePage";
import { DetailScreen } from "../links/DetailScreen";
import { Part } from "../links/DetailParts";
import { MlflowLinks } from "../links/MlflowLink";
import { ResourceLink } from "../links/ResourceLink";
import { isResourceId } from "../links/resources";
import { NotChartedNote } from "../charts/placed/common";
import { QuickLink, Reading, Refused, StoreNotice, Stored, TrackingNotices, TrackingRunsTable, Word } from "./Tracking";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "TrackingExperiment";

function Runs({ experiment }: { experiment: string }) {
  const t = useT();
  const page = usePageState();
  const query = useTrackingRuns({ experiment, limit: page.limit, offset: page.offset });
  const data = query.data;
  return (
    <Part id="tracking-experiment-runs" term="concept.tracking_runs" title={t("views.tracking_experiment.runs_title")} empty={null}>
      {page.invalid === null ? null : (
        <p className="notice notice-warn" role="note" data-invalid-page="true">
          {page.invalid}
        </p>
      )}
      <Reading text={t("views.tracking_experiment.runs_loading")} query={query} />
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <StoreNotice store={data.store} problem={data.problem} />
          <Refused measure={data.refused} />
          {data.items === null ? (
            <UnreadablePanel what={t("views.tracking_experiment.runs_unreadable_what")} reason={data.total} />
          ) : data.items.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.tracking_experiment.runs_empty")}
            </p>
          ) : (
            <TrackingRunsTable items={data.items} />
          )}
          <Pager
            title={t("views.tracking_experiment.pager_title")}
            total={data.total}
            page={page}
            maxLimit={data.max_limit}
            count={data.items === null ? null : data.items.length}
          />
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </Part>
  );
}

function Body({ data }: { data: TrackingExperimentDetail }) {
  const t = useT();
  const item = data.item;
  return (
    <>
      <NotChartedNote of={SCREEN} />
      <TrackingNotices />
      <MlflowLinks links={[{ kind: "experiment", experiment: item.experiment_id }]} />
      {item.integrity === "ok" ? null : (
        <p className="notice notice-unreadable" role="note" data-unreadable="true">
          {t("views.tracking_experiment.unreadable")}
        </p>
      )}
      <dl className="facts">
        <Fact label={t("views.tracking_experiment.experiment_id")} term="field.tracking_experiment">
          <code data-experiment-id={item.experiment_id}>{item.experiment_id}</code>
        </Fact>
        <Fact label={t("views.tracking_experiment.experiment_name")} term="field.tracking_experiment_name">
          <Word text={item.experiment_name} />
          <QuickLink run={item.quick_run} />
          {item.case === null || item.case === undefined ? null : (
            <>
              {" "}
              <ResourceLink kind="case" id={item.case} />
            </>
          )}
        </Fact>
        <Fact label={t("views.tracking_experiment.kind")} term="field.tracking_kind">
          <Word text={item.kind} />
        </Fact>
        <Fact label={t("views.tracking_experiment.lifecycle")} term="field.tracking_lifecycle">
          <Word text={item.lifecycle} />
        </Fact>
        <Fact label={t("views.tracking_experiment.run_count")} term="field.tracking_run_count">
          <MeasureValue measure={item.run_count} />
        </Fact>
        <Fact label={t("views.tracking_experiment.deleted_run_count")} term="field.tracking_run_count">
          <MeasureValue measure={item.deleted_run_count} />
        </Fact>
        <Fact label={t("views.tracking_experiment.created")} term="dimension.created_at">
          <Stored value={item.created_at} />
        </Fact>
        <Fact label={t("views.tracking_experiment.updated")} term="dimension.updated_at">
          <Stored value={item.updated_at} />
        </Fact>
      </dl>
      {isResourceId("tracking_experiment", item.experiment_id) ? <Runs experiment={item.experiment_id} /> : null}
    </>
  );
}

/** One MLflow experiment by its numeric id: its facts and its runs, newest first. */
export function TrackingExperiment() {
  const t = useT();
  const { experiment } = useParams();
  return (
    <DetailScreen
      kind="tracking_experiment"
      id={experiment}
      titleId="tracking-experiment-title"
      title={t("views.tracking_experiment.title")}
      term="screen.tracking_experiment"
      trail={(id) => [
        { label: t("views.tracking_experiment.trail_tracking"), path: "/tracking" },
        { label: id === "" ? t("views.tracking_experiment.not_an_experiment") : id },
      ]}
      useRead={useTrackingExperimentDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
