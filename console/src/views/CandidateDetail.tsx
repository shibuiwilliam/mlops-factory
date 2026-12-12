import { useParams } from "react-router";
import type { Candidate, CandidateDevMetrics, CandidateItem } from "../api/client";
import { useCandidate } from "../api/queries";
import { useCandidateDevMetrics } from "../api/detailQueries";
import { useT } from "../i18n/I18nProvider";
import type { MessageKey } from "../i18n";
import { Col } from "../components/Col";
import { ErrorPanel } from "../components/ErrorPanel";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { MeasureValue } from "../components/MeasureValue";
import { CandidateMlflow } from "../links/CandidateMlflow";
import { ResourceLink } from "../links/ResourceLink";
import { CandidateFacts } from "../components/CandidateFacts";
import { RowsTable } from "../components/RowsTable";
import { Heading } from "../components/Heading";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { ListLink, More, Related } from "../links/DetailParts";
import { CandidateLineage } from "../charts/placed/Lineage";
import { NotChartedNote } from "../charts/placed/common";

/** Why the dev metrics of a candidate are, or are not, listed (a sentence for each state of the read). */
const DEV_STATES: Readonly<Record<CandidateDevMetrics["dev_state"], MessageKey>> = {
  recorded: "views.candidate_detail.dev.recorded",
  none_recorded: "views.candidate_detail.dev.none_recorded",
  candidate_not_verified: "views.candidate_detail.dev.candidate_not_verified",
  no_run_recorded: "views.candidate_detail.dev.no_run_recorded",
  run_id_unusable: "views.candidate_detail.dev.run_id_unusable",
  store_missing: "views.candidate_detail.dev.store_missing",
  store_refused: "views.candidate_detail.dev.store_refused",
  store_unreadable: "views.candidate_detail.dev.store_unreadable",
  run_not_found: "views.candidate_detail.dev.run_not_found",
};

/** The states in which the run was read in the tracking store: only then a link to it leads somewhere. */
const RUN_FOUND: ReadonlySet<CandidateDevMetrics["dev_state"]> = new Set(["recorded", "none_recorded"]);

type DevItem = NonNullable<CandidateDevMetrics["items"]>[number];

/** How a value that is not a finite number was recorded, in words (a finite one needs no word). */
const DEV_AS: Readonly<Record<Exclude<DevItem["recorded"], "finite">, MessageKey>> = {
  nan: "views.candidate_detail.dev.nan",
  positive_infinity: "views.candidate_detail.dev.positive_infinity",
  negative_infinity: "views.candidate_detail.dev.negative_infinity",
  unreadable: "views.candidate_detail.dev.unreadable_value",
};

function DevTable({ items }: { items: readonly DevItem[] }) {
  const t = useT();
  return (
    <LegendScope>
      <table className="rows" data-dev-metrics="true">
        <caption>{t("views.candidate_detail.dev.caption")}</caption>
        <thead>
          <tr>
            <Col term="field.tracking_metric_name">{t("views.candidate_detail.dev.col_name")}</Col>
            <Col term="field.tracking_metric_value">{t("views.candidate_detail.dev.col_value")}</Col>
          </tr>
        </thead>
        <tbody>
          {items.map((m) => (
            <tr key={m.metric_name} data-dev-metric={m.metric_name} data-recorded-as={m.recorded}>
              <th scope="row">
                <code data-i18n-skip="true">{m.metric_name}</code>
                <span className="flag" data-optimistic="true">
                  {" "}
                  {t("views.candidate_detail.dev.optimistic")}
                </span>
              </th>
              <td>
                <MeasureValue measure={m.reading} />
                {m.recorded === "finite" ? null : (
                  <span className="hint" data-recorded={m.recorded}>
                    {" "}
                    {t(DEV_AS[m.recorded])}
                  </span>
                )}{" "}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </LegendScope>
  );
}

function DevAnswer({ data }: { data: CandidateDevMetrics }) {
  const t = useT();
  const items = data.items;
  return (
    <>
      <p className={data.dev_state === "recorded" ? "hint" : "notice notice-info"} role="note" data-dev-state={data.dev_state}>
        {t(DEV_STATES[data.dev_state])}
      </p>
      {data.run_id === null || data.run_id === undefined ? null : (
        <p data-dev-run="true">
          {t("views.candidate_detail.dev.run")}{" "}
          {RUN_FOUND.has(data.dev_state) ? <ResourceLink kind="tracking_run" id={data.run_id} /> : <code data-i18n-skip="true">{data.run_id}</code>}
        </p>
      )}
      {data.run_deleted === true ? (
        <p className="notice notice-warn" role="note" data-dev-run-deleted="true">
          {t("views.candidate_detail.dev.run_deleted")}
        </p>
      ) : null}
      {items === null || items.length === 0 ? null : <DevTable items={items} />}
      {data.items_more ? (
        <p className="hint" data-more="true">
          {t("views.candidate_detail.dev.more")}
        </p>
      ) : null}
      <p className="hint" data-dev-hidden="true">
        {t("views.candidate_detail.dev.hidden")}
        <InfoChip term="concept.tracking_hidden" /> <MeasureValue measure={data.hidden_metrics} />
      </p>
    </>
  );
}

function DevRead({ digest }: { digest: string }) {
  const t = useT();
  const query = useCandidateDevMetrics(digest);
  return (
    <>
      {query.isPending ? <p role="status">{t("views.candidate_detail.dev.loading")}</p> : null}
      {query.isError && query.data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
      {query.data === undefined ? null : <DevAnswer data={query.data} />}
    </>
  );
}

/**
 * The dev metrics recorded for the candidate's tracking run (Y33): listed only when the record holds them, each marked
 * optimistic; otherwise it is said why none is. They are read from the tracking store, which the candidate's digest does
 * not bind, and they are not acceptance values.
 */
function DevMetrics({ item }: { item: CandidateItem }) {
  const t = useT();
  return (
    <section aria-labelledby="candidate-dev" className="panel" data-panel="candidate-dev">
      <Heading level={3} id="candidate-dev" term="concept.candidate_dev_metrics">
        {t("views.candidate_detail.dev.title")}
      </Heading>
      <p data-optimistic-note="true">
        {t("views.candidate_detail.dev.optimistic_note")}
        <InfoChip term="concept.optimistic_dev_value" />
      </p>
      <p className="hint" data-dev-source="true">
        {t("views.candidate_detail.dev.source")}
      </p>
      {item.integrity === "verified" ? (
        <DevRead digest={item.candidate} />
      ) : (
        <p className="notice notice-unreadable" role="note" data-dev-state="candidate_not_verified">
          {t("views.candidate_detail.dev.candidate_not_verified")}
        </p>
      )}
    </section>
  );
}

/**
 * One candidate by digest (Y18 adds the way back and what names it): the facts of the candidate, its case and model
 * as links, its recorded dev metrics (Y33), the release records that serve it and the permits issued for it. The
 * identifier in the address is checked before any request is made.
 */
function Body({ data }: { data: Candidate }) {
  const t = useT();
  return (
    <>
      <CandidateFacts item={data.item} />
      <CandidateLineage data={data} />
      <DevMetrics item={data.item} />
      <section aria-labelledby="candidate-mlflow" className="panel" data-panel="candidate-mlflow">
        <Heading level={3} id="candidate-mlflow" term="concept.tracking_registry">
          {t("components.mlflow.candidate_title")}
        </Heading>
        {data.item.integrity === "verified" ? <CandidateMlflow digest={data.item.candidate} /> : null}
      </section>
      <NotChartedNote of="CandidateDetail">
        <ListLink path="/search" project={data.item.case ?? undefined}>
          {t("views.candidate_detail.trials_link")}
        </ListLink>
      </NotChartedNote>
      <Related id="candidate-related">
        <section aria-labelledby="candidate-releases" className="panel">
          <Heading level={4} id="candidate-releases" term="concept.release_record">
            {t("views.candidate_detail.releases_title")}
          </Heading>
          {data.releases === null ? (
            <p className="notice notice-unreadable" role="note" data-unreadable="true">
              {t("views.candidate_detail.releases_unreadable")}
            </p>
          ) : data.releases.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.candidate_detail.releases_none")}
            </p>
          ) : (
            <RowsTable caption={t("views.candidate_detail.releases_caption")} rows={data.releases} />
          )}
          <More shown={data.releases_more}>{t("views.candidate_detail.releases_more")}</More>
        </section>
        <section aria-labelledby="candidate-permits" className="panel">
          <Heading level={4} id="candidate-permits" term="concept.permit">
            {t("views.candidate_detail.permits_title")}
          </Heading>
          {data.permits === null ? (
            <p className="notice notice-unreadable" role="note" data-unreadable="true">
              {t("views.candidate_detail.permits_unreadable")}
            </p>
          ) : data.permits.length === 0 ? (
            <p className="none" data-empty="true">
              {t("views.candidate_detail.permits_none")}
            </p>
          ) : (
            <RowsTable caption={t("views.candidate_detail.permits_caption")} rows={data.permits} />
          )}
          <More shown={data.permits_more}>{t("views.candidate_detail.permits_more")}</More>
        </section>
      </Related>
    </>
  );
}

export function CandidateDetail() {
  const t = useT();
  const { digest } = useParams();
  return (
    <DetailScreen
      kind="candidate"
      id={digest}
      titleId="candidate-title"
      title={t("views.candidate_detail.title")}
      term="screen.candidate"
      trail={(id) => [
        { label: t("views.candidate_detail.trail_models"), path: "/models" },
        { label: id === "" ? t("views.candidate_detail.not_a_digest") : shortId(id) },
      ]}
      useRead={useCandidate}
      invalid={t("views.candidate_detail.invalid")}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
