import type { Row } from "../api/client";
import { Col } from "./Col";
import { DigestText, isDigestLike } from "./DigestText";
import { termId } from "../glossary";
import { InfoChip, LegendScope, NameChip, legendMark, useInLegend } from "./InfoChip";
import { MeasureValue } from "./MeasureValue";
import { providedText } from "./measure";
import { isBlank } from "../api/validate";
import { Time, isTimeDimension } from "../format";
import { useT } from "../i18n/I18nProvider";
import { ResourceLink } from "../links/ResourceLink";
import type { ResourceKind } from "../links/resources";

/** The dimensions whose value is a state word: the word gets the chip of the word (the others are names of the project). */
export const STATE_DIMENSIONS: ReadonlySet<string> = new Set(["state", "to_state", "status", "provenance"]);

/**
 * The dimensions that name a resource with a detail screen (Y18), by the resource they name. A value is a link only
 * when it has the shape of an id of that kind (`ResourceLink` checks): the markers the console shows for what it could
 * not show are text with the reason. `op_id`, `plan_digest`, `permit_digest` and `upstream` name things that have no
 * detail screen: they stay text. (`evaluation_report` is a link since Y33: the report has a screen.)
 */
export const RESOURCE_DIMENSIONS: Readonly<Record<string, Exclude<ResourceKind, "model">>> = {
  case: "case",
  candidate: "candidate",
  release_id: "release",
  from_release: "release",
  to_release: "release",
  used_by_release: "release",
  permit_id: "permit",
  job_id: "job",
  evaluation_report: "evaluation",
};

function Dimensions({ dimensions, selfId }: { dimensions: Row["dimensions"]; selfId?: string | undefined }) {
  const t = useT();
  const inLegend = useInLegend();
  const entries = Object.entries(dimensions);
  if (entries.length === 0) return <span className="none">{t("components.rows.no_dimensions")}</span>;
  return (
    <dl className="dims">
      {entries.map(([name, value]) => (
        <div key={name}>
          <dt {...(isBlank(name) ? {} : legendMark(inLegend, termId("dimension", name)))}>
            {isBlank(name) ? t("components.rows.unnamed") : name.replaceAll("_", " ")}
            {isBlank(name) ? null : <NameChip kind="dimension" name={name} />}
          </dt>
          <dd>
            {value === null || isBlank(value) ? (
              <span className="none">{providedText(value, t)}</span>
            ) : RESOURCE_DIMENSIONS[name] !== undefined && value !== selfId ? (
              <ResourceLink kind={RESOURCE_DIMENSIONS[name]} id={value} />
            ) : isDigestLike(value) ? (
              <DigestText digest={value} />
            ) : isTimeDimension(name, value) ? (
              <Time value={value} />
            ) : (
              <>
                {STATE_DIMENSIONS.has(name) ? <span {...legendMark(inLegend, termId("word", value))}>{value}</span> : value}
                {STATE_DIMENSIONS.has(name) ? <NameChip kind="word" name={value} /> : null}
              </>
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** `candidate_model` names the model of the row's candidate: a link to that model of the row's case (the case is a dimension). */
function modelLink(metric: string, row: Row): { resource?: { kind: "model"; owner: string | null } } {
  return metric === "candidate_model" ? { resource: { kind: "model", owner: row.dimensions.case ?? null } } : {};
}

/**
 * Rows of the read API as a table: what the row is (section, provenance), its dimensions, and every one
 * of its values through `MeasureValue`. A row that holds a refused value is marked as such. A row with no
 * value says so, and a list with no row is the caller's "no rows" text, never an empty table.
 */
export function RowsTable({ caption, rows, selfId }: { caption: string; rows: readonly Row[]; selfId?: string | undefined }) {
  return (
    <LegendScope>
      <RowsTableBody caption={caption} rows={rows} selfId={selfId} />
    </LegendScope>
  );
}

function RowsTableBody({ caption, rows, selfId }: { caption: string; rows: readonly Row[]; selfId?: string | undefined }) {
  const t = useT();
  const inLegend = useInLegend();
  return (
    <table className="rows">
      <caption>{caption}</caption>
      <thead>
        <tr>
          <Col term="field.row">{t("components.rows.col_row")}</Col>
          <Col term="field.dimensions">{t("components.rows.col_dimensions")}</Col>
          <Col term="field.values">{t("components.rows.col_values")}</Col>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => {
          const refused = row.values.some((v) => v.state === "refused");
          return (
            <tr key={row.id} data-row-id={row.id} data-refused={refused ? "true" : "false"}>
              <th scope="row">
                <span {...legendMark(inLegend, termId("section", row.section))}>{row.section}</span>
                <NameChip kind="section" name={row.section} /> ·{" "}
                <span {...legendMark(inLegend, termId("family", row.family))}>{row.family}</span>
                <NameChip kind="family" name={row.family} />
                {row.provenance === "live" ? null : (
                  <>
                    <span className="flag" {...legendMark(inLegend, termId("word", row.provenance))}>
                      {" "}
                      {row.provenance}
                    </span>
                    <NameChip kind="word" name={row.provenance} />
                  </>
                )}
                {refused ? (
                  <>
                    <span className="flag flag-refused" {...legendMark(inLegend, "concept.refused_row")}>
                      {" "}
                      {t("components.rows.refused_row")}
                    </span>
                    {inLegend ? null : <InfoChip term="concept.refused_row" />}
                  </>
                ) : null}
              </th>
              <td>
                <Dimensions dimensions={row.dimensions} selfId={selfId} />
              </td>
              <td>
                {row.values.length === 0 ? (
                  <span className="none">{t("components.rows.no_values")}</span>
                ) : (
                  <ul className="plain">
                    {row.values.map((measure, index) => (
                      <li key={`${measure.metric}-${String(index)}`}>
                        <MeasureValue measure={measure} showMetric {...modelLink(measure.metric, row)} />
                      </li>
                    ))}
                  </ul>
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
