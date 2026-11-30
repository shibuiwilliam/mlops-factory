import type { InferenceGroupItem, Measure, Row } from "../../api/client";
import { shortDigest } from "../../components/DigestText";
import { measuredNumber, measuredWord } from "../../components/measure";
import { MeasureValue } from "../../components/MeasureValue";
import { Num, formatNumber } from "../../format";
import { useT, type MessageKey, type Translate } from "../../i18n";
import { barItemsOf, barItemsOfRow, carriesAny, rowLabel, rowLabels } from "../adapters";
import { BarCompare } from "../BarCompare";
import { reasonOf } from "../words";
import { CapNote, MAX_CHARTS, PageNote, rawLabelAttributes } from "./common";

const LATENCY = [
  { id: "inference_latency_p50", label: "p50", metric: "inference_latency_p50" },
  { id: "inference_latency_p95", label: "p95", metric: "inference_latency_p95" },
];

/** The message of what the latency covers, in words (docs of the dashboard: `n_lat` counts the attempts that answered ok). */
export const LATENCY_SCOPE: MessageKey = "charts.inference.scope";

/**
 * The latency percentiles of each aggregate row of THIS PAGE that has them (lower is better), each bar named with the
 * number of answered requests behind it. They cover answered requests only, and this page only: both are said.
 */
export function InferenceLatency({ rows, total, level = 3 }: { rows: readonly Row[]; total: number | null; level?: 3 | 4 }) {
  const t = useT();
  const withLatency = rows.filter((row) => carriesAny(row, LATENCY.map((entry) => entry.metric)));
  const shown = withLatency.slice(0, MAX_CHARTS);
  return (
    <div data-placed="inference-latency">
      {shown.length === 0 ? (
        <BarCompare
          title={t("charts.inference.title")}
          term="concept.chart_inference_latency"
          level={level}
          items={[]}
          direction="lower_is_better"
          axisName={t("charts.inference.axis")}
          emptyText={t("charts.inference.empty")}
        />
      ) : (
        shown.map((row) => {
          const bars = barItemsOfRow(t, row, LATENCY, { withN: true });
          const fallback = t("charts.fallback.all_requests");
          return (
            <div key={row.id} data-placed-row={row.id} {...rawLabelAttributes(rowLabels(row, fallback, t))}>
              <BarCompare
                title={t("charts.inference.title_row", { label: rowLabel(row, fallback, t) })}
                term="concept.chart_inference_latency"
                level={level}
                items={bars.items}
                direction="lower_is_better"
                axisName={t("charts.inference.axis")}
                unit={bars.unit}
                notDrawn={bars.notDrawn}
              />
            </div>
          );
        })
      )}
      <p className="hint" data-chart-latency-scope="true">
        {t(LATENCY_SCOPE)}
      </p>
      <CapNote shown={shown.length} total={withLatency.length} what={t("charts.cap.what.rows_with_latency")} kind="page" />
      <PageNote onPage={rows.length} total={total} what={t("charts.page.rows")} />
    </div>
  );
}

/** What names a group in a chart's title: the case, the provenance and the candidate, release or backend. */
function groupLabel(t: Translate, group: InferenceGroupItem): { readonly short: string; readonly full: string } {
  const named = group.release_id ?? group.candidate;
  const backend = measuredWord(group.backend) ?? reasonOf(t, group.backend.reason ?? null);
  const parts = (key: string) => [group.case, group.provenance, key].join(" / ");
  if (named === null) return { short: parts(backend), full: parts(backend) };
  const hex = /^(rel-[0-9a-f]{12})[0-9a-f]+$/.exec(named)?.[1];
  return { short: parts(shortDigest(named) ?? (hex === undefined ? named : `${hex}…`)), full: parts(named) };
}

const timed = (group: InferenceGroupItem): boolean => measuredNumber(group.latency_p50) !== null || measuredNumber(group.latency_p95) !== null;

/** One percentile as a bar entry, named with the number of successful responses it is of (`n` of its measure). */
function percentile(t: Translate, label: string, measure: Measure) {
  const n = measure.n;
  const named = typeof n === "number" ? `${label} (n=${formatNumber(n)})` : t("charts.adapter.n_not_recorded", { label });
  return { id: measure.metric, label: named, measure };
}

/**
 * The latency percentiles of the successful responses of each group of THIS PAGE that has them, with the number of
 * successful responses beside each chart. A group whose latency is not measured gets no chart; with none at all the
 * frame says there is no data (never a flat line or a zero).
 */
export function InferenceGroupLatency({ groups, total, level = 4 }: { groups: readonly InferenceGroupItem[]; total: number | null; level?: 3 | 4 }) {
  const t = useT();
  const withLatency = groups.filter(timed);
  const shown = withLatency.slice(0, MAX_CHARTS);
  // "no data" only when the answer says there was nothing to measure; a latency that is withheld is data not shown
  const nothing = groups.every((group) => group.latency_p50.reason === "not_measured" && group.latency_p95.reason === "not_measured");
  return (
    <div data-placed="inference-group-latency">
      {shown.length === 0 ? (
        <BarCompare
          title={t("charts.inference_groups.title")}
          term="concept.chart_inference_groups"
          level={level}
          items={[]}
          direction="lower_is_better"
          axisName={t("charts.inference_groups.axis")}
          emptyText={t("charts.inference_groups.empty")}
          notDrawn={nothing ? undefined : t("charts.inference_groups.withheld")}
        />
      ) : (
        shown.map((group) => {
          const label = groupLabel(t, group);
          const bars = barItemsOf(t, [percentile(t, "p50", group.latency_p50), percentile(t, "p95", group.latency_p95)]);
          return (
            <div key={group.id} data-placed-row={group.id} {...rawLabelAttributes(label)}>
              <BarCompare
                title={t("charts.inference_groups.title_row", { label: label.short })}
                term="concept.chart_inference_groups"
                level={level}
                items={bars.items}
                direction="lower_is_better"
                axisName={t("charts.inference_groups.axis")}
                unit={bars.unit}
                notDrawn={bars.notDrawn}
              />
              <p data-chart-successes="true">
                {t("charts.inference_groups.successes")} <MeasureValue measure={group.ok_responses} />
              </p>
            </div>
          );
        })
      )}
      {shown.length > 0 && groups.length > withLatency.length ? (
        <p className="hint" data-chart-untimed="true">
          {t("charts.inference_groups.untimed")} <Num value={groups.length - withLatency.length} />
        </p>
      ) : null}
      <p className="hint" data-chart-latency-scope="true">
        {t(LATENCY_SCOPE)}
      </p>
      <CapNote shown={shown.length} total={withLatency.length} what={t("charts.cap.what.groups_with_latency")} kind="page" />
      <PageNote onPage={groups.length} total={total} what={t("charts.page.groups")} />
    </div>
  );
}
