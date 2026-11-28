import { useLocation } from "react-router";
import type { Candidate } from "../../api/client";
import { useT, type Translate } from "../../i18n";
import { resourceTarget, type ResourceKind } from "../../links/resources";
import { LineageGraph, type LineageEdge, type LineageNode } from "../LineageGraph";

/** At most this many releases and this many permits are drawn as nodes; the lists below the picture have the rest. */
export const MAX_LINEAGE_RELEASES = 5;

/** The address of a resource's screen, built by the same function `ResourceLink` uses, or null when the id is not shaped like one. */
function addressOf(t: Translate, kind: ResourceKind, id: string | null | undefined, search: string, owner?: string | null): string | null {
  if (id === null || id === undefined) return null;
  const target = resourceTarget({ kind, id, case: owner }, search, t);
  return target.ok ? `${target.pathname}${target.search}` : null;
}

/**
 * The lineage of a candidate as the console can read it: its case and model, the candidate itself, the permits issued for
 * it and the release records that serve it. Every node is a link to its screen when the id has the shape of one. A
 * permit is drawn before the release that names it; a release that names no listed permit hangs from the candidate.
 * What the read model does not hold (data, split, evaluation) is NOT drawn.
 */
export function CandidateLineage({ data }: { data: Candidate }) {
  const t = useT();
  const { search } = useLocation();
  const item = data.item;
  const nodes: LineageNode[] = [];
  const edges: LineageEdge[] = [];
  if (item.case !== null && item.case !== undefined) {
    nodes.push({ id: "case", label: t("charts.lineage.node.case"), kind: "case", ref: item.case, to: addressOf(t, "case", item.case, search) });
  }
  if (item.model_id !== null && item.model_id !== undefined) {
    nodes.push({ id: "model", label: t("charts.lineage.node.model"), kind: "model", ref: item.model_id, to: addressOf(t, "model", item.model_id, search, item.case) });
    if (item.case !== null && item.case !== undefined) edges.push({ from: "case", to: "model" });
    edges.push({ from: "model", to: "candidate" });
  } else if (item.case !== null && item.case !== undefined) {
    edges.push({ from: "case", to: "candidate" });
  }
  // the status word of each node is the one the records give it (a permit that is revoked is not drawn as a live one)
  nodes.push({ id: "candidate", label: t("charts.lineage.node.candidate"), kind: "candidate", ref: item.candidate, status: t("charts.lineage.integrity", { value: item.integrity }) });
  const permits = (data.permits ?? []).slice(0, MAX_LINEAGE_RELEASES);
  const permitNodes = new Set<string>();
  for (const row of permits) {
    const id = row.dimensions.permit_id;
    if (id === null || id === undefined || permitNodes.has(id)) continue;
    permitNodes.add(id);
    const status = row.dimensions["status"];
    nodes.push({ id: `permit:${id}`, label: t("charts.lineage.node.permit"), kind: "permit", ref: id, to: addressOf(t, "permit", id, search), status: status === undefined || status === null || status === "" ? null : status });
    edges.push({ from: "candidate", to: `permit:${id}` });
  }
  const releases = (data.releases ?? []).slice(0, MAX_LINEAGE_RELEASES);
  const releaseNodes = new Set<string>();
  for (const row of releases) {
    const id = row.dimensions.release_id;
    if (id === null || id === undefined || releaseNodes.has(id)) continue;
    releaseNodes.add(id);
    const current = row.dimensions["current"];
    nodes.push({
      id: `release:${id}`,
      label: t("charts.lineage.node.release"),
      kind: "release",
      ref: id,
      to: addressOf(t, "release", id, search),
      status: current === "yes" ? t("charts.lineage.record_current") : current === "no" ? t("charts.lineage.record_not_current") : null,
    });
    const permit = row.dimensions.permit_id;
    edges.push({ from: permit !== null && permit !== undefined && permitNodes.has(permit) ? `permit:${permit}` : "candidate", to: `release:${id}` });
  }
  const cut = (data.permits ?? []).length > permits.length || (data.releases ?? []).length > releases.length || data.permits_more || data.releases_more;
  return (
    <div data-placed="candidate-lineage">
      <LineageGraph
        title={t("charts.lineage.title")}
        term="concept.chart_lineage"
        level={3}
        nodes={nodes}
        edges={edges}
        emptyText={t("charts.lineage.empty")}
      />
      {data.permits === null || data.releases === null ? (
        <p className="notice notice-unreadable" role="note" data-unreadable="true">
          {t(data.permits === null && data.releases === null ? "charts.lineage.unreadable.both" : data.permits === null ? "charts.lineage.unreadable.permits" : "charts.lineage.unreadable.releases")}
        </p>
      ) : null}
      {cut ? (
        <p className="hint" data-chart-cap="true">
          {t("charts.lineage.cap", { max: MAX_LINEAGE_RELEASES })}
        </p>
      ) : null}
    </div>
  );
}
