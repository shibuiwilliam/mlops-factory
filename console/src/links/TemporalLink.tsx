import { useTemporalServer } from "../api/queries";
import { ExternalLink } from "../components/ExternalLink";
import { useT } from "../i18n/I18nProvider";
import type { MessageKey } from "../i18n";
import { temporalPath, type TemporalTarget } from "./external";

/** The name of the tool for tests and the stylesheet (not shown). */
const TOOL = "temporal";
/** The Temporal UI keeps its place in the path itself (not after a `#`): see `temporalPath`. */
const ROUTING = "path";

const WHY: Readonly<Record<"stopped" | "stale" | "unreadable" | "unverified", MessageKey>> = {
  unverified: "components.temporal.server.unverified",
  stopped: "components.temporal.server.stopped",
  stale: "components.temporal.server.stale",
  unreadable: "components.temporal.server.unreadable",
};

/** What the console knows of the Temporal server: where its UI is (a loopback base, only when its recorded process is shown to be ours) or why there is no link. */
export type TemporalUi =
  | { readonly status: "loading" }
  | { readonly status: "failed" }
  | { readonly status: "down"; readonly why: MessageKey }
  | { readonly status: "up"; readonly base: string };

export function useTemporalUi(): TemporalUi {
  const query = useTemporalServer();
  const data = query.data;
  // a read that fails now is no proof of what an older answer said: the link goes, a server that stopped does not outlive it
  if (query.isError) return { status: "failed" };
  if (data === undefined) return { status: "loading" };
  if (data.server === "running" && data.base_url !== null && data.base_url !== undefined) return { status: "up", base: data.base_url };
  return { status: "down", why: WHY[data.server === "running" ? "unreadable" : data.server] };
}

/** The sentence that says why there is no link (the state of the one reading of where the UI is). */
export function reasonOf(server: TemporalUi): MessageKey {
  if (server.status === "loading") return "components.temporal.loading";
  if (server.status === "failed") return "components.temporal.read_failed";
  return server.status === "down" ? server.why : "components.temporal.read_failed";
}

/** Whether a workflow can be linked at all: its id (and its run id, when one is given) must be of the shape the factory makes. */
export function linkable(target: TemporalTarget): boolean {
  return temporalPath(target) !== null;
}

/**
 * A link to one workflow's page in the Temporal UI, from the workflow id (and run id) a record holds. Nothing is shown for an id
 * of another shape (a marker, for one). No link is offered, with the reason in words, when the server is not running, its
 * record cannot be read or its process cannot be shown to be this project's. `compact` is for a table row or a card of many:
 * it shows the link only when there is one, because the reason is said once on the screen by `TemporalNotes`.
 */
export function TemporalLink({ ids, compact = false }: { ids: TemporalTarget; compact?: boolean }) {
  const t = useT();
  const server = useTemporalUi();
  const path = temporalPath(ids);
  if (path === null) return null;
  if (server.status === "up") {
    const run = ids.run !== undefined && ids.run !== null;
    return (
      <ExternalLink base={server.base} path={path} tool={TOOL} routing={ROUTING} title={t("components.temporal.link.title")}>
        {t(run ? "components.temporal.link.run" : "components.temporal.link.workflow")}
      </ExternalLink>
    );
  }
  if (compact) return null;
  return (
    <span className="hint" data-external-link="none" data-temporal-link-server={server.status}>
      {t(reasonOf(server))}
    </span>
  );
}

/** The one sentence a screen with Temporal links says: the Temporal UI is a separate tool that asks nobody who they are and can terminate or delete workflows; this console only reads. */
export function TemporalWriteNote() {
  const t = useT();
  return (
    <p className="hint" data-temporal-write-note="true">
      {t("components.temporal.write_note")}
    </p>
  );
}

/**
 * What a screen with many Temporal links (a table, a list of proposals) says once: why there is no link when none is offered
 * (its rows show a link only when there is one), and the write note.
 */
export function TemporalNotes() {
  const t = useT();
  const server = useTemporalUi();
  return (
    <div className="hint" role="group" aria-label={t("components.temporal.links_aria")} data-temporal-links="true">
      {server.status === "up" ? null : (
        <p className="hint" data-external-link="none" data-temporal-link-server={server.status}>
          {t(reasonOf(server))}
        </p>
      )}
      <TemporalWriteNote />
    </div>
  );
}
