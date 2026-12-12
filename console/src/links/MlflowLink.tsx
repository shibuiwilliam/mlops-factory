import { useTrackingServer } from "../api/queries";
import { ExternalLink } from "../components/ExternalLink";
import { useT } from "../i18n/I18nProvider";
import type { MessageKey } from "../i18n";
import { mlflowPath, type MlflowTarget } from "./external";

/** The name of the tool for tests and the stylesheet (not shown). */
const TOOL = "mlflow";

const LABELS: Readonly<Record<MlflowTarget["kind"], MessageKey>> = {
  home: "components.mlflow.link.home",
  experiment: "components.mlflow.link.experiment",
  run: "components.mlflow.link.run",
  model_version: "components.mlflow.link.model_version",
};

const WHY: Readonly<Record<"stopped" | "stale" | "unreadable" | "unverified", MessageKey>> = {
  unverified: "components.mlflow.server.unverified",
  stopped: "components.mlflow.server.stopped",
  stale: "components.mlflow.server.stale",
  unreadable: "components.mlflow.server.unreadable",
};

/** What the console knows of the MLflow server: where it is (a loopback base, only when its recorded process is alive) or why there is no link. */
export type MlflowServer =
  | { readonly status: "loading" }
  | { readonly status: "failed" }
  | { readonly status: "down"; readonly why: MessageKey }
  | { readonly status: "up"; readonly base: string };

export function useMlflowServer(): MlflowServer {
  const query = useTrackingServer();
  const data = query.data;
  // a read that fails now is no proof of what an older answer said: the link goes, a server that stopped does not outlive it
  if (query.isError) return { status: "failed" };
  if (data === undefined) return { status: "loading" };
  if (data.server === "running" && data.base_url !== null && data.base_url !== undefined) return { status: "up", base: data.base_url };
  return { status: "down", why: WHY[data.server === "running" ? "unreadable" : data.server] };
}

/**
 * A link to one MLflow screen (experiment, run, model version) from ids the console read. No link is offered, with the
 * reason in words, when the server is not running, its record cannot be read, or an id is not of the shape of its kind
 * (a marker, for one). `compact` is for a table row: it shows the link only when there is one (nothing otherwise), because
 * the reason is said once on the screen by `MlflowLinks`.
 */
export function MlflowLink({ link, compact = false }: { link: MlflowTarget; compact?: boolean }) {
  const t = useT();
  const server = useMlflowServer();
  const path = mlflowPath(link);
  if (path === null) return null;
  if (server.status === "up") {
    return (
      <ExternalLink base={server.base} path={path} tool={TOOL} title={t("components.mlflow.link.title")}>
        {t(LABELS[link.kind])}
      </ExternalLink>
    );
  }
  if (compact) return null;
  const reason = server.status === "loading" ? "components.mlflow.loading" : server.status === "failed" ? "components.mlflow.read_failed" : server.why;
  return (
    <span className="hint" data-external-link="none" data-mlflow-server={server.status}>
      {t(reason)}
    </span>
  );
}

/**
 * The MLflow links of a screen as one line: each link, the reason when none is offered, and the note that the MLflow UI
 * is a separate tool that can change records (this console only reads).
 */
export function MlflowLinks({ links }: { links: readonly MlflowTarget[] }) {
  const t = useT();
  const server = useMlflowServer();
  const usable = links.filter((link) => mlflowPath(link) !== null);
  if (usable.length === 0) return null;
  return (
    <div className="hint" role="group" aria-label={t("components.mlflow.links_aria")} data-mlflow-links="true">
      {server.status === "up" ? (
        <ul className="inline-list">
          {usable.map((link, index) => (
            <li key={`${link.kind}-${String(index)}`}>
              <MlflowLink link={link} />
            </li>
          ))}
        </ul>
      ) : (
        <MlflowLink link={usable[0] as MlflowTarget} />
      )}
      <p className="hint" data-mlflow-write-note="true">
        {t("components.mlflow.write_note")}
      </p>
    </div>
  );
}
