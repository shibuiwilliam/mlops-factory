import { InfoChip } from "../components/InfoChip";
import { useT } from "../i18n/I18nProvider";
import { useSelection } from "./useScope";

/**
 * Said where a thing is NOT limited by the selected Project, when one is selected: the kill switch (one flag for the
 * whole factory), and the targets of an operation that are named by an id (a job, a workflow, a review item), which can
 * belong to any project. `what` is the sentence for the selected project. Nothing is shown with no Project selected.
 * (An operation never reads the selection: this is only the words, so the person does not take it for a project's own.)
 */
export function NotProjectScoped({ what }: { what: (project: string) => string }) {
  const t = useT();
  const { project } = useSelection();
  if (project === undefined) return null;
  return (
    <p className="notice notice-info scope-note scope-global" role="note" data-scope-reach="true" data-project={project}>
      <strong>{t("scope.global_period")}</strong> {what(project)}
      <InfoChip term="concept.scope_global" />
    </p>
  );
}

/** The compact form for the banner that is on every page. */
export function KillSwitchScope() {
  const t = useT();
  const { project } = useSelection();
  if (project === undefined) return null;
  return (
    <p className="killswitch-scope" data-scope-reach="kill-switch" data-project={project}>
      {t("scope.kill_switch", { project })}
      <InfoChip term="concept.scope_global" />
    </p>
  );
}
