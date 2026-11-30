import type { ActivityRecent } from "../api/client";
import { useActivityRecent } from "../api/queries";
import { ErrorPanel } from "../components/ErrorPanel";
import { Fact } from "../components/Fact";
import { FreshnessBar } from "../components/FreshnessBar";
import { Heading } from "../components/Heading";
import { MeasureValue } from "../components/MeasureValue";
import { SourcesPanel } from "../components/SourcesPanel";
import { useT, type MessageKey } from "../i18n";

/** Which store a hint is about: a mark of the page, not text. */
const RECENT_STORES = { quick: "quick", tracking: "tracking" } as const;

/** Why a count of a store is missing or zero, in words; nothing for a store that was read. */
function StoreHint({ of, store, missing, notRead }: { of: string; store: ActivityRecent["quick_store"]; missing: MessageKey; notRead: MessageKey }) {
  const t = useT();
  if (store === "present") return null;
  return (
    <p className={store === "missing" ? "hint" : "notice notice-unreadable"} role="note" data-recent-store={of} data-store={store}>
      {t(store === "missing" ? missing : notRead)}
    </p>
  );
}

/**
 * The Overview's recent quick runs and MLflow experiments (Y37): read apart from the rest of the Overview, so a
 * failure hides only these two.
 */
export function RecentActivity() {
  const t = useT();
  const query = useActivityRecent();
  const data = query.data;
  return (
    <section aria-labelledby="overview-activity" className="panel" data-panel="overview-activity">
      <Heading level={3} id="overview-activity" term="concept.activity_recent">
        {t("views.activity.recent.title")}
      </Heading>
      {query.isPending ? <p role="status">{t("views.activity.recent.loading")}</p> : null}
      {query.isError && data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
      {data === undefined ? null : (
        <>
          <FreshnessBar query={query} data={data} />
          <dl className="facts">
            <Fact label={t("views.activity.recent.quick")} term="metric.recent_quick_run_count">
              <MeasureValue measure={data.recent_quick} />
            </Fact>
            <Fact label={t("views.activity.recent.experiments")} term="metric.mlflow_experiment_count">
              <MeasureValue measure={data.tracking_experiments} />
            </Fact>
          </dl>
          <StoreHint of={RECENT_STORES.quick} store={data.quick_store} missing="views.activity.recent.quick_missing" notRead="views.activity.recent.quick_not_read" />
          <StoreHint of={RECENT_STORES.tracking} store={data.tracking_store} missing="views.activity.recent.tracking_missing" notRead="views.activity.recent.tracking_not_read" />
          <p className="hint">{t("views.activity.recent.hint")}</p>
          <SourcesPanel sources={data.sources} />
        </>
      )}
    </section>
  );
}
