import { useState } from "react";
import type { ActivityNow } from "../api/client";
import { usePollingConfig } from "../api/polling";
import { useActivityNow } from "../api/queries";
import { Time, formatNumber } from "../format";
import { useT } from "../i18n/I18nProvider";
import type { MessageKey } from "../i18n/translate";
import { ResourceLink } from "../links/ResourceLink";
import { ErrorPanel } from "./ErrorPanel";
import { MeasureValue } from "./MeasureValue";
import { measuredNumber } from "./measure";

type Item = ActivityNow["running"][number];
type Store = ActivityNow["stores"][number];
type Kind = Item["kind"];
type State = Item["run_state"];
type Problem = NonNullable<Store["problem"]>;

const KINDS: Readonly<Record<Kind, MessageKey>> = {
  quick: "components.activity_now.kind.quick",
  pipeline: "components.activity_now.kind.pipeline",
  loop: "components.activity_now.kind.loop",
  batch: "components.activity_now.kind.batch",
  async_job: "components.activity_now.kind.async_job",
  job: "components.activity_now.kind.job",
  acceptance: "components.activity_now.kind.acceptance",
  release_operation: "components.activity_now.kind.release_operation",
};
const STATES: Readonly<Record<State, MessageKey>> = {
  running: "components.activity_now.state.running",
  queued: "components.activity_now.state.queued",
  observing: "components.activity_now.state.observing",
  proposing: "components.activity_now.state.proposing",
  checking: "components.activity_now.state.checking",
  comparing: "components.activity_now.state.comparing",
  started: "components.activity_now.state.started",
  green_ready: "components.activity_now.state.green_ready",
  checked: "components.activity_now.state.checked",
  shadowed: "components.activity_now.state.shadowed",
  admitted: "components.activity_now.state.admitted",
  switching: "components.activity_now.state.switching",
  routed: "components.activity_now.state.routed",
  recorded: "components.activity_now.state.recorded",
  succeeded: "components.activity_now.state.succeeded",
  completed: "components.activity_now.state.completed",
  frozen: "components.activity_now.state.frozen",
  kept: "components.activity_now.state.kept",
  failed: "components.activity_now.state.failed",
  tolerance_exceeded: "components.activity_now.state.tolerance_exceeded",
  refused: "components.activity_now.state.refused",
  halted: "components.activity_now.state.halted",
  aborted: "components.activity_now.state.aborted",
  rolled_back: "components.activity_now.state.rolled_back",
  lost: "components.activity_now.state.lost",
  unknown: "components.activity_now.state.unknown",
};
const STORES: Readonly<Record<Store["store"], MessageKey>> = {
  present: "components.activity_now.store.present",
  missing: "components.activity_now.store.missing",
  refused: "components.activity_now.store.refused",
  unreadable: "components.activity_now.store.unreadable",
};
const PROBLEMS: Readonly<Record<Problem, MessageKey>> = {
  symlink_in_path: "components.activity_now.problem.symlink_in_path",
  not_a_directory: "components.activity_now.problem.not_a_directory",
  not_a_file: "components.activity_now.problem.not_a_file",
  linked_file: "components.activity_now.problem.linked_file",
  unreadable: "components.activity_now.problem.unreadable",
  not_a_database: "components.activity_now.problem.not_a_database",
  missing_column: "components.activity_now.problem.missing_column",
  missing_table: "components.activity_now.problem.missing_table",
  locked: "components.activity_now.problem.locked",
  needs_recovery: "components.activity_now.problem.needs_recovery",
  changed_during_read: "components.activity_now.problem.changed_during_read",
};

/** One run as the records say it. Its resource opens through `ResourceLink`; a kind with no detail screen is the id as text. */
function PaneItem({ item }: { item: Item }) {
  const t = useT();
  return (
    <li data-pane-item="true" data-phase={item.phase} data-kind={item.kind} data-activity-state={item.run_state} data-resource-kind={item.resource_kind ?? "none"}>
      <strong>{t(KINDS[item.kind])}</strong> · {t(STATES[item.run_state])} ·{" "}
      {item.resource_kind === null || item.resource_kind === undefined ? (
        <span data-no-detail="true">
          <code data-i18n-skip="true">{item.resource_id}</code> <span className="hint">{t("components.activity_now.item.no_detail")}</span>
        </span>
      ) : (
        <ResourceLink kind={item.resource_kind} id={item.resource_id} />
      )}
      {item.case === null || item.case === undefined ? null : (
        <>
          {" "}
          · <ResourceLink kind="case" id={item.case} />
        </>
      )}{" "}
      · {t("components.activity_now.item.started")} <Time value={item.started_at} />
      {item.phase === "running" ? null : (
        <>
          {" "}
          · {t("components.activity_now.item.ended")} <Time value={item.ended_at} />
        </>
      )}
    </li>
  );
}

/** How many running items the backend lists at most (`RUNNING_SHOWN` of `activity_now.py`); more are counted, not listed. */
const RUNNING_SHOWN = 20;

function Items({ items, label }: { items: readonly Item[]; label: string }) {
  return (
    <ul aria-label={label} className="activity-pane-items">
      {items.map((item, index) => (
        <PaneItem key={`${item.kind}-${item.resource_id}-${item.phase}-${item.started_at ?? ""}-${String(index)}`} item={item} />
      ))}
    </ul>
  );
}

/** One of the two final results: the item, or why there is none (never "none exists" when the read was not complete). */
function Latest({ item, which, complete }: { item: Item | null | undefined; which: "failure" | "completion"; complete: boolean }) {
  const t = useT();
  const title = t(which === "failure" ? "components.activity_now.latest.failure" : "components.activity_now.latest.completion");
  return (
    <div data-latest={which} data-found={item === null || item === undefined ? "no" : "yes"}>
      <p>
        <strong>{title}</strong>
      </p>
      {item === null || item === undefined ? (
        <p className="hint" data-complete={complete ? "true" : "false"}>
          {complete
            ? t(which === "failure" ? "components.activity_now.latest.none_failure" : "components.activity_now.latest.none_completion")
            : t("components.activity_now.latest.not_found")}
        </p>
      ) : (
        <Items items={[item]} label={title} />
      )}
    </div>
  );
}

/** The sources that were not read completely: one line per source, saying what was not read (never a count of 0 for it). */
function SourceProblems({ stores }: { stores: readonly Store[] }) {
  const t = useT();
  const lines: { key: string; text: string }[] = [];
  for (const s of stores) {
    const source = t(KINDS[s.origin]);
    if (s.store === "refused" || s.store === "unreadable") {
      const state = t(STORES[s.store]);
      lines.push({
        key: `${s.origin}-unread`,
        text:
          s.problem === null || s.problem === undefined
            ? t("components.activity_now.source.unread", { source, state })
            : t("components.activity_now.source.unread_why", { source, state, problem: t(PROBLEMS[s.problem]) }),
      });
      continue;
    }
    if (s.cut === true) lines.push({ key: `${s.origin}-cut`, text: t("components.activity_now.source.cut", { source, bound: s.read_bound }) });
    if (s.final_cut === true) lines.push({ key: `${s.origin}-final`, text: t("components.activity_now.source.final_cut", { source }) });
    if ((s.unreadable_count ?? 0) > 0) lines.push({ key: `${s.origin}-rows`, text: t("components.activity_now.source.unreadable_rows", { source, count: s.unreadable_count ?? 0 }) });
  }
  if (lines.length === 0) return null;
  return (
    <div data-pane-sources="true">
      <p>
        <strong>{t("components.activity_now.sources.title")}</strong>
      </p>
      <ul>
        {lines.map((line) => (
          <li key={line.key} data-source-problem="true">
            {line.text}
          </li>
        ))}
      </ul>
    </div>
  );
}

/** True when any source was not read completely or any row could not be used: what the pane says is then not the whole picture. */
function isPartial(data: ActivityNow): boolean {
  return (
    !data.results_complete ||
    data.stores.some((s) => s.store === "refused" || s.store === "unreadable" || s.cut === true || s.final_cut === true || (s.unreadable_count ?? 0) > 0)
  );
}

/** The one line that says what is running, with the figure only when it is measured (else the reason, and how many are listed). */
function Headline({ data }: { data: ActivityNow }) {
  const t = useT();
  const listed = data.running.length;
  if (data.activity === "running") {
    return (
      <>
        {t("components.activity_now.headline.running")} <MeasureValue measure={data.running_count} />
        {measuredNumber(data.running_count) === null ? <> · {t("components.activity_now.headline.running_listed", { listed })}</> : null}
      </>
    );
  }
  if (data.activity === "idle") return <>{t(isPartial(data) ? "components.activity_now.headline.idle_partial" : "components.activity_now.headline.idle")}</>;
  return <>{listed > 0 ? t("components.activity_now.headline.unknown_some", { listed }) : t("components.activity_now.headline.unknown")}</>;
}

/** Said when the list is cut to what the backend lists: how many of how many (when the total is measured). */
function RunningShown({ data }: { data: ActivityNow }) {
  const t = useT();
  const total = measuredNumber(data.running_count);
  const shown = data.running.length;
  if (total !== null && total <= shown) return null;
  return (
    <p className="hint" data-pane-shown="true">
      {total === null ? t("components.activity_now.running.shown_cut", { shown }) : t("components.activity_now.running.shown", { shown, total })}
    </p>
  );
}

/**
 * What is running now, under the header of every screen (Y40, ADR-0085 decision 2). It shows the running items, or when
 * there are none the latest failure and the latest completion, each with a link to its resource's screen, and it says in
 * words that this is read from records (not a live look at processes) and how often it is read again.
 *
 * It never says more than the answer does: `stale` items are listed apart and never counted as running; an `unknown`
 * activity is said as unknown (never "nothing"); a latest result that was not found says "not found in what was read"
 * when the read was not complete; a source that could not be read or was cut is named. The open or closed state of the
 * details is held in memory only (it is not stored in the browser) and the headline stays visible when it is closed.
 * It is not filtered by the Project, and it starts and changes nothing.
 */
export function ActivityPane() {
  const t = useT();
  const query = useActivityNow();
  const { defaultMs } = usePollingConfig();
  const [open, setOpen] = useState(true);
  const data = query.data;
  const seconds = formatNumber(defaultMs / 1000);
  const state = data === undefined ? (query.isError ? "unread" : "reading") : data.activity;
  return (
    <section className="notice notice-info activity-pane" aria-label={t("components.activity_now.aria")} data-activity-pane="true" data-activity={state}>
      <p className="activity-pane-head">
        <strong>{t("components.activity_now.title")}</strong>
        {" · "}
        {data === undefined ? (
          <span data-pane-headline="true">{t(query.isError ? "components.activity_now.unread" : "components.activity_now.reading")}</span>
        ) : (
          <span data-pane-headline="true">
            <Headline data={data} />
          </span>
        )}{" "}
        <button
          type="button"
          aria-expanded={open}
          onClick={() => {
            setOpen((value) => !value);
          }}
        >
          {t(open ? "components.activity_now.toggle.hide" : "components.activity_now.toggle.show")}
        </button>
      </p>
      <p className="hint" data-pane-basis="true">
        {t("components.activity_now.basis")} {t("components.activity_now.refresh", { seconds })}
        {data === undefined ? null : (
          <>
            {" "}
            {t("components.activity_now.read_at")} <Time value={data.generated_at} />
          </>
        )}
      </p>
      {data !== undefined && isPartial(data) ? (
        <p className="notice notice-warn" role="note" data-pane-partial="true">
          {t("components.activity_now.partial")}
        </p>
      ) : null}
      {query.isError && data !== undefined ? (
        <p className="notice notice-stale" role="note" data-pane-stale-read="true">
          {t("components.activity_now.stale_read")}
        </p>
      ) : null}
      {query.isError && data === undefined ? (
        <ErrorPanel
          error={query.error}
          onRetry={() => {
            void query.refetch();
          }}
        />
      ) : null}
      {data === undefined || !open ? null : (
        <div data-pane-details="true" className="activity-pane-details" tabIndex={0} role="region" aria-label={t("components.activity_now.details.aria")}>
          {data.running.length > 0 ? <Items items={data.running} label={t("components.activity_now.running.title")} /> : null}
          {data.running.length >= RUNNING_SHOWN ? <RunningShown data={data} /> : null}
          {data.stale.length > 0 ? (
            <div data-pane-stale="true">
              <p>
                <strong>{t("components.activity_now.stale.title", { count: data.stale.length })}</strong>
              </p>
              <Items items={data.stale} label={t("components.activity_now.stale.title", { count: data.stale.length })} />
            </div>
          ) : null}
          {data.running.length === 0 ? (
            <>
              <Latest item={data.latest_failure} which="failure" complete={data.results_complete} />
              <Latest item={data.latest_completion} which="completion" complete={data.results_complete} />
            </>
          ) : null}
          <SourceProblems stores={data.stores} />
        </div>
      )}
    </section>
  );
}
