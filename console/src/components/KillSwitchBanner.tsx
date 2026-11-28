import { useEffect, useRef, useState } from "react";
import { isApiError } from "../api/errors";
import { usePollingConfig } from "../api/polling";
import { useKillSwitch } from "../api/queries";
import { formatDateTime } from "../format";
import { useT } from "../i18n/I18nProvider";
import type { Translate } from "../i18n/translate";
import { ErrorPanel } from "./ErrorPanel";
import { KillSwitchScope } from "../scope/NotProjectScoped";
import { InfoChip } from "./InfoChip";
import { MeasureValue } from "./MeasureValue";
import { measuredWord } from "./measure";

function clock(ms: number, t: Translate): string {
  return formatDateTime(ms / 1000, { t });
}

/** The current time, refreshed on a short period (null until the first tick). */
function useNow(periodMs: number): number | null {
  const [now, setNow] = useState<number | null>(null);
  useEffect(() => {
    const id = setInterval(() => {
      setNow(Date.now());
    }, periodMs);
    return () => {
      clearInterval(id);
    };
  }, [periodMs]);
  return now;
}

/** True from the moment the tab becomes visible again until a newer answer arrives. */
function useResumed(dataUpdatedAt: number): boolean {
  const latest = useRef(dataUpdatedAt);
  const [resumedFrom, setResumedFrom] = useState<number | null>(null);
  useEffect(() => {
    latest.current = dataUpdatedAt;
  }, [dataUpdatedAt]);
  useEffect(() => {
    const onChange = () => {
      if (document.visibilityState === "visible") setResumedFrom(latest.current);
    };
    document.addEventListener("visibilitychange", onChange);
    return () => {
      document.removeEventListener("visibilitychange", onChange);
    };
  }, []);
  return resumedFrom !== null && resumedFrom === dataUpdatedAt;
}

/**
 * The kill switch, on every page (also on the error screen that replaces the layout), read live from
 * `/api/kill-switch` (every 2 s while the tab is visible). It is the one `aria-live` status region of the
 * screens, so a change is announced.
 *
 * It never shows a state as current that it cannot vouch for. The headline names the state AND its age:
 * "Kill switch: clear as of 07:30:00 UTC (STALE, refreshing)" when the answer is older than two poll
 * periods, when the tab just became visible and a refresh is in flight, or when the last refresh failed.
 * `set` is always shown prominently, stale or not. Before the first answer, after a failure to read, or
 * when the state is not measured it says "unknown" (never "clear"); an answer with unreadable details
 * still shows the state it could read, with a note.
 */
export function KillSwitchBanner() {
  const t = useT();
  const query = useKillSwitch();
  const { killSwitchMs } = usePollingConfig();
  const now = useNow(Math.min(1_000, killSwitchMs));
  const resumed = useResumed(query.dataUpdatedAt);
  const read = query.data;
  const word = read === undefined ? null : measuredWord(read.kill_switch);
  const state = word === "set" ? "set" : word === "clear" ? "clear" : "unknown";
  const age = now === null ? 0 : Math.max(0, now - query.dataUpdatedAt);
  const failed = query.isError && read !== undefined;
  const stale = read !== undefined && (failed || age > 2 * killSwitchMs || (resumed && query.isFetching));
  const why = failed
    ? t("components.kill.why_failed")
    : query.isFetching
      ? t("components.kill.why_refreshing")
      : t("components.kill.why_no_newer");
  const name = state === "set" ? t("components.kill.set") : state === "clear" ? t("components.kill.clear") : t("components.kill.unknown");
  const classes = stale ? `killswitch killswitch-${state} killswitch-stale` : `killswitch killswitch-${state}`;
  // the chip is beside the live region, not in it: a change of the switch is announced without the button's name
  return (
    <div className="killswitch-row">
      <section
        className={classes}
        aria-label={t("components.kill.aria")}
        role="status"
        aria-live="polite"
        aria-atomic="true"
        data-kill-switch={read === undefined ? "unread" : state}
        data-stale={stale ? "true" : "false"}
      >
        {read === undefined ? (
          query.isError ? (
            <>
              <strong>{t("components.kill.unread")}</strong>
              <ErrorPanel
                error={query.error}
                onRetry={() => {
                  void query.refetch();
                }}
              />
            </>
          ) : (
            <strong>{t("components.kill.reading")}</strong>
          )
        ) : (
          <>
            <strong>
              {t("components.kill.headline", {
                name,
                stale: stale ? t("components.kill.stale_suffix", { time: clock(query.dataUpdatedAt, t), why }) : "",
              })}
            </strong>{" "}
            <MeasureValue measure={read.kill_switch} chips={false} />
            {state === "set" && read.full !== null ? (
              <>
                {" "}
                {t("components.kill.set_by")} <MeasureValue measure={read.full.set_by} chips={false} /> {t("components.kill.since")}{" "}
                <MeasureValue measure={read.full.since} chips={false} />
              </>
            ) : null}
            {read.full === null ? (
              <span className="notice notice-warn" data-details-unreadable="true">
                {" "}
                {t("components.kill.details_unreadable")}
              </span>
            ) : null}
            {failed ? (
              <span className="notice notice-stale">
                {" "}
                {t("components.kill.refresh_failed", {
                  kind: isApiError(query.error) ? query.error.kind : t("components.kill.failure_word"),
                })}
              </span>
            ) : null}
          </>
        )}
      </section>
      <span className="killswitch-chip">
        <InfoChip term="concept.kill_switch" />
      </span>
      <KillSwitchScope />
    </div>
  );
}
