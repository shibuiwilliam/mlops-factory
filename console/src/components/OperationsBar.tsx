import type { UseQueryResult } from "@tanstack/react-query";
import type { ReactNode } from "react";
import type { Me } from "../api/client";
import { isApiError } from "../api/errors";
import { useT } from "../i18n/I18nProvider";
import type { MessageKey, Translate } from "../i18n/translate";
import { InfoChip } from "./InfoChip";

type Reason = NonNullable<Me["reason"]>;

const TONE_CLASS = {
  warn: "notice notice-warn operations-bar",
  info: "notice notice-info operations-bar operations-bar-readonly",
} as const;

/** What each reason code of `GET /api/me` means for the person (the console sends a code, never a sentence). */
const REASON_KEYS: Readonly<Record<Reason, MessageKey>> = {
  no_actor_registered: "components.ops.reason.no_actor_registered",
  no_human_actor: "components.ops.reason.no_human_actor",
  several_human_actors: "components.ops.reason.several_human_actors",
  subject_changed: "components.ops.reason.subject_changed",
  registry_unavailable: "components.ops.reason.registry_unavailable",
};

export function reasonText(reason: Reason | null, t: Translate): string {
  return t(reason === null ? "components.ops.reason.none" : REASON_KEYS[reason]);
}

/** The commands that fix a read-only start, as the console lists them (text only, never run from here). */
export function Remedies({ remedies }: { remedies: Me["remedies"] }) {
  const t = useT();
  if (remedies.length === 0) return null;
  return (
    <>
      {" "}
      {t("components.ops.to_fix")}{" "}
      {remedies.map((remedy, index) => (
        <span key={remedy}>
          {index === 0 ? "" : t("components.ops.or")}
          <code>{remedy}</code>
        </span>
      ))}
      {t("components.ops.end")}
    </>
  );
}

/** Why the operations are disabled, in words, with the commands that fix it. */
export function DisabledReason({ me }: { me: Me }) {
  const t = useT();
  return (
    <>
      {t("components.ops.disabled", { reason: reasonText(me.reason, t) })}
      <Remedies remedies={me.remedies} />
    </>
  );
}

/**
 * The bar that is on every page (it has no close button and no way to hide it): it says, in the console's own words,
 * that the operations are OPEN. There is no login: whoever can reach this port can stop the system, resume it,
 * cancel a job or a workflow and record a review decision, as the actor the console resolved when it started. The
 * bar says that actor's name and role, and when the console chose it by itself (the one registered human actor)
 * says so and how to pin it. Nothing here calls the operations safe or secured: they are not, they are open.
 *
 * When no actor was resolved the bar says the console is read-only and why. While the answer is unknown (not read
 * yet, or the read failed) the bar says that too, and the controls stay disabled.
 */
export function OperationsBar({ me }: { me: UseQueryResult<Me> }) {
  const t = useT();
  const data = me.data;
  const status = (state: "open" | "disabled" | "unknown", tone: "warn" | "info", children: ReactNode) => (
    <section
      aria-label={t("components.ops.aria")}
      className={TONE_CLASS[tone]}
      data-testid="operations-bar"
      data-operations={state}
    >
      {children} <InfoChip term="concept.operations_bar" />
    </section>
  );
  if (data === undefined) {
    return status(
      "unknown",
      "warn",
      me.isError
        ? t("components.ops.unreadable", { failure: failureText(me.error, t) })
        : t("components.ops.checking"),
    );
  }
  const refresh = me.isError ? (
    <span data-testid="me-refresh-warning">
      {" "}
      {t("components.ops.refresh_failed", { failure: failureText(me.error, t) })}{" "}
      <button
        type="button"
        onClick={() => {
          void me.refetch();
        }}
      >
        {t("components.ops.retry")}
      </button>
    </span>
  ) : null;
  if (data.can_operate) {
    return status(
      "open",
      "warn",
      <>
        <strong>
          {t("components.ops.open", { actor: data.actor_id ?? "", role: data.role ?? "" })}
        </strong>
        {data.auto_selected ? (
          <>
            {" "}
            {t("components.ops.auto_selected")}{" "}
            {/* i18n-allow: the --as flag of the CLI command */}
            <code>--as</code> {t("components.ops.pins")}{" "}
            <code>factory console serve --as {data.actor_id}</code>.
          </>
        ) : null}
        {refresh}
      </>,
    );
  }
  return status(
    "disabled",
    "info",
    <>
      <strong>{t("components.ops.read_only")}</strong> <DisabledReason me={data} />
      {refresh}
    </>,
  );
}

function failureText(error: unknown, t: Translate): string {
  return isApiError(error) && error.status !== null
    ? t("components.ops.failure_http", { status: String(error.status) })
    : t("components.ops.failure_no_answer");
}
