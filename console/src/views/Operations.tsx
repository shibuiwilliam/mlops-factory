import { NotProjectScoped } from "../scope/NotProjectScoped";
import { Fragment, useState, type ReactNode } from "react";
import { useMe } from "../api/me";
import { useApi } from "../api/context";
import { sayMsg } from "../api/errors";
import { HOLD_REASONS, PATTERNS, REJECT_REASONS, reasonProblem } from "../api/operations";
import { useKillSwitch, usePermits } from "../api/queries";
import { ActionPanel, type FieldSpec, type OperationOutcome, type Values } from "../components/ActionPanel";
import { LastOperation } from "../components/LastOperation";
import { ErrorPanel } from "../components/ErrorPanel";
import { Heading } from "../components/Heading";
import { NotChartedNote } from "../charts/placed/common";
import { DisabledReason } from "../components/OperationsBar";
import { PagedRowsPanel } from "../components/PagedRowsPanel";
import { measuredWord } from "../components/measure";
import { usePageState } from "../components/usePage";
import { useT, type MessageKey, type Translate } from "../i18n";

function reasonField(t: Translate): FieldSpec {
  return {
    name: "reason",
    label: t("views.operations.reason.label"),
    term: "field.reason_text",
    kind: "text",
    maxLength: 200,
    check: (value) => {
      const problem = reasonProblem(value);
      return problem === null ? null : sayMsg(problem, t);
    },
    hint: t("views.operations.reason.hint"),
  };
}

function reasonCodeProblem(t: Translate, value: string, values: Values): string | null {
  const allowed: readonly string[] = values.action === "hold" ? HOLD_REASONS : REJECT_REASONS;
  return allowed.includes(value)
    ? null
    : t("views.operations.reason_code.problem", {
        action: values.action ?? "hold",
        allowed: allowed.join(", ").replaceAll("_", " "),
      });
}

/** What a person typed (the reason of an operation): a value, not console text. */
function Quote({ children }: { children: ReactNode }) {
  return (
    <q className="quoted" data-i18n-skip>
      {children}
    </q>
  );
}

/** The name of this screen in the table of screens that have no chart. */
const SCREEN = "Operations";

const SLOT = "\u0001";

/**
 * A message with values that are elements (an id in `<code>`, a name in `<strong>`): the message names each as
 * `{name}`, so the order of the words is the language's own, and the element is put where the name stood.
 */
function rich(t: Translate, key: MessageKey, nodes: Readonly<Record<string, ReactNode>>): ReactNode {
  const params = Object.fromEntries(Object.keys(nodes).map((name) => [name, `${SLOT}${name}${SLOT}`]));
  const text = (t as (key: MessageKey, params: Record<string, string>) => string)(key, params);
  return text.split(SLOT).map((part, i) => (i % 2 === 0 ? part : <Fragment key={i}>{nodes[part]}</Fragment>));
}

/** The command a permit is issued with: a command, shown as it is typed in either language. */
const PERMIT_COMMAND = "factory permit ...";

/**
 * Operations (Y06; open since Y20/Y22, ADR-0073): stop and resume the kill switch, cancel a job or a workflow, hold
 * or reject a review item. There is no login: when the console resolved an operating actor (`GET /api/me`,
 * `can_operate`) every control is enabled and runs as that actor, and the bar on every page says so. Every operation
 * is confirm-then-act (see `ActionPanel`): the impact is shown and nothing is sent before the confirm button. The
 * console decides nothing here: its policy check and audit row follow, and a refusal is shown as what it is. When it
 * resolved nobody, every control is shown disabled with the reason and the commands that fix it. Release permits are
 * shown (read-only); issuing and revoking one is done with `factory permit` or on the :8200 review screen.
 */
export function Operations() {
  const t = useT();
  const REASON = reasonField(t);
  const api = useApi();
  const me = useMe();
  // the outcome of the last operation: kept here, because the panel that sent it can be replaced (Stop <-> Resume)
  const [last, setLast] = useState<OperationOutcome | null>(null);
  const kill = useKillSwitch();
  const pmPage = usePageState("pm_");
  const permits = usePermits({ limit: pmPage.limit, offset: pmPage.offset });
  const switchWord = kill.data === undefined ? null : measuredWord(kill.data.kill_switch);
  const profile = me.data;
  const runsAs = profile?.can_operate === true ? `${profile.actor_id ?? ""} (${profile.role ?? ""})` : undefined;
  // controls are enabled only when the console says it can operate; until it says so (not read yet, or the read
  // failed) and when it says it cannot, they are shown disabled with the reason. It is not an authorization.
  const lockedReason: ReactNode | undefined =
    profile === undefined
      ? me.isError
        ? t("views.operations.locked.read_failed")
        : t("views.operations.locked.pending")
      : profile.can_operate
        ? undefined
        : <DisabledReason me={profile} />;
  return (
    <section aria-labelledby="operations-title">
      <Heading level={2} id="operations-title" term="screen.operations">
        {t("views.operations.title")}
      </Heading>
      <p className="hint">
        {runsAs !== undefined ? t("views.operations.open") : t("views.operations.not_available")} {t("views.operations.each_one")}
      </p>
      <NotChartedNote of={SCREEN} />
      {me.isPending ? <p role="status">{t("views.operations.checking")}</p> : null}
      {me.isError && profile === undefined ? (
        <ErrorPanel
          error={me.error}
          onRetry={() => {
            void me.refetch();
          }}
        />
      ) : null}
      {profile?.can_operate === false ? (
        <p className="notice notice-info" role="note" data-read-only="true">
          <DisabledReason me={profile} />
        </p>
      ) : null}
      {last === null ? null : (
        <LastOperation
          outcome={last}
          onDismiss={() => {
            setLast(null);
          }}
        />
      )}
      <section aria-labelledby="ops-kill-title" className="panel" data-group="kill-switch">
        <Heading level={3} id="ops-kill-title" term="concept.kill_switch">
          {t("views.operations.kill.heading")}
        </Heading>
        <NotProjectScoped what={(p) => t("views.operations.kill.scope", { project: p })} />
        <p data-kill-state={switchWord ?? "unknown"}>
          {switchWord === "set"
            ? t("views.operations.kill.set")
            : switchWord === "clear"
              ? t("views.operations.kill.clear")
              : t("views.operations.kill.unknown")}
        </p>
        {switchWord === "set" ? (
          <ActionPanel
            key="ops-resume"
            id="ops-resume"
            lockedReason={lockedReason}
            runsAs={runsAs}
            onOutcome={setLast}
            title={t("views.operations.resume.title")}
            term="operation.resume"
            tag="resume"
            intro={t("views.operations.resume.intro")}
            fields={[REASON]}
            impact={(v) => (
              <>
                <NotProjectScoped what={(p) => t("views.operations.resume.scope", { project: p })} />
                <p>
                  {t("views.operations.resume.impact")} {t("views.operations.reason.is")} <Quote>{v.reason}</Quote>
                </p>
              </>
            )}
            actionLabel={t("views.operations.resume.action")}
            execute={(v, requestId) => api.resumeKillSwitch({ request_id: requestId, reason: (v.reason ?? "").trim() })}
          />
        ) : (
          <ActionPanel
            key="ops-stop"
            id="ops-stop"
            lockedReason={lockedReason}
            runsAs={runsAs}
            onOutcome={setLast}
            title={t("views.operations.stop.title")}
            term="operation.stop"
            tag="stop"
            intro={t("views.operations.stop.intro")}
            fields={[REASON]}
            impact={(v) => (
              <>
                <NotProjectScoped what={(p) => t("views.operations.stop.scope", { project: p })} />
                <p>{t("views.operations.stop.impact")}</p>
                <p>
                  {t("views.operations.reason.is")} <Quote>{v.reason}</Quote>
                </p>
              </>
            )}
            actionLabel={t("views.operations.stop.action")}
            execute={(v, requestId) => api.stopKillSwitch({ request_id: requestId, reason: (v.reason ?? "").trim() })}
          />
        )}
      </section>

      <section aria-labelledby="ops-cancel-title" className="panel" data-group="cancel">
        <Heading level={3} id="ops-cancel-title" term="concept.cancel">
          {t("views.operations.cancel.heading")}
        </Heading>
        <NotProjectScoped what={(p) => t("views.operations.cancel.scope", { project: p })} />
        <ActionPanel
          id="ops-cancel-job"
          lockedReason={lockedReason}
          runsAs={runsAs}
            onOutcome={setLast}
          title={t("views.operations.cancel_job.title")}
          term="operation.cancel_job"
          tag="job"
          intro={t("views.operations.cancel_job.intro")}
          fields={[
            {
              name: "job_id",
              label: t("views.operations.cancel_job.id_label"),
              term: "field.job_id",
              kind: "text",
              pattern: PATTERNS.jobId,
              hint: t("views.operations.cancel_job.id_hint"),
              maxLength: 40,
            },
            REASON,
          ]}
          impact={(v) => (
            <>
              <NotProjectScoped what={(p) => t("views.operations.cancel_job.scope", { project: p })} />
              <p>{rich(t, "views.operations.cancel_job.impact", { job: <code>{v.job_id}</code> })}</p>
              <p>
                {t("views.operations.reason.is")} <Quote>{v.reason}</Quote>
              </p>
            </>
          )}
          actionLabel={t("views.operations.cancel_job.action")}
          execute={(v, requestId) =>
            api.cancelJob({ request_id: requestId, reason: (v.reason ?? "").trim(), job_id: (v.job_id ?? "").trim() })
          }
        />
        <ActionPanel
          id="ops-cancel-workflow"
          lockedReason={lockedReason}
          runsAs={runsAs}
            onOutcome={setLast}
          title={t("views.operations.cancel_workflow.title")}
          term="operation.cancel_workflow"
          tag="workflow"
          intro={t("views.operations.cancel_workflow.intro")}
          fields={[
            {
              name: "workflow_id",
              label: t("views.operations.cancel_workflow.id_label"),
              term: "field.workflow_id",
              kind: "text",
              pattern: PATTERNS.workflowId,
              hint: t("views.operations.cancel_workflow.id_hint"),
              maxLength: 80,
            },
            REASON,
          ]}
          impact={(v) => (
            <>
              <NotProjectScoped what={(p) => t("views.operations.cancel_workflow.scope", { project: p })} />
              <p>{rich(t, "views.operations.cancel_workflow.impact", { workflow: <code>{v.workflow_id}</code> })}</p>
              <p>
                {t("views.operations.reason.is")} <Quote>{v.reason}</Quote>
              </p>
            </>
          )}
          actionLabel={t("views.operations.cancel_workflow.action")}
          execute={(v, requestId) =>
            api.cancelWorkflow({
              request_id: requestId,
              reason: (v.reason ?? "").trim(),
              workflow_id: (v.workflow_id ?? "").trim(),
            })
          }
        />
      </section>

      <section aria-labelledby="ops-permit-title" className="panel" data-group="permits">
        <Heading level={3} id="ops-permit-title" term="concept.permit">
          {t("views.operations.permits.heading")}
        </Heading>
        <p className="notice notice-info" role="note" data-permit-note="true">
          {rich(t, "views.operations.permits.note", { command: <code>{PERMIT_COMMAND}</code> })}
        </p>
        <PagedRowsPanel
          id="ops-permit-list"
          term="concept.permit"
          title={t("views.operations.permits.title")}
          query={permits}
          page={pmPage}
          note={t("views.operations.permits.list_note")}
        />
      </section>

      <section aria-labelledby="ops-review-title" className="panel" data-group="review">
        <Heading level={3} id="ops-review-title" term="concept.review_queue">
          {t("views.operations.review.heading")}
        </Heading>
        <NotProjectScoped what={(p) => t("views.operations.review.scope", { project: p })} />
        <ActionPanel
          id="ops-review-decide"
          lockedReason={lockedReason}
          runsAs={runsAs}
            onOutcome={setLast}
          title={t("views.operations.review.title")}
          term="operation.review_decide"
          tag="review"
          intro={t("views.operations.review.intro")}
          fields={[
            {
              name: "item_id",
              label: t("views.operations.review.item_label"),
              term: "field.item_id",
              kind: "text",
              pattern: PATTERNS.itemId,
              hint: t("views.operations.review.item_hint"),
              maxLength: 40,
            },
            {
              name: "expected_revision",
              label: t("views.operations.review.revision_label"),
              term: "field.expected_revision",
              kind: "number",
              pattern: /^\d{1,5}$/,
              hint: t("views.operations.review.revision_hint"),
              maxLength: 5,
            },
            {
              name: "action",
              label: t("views.operations.review.decision_label"),
              term: "field.review_decision",
              kind: "select",
              options: ["hold", "reject"],
            },
            {
              name: "reason",
              label: t("views.operations.review.code_label"),
              term: "field.review_reason_code",
              kind: "select",
              options: [...HOLD_REASONS, ...REJECT_REASONS],
              check: (value, values) => reasonCodeProblem(t, value, values),
            },
          ]}
          impact={(v) => (
            <>
              <NotProjectScoped what={(p) => t("views.operations.review.item_scope", { project: p })} />
              <p>
                {rich(t, "views.operations.review.impact", {
                  action: <strong data-i18n-skip>{v.action}</strong>,
                  item: <code>{v.item_id}</code>,
                  revision: v.expected_revision ?? "",
                  reason: <strong data-i18n-skip>{(v.reason ?? "").replaceAll("_", " ")}</strong>,
                })}{" "}
                {v.action === "hold" ? t("views.operations.review.hold_effect") : t("views.operations.review.reject_effect")}
              </p>
            </>
          )}
          actionLabel={t("views.operations.review.action")}
          execute={(v, requestId) => {
            const action = v.action === "reject" ? "reject" : "hold";
            const reason = [...HOLD_REASONS, ...REJECT_REASONS].find((r) => r === v.reason);
            if (reason === undefined) return Promise.reject(new Error(t("views.operations.review.bad_code")));
            return api.decideReview({
              request_id: requestId,
              item_id: (v.item_id ?? "").trim(),
              expected_revision: Number(v.expected_revision),
              action,
              reason,
            });
          }}
        />
      </section>
    </section>
  );
}
