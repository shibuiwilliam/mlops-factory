import { useParams } from "react-router";
import type { QuickRunDetail as QuickRunDetailAnswer } from "../api/client";
import { useQuickDetail } from "../api/detailQueries";
import { useT } from "../i18n/I18nProvider";
import type { MessageKey } from "../i18n";
import type { Translate } from "../i18n/translate";
import { Col } from "../components/Col";
import { DigestText } from "../components/DigestText";
import { Fact } from "../components/Fact";
import { LegendScope } from "../components/InfoChip";
import { MeasureValue } from "../components/MeasureValue";
import { measuredNumber } from "../components/measure";
import { StatusBadge } from "../components/StatusBadge";
import { Time, Num } from "../format";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { Part } from "../links/DetailParts";
import { MlflowLinks } from "../links/MlflowLink";
import { ResourceLink } from "../links/ResourceLink";
import { NotChartedNote } from "../charts/placed/common";
import { NotMeasured, Plain, QuickNotices, Verdict } from "./Quick";

/** The name of this screen in the inventory of charts (`NOT_CHARTED`): a lookup key, not text. */
const SCREEN = "QuickDetail";

/** A count the summary records, or "not recorded" (a count that is absent or not a number is never shown as 0). */
function Recorded({ value }: { value: number | null | undefined }) {
  const t = useT();
  return value === null || value === undefined ? <span className="none">{t("views.quick_detail.not_recorded")}</span> : <Num value={value} />;
}

function Words({ text }: { text: string }) {
  return <span data-i18n-skip="true">{text.replaceAll("_", " ")}</span>;
}

/** The notes of a family: what is recorded as true; "none" only when every flag is recorded false; else not recorded. */
function flagsText(t: Translate, f: QuickRunDetailAnswer["families"][number]): string {
  const marks = [
    [f.skipped_budget, "views.quick_detail.flag_skipped"],
    [f.dropped, "views.quick_detail.flag_dropped"],
    [f.time_cut, "views.quick_detail.flag_time_cut"],
  ] as const;
  const on = marks.filter(([flag]) => flag === true).map(([, key]) => t(key));
  if (on.length > 0) return on.join(", ");
  return marks.some(([flag]) => flag === null || flag === undefined) ? t("views.quick_detail.not_recorded") : t("views.quick_detail.flag_none");
}

/** Why there is no link to the experiment on the Tracking screen, in words. */
const NO_TRACKING: Readonly<Record<Exclude<QuickRunDetailAnswer["tracking_state"], "found">, MessageKey>> = {
  not_found: "views.quick_detail.tracking_not_found",
  store_missing: "views.quick_detail.tracking_store_missing",
  store_refused: "views.quick_detail.tracking_store_refused",
  store_unreadable: "views.quick_detail.tracking_store_unreadable",
};

/** The experiment `quick/<run id>` on the Tracking screen, by the id the backend found in the MLflow store; when
 *  there is no id, what the store said instead. A link is never made up from the name. */
function TrackingExperimentLink({ data }: { data: QuickRunDetailAnswer }) {
  const t = useT();
  const state = data.tracking_state;
  const id = data.tracking_experiment_id;
  return (
    <>
      <p data-tracking-experiment={state}>
        {state !== "found" ? (
          <span className="none">{t(NO_TRACKING[state])}</span>
        ) : id === null || id === undefined ? (
          <span className="none">{t("views.quick_detail.tracking_not_found")}</span>
        ) : (
          <>
            {t("views.quick_detail.experiment_tracking")} <ResourceLink kind="tracking_experiment" id={id} />
          </>
        )}
      </p>
      {state === "found" && id !== null && id !== undefined ? <MlflowLinks links={[{ kind: "experiment", experiment: id }]} /> : null}
    </>
  );
}

function Body({ data }: { data: QuickRunDetailAnswer }) {
  const t = useT();
  const item = data.item;
  const measured = item.summary_state === "present";
  const testRows = measuredNumber(data.test_count);
  const threshold = data.small_sample_threshold ?? 200;
  const small = data.small_sample_caution === true || (testRows !== null && testRows < threshold);
  const unreadable = item.run_state === "unreadable";
  return (
    <>
      <NotChartedNote of={SCREEN} />
      <QuickNotices detail />
      {small ? (
        <p className="notice notice-warn" role="note" data-small-sample="true">
          {t("views.quick_detail.small_sample", { threshold: String(threshold) })}
        </p>
      ) : null}
      {unreadable ? (
        <p className="notice notice-unreadable" role="note" data-unreadable="true">
          {t("views.quick_detail.unreadable")}
        </p>
      ) : null}
      <dl className="facts">
        <Fact label={t("views.quick_detail.run_id")} term="field.quick_run_id">
          <code data-run-id="true">{item.run_id}</code>
        </Fact>
        <Fact label={t("views.quick_detail.state")} term="field.quick_state">
          <StatusBadge status={item.run_state} />
          {item.reason === null || item.reason === undefined ? null : (
            <>
              {" "}
              <Words text={item.reason} />
            </>
          )}
        </Fact>
        <Fact label={t("views.quick_detail.task")} term="field.quick_task">
          <Plain text={item.task} item={item} />
        </Fact>
        <Fact label={t("views.quick_detail.metric")} term="field.quick_metric">
          <Plain text={item.primary_metric} item={item} />
          {item.direction === null || item.direction === undefined ? null : (
            <>
              {" "}
              <span className="hint" data-i18n-skip="true">
                ({item.direction})
              </span>
            </>
          )}
        </Fact>
        <Fact label={t("views.quick_detail.profile")} term="field.quick_profile">
          {data.profile === null || data.profile === undefined ? t("views.quick_detail.not_recorded") : <code>{data.profile}</code>}
        </Fact>
        <Fact label={t("views.quick_detail.attempt")} term="field.quick_attempt">
          {data.attempt === null || data.attempt === undefined ? t("views.quick_detail.not_recorded") : <Num value={data.attempt} />}
        </Fact>
        <Fact label={t("views.quick_detail.created")} term="dimension.created_at">
          <Time value={item.created_at} missing={t("components.status.not_recorded")} />
        </Fact>
        <Fact label={t("views.quick_detail.updated")} term="dimension.updated_at">
          <Time value={item.updated_at} missing={t("components.status.not_recorded")} />
        </Fact>
        <Fact label={t("views.quick_detail.test_used")} term="concept.quick_run">
          {data.test_split_used_once === null || data.test_split_used_once === undefined
            ? t("views.quick_detail.not_recorded")
            : data.test_split_used_once
              ? t("views.quick_detail.test_used_once")
              : t("views.quick_detail.test_not_used")}
        </Fact>
      </dl>

      <Part id="quick-steps" term="concept.quick_steps" title={t("views.quick_detail.steps_title")} empty={null}>
        <LegendScope>
          <table className="rows" data-quick-steps="true">
            <caption>{t("views.quick_detail.steps_caption")}</caption>
            <thead>
              <tr>
                <Col term="field.quick_step">{t("views.quick_detail.steps_col_step")}</Col>
                <Col term="field.quick_state">{t("views.quick_detail.steps_col_state")}</Col>
                <Col term="field.quick_attempt">{t("views.quick_detail.steps_col_attempts")}</Col>
                <Col term="field.quick_reason">{t("views.quick_detail.steps_col_reason")}</Col>
              </tr>
            </thead>
            <tbody>
              {data.steps.map((step) => (
                <tr key={step.step} data-step={step.step} data-step-state={step.step_state}>
                  <th scope="row">
                    <code>{step.step}</code>
                  </th>
                  <td>
                    <StatusBadge status={step.step_state} />
                  </td>
                  <td>{step.attempt === null || step.attempt === undefined ? t("views.quick_detail.not_recorded") : <Num value={step.attempt} />}</td>
                  <td>{step.reason === null || step.reason === undefined ? t("views.quick_detail.no_reason") : <Words text={step.reason} />}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </LegendScope>
      </Part>

      <Part id="quick-split" term="concept.quick_split" title={t("views.quick_detail.split_title")} empty={null}>
        <dl className="facts">
          <Fact label={t("views.quick_detail.split_strategy")} term="field.quick_strategy">
            {data.split_strategy === null || data.split_strategy === undefined ? <NotMeasured item={item} /> : <code>{data.split_strategy}</code>}
          </Fact>
          <Fact label={t("views.quick_detail.train_count")} term="field.quick_counts">
            <MeasureValue measure={data.train_count} />
          </Fact>
          <Fact label={t("views.quick_detail.valid_count")} term="field.quick_counts">
            <MeasureValue measure={data.valid_count} />
          </Fact>
          <Fact label={t("views.quick_detail.test_count")} term="field.quick_counts">
            <MeasureValue measure={data.test_count} />
          </Fact>
          <Fact label={t("views.quick_detail.feature_count")} term="field.quick_counts">
            <MeasureValue measure={data.feature_count} />
          </Fact>
        </dl>
      </Part>

      <Part id="quick-search" term="concept.quick_search" title={t("views.quick_detail.search_title")} empty={null}>
        <p className="hint" data-optimistic-note="true">
          {t("views.quick_detail.search_optimistic")}
        </p>
        <dl className="facts">
          <Fact label={t("views.quick_detail.trials_requested")} term="field.quick_trials">
            <MeasureValue measure={data.trials_requested} />
          </Fact>
          <Fact label={t("views.quick_detail.trials_completed")} term="field.quick_trials">
            <MeasureValue measure={data.trials_completed} />
          </Fact>
          <Fact label={t("views.quick_detail.trials_failed")} term="field.quick_trials">
            <MeasureValue measure={data.trials_failed} />
          </Fact>
          <Fact label={t("views.quick_detail.best_search_value")} term="field.quick_valid_value">
            <MeasureValue measure={data.best_search_value} />
          </Fact>
        </dl>
        {data.families.length === 0 ? (
          measured ? (
            <p className="none" data-empty="true">
              {t("views.quick_detail.families_none")}
            </p>
          ) : (
            <NotMeasured item={item} />
          )
        ) : (
          <LegendScope>
            <table className="rows" data-quick-families="true">
              <caption>{t("views.quick_detail.families_caption")}</caption>
              <thead>
                <tr>
                  <Col term="field.quick_family">{t("views.quick_detail.families_col_family")}</Col>
                  <Col term="field.quick_trials">{t("views.quick_detail.families_col_allocated")}</Col>
                  <Col term="field.quick_trials">{t("views.quick_detail.families_col_completed")}</Col>
                  <Col term="field.quick_trials">{t("views.quick_detail.families_col_failed")}</Col>
                  <Col term="field.quick_valid_value">{t("views.quick_detail.families_col_best")}</Col>
                  <Col term="field.quick_state">{t("views.quick_detail.families_col_flags")}</Col>
                </tr>
              </thead>
              <tbody>
                {data.families.map((f) => (
                  <tr key={f.family} data-family={f.family}>
                    <th scope="row">
                      <code>{f.family}</code>
                    </th>
                    <td>
                      <Recorded value={f.allocated_trials} />
                    </td>
                    <td>
                      <Recorded value={f.completed_trials} />
                    </td>
                    <td>
                      <Recorded value={f.failed_trials} />
                    </td>
                    <td>
                      <MeasureValue measure={f.best_value} />
                    </td>
                    <td>
                      {flagsText(t, f)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </LegendScope>
        )}
      </Part>

      <Part id="quick-comparison" term="concept.quick_comparison" title={t("views.quick_detail.comparison_title")} empty={null}>
        <dl className="facts">
          <Fact label={t("views.quick_detail.test_value")} term="field.quick_test_value">
            <MeasureValue measure={item.test_value} />
          </Fact>
          <Fact label={t("views.quick_detail.dummy_value")} term="field.quick_test_value">
            <MeasureValue measure={data.dummy_value} />
          </Fact>
          <Fact label={t("views.quick_detail.linear_value")} term="field.quick_test_value">
            <MeasureValue measure={data.linear_value} />
          </Fact>
          <Fact label={t("views.quick_detail.valid_value")} term="field.quick_valid_value">
            <MeasureValue measure={data.valid_value} />
          </Fact>
          <Fact label={t("views.quick_detail.interval")} term="field.quick_interval">
            {data.interval === null || data.interval === undefined ? (
              <NotMeasured item={item} />
            ) : (
              <>
                <code>{data.interval.method}</code> ·{" "}
                {data.interval.bootstrap_count === null || data.interval.bootstrap_count === undefined ? (
                  t("views.quick_detail.resamples_not_recorded")
                ) : (
                  <>
                    <Num value={data.interval.bootstrap_count} /> {t("views.quick_detail.resamples")}
                  </>
                )}{" "}
                ·{" "}
                <MeasureValue measure={data.interval.low} /> – <MeasureValue measure={data.interval.high} />
              </>
            )}
          </Fact>
          <Fact label={t("views.quick_detail.verdict_vs_dummy")} term="field.quick_verdict">
            <Verdict verdict={item.verdict_vs_dummy} item={item} />
          </Fact>
          <Fact label={t("views.quick_detail.verdict_vs_linear")} term="field.quick_verdict">
            <Verdict verdict={item.verdict_vs_linear} item={item} />
          </Fact>
        </dl>
        {data.comparisons.length === 0 ? (
          <p className="none" data-empty="true">
            {measured ? t("views.quick_detail.comparisons_none") : t("views.quick_detail.comparisons_not_measured")}
          </p>
        ) : (
          <>
            <LegendScope>
              <table className="rows" data-quick-comparisons="true">
                <caption>{t("views.quick_detail.comparisons_caption")}</caption>
                <thead>
                  <tr>
                    <Col term="field.quick_difference">{t("views.quick_detail.comparisons_col_baseline")}</Col>
                    <Col term="field.quick_verdict">{t("views.quick_detail.comparisons_col_verdict")}</Col>
                    <Col term="field.quick_difference">{t("views.quick_detail.comparisons_col_difference")}</Col>
                    <Col term="field.quick_interval">{t("views.quick_detail.comparisons_col_low")}</Col>
                    <Col term="field.quick_interval">{t("views.quick_detail.comparisons_col_high")}</Col>
                  </tr>
                </thead>
                <tbody>
                  {data.comparisons.map((c) => (
                    <tr key={c.baseline} data-baseline={c.baseline}>
                      <th scope="row">
                        <code>{c.baseline}</code>
                      </th>
                      <td>
                        <StatusBadge status={c.verdict} />
                      </td>
                      <td>
                        <MeasureValue measure={c.difference} />
                      </td>
                      <td>
                        <MeasureValue measure={c.interval_low} />
                      </td>
                      <td>
                        <MeasureValue measure={c.interval_high} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </LegendScope>
            <p className="hint" data-tuning-note="true">
              {t("views.quick_detail.comparisons_tuning")}
            </p>
          </>
        )}
      </Part>

      <Part
        id="quick-warnings"
        term="concept.quick_warnings"
        title={t("views.quick_detail.warnings_title")}
        empty={data.warnings.length === 0 ? (measured ? t("views.quick_detail.warnings_none") : t("views.quick_detail.warnings_not_measured")) : null}
      >
        <LegendScope>
          <table className="rows" data-quick-warnings="true">
            <caption>{t("views.quick_detail.warnings_caption")}</caption>
            <thead>
              <tr>
                <Col term="field.quick_warning_code">{t("views.quick_detail.warnings_col_code")}</Col>
                <Col term="field.quick_step">{t("views.quick_detail.warnings_col_step")}</Col>
                <Col term="field.quick_counts">{t("views.quick_detail.warnings_col_count")}</Col>
              </tr>
            </thead>
            <tbody>
              {data.warnings.map((w, index) => (
                <tr key={`${w.code}-${w.step ?? ""}-${String(index)}`} data-warning={w.code}>
                  <th scope="row">
                    <Words text={w.code} />
                  </th>
                  <td>{w.step === null || w.step === undefined ? t("views.quick_detail.not_recorded") : <code>{w.step}</code>}</td>
                  <td>{w.count === null || w.count === undefined ? t("views.quick_detail.no_count") : <Num value={w.count} />}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </LegendScope>
      </Part>

      <Part
        id="quick-importance"
        term="concept.quick_importance"
        title={t("views.quick_detail.importance_title")}
        empty={data.importances.length === 0 ? (measured ? t("views.quick_detail.importance_none") : t("views.quick_detail.importance_not_measured")) : null}
      >
        <p className="hint" data-importance-model={data.importance_model ?? "none"}>
          {t("views.quick_detail.importance_model")}
        </p>
        <LegendScope>
          <table className="rows" data-quick-importances="true">
            <caption>{t("views.quick_detail.importance_caption")}</caption>
            <thead>
              <tr>
                <Col term="field.quick_column">{t("views.quick_detail.importance_col_column")}</Col>
                <Col term="field.quick_importance_value">{t("views.quick_detail.importance_col_value")}</Col>
              </tr>
            </thead>
            <tbody>
              {data.importances.map((e) => (
                <tr key={`${String(e.position)}-${e.column_name}`} data-position={e.position}>
                  <th scope="row">
                    <code data-i18n-skip="true">{e.column_name}</code>
                  </th>
                  <td>
                    <MeasureValue measure={e.importance} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </LegendScope>
      </Part>

      <Part
        id="quick-classes"
        term="concept.quick_classes"
        title={t("views.quick_detail.classes_title")}
        empty={data.classes.length === 0 ? (measured ? t("views.quick_detail.classes_none") : t("views.quick_detail.classes_not_measured")) : null}
      >
        <LegendScope>
          <table className="rows" data-quick-classes="true">
            <caption>{t("views.quick_detail.classes_caption")}</caption>
            <thead>
              <tr>
                <Col term="concept.quick_classes">{t("views.quick_detail.classes_col_class")}</Col>
                <Col term="field.quick_class_counts">{t("views.quick_detail.classes_col_support")}</Col>
                <Col term="field.quick_class_counts">{t("views.quick_detail.classes_col_predicted")}</Col>
                <Col term="field.quick_class_counts">{t("views.quick_detail.classes_col_true_positive")}</Col>
              </tr>
            </thead>
            <tbody>
              {data.classes.map((c) => (
                <tr key={c.index} data-class-index={c.index}>
                  <th scope="row">
                    <code data-i18n-skip="true">{c.class_name}</code>
                  </th>
                  <td>
                    <Num value={c.support} />
                  </td>
                  <td>
                    <Num value={c.predicted} />
                  </td>
                  <td>
                    <Num value={c.true_positive} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </LegendScope>
      </Part>

      <Part id="quick-model" term="concept.quick_model" title={t("views.quick_detail.model_title")} empty={null}>
        <dl className="facts">
          <Fact label={t("views.quick_detail.model_family")} term="field.quick_family">
            {data.model_family === null || data.model_family === undefined ? <NotMeasured item={item} /> : <code>{data.model_family}</code>}
          </Fact>
          <Fact label={t("views.quick_detail.model_digest")} term="field.quick_digest">
            {data.model_digest === null || data.model_digest === undefined ? <NotMeasured item={item} /> : <DigestText digest={data.model_digest} />}
          </Fact>
          <Fact label={t("views.quick_detail.run_path")} term="field.quick_report_path">
            {data.run_path === null || data.run_path === undefined ? t("views.quick_detail.not_recorded") : <code data-i18n-skip="true">{data.run_path}</code>}
          </Fact>
          <Fact label={t("views.quick_detail.report_path")} term="field.quick_report_path">
            {data.report_path === null || data.report_path === undefined ? (
              t("views.quick_detail.report_absent")
            ) : (
              <code data-i18n-skip="true" data-report-path="true">
                {data.report_path}
              </code>
            )}
          </Fact>
          <Fact label={t("views.quick_detail.experiment")} term="field.quick_experiment">
            <code data-i18n-skip="true" data-experiment="true">
              {data.experiment}
            </code>
            <span className="hint"> {t("views.quick_detail.experiment_hint")}</span>
            <TrackingExperimentLink data={data} />
          </Fact>
        </dl>
      </Part>

      <Part
        id="quick-events"
        term="concept.quick_events"
        title={t("views.quick_detail.events_title")}
        empty={data.events !== null && data.events.length === 0 ? t("views.quick_detail.events_none") : null}
        unreadable={data.events === null}
      >
        <p className="hint">{t("views.quick_detail.events_hint")}</p>
        <LegendScope>
          <table className="rows" data-quick-events="true">
            <caption>{t("views.quick_detail.events_caption")}</caption>
            <thead>
              <tr>
                <Col term="field.quick_event_kind">{t("views.quick_detail.events_col_kind")}</Col>
                <Col term="dimension.created_at">{t("views.quick_detail.events_col_time")}</Col>
                <Col term="field.quick_attempt">{t("views.quick_detail.events_col_attempt")}</Col>
                <Col term="field.quick_step">{t("views.quick_detail.events_col_step")}</Col>
                <Col term="field.quick_event_values">{t("views.quick_detail.events_col_values")}</Col>
              </tr>
            </thead>
            <tbody>
              {(data.events ?? []).map((e) => (
                <tr key={e.seq} data-event-kind={e.kind} data-seq={e.seq}>
                  <th scope="row">
                    <Words text={e.kind} />
                    {e.catch_up ? <span className="hint"> {t("views.quick_detail.events_catch_up")}</span> : null}
                  </th>
                  <td>
                    <Time value={e.at} missing={t("components.status.not_recorded")} />
                  </td>
                  <td>{e.attempt === null || e.attempt === undefined ? t("views.quick_detail.not_recorded") : <Num value={e.attempt} />}</td>
                  <td>{e.step === null || e.step === undefined ? t("views.quick_detail.not_recorded") : <code>{e.step}</code>}</td>
                  <td>
                    {e.reason === null || e.reason === undefined ? null : (
                      <>
                        <Words text={e.reason} />{" "}
                      </>
                    )}
                    {e.result_digest === null || e.result_digest === undefined ? null : (
                      <>
                        <DigestText digest={e.result_digest} />{" "}
                      </>
                    )}
                    {e.counts.map((c) => (
                      <span key={c.name} data-i18n-skip="true">
                        {c.name}={c.amount}{" "}
                      </span>
                    ))}
                    {e.test_value === null || e.test_value === undefined ? null : <MeasureValue measure={e.test_value} />}
                    {e.verdict_vs_dummy === null || e.verdict_vs_dummy === undefined ? null : (
                      <>
                        {" "}
                        <StatusBadge status={e.verdict_vs_dummy} />
                      </>
                    )}
                    {e.verdict_vs_linear === null || e.verdict_vs_linear === undefined ? null : (
                      <>
                        {" "}
                        <StatusBadge status={e.verdict_vs_linear} />
                      </>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </LegendScope>
        {data.events_more ? (
          <p className="hint" data-more="true">
            {t("views.quick_detail.events_more")}
          </p>
        ) : null}
      </Part>

      <Part id="quick-commands" term="concept.quick_commands" title={t("views.quick_detail.commands_title")} empty={null}>
        <p className="hint">{t("views.quick_detail.commands_hint")}</p>
        <LegendScope>
          <table className="rows" data-quick-commands="true">
            <caption>{t("views.quick_detail.commands_caption")}</caption>
            <thead>
              <tr>
                <Col term="field.quick_command">{t("views.quick_detail.commands_col_what")}</Col>
                <Col term="field.quick_command">{t("views.quick_detail.commands_col_command")}</Col>
              </tr>
            </thead>
            <tbody>
              {data.commands.map((c) => (
                <tr key={c.kind} data-command-kind={c.kind}>
                  <th scope="row">
                    <Words text={c.kind} />
                  </th>
                  <td>
                    <code data-i18n-skip="true">{c.command}</code>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </LegendScope>
      </Part>
    </>
  );
}

/** One quick run by its id: the state of its steps, the counts, the baselines, the warnings and the ledger's record. */
export function QuickDetail() {
  const t = useT();
  const { run } = useParams();
  return (
    <DetailScreen
      kind="quick"
      id={run}
      titleId="quick-detail-title"
      title={t("views.quick_detail.title")}
      term="screen.quick_detail"
      trail={(id) => [
        { label: t("views.quick_detail.trail_quick"), path: "/quick" },
        { label: id === "" ? t("views.quick_detail.not_a_run") : shortId(id) },
      ]}
      useRead={useQuickDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
