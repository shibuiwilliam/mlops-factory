import { useParams } from "react-router";
import type { LoopDetail as LoopDetailAnswer, LoopHypothesis, LoopIteration } from "../api/client";
import { useLoopDetail } from "../api/detailQueries";
import { useT, type MessageKey } from "../i18n";
import { Col } from "../components/Col";
import { Fact } from "../components/Fact";
import { Heading } from "../components/Heading";
import { InfoChip, LegendScope } from "../components/InfoChip";
import { MeasureValue } from "../components/MeasureValue";
import { StatusBadge } from "../components/StatusBadge";
import { Num, Time } from "../format";
import { DetailScreen, shortId } from "../links/DetailScreen";
import { Part, Related } from "../links/DetailParts";
import { ResourceLink } from "../links/ResourceLink";
import type { TemporalTarget } from "../links/external";
import { TemporalLink, TemporalNotes, linkable } from "../links/TemporalLink";
import { requestOfLoop } from "../links/resources";
import { LoopTrials } from "../charts/placed/Loops";
import { NotChartedNote } from "../charts/placed/common";
import { OPTIMISM_NOTICE_KEY, SearchCard } from "./Search";

/** The name of this screen in the inventory of charts (`NO_CHART_FOR`): a lookup key, not text. */
const SCREEN = "LoopDetail";

/** Names of stored facts as the answer lists them in `unreadable_fields`: lookup keys, not text. */
const FIELD = {
  case: "case",
  proposer: "proposer",
} as const;

type Hypothesis = LoopHypothesis;
type Sentence = LoopIteration["sentences"][number];
type Withheld = NonNullable<Hypothesis["params"][number]["withheld"]>;
type Setting = number | boolean | string;

const PROGRESS: Readonly<Record<LoopIteration["progress"], MessageKey>> = {
  adopted: "views.loop_detail.progress.adopted",
  kept: "views.loop_detail.progress.kept",
  failed: "views.loop_detail.progress.failed",
  refused: "views.loop_detail.progress.refused",
  range_admitted: "views.loop_detail.progress.range_admitted",
  proposer_stop: "views.loop_detail.progress.proposer_stop",
  open: "views.loop_detail.progress.open",
  not_checked: "views.loop_detail.progress.not_checked",
  unknown: "views.loop_detail.progress.unknown",
};
const VERDICTS: Readonly<Record<NonNullable<LoopIteration["verdict"]>, MessageKey>> = {
  supported: "views.loop_detail.verdict.supported",
  refuted: "views.loop_detail.verdict.refuted",
  inconclusive: "views.loop_detail.verdict.inconclusive",
};
const OUTCOMES: Readonly<Record<NonNullable<LoopDetailAnswer["outcome"]>, MessageKey>> = {
  incumbent_kept: "views.loop_detail.outcome.incumbent_kept",
  candidate_frozen: "views.loop_detail.outcome.candidate_frozen",
  acceptance_cap: "views.loop_detail.outcome.acceptance_cap",
  test_hook_not_frozen: "views.loop_detail.outcome.test_hook_not_frozen",
  other: "views.loop_detail.outcome.other",
};
const WITHHELD: Readonly<Record<Withheld, MessageKey>> = {
  not_tunable: "views.loop_detail.withheld.not_tunable",
  outside_range: "views.loop_detail.withheld.outside_range",
  wrong_type: "views.loop_detail.withheld.wrong_type",
  seed_not_admitted: "views.loop_detail.withheld.seed_not_admitted",
  unreadable: "views.loop_detail.withheld.unreadable",
  case_unknown: "views.loop_detail.withheld.case_unknown",
  too_long: "views.loop_detail.withheld.too_long",
};
const PARTS: Readonly<Record<Sentence["part"], MessageKey>> = {
  observation: "views.loop_detail.part.observation",
  change: "views.loop_detail.part.change",
  mechanism: "views.loop_detail.part.mechanism",
  refute_if: "views.loop_detail.part.refute_if",
  proposer_note: "views.loop_detail.part.proposer_note",
};
const START: Readonly<Record<Exclude<LoopDetailAnswer["start"]["availability"], "recorded">, MessageKey>> = {
  not_recorded: "views.loop_detail.start.not_recorded",
  unreadable: "views.loop_detail.start.unreadable",
};
const SEARCH: Readonly<Record<Exclude<LoopDetailAnswer["search_state"], "read">, MessageKey>> = {
  not_a_search: "views.loop_detail.search.not_a_search",
  incomplete: "views.loop_detail.search.incomplete",
  unreadable: "views.loop_detail.search.unreadable",
  unknown: "views.loop_detail.search.unknown",
};

function NotRecorded() {
  const t = useT();
  return <span className="none">{t("components.status.not_recorded")}</span>;
}

/** An identifier or a word of the API as it is written (not translated). */
function Identifier({ text }: { text: string | null | undefined }) {
  return text === null || text === undefined ? <NotRecorded /> : <code data-i18n-skip="true">{text}</code>;
}

/** A part that cannot be read is said so, never "not recorded". */
function CannotRead() {
  const t = useT();
  return (
    <span className="notice notice-unreadable" data-cannot-read="true">
      {t("views.loop_detail.cannot_read")}
    </span>
  );
}

function Count({ n }: { n: number | null | undefined }) {
  return n === null || n === undefined ? <NotRecorded /> : <>{String(n)}</>;
}

/** A value that was read and that a hypothesis may not hold: said so, never "unreadable" and never shown. */
function Invalid() {
  const t = useT();
  return (
    <span className="notice notice-warn" data-invalid="true">
      {t("views.loop_detail.invalid")}
    </span>
  );
}

/** A stored fact: `cannot be read` or `not valid` when the answer names it so, else what is recorded. */
function Stored({ unreadable, invalid = false, text }: { unreadable: boolean; invalid?: boolean; text: string | null | undefined }) {
  if (unreadable) return <CannotRead />;
  return invalid ? <Invalid /> : <Identifier text={text} />;
}

function SettingText({ setting }: { setting: Setting }) {
  return typeof setting === "number" ? <Num value={setting} parameter /> : <code data-i18n-skip="true">{String(setting)}</code>;
}

function WithheldText({ why }: { why: Withheld }) {
  const t = useT();
  return (
    <span className="notice-inline" data-withheld={why}>
      {t(WITHHELD[why])}
    </span>
  );
}

/** Why the loop stopped: the reason code, or in words that it has not stopped, records none, or cannot be read. */
function StopReason({ data }: { data: LoopDetailAnswer }) {
  const t = useT();
  const reason = data.summary.stop_reason;
  return (
    <span data-stop-state={data.stop_state} data-stop-reason={reason ?? "none"}>
      {data.stop_state === "recorded" && reason !== null && reason !== undefined ? (
        <span data-i18n-skip="true">{reason.replaceAll("_", " ")}</span>
      ) : data.stop_state === "not_stopped" ? (
        t("views.loop_detail.stop.not_stopped")
      ) : data.stop_state === "unreadable" ? (
        <span className="notice notice-unreadable">{t("views.loop_detail.stop.unreadable")}</span>
      ) : (
        <NotRecorded />
      )}
    </span>
  );
}

function Notices({ data }: { data: LoopDetailAnswer }) {
  const t = useT();
  return (
    <>
      {data.integrity === "unreadable" ? (
        <p className="notice notice-unreadable" role="note" data-unreadable="true">
          {t("views.loop_detail.notice.created_unreadable")}
        </p>
      ) : null}
      {data.events_truncated ? (
        <p className="notice notice-warn" role="note" data-events-truncated="true">
          {t("views.loop_detail.notice.truncated")}
        </p>
      ) : null}
      {data.time_refused ? (
        <p className="notice notice-unreadable" role="note" data-time-refused="true">
          {t("views.loop_detail.notice.time")}
        </p>
      ) : null}
      <p data-unreadable-events="true">
        {t("views.loop_detail.unreadable_events")}
        <InfoChip term="metric.unreadable_events" /> <MeasureValue measure={data.unreadable_events} />
      </p>
    </>
  );
}

function Facts({ data }: { data: LoopDetailAnswer }) {
  const t = useT();
  const loop = data.summary;
  const request = requestOfLoop(data.loop_id);
  const cannot = (name: LoopDetailAnswer["unreadable_fields"][number]) => data.unreadable_fields.includes(name);
  // what the loop's first event holds: when it, or one of its fields, cannot be read, that setting is unknown
  const setting = (name: LoopDetailAnswer["unreadable_fields"][number], text: string | null | undefined) => (
    <Stored unreadable={cannot(name) || (data.integrity === "unreadable" && (text === null || text === undefined))} text={text} />
  );
  return (
    <dl className="facts" data-loop-facts="true">
      <Fact label={t("views.loop_detail.loop")} term="concept.loop">
        <code data-i18n-skip="true">{data.loop_id}</code>
      </Fact>
      <Fact label={t("views.loop_detail.request")} term="field.request_id">
        {request === null ? <NotRecorded /> : <ResourceLink kind="experiment" id={request} />}
      </Fact>
      <Fact label={t("views.loop_detail.case")} term="field.case">
        {data.case === null || data.case === undefined ? setting(FIELD.case, data.case) : <ResourceLink kind="case" id={data.case} />}
      </Fact>
      <Fact label={t("views.loop_detail.model")} term="field.model_id">
        {setting("model_name", data.model_name)}
      </Fact>
      <Fact label={t("views.loop_detail.proposer")} term="field.loop_proposer">
        {setting(FIELD.proposer, data.proposer)}
      </Fact>
      <Fact label={t("views.loop_detail.primary_metric")} term="field.loop_primary_metric">
        {setting("primary_metric", data.primary_metric)} {setting("metric_direction", data.metric_direction)}
      </Fact>
      <Fact label={t("views.loop_detail.state")} term="field.last_recorded_state">
        <StatusBadge status={loop.status} />
      </Fact>
      <Fact label={t("views.loop_detail.stop_reason")} term="field.stop_reason">
        <StopReason data={data} />
      </Fact>
      <Fact label={t("views.loop_detail.outcome_label")} term="field.loop_outcome">
        {cannot("outcome") || (data.stop_state === "unreadable" && (data.outcome === null || data.outcome === undefined)) ? (
          <span className="notice notice-unreadable" data-outcome="unreadable">
            {t("views.loop_detail.outcome.unreadable")}
          </span>
        ) : data.outcome === null || data.outcome === undefined ? (
          <NotRecorded />
        ) : (
          <span data-outcome={data.outcome}>{t(OUTCOMES[data.outcome])}</span>
        )}
      </Fact>
      <Fact label={t("views.loop_detail.best_trial")} term="field.loop_best_trial">
        {cannot("best_trial") || (data.stop_state === "unreadable" && (data.best_trial === null || data.best_trial === undefined)) ? <CannotRead /> : <Count n={data.best_trial} />}
      </Fact>
      <Fact label={t("views.loop_detail.created")} term="dimension.created_at">
        <Time value={loop.created_at} missing={t(data.time_refused ? "views.loop_detail.cannot_read" : "components.status.not_recorded")} />
      </Fact>
      <Fact label={t("views.loop_detail.updated")} term="dimension.updated_at">
        <Time value={loop.updated_at} missing={t(data.time_refused ? "views.loop_detail.cannot_read" : "components.status.not_recorded")} />
      </Fact>
    </dl>
  );
}

function Counts({ data }: { data: LoopDetailAnswer }) {
  const t = useT();
  const loop = data.summary;
  return (
    <Part id="loop-counts" term="concept.loop" title={t("views.loop_detail.counts.title")} empty={null}>
      <dl className="facts" data-loop-counts="true">
        <Fact label={t("views.loop_detail.counts.proposals")} term="metric.iteration_count">
          <MeasureValue measure={data.iteration_count} />
        </Fact>
        <Fact label={t("views.loop_detail.counts.trials")} term="metric.trials">
          <MeasureValue measure={loop.trials} />
        </Fact>
        <Fact label={t("views.loop_detail.counts.attempts")} term="field.loop_attempts">
          <MeasureValue measure={loop.attempts} />
        </Fact>
        <Fact label={t("views.loop_detail.counts.stagnation")} term="metric.stagnation">
          <MeasureValue measure={loop.stagnation} />
        </Fact>
        <Fact label={t("views.loop_detail.counts.resumes")} term="metric.resumes">
          <MeasureValue measure={loop.resumes} />
        </Fact>
        <Fact label={t("views.loop_detail.counts.fixes")} term="metric.fixes">
          <MeasureValue measure={loop.fixes} />
        </Fact>
      </dl>
      <LoopTrials loop={loop} />
      <NotChartedNote of={SCREEN} />
    </Part>
  );
}

function Start({ data }: { data: LoopDetailAnswer }) {
  const t = useT();
  const start = data.start;
  return (
    <Part id="loop-start" term="concept.loop_start" title={t("views.loop_detail.start.title")} empty={null}>
      {start.availability === "recorded" ? null : (
        <p className="notice" role="note" data-start={start.availability}>
          {t(START[start.availability])}
        </p>
      )}
      <dl className="facts" data-loop-start="true">
        <Fact label={t("views.loop_detail.values.metric")} term="field.loop_primary_metric">
          <Stored unreadable={start.unreadable_fields.includes("metric_name")} text={start.metric_name} />
        </Fact>
        <Fact label={t("views.loop_detail.values.dev_value")} term="metric.loop_dev_value">
          <MeasureValue measure={start.dev_value} />
        </Fact>
        <Fact label={t("views.loop_detail.values.dev_lower")} term="metric.loop_dev_lower_bound">
          <MeasureValue measure={start.dev_lower} />
        </Fact>
        <Fact label={t("views.loop_detail.values.dev_upper")} term="metric.loop_dev_upper_bound">
          <MeasureValue measure={start.dev_upper} />
        </Fact>
        <Fact label={t("views.loop_detail.values.row_count")} term="metric.loop_dev_row_count">
          <MeasureValue measure={start.row_count} />
        </Fact>
      </dl>
    </Part>
  );
}

type ProposalField = LoopIteration["unreadable_fields"][number];

function Values({ item }: { item: LoopIteration }) {
  const t = useT();
  const cannot = (name: ProposalField) => item.unreadable_fields.includes(name);
  return (
    <>
      <p className="hint">{t("views.loop_detail.values.hint")}</p>
      <dl className="facts" data-loop-values="true">
        <Fact label={t("views.loop_detail.values.metric")} term="field.loop_primary_metric">
          <Stored unreadable={cannot("metric_name")} text={item.metric_name} />
        </Fact>
        <Fact label={t("views.loop_detail.values.dev_value")} term="metric.loop_dev_value">
          <MeasureValue measure={item.dev_value} />
        </Fact>
        <Fact label={t("views.loop_detail.values.dev_lower")} term="metric.loop_dev_lower_bound">
          <MeasureValue measure={item.dev_lower} />
        </Fact>
        <Fact label={t("views.loop_detail.values.dev_upper")} term="metric.loop_dev_upper_bound">
          <MeasureValue measure={item.dev_upper} />
        </Fact>
        <Fact label={t("views.loop_detail.values.incumbent")} term="metric.loop_incumbent_value">
          <MeasureValue measure={item.incumbent_value} />
          {cannot("incumbent_trial") ? (
            <span className="hint" data-field="incumbent_trial">
              {" "}
              {t("views.loop_detail.values.incumbent_unreadable")} <CannotRead />
            </span>
          ) : item.incumbent_trial === null || item.incumbent_trial === undefined ? null : (
            <span className="hint"> {t("views.loop_detail.values.incumbent_trial", { n: String(item.incumbent_trial) })}</span>
          )}
        </Fact>
        <Fact label={t("views.loop_detail.values.delta")} term="metric.loop_delta">
          <MeasureValue measure={item.delta} />
        </Fact>
        <Fact label={t("views.loop_detail.values.delta_lower")} term="metric.loop_delta_lower_bound">
          <MeasureValue measure={item.delta_lower} />
        </Fact>
        <Fact label={t("views.loop_detail.values.delta_upper")} term="metric.loop_delta_upper_bound">
          <MeasureValue measure={item.delta_upper} />
        </Fact>
        <Fact label={t("views.loop_detail.values.threshold")} term="metric.loop_adopt_threshold">
          <MeasureValue measure={item.threshold} />
        </Fact>
      </dl>
    </>
  );
}

function Params({ hypothesis, n }: { hypothesis: Hypothesis; n: number }) {
  const t = useT();
  const params = hypothesis.params;
  const ranges = hypothesis.ranges;
  return (
    <>
      {params.length === 0 ? null : (
        <table className="rows" data-loop-params="true">
          <caption>{t("views.loop_detail.params.caption", { n: String(n) })}</caption>
          <thead>
            <tr>
              <Col term="field.parameter">{t("views.loop_detail.params.col_parameter")}</Col>
              <Col term="field.loop_setting">{t("views.loop_detail.params.col_setting")}</Col>
            </tr>
          </thead>
          <tbody>
            {params.map((p, index) => (
              <tr key={`${p.path}-${String(index)}`}>
                <th scope="row">
                  <code data-i18n-skip="true">{p.path}</code>
                </th>
                <td>
                  {p.withheld !== null && p.withheld !== undefined ? (
                    <WithheldText why={p.withheld} />
                  ) : p.setting === null || p.setting === undefined ? (
                    <NotRecorded />
                  ) : (
                    <SettingText setting={p.setting} />
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {hypothesis.params_not_listed === 0 ? null : (
        <p className="hint" data-params-more="true">
          {t("views.loop_detail.params.more", { count: String(hypothesis.params_not_listed) })}
        </p>
      )}
      {ranges.length === 0 ? null : (
        <table className="rows" data-loop-ranges="true">
          <caption>{t("views.loop_detail.ranges.caption", { n: String(n) })}</caption>
          <thead>
            <tr>
              <Col term="field.parameter">{t("views.loop_detail.params.col_parameter")}</Col>
              <Col term="field.range_bounds">{t("views.loop_detail.ranges.col_bounds")}</Col>
            </tr>
          </thead>
          <tbody>
            {ranges.map((r, index) => (
              <tr key={`${r.path}-${String(index)}`}>
                <th scope="row">
                  <code data-i18n-skip="true">{r.path}</code>
                </th>
                <td>
                  {r.withheld !== null && r.withheld !== undefined ? (
                    <>
                      <WithheldText why={r.withheld} />
                      {r.choices_not_listed === 0 ? null : (
                        <span data-choices-not-listed={String(r.choices_not_listed)}> {t("views.loop_detail.ranges.choices_count", { count: String(r.choices_not_listed) })}</span>
                      )}
                    </>
                  ) : r.choices.length > 0 ? (
                    r.choices.map((c, i) => (
                      <span key={`${String(c)}-${String(i)}`}>
                        {i === 0 ? "" : t("views.loop_detail.ranges.choice_sep")}
                        <SettingText setting={c} />
                      </span>
                    ))
                  ) : (
                    <>
                      {r.low === null || r.low === undefined ? t("views.loop_detail.ranges.owner_bound") : <SettingText setting={r.low} />}{" "}
                      {t("views.loop_detail.ranges.to")}{" "}
                      {r.high === null || r.high === undefined ? t("views.loop_detail.ranges.owner_bound") : <SettingText setting={r.high} />}
                    </>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {hypothesis.unreadable_fields.includes("params") || hypothesis.invalid_fields.includes("params") ? (
        <p data-field="params">
          {t("views.loop_detail.params.unreadable")} {hypothesis.unreadable_fields.includes("params") ? <CannotRead /> : <Invalid />}
        </p>
      ) : null}
      {hypothesis.unreadable_fields.includes("ranges") || hypothesis.invalid_fields.includes("ranges") ? (
        <p data-field="ranges">
          {t("views.loop_detail.ranges.unreadable")} {hypothesis.unreadable_fields.includes("ranges") ? <CannotRead /> : <Invalid />}
        </p>
      ) : null}
      {hypothesis.ranges_not_listed === 0 ? null : (
        <p className="hint" data-ranges-more="true">
          {t("views.loop_detail.ranges.more", { count: String(hypothesis.ranges_not_listed) })}
        </p>
      )}
    </>
  );
}

function HypothesisPart({ hypothesis, n }: { hypothesis: Hypothesis; n: number }) {
  const t = useT();
  if (hypothesis.availability === "not_recorded") {
    return (
      <p className="none" data-hypothesis="not_recorded">
        {t("views.loop_detail.hypothesis.not_recorded")}
      </p>
    );
  }
  const cannot = (name: Hypothesis["unreadable_fields"][number]) => hypothesis.unreadable_fields.includes(name);
  const invalid = (name: Hypothesis["invalid_fields"][number]) => hypothesis.invalid_fields.includes(name);
  return (
    <div data-hypothesis={hypothesis.availability}>
      {hypothesis.availability === "unreadable" ? (
        <p className="notice notice-unreadable" role="note">
          {t("views.loop_detail.hypothesis.unreadable")}
        </p>
      ) : null}
      {hypothesis.availability === "invalid" ? (
        <p className="notice notice-warn" role="note">
          {t("views.loop_detail.hypothesis.invalid")}
        </p>
      ) : null}
      <dl className="facts">
        <Fact label={t("views.loop_detail.hypothesis.model")} term="field.model_id">
          <Stored unreadable={cannot("model_name")} invalid={invalid("model_name")} text={hypothesis.model_name} />
        </Fact>
        <Fact label={t("views.loop_detail.hypothesis.expected")} term="field.loop_expected">
          <Stored unreadable={cannot("expected_metric")} invalid={invalid("expected_metric")} text={hypothesis.expected_metric} />{" "}
          <Stored unreadable={cannot("expected_direction")} invalid={invalid("expected_direction")} text={hypothesis.expected_direction} />
        </Fact>
        <Fact label={t("views.loop_detail.hypothesis.min_effect")} term="metric.min_effect">
          {invalid("min_effect") ? (
            <Invalid />
          ) : hypothesis.min_effect_withheld ? (
            <span data-withheld="min_effect">{t("views.loop_detail.hypothesis.min_effect_withheld")}</span>
          ) : (
            <MeasureValue measure={hypothesis.min_effect} />
          )}
        </Fact>
        <Fact label={t("views.loop_detail.hypothesis.scope_paths")} term="field.loop_scope_paths">
          {cannot("scope_paths") ? <CannotRead /> : invalid("scope_paths") ? <Invalid /> : <Count n={hypothesis.scope_paths} />}
        </Fact>
      </dl>
      <Params hypothesis={hypothesis} n={n} />
    </div>
  );
}

/** The sentences of a proposal: never their words. The marker names the stored bytes; the length counts characters. */
function Sentences({ sentences, n }: { sentences: readonly Sentence[]; n: number }) {
  const t = useT();
  if (sentences.length === 0) return null;
  return (
    <table className="rows" data-loop-sentences="true">
      <caption>{t("views.loop_detail.sentences.caption", { n: String(n) })}</caption>
      <thead>
        <tr>
          <Col term="field.loop_sentence">{t("views.loop_detail.sentences.col_part")}</Col>
          <Col term="field.loop_sentence_marker">{t("views.loop_detail.sentences.col_marker")}</Col>
          <Col term="field.loop_sentence_length">{t("views.loop_detail.sentences.col_length")}</Col>
        </tr>
      </thead>
      <tbody>
        {sentences.map((s) => (
          <tr key={s.part} data-sentence={s.part} data-availability={s.availability}>
            <th scope="row">{t(PARTS[s.part])}</th>
            <td>{s.availability === "unreadable" ? <CannotRead /> : s.availability === "invalid" ? <Invalid /> : <Identifier text={s.text_digest} />}</td>
            <td>{s.availability === "unreadable" ? <CannotRead /> : s.availability === "invalid" ? <Invalid /> : <Count n={s.text_length} />}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Point({ item }: { item: LoopIteration }) {
  const t = useT();
  const points = item.range_points;
  const closed = item.range_closed;
  const cannot = (name: ProposalField) => item.unreadable_fields.includes(name);
  return (
    <>
      {item.progress !== "range_admitted" ? null : (
        <Fact label={t("views.loop_detail.proposal.range_points")} term="field.points_drawn">
          <span data-range-points={points === null || points === undefined ? "unknown" : String(points)}>
            {points === null || points === undefined ? t("views.loop_detail.proposal.range_unknown") : String(points)}{" "}
            {closed === true
              ? t("views.loop_detail.proposal.range_closed")
              : closed === false
                ? t("views.loop_detail.proposal.range_open")
                : t("views.loop_detail.proposal.range_openness_unknown")}
          </span>
        </Fact>
      )}
      {cannot("range_point") ? (
        <Fact label={t("views.loop_detail.proposal.range")} term="field.proposal_range">
          <CannotRead />
        </Fact>
      ) : item.range_proposal === null || item.range_proposal === undefined ? null : (
        <Fact label={t("views.loop_detail.proposal.range")} term="field.proposal_range">
          {t("views.loop_detail.proposal.range_of", { n: String(item.range_proposal) })}
        </Fact>
      )}
      {cannot("study_trial") ? (
        <Fact label={t("views.loop_detail.proposal.study_trial")} term="field.trial">
          <CannotRead />
        </Fact>
      ) : item.study_trial === null || item.study_trial === undefined ? null : (
        <Fact label={t("views.loop_detail.proposal.study_trial")} term="field.trial">
          {String(item.study_trial)}
        </Fact>
      )}
      {cannot("study_status") ? (
        <Fact label={t("views.loop_detail.proposal.study_status")} term="field.status">
          <CannotRead />
        </Fact>
      ) : item.study_status === null || item.study_status === undefined ? null : (
        <Fact label={t("views.loop_detail.proposal.study_status")} term="field.status">
          <StatusBadge status={item.study_status} />
        </Fact>
      )}
      {cannot("workflow") ? (
        <Fact label={t("views.loop_detail.proposal.workflow")} term="concept.workflow">
          <CannotRead />
        </Fact>
      ) : item.workflow_id === null || item.workflow_id === undefined ? null : (
        <Fact label={t("views.loop_detail.proposal.workflow")} term="concept.workflow">
          <ResourceLink kind="workflow" id={item.workflow_id} unreadable={item.workflow_recorded ? undefined : t("views.loop_detail.proposal.workflow_missing")} />
          {temporalOf(item) === null ? null : (
            <>
              {" "}
              <TemporalLink compact ids={temporalOf(item) as TemporalTarget} />
            </>
          )}
        </Fact>
      )}
    </>
  );
}

/** The Temporal workflow of a proposal's trial, only when its workflow has events in the ledger (it ran in Temporal) and the record holds its id (and the run id, if it does). */
function temporalOf(item: LoopIteration): TemporalTarget | null {
  if (!item.workflow_recorded || item.workflow_id === null || item.workflow_id === undefined) return null;
  const ids = { workflow: item.workflow_id, run: item.workflow_run_id };
  return linkable(ids) ? ids : null;
}

function Proposal({ item }: { item: LoopIteration }) {
  const t = useT();
  const n = item.proposal;
  const codes = item.refusal_codes;
  const hasTrial = item.loop_trial !== null && item.loop_trial !== undefined;
  const cannot = (name: ProposalField) => item.unreadable_fields.includes(name);
  return (
    <article className="panel" data-proposal={String(n)} data-progress={item.progress} data-integrity={item.integrity}>
      <Heading level={4} term="concept.loop_proposal">
        {t("views.loop_detail.proposal.title", { n: String(n) })}
      </Heading>
      {item.integrity === "unreadable" ? (
        <p className="notice notice-unreadable" role="note">
          {t("views.loop_detail.proposal.unreadable")}
        </p>
      ) : null}
      <dl className="facts">
        <Fact label={t("views.loop_detail.proposal.progress")} term="field.loop_progress">
          <span data-progress-text="true">{t(PROGRESS[item.progress])}</span>
          {cannot("action") ? (
            <span data-field="action">
              {" "}
              {t("views.loop_detail.proposal.action_unreadable")} <CannotRead />
            </span>
          ) : null}
        </Fact>
        <Fact label={t("views.loop_detail.proposal.proposer")} term="field.loop_proposer">
          <Stored unreadable={cannot(FIELD.proposer)} text={item.proposer} />
        </Fact>
        {codes.length === 0 && !cannot("refusal_codes") ? null : (
          <Fact label={t("views.loop_detail.proposal.refusals")} term="field.loop_refusal">
            {cannot("refusal_codes") ? <CannotRead /> : null}
            <ul className="plain" data-refusals="true">
              {codes.map((c, i) => (
                <li key={`${c}-${String(i)}`}>
                  <code data-i18n-skip="true">{c}</code>
                </li>
              ))}
            </ul>
          </Fact>
        )}
        {item.claim_differs === false ? null : (
          <Fact label={t("views.loop_detail.proposal.claim")} term="field.loop_claim">
            {item.claim_differs === true ? (
              <span data-claim-differs="true">{t("views.loop_detail.proposal.claim_differs")}</span>
            ) : (
              <span data-claim-differs="unknown">{t("views.loop_detail.proposal.claim_unknown")}</span>
            )}
          </Fact>
        )}
        {hasTrial ? (
          <Fact label={t("views.loop_detail.proposal.trial")} term="field.loop_trial">
            <Count n={item.loop_trial} />
          </Fact>
        ) : null}
        <Fact label={t("views.loop_detail.proposal.attempts")} term="field.loop_attempts">
          <MeasureValue measure={item.attempt_count} />
        </Fact>
        {item.progress === "adopted" || item.progress === "kept" || cannot("verdict") ? (
          <Fact label={t("views.loop_detail.proposal.verdict")} term="field.loop_verdict">
            {cannot("verdict") ? (
              <CannotRead />
            ) : item.verdict === null || item.verdict === undefined ? (
              <NotRecorded />
            ) : (
              <span data-verdict={item.verdict}>{t(VERDICTS[item.verdict])}</span>
            )}
          </Fact>
        ) : null}
        {cannot("failure_class") ? (
          <Fact label={t("views.loop_detail.proposal.failure")} term="field.loop_failure">
            <CannotRead />
          </Fact>
        ) : item.failure_class === null || item.failure_class === undefined ? null : (
          <Fact label={t("views.loop_detail.proposal.failure")} term="field.loop_failure">
            <code data-i18n-skip="true">{item.failure_class}</code>
          </Fact>
        )}
        <Point item={item} />
      </dl>
      {hasTrial ? (
        <Values item={item} />
      ) : (
        <p className="none" data-no-values={item.progress === "unknown" ? "unknown" : "no_trial"}>
          {item.progress === "unknown" ? t("views.loop_detail.proposal.values_unknown") : t("views.loop_detail.proposal.no_trial")}
        </p>
      )}
      {item.hypothesis === null || item.hypothesis === undefined ? null : <HypothesisPart hypothesis={item.hypothesis} n={n} />}
      <Sentences sentences={item.sentences} n={n} />
    </article>
  );
}

function Proposals({ data }: { data: LoopDetailAnswer }) {
  const t = useT();
  const older = data.iterations_not_listed;
  return (
    <Part
      id="loop-proposals"
      term="concept.loop_proposal"
      title={t("views.loop_detail.proposals.title")}
      // a count that is not a number (the record is cut or an event cannot be read) is never said as "no proposal"
      empty={
        data.iterations.length === 0 && older === 0
          ? data.events_truncated || (data.iteration_count.reason !== null && data.iteration_count.reason !== undefined)
            ? t("views.loop_detail.proposals.none_read")
            : t("views.loop_detail.proposals.empty")
          : null
      }
    >
      <p className="hint" data-sentences-note="true">
        {t("views.loop_detail.proposals.sentences_note")}
      </p>
      {older === 0 ? null : (
        <p className="notice notice-warn" role="note" data-not-listed={String(older)}>
          {t("views.loop_detail.proposals.not_listed", { count: String(older) })}
        </p>
      )}
      {data.iterations.some((item) => temporalOf(item) !== null) ? <TemporalNotes /> : null}
      <LegendScope>
        {data.iterations.map((item) => (
          <Proposal key={item.proposal} item={item} />
        ))}
      </LegendScope>
    </Part>
  );
}

function ParameterSearch({ data }: { data: LoopDetailAnswer }) {
  const t = useT();
  const search = data.search;
  return (
    <Part id="loop-search" term="concept.search" title={t("views.loop_detail.search.title")} empty={null}>
      {data.search_state === "read" && search !== null && search !== undefined ? (
        <>
          <p data-withheld-values="true">
            {t("views.loop_detail.search.withheld")}
            <InfoChip term="metric.withheld_values" /> <MeasureValue measure={data.withheld_values} />
          </p>
          <p data-not-listed-values="true">
            {t("views.loop_detail.search.not_listed")}
            <InfoChip term="metric.not_listed_values" /> <MeasureValue measure={data.not_listed_values} />
          </p>
          <SearchCard search={search} self />
        </>
      ) : data.search_state === "read" ? (
        <p className="notice notice-unreadable" role="note" data-search-state="unreadable">
          {t(SEARCH.unreadable)}
        </p>
      ) : (
        <p className={data.search_state === "not_a_search" ? "none" : "notice notice-unreadable"} role="note" data-search-state={data.search_state}>
          {t(SEARCH[data.search_state])}
        </p>
      )}
    </Part>
  );
}

function Body({ data }: { data: LoopDetailAnswer }) {
  const t = useT();
  const request = requestOfLoop(data.loop_id);
  return (
    <>
      <Notices data={data} />
      <Facts data={data} />
      <Counts data={data} />
      <Start data={data} />
      <Proposals data={data} />
      <ParameterSearch data={data} />
      <Related id="loop-related">
        <p>
          {t("views.loop_detail.related.request")}{" "}
          {request === null ? <NotRecorded /> : <ResourceLink kind="experiment" id={request} />}
        </p>
      </Related>
    </>
  );
}

/** What every dev value on this screen is, said in every state of the screen. */
function OptimismNotice() {
  const t = useT();
  return (
    <p className="notice notice-warn" role="note" data-testid="optimism-notice">
      {t(OPTIMISM_NOTICE_KEY)}
      <InfoChip term="concept.optimistic_dev_value" />
    </p>
  );
}

/** One experiment loop: per proposal what was proposed (never its words) and what became of it, why it stopped, and its search. */
export function LoopDetail() {
  const t = useT();
  const { loop } = useParams();
  return (
    <DetailScreen
      kind="loop"
      id={loop}
      titleId="loop-detail-title"
      title={t("views.loop_detail.title")}
      term="screen.loop_detail"
      notice={<OptimismNotice />}
      trail={(id) => [
        { label: t("views.loop_detail.trail_development"), path: "/development" },
        { label: id === "" ? t("views.loop_detail.not_a_loop") : shortId(id) },
      ]}
      useRead={useLoopDetail}
    >
      {(data) => <Body data={data} />}
    </DetailScreen>
  );
}
