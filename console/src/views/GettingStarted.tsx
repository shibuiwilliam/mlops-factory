import { OPERATION_NAMES } from "../api/operations";
import { Heading } from "../components/Heading";
import { InfoChip } from "../components/InfoChip";
import { Num, Time } from "../format";
import { GlossaryLookup } from "../gettingStarted/GlossaryLookup";
import { useRich } from "../gettingStarted/rich";
import { ScreenLink } from "../gettingStarted/ScreenLink";
import { ScreenMap } from "../gettingStarted/ScreenMap";
import {
  COMMANDS,
  NUMBER_EXAMPLES,
  OPERATIONS_PATH,
  OPERATION_GUIDE,
  REVIEW_PORT,
  TIME_EXAMPLE,
  WALKTHROUGH,
} from "../gettingStarted/content";
import { useT } from "../i18n";
import { NAV, navKey } from "../nav";

/**
 * Getting Started (Y19, ADR-0073 decision 8): static text, no read of the API. It says what the console can and cannot
 * do, a three-minute walkthrough, a map of the screens (drawn in the chart frame, with its table), how to read the
 * Project and Model, the chips, the numbers and the times, how to operate (there is no login), and the entrance to the
 * glossary. The list of operations comes from the registry of `api/operations.ts`, not from a copy written here. Every
 * sentence is a message of the catalog (`gettingStarted.*`, Y27): the page reads in the language of the address.
 */
export function GettingStarted() {
  const t = useT();
  const rich = useRich();
  const labelOf = (path: string): string => {
    const item = NAV.find((entry) => entry.path === path);
    return item === undefined ? path : t(navKey(item));
  };
  /** The screens that show the console's reads: every screen of the navigation but this one. */
  const readScreens = NAV.filter((item) => item.path !== "/getting-started")
    .map((item) => t(navKey(item)))
    .join(t("gettingStarted.list_sep"));
  const code = (text: string) => <code>{text}</code>;
  return (
    <section aria-labelledby="getting-started-title" data-testid="getting-started">
      <Heading level={2} id="getting-started-title" term="screen.getting_started">
        {t("shell.nav.getting_started")}
      </Heading>
      <p className="hint">{t("gettingStarted.intro")}</p>

      <section aria-labelledby="start-scope" data-section="scope">
        <Heading level={3} id="start-scope" term="concept.start_scope">
          {t("gettingStarted.scope.title")}
        </Heading>
        <p>
          <strong>{t("gettingStarted.scope.can")}</strong>
        </p>
        <ul>
          <li>{t("gettingStarted.scope.can_view", { screens: readScreens })}</li>
          <li>{t("gettingStarted.scope.can_operate", { operations: labelOf(OPERATIONS_PATH), count: OPERATION_NAMES.length })}</li>
        </ul>
        <p>
          <strong>{t("gettingStarted.scope.cannot")}</strong>
        </p>
        <ul data-testid="cannot-do">
          <li>{t("gettingStarted.scope.cannot_raw")}</li>
          <li>{t("gettingStarted.scope.cannot_acceptance")}</li>
          <li>{t("gettingStarted.scope.cannot_promote", { release: labelOf("/release") })}</li>
          <li>
            {rich(
              "gettingStarted.scope.cannot_permit",
              { issue: code(COMMANDS.permitIssue), revoke: code(COMMANDS.permitRevoke) },
              { port: REVIEW_PORT },
            )}
          </li>
          <li>{t("gettingStarted.scope.cannot_criteria")}</li>
          <li>{t("gettingStarted.scope.cannot_labels", { port: REVIEW_PORT })}</li>
        </ul>
      </section>

      <section aria-labelledby="start-walkthrough" data-section="walkthrough">
        <Heading level={3} id="start-walkthrough" term="concept.start_walkthrough">
          {t("gettingStarted.walk.title")}
        </Heading>
        <ol data-testid="walkthrough">
          {WALKTHROUGH.map((step, index) => (
            <li key={`${String(index)}-${step.path}`}>
              {rich("gettingStarted.walk.item", {
                screen: (
                  <ScreenLink path={step.path} label={labelOf(step.path)}>
                    {labelOf(step.path)}
                  </ScreenLink>
                ),
                text: t(step.text),
              })}
            </li>
          ))}
        </ol>
      </section>

      <ScreenMap />

      <section aria-labelledby="start-project" data-section="project">
        <Heading level={3} id="start-project" term="control.project">
          {t("gettingStarted.project.title")}
        </Heading>
        <ul>
          <li>{t("gettingStarted.project.cases")}</li>
          <li>{rich("gettingStarted.project.model", { chip: <InfoChip term="control.model" /> })}</li>
          <li>{rich("gettingStarted.project.address", { query: code("?project=…&model=…") })}</li>
          <li>{t("gettingStarted.project.global")}</li>
        </ul>
      </section>

      <section aria-labelledby="start-chips" data-section="chips">
        <Heading level={3} id="start-chips" term="concept.info_chip">
          {t("gettingStarted.chips.title")}
        </Heading>
        <ul>
          <li>{t("gettingStarted.chips.open")}</li>
          <li>{t("gettingStarted.chips.operation")}</li>
          <li>{t("gettingStarted.chips.description")}</li>
        </ul>
      </section>

      <section aria-labelledby="start-formats" data-section="formats">
        <Heading level={3} id="start-formats" term="concept.start_formats">
          {t("gettingStarted.formats.title")}
        </Heading>
        <ul>
          <li>{rich("gettingStarted.formats.rounding", { small: code("<0.001") })}</li>
          <li data-testid="number-examples">
            {rich("gettingStarted.formats.examples", {
              numbers: NUMBER_EXAMPLES.map((raw, index) => (
                <span key={raw}>
                  {index === 0 ? "" : t("gettingStarted.list_sep")}
                  <Num value={raw} />
                </span>
              )),
            })}
          </li>
          <li>
            {rich("gettingStarted.formats.time", {
              format: code("yyyy-mm-dd hh:mm:ss (timezone)"),
              example: (
                <span data-testid="time-example">
                  <Time value={TIME_EXAMPLE} />
                </span>
              ),
            })}
          </li>
          <li>{t("gettingStarted.formats.optimistic", { screen: labelOf("/search") })}</li>
        </ul>
      </section>

      <section aria-labelledby="start-operating" data-section="operating">
        <Heading level={3} id="start-operating" term="concept.start_operating">
          {t("gettingStarted.operating.title")}
        </Heading>
        <ul>
          <li>{t("gettingStarted.operating.entry")}</li>
          <li>
            {rich("gettingStarted.operating.subject", {
              serveAs: code(COMMANDS.serveAs),
              actorAdd: code(`${COMMANDS.actorAdd} ${COMMANDS.actorAddArgs}`),
              chip: <InfoChip term="concept.operating_actor" />,
            })}
          </li>
          <li>{rich("gettingStarted.operating.bar", { chip: <InfoChip term="concept.operations_bar" /> })}</li>
          <li>{t("gettingStarted.operating.no_caller_check")}</li>
          <li>{rich("gettingStarted.operating.subject_changed", { code: code("subject_changed") })}</li>
        </ul>
        <p>
          {rich("gettingStarted.operating.where", {
            screen: (
              <ScreenLink path={OPERATIONS_PATH} label={labelOf(OPERATIONS_PATH)}>
                {labelOf(OPERATIONS_PATH)}
              </ScreenLink>
            ),
            chip: <InfoChip term="concept.last_operation" />,
          })}
        </p>
        <ul data-testid="operation-list" aria-label={t("gettingStarted.operating.list")}>
          {OPERATION_NAMES.map((name) => (
            <li key={name} data-operation={name}>
              <code>{name}</code>
              <InfoChip term={OPERATION_GUIDE[name].term} /> {t(OPERATION_GUIDE[name].summary)}
              <span data-roles={OPERATION_GUIDE[name].roles.join(" ")}>
                {t("gettingStarted.operating.roles", { roles: OPERATION_GUIDE[name].roles.join(t("gettingStarted.roles_sep")) })}
              </span>
            </li>
          ))}
        </ul>
        <p data-testid="permit-note">
          {rich(
            "gettingStarted.operating.permit",
            {
              issue: code(COMMANDS.permitIssue),
              revoke: code(COMMANDS.permitRevoke),
              serve: code(COMMANDS.permitServe),
              chip: <InfoChip term="concept.permit" />,
            },
            { port: REVIEW_PORT },
          )}
        </p>
      </section>

      <section aria-labelledby="start-glossary" data-section="glossary">
        <Heading level={3} id="start-glossary" term="concept.glossary_lookup">
          {t("gettingStarted.glossary.title")}
        </Heading>
        <p className="hint">{t("gettingStarted.glossary.hint")}</p>
        <GlossaryLookup />
      </section>
    </section>
  );
}
