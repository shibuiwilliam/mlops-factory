import type { CaseItem } from "../api/client";
import { Col } from "./Col";
import { useT } from "../i18n/I18nProvider";
import { Fact } from "./Fact";
import { LegendScope } from "./InfoChip";
import { MeasureList, MeasureValue } from "./MeasureValue";

/**
 * The facts of one case (Cases screen and the case's own screen): baseline and comparison models (links to the
 * models of that case), the current and newest candidate (links to the candidates), the number of candidates and
 * the route generation. A value that is not measured says so with its reason and is not a link.
 */
export function CaseFacts({ item }: { item: CaseItem }) {
  const t = useT();
  const model = { kind: "model", owner: item.case } as const;
  const candidate = { kind: "candidate" } as const;
  return (
    <dl className="facts">
      <Fact label={t("components.case.field_baseline")} term="metric.baseline_model">
        <MeasureValue measure={item.baseline_model} resource={model} />
      </Fact>
      <Fact label={t("components.case.field_comparison")} term="metric.comparison_model">
        <MeasureList measures={item.comparison_models} empty={t("components.case.no_comparison")} resource={model} />
      </Fact>
      <Fact label={t("components.case.field_current")} term="metric.current_candidate">
        <MeasureValue measure={item.current_candidate} resource={candidate} />
      </Fact>
      <Fact label={t("components.case.field_newest")} term="metric.newest_candidate">
        <MeasureValue measure={item.newest_candidate} resource={candidate} />
      </Fact>
      <Fact label={t("components.case.field_candidates")} term="metric.candidate_count">
        <MeasureValue measure={item.candidate_count} />
      </Fact>
      <Fact label={t("components.case.field_route_generation")} term="metric.route_generation">
        <MeasureValue measure={item.route_generation} />
      </Fact>
    </dl>
  );
}

/** The contracts of one case: name, version and digest (a contract has no detail screen, so its digest is not a link). */
export function ContractsTable({ item }: { item: CaseItem }) {
  const t = useT();
  return (
    <LegendScope>
      <table>
        <caption>{t("components.case.contracts_caption", { case: item.case })}</caption>
        <thead>
          <tr>
            <Col term="field.contract">{t("components.case.col_contract")}</Col>
            <Col term="metric.contract_version">{t("components.case.col_version")}</Col>
            <Col term="metric.contract_digest">{t("components.case.col_digest")}</Col>
          </tr>
        </thead>
        <tbody>
          {item.contracts.length === 0 ? (
            <tr>
              <th scope="row">{t("components.case.no_contract_name")}</th>
              <td colSpan={2}>{t("components.case.no_contract")}</td>
            </tr>
          ) : (
            item.contracts.map((contract) => (
              <tr key={contract.name}>
                <th scope="row">{contract.name}</th>
                <td>
                  <MeasureValue measure={contract.version} />
                </td>
                <td>
                  <MeasureValue measure={contract.digest} />
                </td>
              </tr>
            ))
          )}
        </tbody>
      </table>
    </LegendScope>
  );
}
