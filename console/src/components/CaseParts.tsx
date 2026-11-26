import type { CaseItem } from "../api/client";
import { Col } from "./Col";
import { Fact } from "./Fact";
import { LegendScope } from "./InfoChip";
import { MeasureList, MeasureValue } from "./MeasureValue";

/**
 * The facts of one case (Cases screen and the case's own screen): baseline and comparison models (links to the
 * models of that case), the current and newest candidate (links to the candidates), the number of candidates and
 * the route generation. A value that is not measured says so with its reason and is not a link.
 */
export function CaseFacts({ item }: { item: CaseItem }) {
  const model = { kind: "model", owner: item.case } as const;
  const candidate = { kind: "candidate" } as const;
  return (
    <dl className="facts">
      <Fact label="Baseline model" term="metric.baseline_model">
        <MeasureValue measure={item.baseline_model} resource={model} />
      </Fact>
      <Fact label="Comparison models" term="metric.comparison_model">
        <MeasureList measures={item.comparison_models} empty="The API listed no comparison model." resource={model} />
      </Fact>
      <Fact label="Current candidate" term="metric.current_candidate">
        <MeasureValue measure={item.current_candidate} resource={candidate} />
      </Fact>
      <Fact label="Newest candidate" term="metric.newest_candidate">
        <MeasureValue measure={item.newest_candidate} resource={candidate} />
      </Fact>
      <Fact label="Candidates" term="metric.candidate_count">
        <MeasureValue measure={item.candidate_count} />
      </Fact>
      <Fact label="Route generation" term="metric.route_generation">
        <MeasureValue measure={item.route_generation} />
      </Fact>
    </dl>
  );
}

/** The contracts of one case: name, version and digest (a contract has no detail screen, so its digest is not a link). */
export function ContractsTable({ item }: { item: CaseItem }) {
  return (
    <LegendScope>
      <table>
        <caption>Contracts of {item.case}</caption>
        <thead>
          <tr>
            <Col term="field.contract">Contract</Col>
            <Col term="metric.contract_version">Version</Col>
            <Col term="metric.contract_digest">Digest</Col>
          </tr>
        </thead>
        <tbody>
          {item.contracts.length === 0 ? (
            <tr>
              <th scope="row">none</th>
              <td colSpan={2}>The API listed no contract for this case.</td>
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
