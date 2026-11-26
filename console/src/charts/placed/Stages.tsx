import type { WorkflowItem } from "../../api/client";
import { flowStagesOf } from "../adapters";
import { StageFlow } from "../StageFlow";

/** The stages of one workflow run with their status and time, as the stage table of the same card lists them. */
export function StageFlowOf({ workflow, title = "Stages of this run", level = 4 }: { workflow: WorkflowItem; title?: string; level?: 3 | 4 }) {
  return (
    <div data-placed="stage-flow" data-workflow={workflow.workflow_id}>
      <StageFlow
        title={title}
        term="concept.chart_stage_flow"
        level={level}
        stages={flowStagesOf(workflow.stages)}
        emptyText="The workflow recorded no stage."
      />
    </div>
  );
}
