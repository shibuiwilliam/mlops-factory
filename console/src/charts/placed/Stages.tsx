import type { WorkflowItem } from "../../api/client";
import { useT } from "../../i18n";
import { flowStagesOf } from "../adapters";
import { StageFlow } from "../StageFlow";

/** The stages of one workflow run with their status and time, as the stage table of the same card lists them. */
export function StageFlowOf({ workflow, title, level = 4 }: { workflow: WorkflowItem; title?: string; level?: 3 | 4 }) {
  const t = useT();
  return (
    <div data-placed="stage-flow" data-workflow={workflow.workflow_id}>
      <StageFlow
        title={title ?? t("charts.stages.title")}
        term="concept.chart_stage_flow"
        level={level}
        stages={flowStagesOf(t, workflow.stages)}
        emptyText={t("charts.stages.empty")}
      />
    </div>
  );
}
