import type { workflowDetail as english } from "../../en/views/WorkflowDetail";

export const workflowDetail: Record<keyof typeof english, string> = {
  "views.workflowDetail.title": "パイプラインの workflow",
  "views.workflowDetail.not_a_workflow_id": "（workflow の ID ではありません）",
  "views.workflowDetail.temporal_server": "Temporal サーバー:",
  "views.workflowDetail.related.case": "ケース",
  "views.workflowDetail.related.not_recorded": "記録なし",
  "views.workflowDetail.related.requests": "試行をここで実行した改善要求",
  "views.workflowDetail.related.requests_unreadable":
    "読み取れません: 探索の試行を読み取れなかったため、それらについては何も述べません（「なし」ではありません）。",
  "views.workflowDetail.related.requests_none": "なし: この workflow を名指しする改善要求の探索試行はありません",
  "views.workflowDetail.related.jobs": "各 stage の台帳上のジョブ",
  "views.workflowDetail.related.jobs_unreadable":
    "読み取れません: 台帳のジョブを読み取れなかったため、各 stage のジョブにはリンクしていません（「なし」ではありません）。",
  "views.workflowDetail.related.jobs_none": "台帳に存在するものはありません",
};
