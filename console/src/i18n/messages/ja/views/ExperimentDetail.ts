import type { experimentDetail as english } from "../../en/views/ExperimentDetail";

export const experimentDetail: Record<keyof typeof english, string> = {
  "views.experiment_detail.title": "改善要求とその実験",
  "views.experiment_detail.trail_development": "開発",
  "views.experiment_detail.not_a_request": "（要求 ID ではありません）",
  "views.experiment_detail.request": "改善要求",
  "views.experiment_detail.case": "ケース",
  "views.experiment_detail.not_recorded": "記録なし",
  "views.experiment_detail.request_state": "要求の状態",
  "views.experiment_detail.created": "作成日時",
  "views.experiment_detail.updated": "更新日時",
  "views.experiment_detail.loops_title": "この要求の実験ループ",
  "views.experiment_detail.loops_empty": "この要求に記録された実験ループはありません。",
  "views.experiment_detail.loops_caption": "この要求の実験ループ（古い順）",
  "views.experiment_detail.searches_title": "パラメータ探索とその試行",
  "views.experiment_detail.searches_empty": "この要求のループでパラメータ探索を実行したものはありません。",
  "views.experiment_detail.budget_title": "この要求の予算",
  "views.experiment_detail.budget_empty": "ダッシュボードには、この要求のスコープの予算の行がありません。",
  "views.experiment_detail.budget_caption": "この要求の予算",
  "views.experiment_detail.workflows_label": "試行が実行されたパイプライン workflow",
  "views.experiment_detail.workflows_unreadable":
    "読み取れません: 台帳の workflow イベントを読み取れなかったため、リンクできる workflow がありません（「なし」という意味ではありません）。",
  "views.experiment_detail.workflows_none": "台帳に存在するものはありません",
};
