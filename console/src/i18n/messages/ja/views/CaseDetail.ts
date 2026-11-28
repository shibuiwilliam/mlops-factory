import type { caseDetail as english } from "../../en/views/CaseDetail";

export const caseDetail: Record<keyof typeof english, string> = {
  "views.case_detail.title": "ケース",
  "views.case_detail.trail_cases": "ケース",
  "views.case_detail.not_a_case": "（ケースではありません）",
  "views.case_detail.stages_unreadable":
    "読み取れません: パイプラインの workflow を読み取れなかったため、stage を描画していません（「なし」という意味ではありません）。",
  "views.case_detail.stages_title": "最新のパイプライン workflow の stage",
  "views.case_detail.stages_empty": "このケースのパイプライン workflow の記録がないため、stage を描画していません。",
  "views.case_detail.stages_newest_unreadable":
    "読み取れません: 最新の workflow の記録を読み取れないため、stage を描画していません。",
  "views.case_detail.newest_workflow": "最新の workflow:",
  "views.case_detail.routes_title": "このケースのルート",
  "views.case_detail.routes_empty": "API はこのケースのルートを一覧にしませんでした。",
  "views.case_detail.routes_caption": "{case} のルート",
  "views.case_detail.only_newest": "最新のものだけを一覧にしています。",
  "views.case_detail.candidates_title": "最新の候補",
  "views.case_detail.candidates_empty": "このケースの候補の記録はありません。",
  "views.case_detail.candidates_caption": "{case} の最新の候補",
  "views.case_detail.candidates_all": "{case} のすべての候補",
  "views.case_detail.releases_title": "最新の release の記録（新しい順）",
  "views.case_detail.releases_empty": "このケースの release の記録はありません。",
  "views.case_detail.releases_caption": "{case} の最新の release の記録",
  "views.case_detail.releases_all": "{case} のすべての release の記録",
  "views.case_detail.workflows_title": "最新のパイプライン workflow",
  "views.case_detail.workflows_empty": "このケースのパイプライン workflow の記録はありません。",
  "views.case_detail.workflows_caption": "{case} の最新のパイプライン workflow",
  "views.case_detail.workflows_all": "{case} のすべての workflow",
  "views.case_detail.loops_title": "最新の実験ループ",
  "views.case_detail.loops_empty": "このケースの実験ループの記録はありません。",
  "views.case_detail.loops_caption": "{case} の最新の実験ループ",
  "views.case_detail.loops_all": "{case} のすべてのループ",
};
