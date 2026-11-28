import type { ledger as english } from "../../en/views/Ledger";

export const ledger: Record<keyof typeof english, string> = {
  "views.ledger.title": "台帳",
  "views.ledger.budget": "予算",
  "views.ledger.loading_budget": "予算を読み込み中…",
  "views.ledger.budget_none": "ダッシュボードは予算の行を返しませんでした（予約も上限もありません）。",
  "views.ledger.budget_caption": "予算の予約と上限",
  "views.ledger.case": "ケース",
  "views.ledger.all_cases": "すべてのケース",
  "views.ledger.state": "状態",
  "views.ledger.all_states": "すべての状態",
  "views.ledger.aggregates_title": "キューの集計",
  "views.ledger.aggregates_none": "ダッシュボードはキューの集計を返しませんでした。",
  "views.ledger.aggregates_caption": "キューの集計",
  "views.ledger.jobs_title": "ジョブ",
  "views.ledger.jobs_note": "ID・操作・状態のみ: ジョブの入力と結果は表示しません。",
};
