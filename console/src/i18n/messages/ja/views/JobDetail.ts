import type { jobDetail as english } from "../../en/views/JobDetail";

export const jobDetail: Record<keyof typeof english, string> = {
  "views.job_detail.title": "ジョブ",
  "views.job_detail.trail_ledger": "台帳",
  "views.job_detail.trail_async_jobs": "推論ジョブ",
  "views.job_detail.not_a_job": "（ジョブ ID ではありません）",
  "views.job_detail.kind_ledger": "台帳のジョブ（stage、学習、取消: 台帳自身の作業の記録）",
  "views.job_detail.kind_async": "非同期の推論ジョブ（ジョブ API の記録: 状態と件数のみ）",
  "views.job_detail.kind_batch": "バッチの推論ジョブ（行とチャンクの状態と件数のみ）",
  "views.job_detail.job_id": "ジョブ ID",
  "views.job_detail.kind_of_job": "ジョブの種類",
  "views.job_detail.ledger_title": "台帳のジョブ",
  "views.job_detail.ledger_hint": "ID・操作・状態のみ: ジョブの入力と結果は表示しません。",
  "views.job_detail.ledger_caption": "台帳のジョブ",
  "views.job_detail.async_title": "非同期の推論ジョブ",
  "views.job_detail.batch_title": "バッチジョブ",
  "views.job_detail.case": "ケース",
  "views.job_detail.not_recorded": "記録なし",
  "views.job_detail.workflows_label": "このジョブを実行した stage を持つパイプライン workflow",
  "views.job_detail.workflows_unreadable":
    "読み取れません: workflow イベントを読み取れなかったため、それらについては何も述べません（「なし」という意味ではありません）。",
  "views.job_detail.workflows_none": "なし: このジョブを名指しする workflow の stage はありません",
};
