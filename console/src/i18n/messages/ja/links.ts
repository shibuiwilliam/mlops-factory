import type { links as english } from "../en/links";

/** The Japanese words of resource links, breadcrumbs and detail screens (Y25). The keys are exactly those of English. */
export const links: Record<keyof typeof english, string> = {
  "links.kind.case": "ケース",
  "links.kind.model": "モデル",
  "links.kind.candidate": "候補",
  "links.kind.release": "リリース",
  "links.kind.workflow": "パイプラインのworkflow",
  "links.kind.experiment": "改善要求",
  "links.kind.permit": "permit",
  "links.kind.job": "ジョブ",

  "links.why.no_id": "{kind}のidが記録されていません",
  "links.why.marker": "コンソールはここにマーカーだけを表示しています。値は{kind}のidの形ではありません",
  "links.why.no_case": "このモデルを持つケースが示されていないため、開く先がありません",
  "links.why.not_of_case": "{id} は {case} のモデルではありません",
  "links.why.not_shaped": "{kind}のidの形ではないため、開く先がありません",
  "links.resource.plain": "（開ける詳細画面はありません: {reason}）",
  "links.resource.open": "{kind} {id} を開く",

  "links.breadcrumb.aria": "パンくずリスト",
  "links.detail.not_found_title": "見つかりません",
  "links.detail.not_found_body":
    "コンソールには、このidの{kind}がありません。もともと存在しなかったか、元になった記録が失われた可能性があります。代わりに何かを表示することはしていません。上の経路から一覧へ戻ってください。",
  "links.detail.loading": "{kind}を読み込み中…",
  "links.detail.invalid_id": "アドレスのidが{kind}のidの形ではないため、何も要求していません。",

  "links.related.title": "関連するリソース",
  "links.part.unreadable": "読み取れません: {title}を読み取れなかったため、これらについては何も述べません（「なし」という意味ではありません）。",
  "links.not_provided": "未提供",
  "links.not_stopped": "停止していません",
  "links.candidates.col_candidate": "候補",
  "links.candidates.col_model": "モデル",
  "links.candidates.col_frozen_at": "固定日時",
  "links.candidates.col_integrity": "整合性",
  "links.workflows.col_workflow": "workflow",
  "links.workflows.col_status": "状態",
  "links.workflows.col_trainings": "新規の学習",
  "links.workflows.col_cache_hits": "キャッシュヒット",
  "links.workflows.col_started": "開始",
  "links.loops.col_loop": "ループ",
  "links.loops.col_state": "最後に記録された状態",
  "links.loops.col_stopped": "停止の理由",
  "links.loops.col_trials": "試行",
};
