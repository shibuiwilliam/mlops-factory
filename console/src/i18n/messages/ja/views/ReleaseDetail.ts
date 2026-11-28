import type { releaseDetail as english } from "../../en/views/ReleaseDetail";

export const releaseDetail: Record<keyof typeof english, string> = {
  "views.release_detail.title": "release",
  "views.release_detail.trail_release": "release",
  "views.release_detail.not_a_release": "（release ID ではありません）",
  "views.release_detail.release_id": "release ID",
  "views.release_detail.case": "ケース",
  "views.release_detail.candidate": "候補",
  "views.release_detail.permit": "permit",
  "views.release_detail.not_recorded": "記録なし",
  "views.release_detail.route_slot": "ルートの slot",
  "views.release_detail.slot_current": "ルートは現在この release を提供しています",
  "views.release_detail.slot_retained":
    "ルートは、未完了のキーのためにこの release を保持しています（Blue/Green のもう一方の slot）",
  "views.release_detail.slot_not_routed": "読み取れたケースのルートは、この release を名指ししていません",
  "views.release_detail.slot_unknown":
    "ルートの文書を読み取れなかったか、ケースに現在のルートがありません。slot については何も分かりません",
  "views.release_detail.entry_title": "release の記録",
  "views.release_detail.entry_empty":
    "この ID の release の記録は書かれていません。以下の操作とルートにだけ名前が現れます。",
  "views.release_detail.entry_caption": "release の記録",
  "views.release_detail.operations_title": "この release を名指しする配備とロールバックの操作",
  "views.release_detail.operations_empty": "この release を名指しする操作はありません。",
  "views.release_detail.operations_caption": "この release を名指しする操作（新しい順）",
  "views.release_detail.operations_more":
    "最新の50件の操作だけを新しい順に一覧にしています（ロールバックが最新です）。それより古いものは含まれません。",
  "views.release_detail.routes_title": "ケースのルート: Blue/Green の slot",
  "views.release_detail.routes_empty": "この release のケースに公開されたルートはありません。",
  "views.release_detail.routes_caption": "この release のケースのルート",
  "views.release_detail.jobs_title": "この release で実行された推論ジョブ",
  "views.release_detail.jobs_empty": "この release を名指しする非同期ジョブやバッチジョブはありません。",
  "views.release_detail.jobs_unreadable_async":
    "読み取れません: 非同期ジョブのストアを読み取れなかったため、一覧のジョブはもう一方のストアのものだけです。",
  "views.release_detail.jobs_unreadable_batch":
    "読み取れません: バッチジョブのテーブルを読み取れなかったため、一覧のジョブはもう一方のストアのものだけです。",
  "views.release_detail.jobs_more": "最新のジョブだけを一覧にしています。",
  "views.release_detail.permit_title": "この release が名指しする permit",
  "views.release_detail.permit_not_named": "この release は permit を名指ししていません。",
  "views.release_detail.permit_absent": "この release は permit を名指ししていますが、対応する permit の行が見つかりませんでした。",
  "views.release_detail.permit_caption": "この release が名指しする permit",
};
