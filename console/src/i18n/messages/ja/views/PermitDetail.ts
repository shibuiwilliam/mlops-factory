import type { permitDetail as english } from "../../en/views/PermitDetail";

export const permitDetail: Record<keyof typeof english, string> = {
  "views.permit_detail.title": "permit",
  "views.permit_detail.trail_release": "release",
  "views.permit_detail.not_a_permit": "（permit ID ではありません）",
  "views.permit_detail.note_before":
    "Release permit はここでは閲覧のみです。permit の発行と失効は CLI（",
  "views.permit_detail.note_after":
    "）または review 画面（:8200）で、それぞれ独自の認証のもとで行います。コンソールにはどちらの操作部品もありません。",
  "views.permit_detail.permit_id": "permit ID",
  "views.permit_detail.case": "ケース",
  "views.permit_detail.candidate": "候補",
  "views.permit_detail.not_recorded": "記録なし",
  "views.permit_detail.entry_title": "permit とその状態",
  "views.permit_detail.entry_caption": "permit",
  "views.permit_detail.operations_title": "この permit を使った操作",
  "views.permit_detail.operations_empty": "この permit を名指しする配備・ロールバックの操作はありません。",
  "views.permit_detail.operations_caption": "この permit を使った操作（新しい順）",
  "views.permit_detail.operations_more": "最新の操作だけを新しい順に一覧にしています。",
  "views.permit_detail.releases_title": "この permit を名指しする release の記録",
  "views.permit_detail.releases_empty": "この permit を名指しする release の記録はありません。",
  "views.permit_detail.releases_caption": "この permit を名指しする release の記録（新しい順）",
  "views.permit_detail.releases_more": "最新の release の記録だけを新しい順に一覧にしています。",
};
