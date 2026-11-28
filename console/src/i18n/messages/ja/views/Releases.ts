import type { releases as english } from "../../en/views/Releases";

export const releases: Record<keyof typeof english, string> = {
  "views.releases.title": "release と配備",
  "views.releases.loading": "release を読み込み中…",
  "views.releases.routes_title": "ルート: Blue/Green の slot とルートの世代",
  "views.releases.routes_none": "API はルートを一覧にしませんでした。",
  "views.releases.routes_caption": "各ケースのルート",
  "views.releases.active_title": "進行中の操作",
  "views.releases.active_unreadable_what": "進行中の操作",
  "views.releases.active_none": "進行中の release 操作はありません。",
  "views.releases.active_caption": "進行中の操作",
  "views.releases.records": "release の記録",
  "views.releases.operations": "配備とロールバックの操作",
  "views.releases.permits": "permit",
  "views.releases.permits_note": "状態を判別できない permit は、有効ではなく unknown として表示します。",
  "views.releases.experiments": "A/B 実験",
};
