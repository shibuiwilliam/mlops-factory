import type { shell as english } from "../en/shell";

export const shell: Record<keyof typeof english, string> = {
  "shell.title": "MLOps Factory コンソール",
  "shell.brand": "MLOps Factory コンソール",
  "shell.who.unknown": "操作の主体は不明です",
  "shell.who.operating": "操作は {actor} · {role} として実行されます",
  "shell.who.read_only": "閲覧のみ · 操作の主体なし",
  "shell.nav.aria": "画面の一覧",
  "shell.main.aria": "画面",
  "shell.not_found": "見つかりません",
  "shell.view_failed.title": "この画面を表示できませんでした。",
  "shell.view_failed.body":
    "コンソールのほかの部分には影響しません。上のバーは引き続き操作の実行主体を示し、ほかの画面も使えます。別の画面を選ぶか、このページを再読み込みしてもう一度お試しください。",
  // @generated screens:nav-labels begin (from screens.json: uv run python -m mlops_factory.console.screens --write)
  "shell.nav.getting_started": "はじめに",
  "shell.nav.overview": "概要",
  "shell.nav.cases": "ケース",
  "shell.nav.models": "モデル",
  "shell.nav.release": "リリース",
  "shell.nav.inference": "推論",
  "shell.nav.monitoring": "監視とレビュー",
  "shell.nav.ledger": "台帳",
  "shell.nav.operations": "操作",
  "shell.nav.pipelines": "パイプライン",
  "shell.nav.search": "検索",
  "shell.nav.development": "開発",
  "shell.nav.async_jobs": "推論ジョブ",
  "shell.nav.quick": "クイック",
  "shell.nav.tracking": "トラッキング",
  "shell.nav.evaluations": "評価",
  "shell.nav.data": "データとレポート",
  "shell.nav.activity": "活動",
  // @generated screens:nav-labels end
};
