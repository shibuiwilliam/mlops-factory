import type { trackingExperiment as english } from "../../en/views/TrackingExperiment";

export const trackingExperiment: Record<keyof typeof english, string> = {
  "views.tracking_experiment.title": "MLflow の実験",
  "views.tracking_experiment.trail_tracking": "トラッキング",
  "views.tracking_experiment.not_an_experiment": "実験の識別子ではありません",
  "views.tracking_experiment.unreadable": "保管された実験の行を完全には読めませんでした。",
  "views.tracking_experiment.experiment_id": "実験の識別子",
  "views.tracking_experiment.experiment_name": "実験の名前",
  "views.tracking_experiment.kind": "種類",
  "views.tracking_experiment.lifecycle": "ライフサイクル",
  "views.tracking_experiment.run_count": "有効な run の数",
  "views.tracking_experiment.deleted_run_count": "削除した run の数",
  "views.tracking_experiment.created": "作成",
  "views.tracking_experiment.updated": "更新",
  "views.tracking_experiment.runs_title": "この実験の run",
  "views.tracking_experiment.runs_loading": "run を読み込んでいます…",
  "views.tracking_experiment.runs_unreadable_what": "この実験の run の一覧",
  "views.tracking_experiment.runs_empty": "この実験には run がありません。",
  "views.tracking_experiment.pager_title": "run の一覧",
};
