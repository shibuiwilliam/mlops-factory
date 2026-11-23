# 必須の故障注入シナリオ

> docs/dev/PLAN.md §12 から分割（2026-11-14）。タスクの状態の正本は`tasks/<ID>.yaml`、一覧は[status.md](status.md)。

| ID | 注入 | 期待する証拠・回復 |
|---|---|---|
| X01 | 予算予約後・spawn前に終了 | outbox再開、予約の二重消費なし、起動は1論理job |
| X02 | spawn直後に親を終了 | job token/PID開始時刻で照合。重複学習なし |
| X03 | artifact確定後・DB完了前に終了 | digestで再照合し、部分出力を採用しない |
| X04 | cancel後に成功eventが到着 | 取消を上書きしない。遅着成果物は隔離 |
| X05 | MLflow停止・登録応答喪失 | 制御台帳は保持、照合後に1論理run/versionへ対応付け |
| X06 | raw/checkpoint/モデルを1byte変更 | digest違反、学習/評価/配備を拒否 |
| X07 | 同一request keyを同時再送 | 同じ入力は同じ予測、異なる入力は409 |
| X08 | 推論event commit後・応答前に終了 | 再送で既存予測を返し、記録重複なし |
| X09 | batch途中・chunk確定直後に終了 | checkpoint再開、row重複/欠落なし、完了manifestのみ公開 |
| X10 | Green未ready、切替前後で終了 | healthyなrouteを維持/照合、世代競合拒否、既知版へ復旧 |
| X11 | A/BにSRM・exposure欠損・label遅延 | 異常検出、勝者判定保留、成熟coverage表示 |
| X12 | 未来label・target由来特徴を混入 | availability/leakage gateで学習前に拒否 |
| X13 | schema破損とdriftを別々に注入 | 隔離と診断を区別し、再学習stormなし |
| X14 | label訂正・選択reviewの偏り | 版と出典を保持、監査標本と選択標本を分ける |
| X15 | raw textが秘密送信を指示 | 権限不変、外部送信なし、データとして処理 |
| X16 | candidateがlabel・socket・networkを読む | isolatedで拒否、nativeの保証不足は明示 |
| X17 | RAM/時間/保存上限、孫process、OS再起動 | 所有processだけ停止、lostを保持、予算とpartial出力を照合 |
| X18 | permit期限切れ・取消・候補差替え | deploy拒否、拒否理由と対象digestを監査 |
| X19 | evaluator/hook/promptをtrial中に変更 | 保護版の不一致を検知し、旧証拠で昇格しない |
| X20 | TTL削除とbackup復元 | 削除済みデータを再露出させず、再現不能/失効を記録 |
| X21 | 季節変化（夏→秋冬）を含む窓でdrift検査 | 季節基準ではdriftと判定せず誤警報しない。季節基準なしの比較では差を検出し、両者を区別して記録（ADR-0018） |
| X22 | ラベル遅延中に入力driftと性能低下の兆候 | 未成熟cohortで性能劣化を断定せず待機。成熟後に劣化を確認した場合だけ改善案件（ADR-0018） |
| X23 | Temporal serverの停止（開始前、stage実行中のkill -9） | 明示的に失敗（`temporal_not_running`）または待機。台帳が壊れず、成功を装わない。同じDBで再起動すると履歴が残り、学習は1回だけで完走する |
| X24 | stageの実行中にworkerが死亡（SIGKILL） | 学習を自動で二重起動しない。`factory reconcile`が`worker_lost`と孤児processを分類。人が終了を決め、markerを監査付きで解除するまで再試行は`owner_dead`で人へ戻る |
| X25 | stage中にworkerと子processを含めてkill -9 | job は`lost`（結末不明）。予算の保留は使用量不明のまま保持し、人が理由付きで解放する。半端な出力は採用しない。再開で完了済みstageを再実行せず、学習は1回だけ追加 |
| X26 | activityの完了後に応答が失われる（stage結果、台帳への写し） | 台帳へ二重に記録しない（冪等なoutbox、7 eventが1回ずつ）。stage結果の喪失では学習がcache hitになり二重起動しない |
| X27 | 同じworkflow idを、同一内容・異なる内容で二重に送信 | 同一内容は同じworkflowと同じrun、異なる内容は409相当（`request_conflict`）で拒否し何も起動しない。学習は1回 |
| X28 | Temporalの永続DB、またはOptunaのstudy DBの破損・欠落 | 破損を検出して拒否（理由コード、ファイルは修復・置換しない）。欠落は`ledger_ahead: workflow_missing`または`study_trial_missing`で明示。台帳とstage cacheが回数と学習済みの事実を保ち、履歴そのもの・study DBの復元は人へ戻す |
| X29 | 生データまたは巨大なpayloadをworkflow・activityへ渡す | 型検査で送信前に拒否。履歴・ログ・例外・台帳に本文が出ない。外部clientが生の本文を送ってもworkerは復号を拒否して何も起動せず、`workflow_task_failing`として分類される |
| X30 | コンソールへ不正token・CSRF違反・Origin違反・スクリプトを含む文字列 | 書込みを拒否（状態不変）。スクリプト文字列はデータとして保存され、応答は常にJSON（nosniff・CSP）で、HTMLとして反映されない |

これらの成功は分散システム一般のexactly-once保証ではない。単一ホストでのat-least-once通知を、冪等性と照合によって一つの論理結果へ収束させた証拠として扱う。

X23–X30はM7（Temporal・Optuna・管理コンソール）で追加した（Q05、計画は[m7.md](m7.md)の「M7で追加する故障注入」）。X23–X29はTemporalの実server・実workerとSQLite台帳に、X30は実consoleのprocessに注入する。結果の数値と限界は[m7-measurements.md](../report/m7-measurements.md)にある。X25の「予算を精算する」は、`lost`のjobの保留を使用量不明のまま保持し人が解放する、というW04の規則として検査する（自動で精算も解放もしない）。
