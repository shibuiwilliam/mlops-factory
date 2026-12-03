# M13・M14の結果（開発の速さとty、ports・adapters・plugin host）

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`、一覧は[status.md](../plan/status.md)。この文書は状態を主張しない。決定は[ADR-0078](../adr/0078-development-speed-and-ty.md)と[ADR-0079](../adr/0079-ports-adapters-plugins.md)、計画は[m13.md](../plan/m13.md)と[m14.md](../plan/m14.md)。2026-12-04に記録した。

## 全件回帰

| task | 結果 | pytest（全層） | 件数（unit・integration・scenarios・security） |
|---|---|---|---|
| T13（M13） | 通過（`tasks/evidence/T13.json`） | 2,013.9秒 | 6,849・2,751・87・411 |
| T14（M14） | 通過（`tasks/evidence/T14.json`） | 1,891.0秒 | 6,929・2,753・87・411 |

どちらも`factory check --static`を含み、静かでないMac（別のprojectの負荷）で単独で実行した。

## M13（開発の待ち時間とty）

- 実装したtask：H16、G05、I01〜I12、K15、T13。
- 測定は[m13-speed.md](m13-speed.md)。全件回帰の壁時計は31.7分（基準値42.3分。1回の測定で、負荷は基準値より高い）。画面taskのfeature verifyのpytestは240.6秒で、目標の150秒には届かなかった。
- mypyは依頼者の決定で依存から外し、ty 1.0.0に替えた（失う検査はADR-0078に記録）。

## M14（ports・adapters・plugin host）

- 実装したtask：P02〜P09、T14（P01は前に完了）。
- 実装の形と、口へ移さなかった場所の理由は、[設計19](../../design/19-ports-and-plugins.md) §8に書いた。
- 層の境界の検査（P02）は、理由つきの許可一覧と、循環の数の上限を持つ。一覧は減らす方向にだけ変えられる。M14の終わりの数：MLflowの直接の利用5か所、Temporalの直接の利用6か所（P08の前は8か所）。
- pluginのhostはdevだけで、許可一覧（`contracts/plugins/allow-list.yaml`）は空のまま、人が持つ。残る限界は設計19 §4。

## 限界と、決めていないこと

- application層（`runtime`・`release`・`approval`・`orchestration.cli`）は、口を使わずに今の実装を直接使う。`composition`をimportすると循環の上限を超えるので、注入の口はM17で扱う。
- P02の基準値（許可一覧と上限）は保護されていない試験fileにある。1回の編集で、違反と上限の両方を足せる。
- P05で残した循環（explainからservingの固定されたloader、loopsとtuningの実行時の辺）はM17へ送った。
- ObjectStoreの`put`は、時間の上限を超えた後に公開されうる（結果は不明として扱う）。ExperimentTrackerとOrchestratorも、時間の上限を超えた呼び出しがthreadの中で続きうる。
- I03で変異試験を別のfileへ移したので、古いtaskのverifyはそれを実行しない（全件回帰は実行する。`tasks/**`は変えていない）。
- I05のworkstealの評価は行っていない。M12の全件回帰T12は未実行のまま。
- 負荷が高いMac（load average 18〜43）では、時間の上限を持つ試験が失敗しうる。I02の入れ子のpytestとP09の孫processの試験で起きた。P09は事象を待つ形に直した。I02の試験は、負荷が高いときの`factory check`で失敗することがある（T13・T14では通った）。
