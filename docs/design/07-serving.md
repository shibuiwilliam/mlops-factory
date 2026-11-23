# 推論・配備・A/Bテスト

> CLAUDE.md §8 から分割（2026-11-14）。目的・制約の正本の一部であり、要約はCLAUDE.mdにある。

ケース別`Predictor`はモデルと前処理を一体でロードし、型付きbatchを受けて型付き予測を返す。推薦はランキング、予測はhorizon付き数値、分類はclass/scoreを返す。オンラインとバッチはこの実装を共有し、同一入力に対する一致を検査する。

通常はMLflow `127.0.0.1:5001`、router `:8000`、Blue `:8101`、Green `:8102`、運用・レビューAPI `:8200`を使う。すべてloopback限定、衝突時は他プロセスを停止せず失敗する。運用APIは推論APIから分離し、認証・Origin/CSRF対策を持つ。起動前のdigest検査、`/livez`、warm-up後の`/readyz`を実装し、開発用auto-reloadはデモに使わない。

バッチは入力snapshot・candidate・設定からjob keyを作り、chunkごとのcheckpointと行IDを持つ。出力は一時領域へ書き、検査済みmanifestの原子的確定で公開する。再開時に行を重複させず、失敗行とcoverageを明示する。

Blue-Greenはslotの配置方式、A/Bはトラフィック割付方式である。両者を同じ状態変数へ押し込めない。Greenを起動・warm-up・互換性検査し、shadowまたはA/Bで検証後、routerのroute世代をcompare-and-swapで切り替える。旧slotはin-flight処理をdrainして保持する。復旧は重みだけでなく前処理・閾値・schema・routeを含むrelease束を戻す。MLflow aliasの更新は追従処理にする。

A/Bは`experiment_id + salt + subject_id`の安定hashで割り付け、確率、assignment、実際のexposure、fallback、outcomeを別々に記録する。推薦は顧客単位、他ケースは契約で単位を固定する。subject不明時の扱いも固定する。主指標、MDE、alpha、検出力、必要標本数、固定終了時点、ガードレール、ラベル成熟期間を開始前に定める。主解析は当初割付に従うITTとし、fallback利用者を都合よく除外しない。途中の安全停止は可能だが、日次p値の覗き見で勝者を決めない。SRM（想定割付比との不一致）と欠損・重複を検査する。

履歴再生では、観測されていない施策の反実仮想報酬は作れない。ラベルが介入に依存しない予測課題は予測損失を比較し、推薦CTR等は明示的な合成応答モデルで機構を検証する。合成実験の結果は`simulated`、実効果の判断は`inconclusive`と区別する。

推論記録は運用APIへの短い同期書込みでdurable化してから成功応答する。記録基盤が利用不能なら、未記録の成功予測を返さず明示的に503とする。推論前にrequestの冪等キー、入力digest、選択releaseと割付を予約し、完了結果も保存して再送に返す。再送途中の配備切替で別releaseへ移さない。長文・画像・顧客履歴は本文に保存せず、アクセス制限された入力参照と必要最小限の特徴量要約を残す。

**M7で加えた推論（実装済み、backendと非同期job）**：推論の実装（backend）をモデル族ごとに測定して選び（V01–V03）、候補は`candidate.v2`の`inference_backend`に記録する。job方式の非同期推論（`/v1/jobs`）は、`--jobs on`で起動したserving workerだけが提供し、実体はTemporalのworkflowで、activityはrouterを通して推論する（V04）。バッチは`factory batch submit`のworkflowで動く（J05）。release・割付・durable記録・起動モデル数は[ADR-0070](../dev/adr/0070-tabular-models-and-serving-backends.md)のDの規則に従う。全件の回帰（T07）は未実施。詳細は[16-serving-backends](16-serving-backends.md)。
