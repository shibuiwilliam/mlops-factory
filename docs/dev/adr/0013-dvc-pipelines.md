# ADR-0013: DVCパイプライン、cache、排他workspace

- 状態：廃止（[ADR-0068](0068-temporal-orchestration.md)で置き換え。DVCは2026-11-21のJ04で退役）
- 実装：`src/mlops_factory/pipelines/{stage,runner,repro_job}.py`、`src/mlops_factory/objects.py`、`pipelines/<case>/{dvc.yaml,params.yaml}`（生成物）、`.dvc/config`
- 注記（2026-11-22）：DAGと実行はTemporalのworkflow（`pipelines/<case>/pipeline.yaml`）に移り、`dvc.yaml`・`dvc.lock`・`.dvc/`は廃止した。同値の検査は[m7-j04-equivalence](../report/m7-j04-equivalence.md)。以下の本文は廃止の前の決定の記録として残す（現行の記述ではない）。

## 決定

- **DAG**：`validate → split → features → train → predict_dev`。各工程は`python -m mlops_factory.pipelines.stage <stage> --case <case>`で、宣言した入力だけを読み`.factory/work/<case>/`にだけ書く。
- **受入集合はDAGへ入れない**：`split`はD02の分割manifestを検証してtrain/devだけをworkへcopyする（operator配下・acceptance・assignmentは読まない）。
- **未実装のcaseを成功扱いしない**：`train`/`predict_dev`はU01–U06が実装するまで終了コード69で失敗し、`dvc repro`全体が失敗になる。cacheの検証用に、テスト専用の`fixture`パイプラインだけが目的変数の平均を出す最小の学習を持つ。
- **cacheの依存**：全工程がstageコード・`data/validate.py`・`uv.lock`に依存し、validateは資産manifest、featuresはdata契約とparamsの`features`、train/predict_devはparamsの`train`と`device`に依存する。時計やネットワークを読む工程はない（cache hitは忠実な再生）。DVCは内容ベースなので、上流が変わっても出力が同一なら下流は再利用される（例：特徴列の変更で目的変数の平均が変わらなければ`predict_dev`は再実行されない）。
- **cache hitの記録**：`dvc status`で実行前のstale工程を取得し、`dvc repro`の出力（`'pipelines/<case>/dvc.yaml:<stage>'`形式の工程名に対応）から実行した工程とcache hitを分けて`pipeline-run.json`に記録する。cache hitを新規学習として報告しない。
- **排他**：caseごとのfile lock（`.factory/locks/pipeline-<case>.lock`）で、workspaceを更新するのは同時に1つだけ。保持中の起動は`PipelineBusy`で拒否する。
- **固定候補は作業出力を参照しない**：凍結はworkの出力を内容アドレスのobject store（`.factory/objects/sha256/…`、一時dir→digest→原子的rename、上書き禁止、読取り専用）へcopyする。以後workが上書きされてもobjectのdigestは変わらない（R02の候補固定が使う）。
- **DVCの設定**：`core.analytics false`・`core.check_update false`（テレメトリ送信なし）、`core.autostage false`、`cache.dir`は`.factory/dvc-cache`（ローカル設定、ADR-0001の保存量計上）。`dvc init`は自動で`git add`するため、利用者のGit indexを変えないよう取り消す（**実装時の不具合**：初回はstageされた状態になり、手で戻した）。
- **executor連携**：operation `pipeline.repro`（`repro_job.py`）はpipelineを実行し、結果を原子的なresult manifestとして書く（W02/W04が検証する）。

## 検証

`tests/integration/test_pipeline.py`（一時git repo：初回5工程→2回目はすべてcache hit、params/device/特徴/データ/目的変数/コード/lockの変更で影響工程だけ再実行、workspaceの排他、object storeの不変、未実装学習の失敗、DAGにacceptanceなし、テレメトリ無効）。
