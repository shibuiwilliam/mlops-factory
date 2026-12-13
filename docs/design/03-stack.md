# 採用する構成

> CLAUDE.md §4 から分割（2026-11-14）。目的・制約の正本の一部であり、要約はCLAUDE.mdにある。

製品名の選定と依存バージョンの実証を区別する。以下を採用し、正確なバージョン・Python patch・モデルrevision・ライセンスを初期スパイクで確認して`uv.lock`と資産manifestに固定する。設計時点で組合せ全体を動作検証したとは主張しない。

| 責務 | 採用OSS・ライブラリ | 選定理由・境界 |
|---|---|---|
| 環境・CLI | uv、Python、Typer、Pydantic、PyYAMLのsafe loader | lock付きの実行と型付きの境界。YAMLから任意Pythonを復元しない |
| 品質 | pytest、Hypothesis、Ruff（注釈の必須を含む）、ty（型検査。M13でmypyから移行し、mypyは依存から外した）、pip-audit | 契約、性質、故障回復を機械検査。型検査の設定が無いことは失敗として扱う |
| データ | pandas、NumPy、SciPy、PyArrow、openpyxl | CSV/Parquet/小規模XLSX。巨大な追加基盤を要しない |
| データ・DAGの版管理 | Git、Temporal（workflow・stage cache。DVCは2026-11-21に退役）、ローカルファイル | 入力と依存に基づく工程再実行。stage cacheをバックアップ扱いしない |
| 表形式ML | scikit-learn、skops | 前処理をPipelineへ含め、CPUで学習可能。永続化の型を明示的に制限 |
| 画像・NLP | PyTorch、torchvision、timm、sentence-transformers、huggingface-hub、safetensors | 小型モデル、重みrevision固定、外部推論API不要 |
| 実験・モデル登録 | MLflow、専用SQLite、ローカルartifact store | 実験UIとモデル版管理。RegistryにDB backendを使う |
| 制御・ジョブ・監査 | SQLite、標準subprocess、psutil、filelock | 単一ホストに限定した小さな状態機械と監督プロセス |
| オンライン・運用API | FastAPI、Uvicorn、httpx | 共通契約をHTTP公開。重い推論をイベントループから分離 |
| バッチ推論 | 共通Predictor、Parquet、CLI worker | オンラインと同じモデル束と変換処理を使用 |
| 集計・監視 | DuckDB、Evidently、matplotlib | Parquetを読み、EDA・品質・driftのHTML/JSONを生成 |
| リネージ | OpenLineage Python client/schema、ローカルJSONイベント | Job/Run/Datasetを記録。専用サーバは不要 |
| 人手レビュー | FastAPIの小さなローカルHTML画面 | ラベル訂正・保留・配備承認と監査を一つの契約で実装 |

パイプラインのDAGと実行はTemporalのworkflow（J04でDVCを退役）、MLflowは実験とRegistry、Factory controllerは予算・承認・外側の状態遷移を担当する。再試行の責任を重複させない。Kubernetes、Kubeflow、Ray、Kafka、Redis、Feast、外部DB、常設GPUは初期構成に含めない。

MLflowのDBとFactoryの制御DBは分ける。DuckDBは不変Parquetの分析に使い、複数プロセスが更新する制御台帳にはしない。MLflow Registryのaliasは可変参照であり、配備時は数値versionとartifact digestを固定する。[MLflow backend](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/)、[Registry](https://mlflow.org/docs/latest/ml/model-registry/)、[DVC pipelines](https://doc.dvc.org/user-guide/pipelines)

```mermaid
flowchart LR
    H[人間: 目的・契約・承認] --> C[契約とタスク]
    C --> A[Claude Code: 実装・仮説・診断]
    A --> T[型付きCLIと開発ハーネス]
    T --> W[Factory controller: 状態・予算・停止]
    W --> P[Temporal workflow: 取得・検査・変換・学習]
    P --> M[MLflowと固定された候補束]
    M --> E[固定版の受入評価器]
    E --> R[配備許可とrelease controller]
    R --> S[RouterとBlue/Green・Batch]
    S --> F[推論記録・遅延ラベル・人手レビュー]
    F --> W
    F --> K[工場改善の回帰ケース]
    K --> T
```

## M7で変えた構成（実装済み、[ADR-0067](../dev/adr/0067-m7-plan.md)）

上の表と図は、M7の後の**現行**の構成である。M7（[m7.md](../dev/plan/m7.md)）で次のとおり変えた。2026-11-22時点で28件中26件がdone。K05（文書）は作成中、T07（全件回帰）は未実施。実測と限界は[m7-results](../dev/report/m7-results.md)。

| 責務 | M7で変えた後 | 範囲と限界 | 詳細 |
|---|---|---|---|
| パイプラインの定義・実行 | Temporalのworkflow（`CasePipelineWorkflow`）・stage activity。再実行の判定はstage cache。DVCは退役（J04、同値の検査の後） | `factory pipeline run`は1回に1ケース。`pipeline status`・`cancel`は作っていない（`factory temporal workflow status｜cancel`を使う） | [15](15-orchestration-and-tuning.md)、ADR-0068 |
| パラメータ探索 | Optuna（`TUNABLES`の範囲の内側、devの検証分割だけ） | anomaly_demoとforecast_demoだけ。並列trialとprunerは無い | [15](15-orchestration-and-tuning.md)、ADR-0069 |
| 表形式ML | ＋dependency group `tabular`（XGBoost・LightGBM。native形式、pickleなし） | fraud_demoとforecast_demoに候補を追加。dev評価だけで、受入評価は実行していない | [16](16-serving-backends.md)、ADR-0070 |
| 推論 | `InferenceBackend`をモデル族ごとに測定して選び、候補が`candidate.v2`に記録する。非同期job API（`/v1/jobs`）を追加。M5の候補は`legacy` | serving frameworkは採らなかった（設計判断。測定していない）。既定はnative（ONNXが速い族があっても既定は変えていない） | [16](16-serving-backends.md)、ADR-0070 |
| ブラウザの入口 | ＋管理コンソール（`console/`のTypeScript、`127.0.0.1:8300`のFastAPI backend） | 読取りの画面と、既存policyを通す操作。review操作は保留と却下だけ（訂正・承認は未実装） | [17](17-management-console.md)、ADR-0071 |

Temporalは`127.0.0.1`のdev serverを単一構成で使い（開発用。HAや本番向けではない）、Docker・外部DB・clusterにしない。再試行の責任は重複させない（学習は自動retryしない）。Kubernetes等を使わない方針は変わらない。

**M16・M17で加えたもの（[ADR-0083](../dev/adr/0083-plugin-project-environment.md)、[ADR-0084](../dev/adr/0084-m17-versioned-changes.md)）**：状態の正本は`tasks/V06.yaml`・`tasks/V07.yaml`・`tasks/V09.yaml`・`tasks/V12.yaml`（いずれもdone）。上の表の採用は変えていない。

- **依存の固定**：`uv.lock`の解決の対象にLinux arm64（`pyproject.toml`の`[tool.uv]`の`environments`）を足した（V09）。macOSで入るものは変えていない（Mac 2種で印を評価して確かめる）。Linux専用に足したのは19 packageで、Linux aarch64ではtorchがCUDA版に解決されるので、既定のcontainerのimageには`vision`・`nlp`の群を入れない。
- **Docker**：containerのComputeRunner（V09）だけが、このMacのDocker Desktop（linux/arm64）を使う。imageは`uv.lock`のLinux arm64の解決からhashを確かめて作り（base imageはdigestで固定）、内容のdigestで識別する。containerで実行してよい操作は今は無い（人の決定）。Temporal・外部DB・clusterをDockerにしない方針（下の段落）は変わらない。
- **cloud**：cloudのSDKは足していない（依頼者の決定）。S3互換のObjectStore（V07、`src/mlops_factory/adapters/s3/`）とremoteのComputeRunner（V12、`src/mlops_factory/adapters/remote/`）は、標準libraryのHTTP（S3の署名SigV4も標準library）で書き、偽の転送とloopbackのserverで試験した。実cloud・実S3・HTTPSでの動作は未確認。どちらも既定はlocalのままで、composition rootの設定で人が選ぶ。
- **plugin**：torchの表形式のplugin（V06、`plugins/torch_tabular/`）は、本体の固定済みのtorchを実行の環境`project`で使い、依存を足していない。
