# MLOps Factory の構成の全体像（開発者向け）

**この文書は、MLOps Factory 自体を開発・検証する人（と Claude Code）のための構成の地図です（開発者向け）。** 層、依存の向き、データと証拠の流れ、状態機械、プロセスとポート、保護 path、拡張の入口、設計判断の索引を、実在するファイル名で示します。

- 利用者向けの全体像は [MLOPS_FACTORY.md](MLOPS_FACTORY.md) と [README.md](README.md) にあります。
- 仕様の正本は [docs/design/](docs/design/01-purpose.md) です。この文書は仕様を置き換えず、矛盾した場合は仕様と ADR が正本です（[CLAUDE.md](CLAUDE.md) の冒頭の規則）。
- この文書は**状態を主張しません**。タスクの状態の正本は `tasks/<ID>.yaml` の `status` と `tasks/evidence/<ID>.json`、一覧は [docs/dev/plan/status.md](docs/dev/plan/status.md)（生成物）です。
- 開発の進め方は [DEVELOPMENT.md](DEVELOPMENT.md)、全ファイルの分類は [docs/dev/materials.md](docs/dev/materials.md) にあります。

**最初に読む図**

図は、本文を読む前の地図です。仕様の正本は、[docs/design/](docs/design/01-purpose.md) と ADR です。図は簡略化しています。矢印は、それぞれの節で説明した向きです。

- **層の全体図**（2.1 の後）：入口、制御と証拠、実行、推論と運用、管理コンソールの分け方。
- **参照の向き**（4.2 の後）：候補から permit、配備、推論、フィードバックまでの、循環しない参照。
- **改善要求の状態機械**（5.1 の後）：状態と遷移の表を図にしたもの。
- **プロセスとポート**（6 章）：`make demo` の起動の順序と、各ポート。
- **保護 path と hook**（7 章）：保護の範囲と、hook が補助である理由。

## 1 目的と範囲

MLOps Factory は、改善要求を入力として、Claude Code がコード・ML パイプライン・実験を反復し、採否を説明できる証拠付きの ML システム変更を作る工場です（[docs/design/01-purpose.md](docs/design/01-purpose.md)）。検証する仮説は、「明示的な契約、実行ハーネス、有限の改善ループを備えることで、Claude Code による ML 開発を、会話に依存せず中断・再開・検証できる」ことです。

- **範囲**：単一の Mac、ローカル、loopback（127.0.0.1）のみ。6 ケース（anomaly_demo・fraud_demo・forecast_demo・recommendation_demo・vision_demo・nlp_demo）。制御台帳は SQLite、パイプラインは Temporal の dev server、実験と Registry は MLflow（専用の SQLite）、推論の API は FastAPI、管理コンソールは TypeScript の frontend と FastAPI の backend です（[docs/design/03-stack.md](docs/design/03-stack.md)、[docs/design/15-orchestration-and-tuning.md](docs/design/15-orchestration-and-tuning.md)、[docs/design/17-management-console.md](docs/design/17-management-console.md)）。
- **再設計（M14〜M17。状態の正本は`tasks/P02.yaml`〜`tasks/P09.yaml`、`tasks/G06.yaml`〜`tasks/G15.yaml`、`tasks/V05.yaml`〜`tasks/V12.yaml`）**：一つは、コア・周辺・外部接続の口・plugin を分けて cloud と ML ライブラリに対応する構成です（[設計19](docs/design/19-ports-and-plugins.md)、[ADR-0079](docs/dev/adr/0079-ports-adapters-plugins.md)）。M14では口、今のコードを包む local の adapter、composition root、層の境界の検査、dev だけの plugin host を足した。M16では quick のモデル族の記述子、torch の表形式モデルの plugin（plugin の実行の環境 `project`。[ADR-0083](docs/dev/adr/0083-plugin-project-environment.md)）、S3 互換の ObjectStore の adapter を足した。M17では `candidate.v3`、Linux arm64 の lock と container の ComputeRunner、case の記述子、評価器の版 2、remote の ComputeRunner を足した（[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md)）。S3 と remote の実接続（本物の cloud・HTTPS）は未確認です。もう一つは、Claude Code 以外の agent（OpenAI Codex・OpenCode）にも対応する、agent に依存しない操作面です（M15。[設計20](docs/design/20-agent-interfaces.md)、[ADR-0080](docs/dev/adr/0080-agent-neutral-operation.md)、[ADR-0082](docs/dev/adr/0082-agents-and-tiers-in-user-docs.md)）。Codex と OpenCode は今は段 T0（対話・助言）だけです。この文書の以下の記述は、今の構成です。
- **文書の英語版**（M18。[ADR-0081](docs/dev/adr/0081-english-documents-and-comments.md)）：利用者向けの文書、設計、開発者向けの入口の文書に、英語版（`README.en.md` と `docs/en/` の下）があります。正本は日本語の文書のままです。この文書の英語版は [docs/en/ARCHITECTURE.md](docs/en/ARCHITECTURE.md) です。
- **範囲外**：Kubernetes 等のクラスタ、外部の DB、常設 GPU、複数利用者、リモート接続、本番の業務への接続（[docs/design/03-stack.md](docs/design/03-stack.md)、[ADR-0001](docs/dev/adr/0001-project-boundary-and-storage.md)）。例外は、運用者の設定ファイルで選んだときだけ使う S3 互換の ObjectStore と remote の ComputeRunner の adapter です（既定は local。実接続は未確認）。
- **主な入口**は Claude Code です。`make` と `uv run factory …` の CLI は補助の入口で、Claude Code が裏で呼ぶ決定的な層であり、Claude Code を使わない人と自動化の入口でもあります（[ADR-0074](docs/dev/adr/0074-claude-code-first-and-console-i18n.md)）。

## 2 層と依存の向き

### 2.1 層

| 層 | 役割 | 主なモジュール（`src/mlops_factory/` 以下） | 正本・仕様 |
|---|---|---|---|
| 契約・証拠 | 6 種の契約、manifest、canonical JSON と SHA-256、内容で識別される保管、case の記述子（組み込みの 6 ケースの表と、そのプロセスの間だけ登録する plugin の case） | `contracts/`（パッケージ。case の記述子は `src/mlops_factory/contracts/case_descriptors.py`）、`src/mlops_factory/canonical.py`、`src/mlops_factory/objects.py`、`src/mlops_factory/snapshot.py`。契約の実体の data はリポジトリ直下の `contracts/` | [05-contracts-evidence](docs/design/05-contracts-evidence.md)、[ADR-0004](docs/dev/adr/0004-contracts-and-canonical-json.md)、[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md) |
| 制御台帳・予算・権限 | SQLite の台帳（予算、承認、状態、監査の連鎖）、操作ポリシーと判定 | `src/mlops_factory/control/`、`src/mlops_factory/policy/`、`contracts/policy/`（`budgets.yaml`、`operations.yaml`） | [09-feedback-human](docs/design/09-feedback-human.md)、[ADR-0005](docs/dev/adr/0005-operation-policy.md)、[ADR-0009](docs/dev/adr/0009-control-plane.md) |
| 評価 | dev 評価の指標・信頼区間・ゲート、固定版の受入評価器（版 2。予測を保存してから読み戻し、その値から指標を計算する）、評価器の独立の再計算 | `src/mlops_factory/evaluation/`（保存した予測は `src/mlops_factory/evaluation/saved.py`、独立の再計算は `src/mlops_factory/evaluation/recheck.py`） | [06-evaluation](docs/design/06-evaluation.md)、[ADR-0022](docs/dev/adr/0022-evaluation-gates.md)、[ADR-0024](docs/dev/adr/0024-acceptance-evaluator.md)、[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md) |
| 開発のハーネスとループ | タスク検証と証拠、hook、並列開発、有界の開発・実験・運用・工場改善のループ | `src/mlops_factory/harness/`、`src/mlops_factory/loops/`（`src/mlops_factory/loops/dev.py`、`src/mlops_factory/loops/experiment/`、`src/mlops_factory/loops/operations/`、`src/mlops_factory/loops/factory/`、`src/mlops_factory/loops/protected.py`） | [08-harness-loops](docs/design/08-harness-loops.md)、[ADR-0031](docs/dev/adr/0031-bounded-dev-loop.md)、[ADR-0051](docs/dev/adr/0051-experiment-loop.md) |
| パイプラインの実行 | Temporal の workflow と activity、stage cache、バッチと非同期推論の workflow | `src/mlops_factory/orchestration/`、`src/mlops_factory/pipelines/`（stage の処理本体と runner） | [15-orchestration-and-tuning](docs/design/15-orchestration-and-tuning.md)、[ADR-0068](docs/dev/adr/0068-temporal-orchestration.md) |
| パラメータ探索 | Optuna の study。範囲は `TUNABLES` の内側、dev の検証分割だけ | `src/mlops_factory/tuning/` | [ADR-0069](docs/dev/adr/0069-optuna-tuning.md) |
| 実験の追跡とモデル登録 | MLflow Tracking と Model Registry（loopback の server） | `src/mlops_factory/tracking/` | [ADR-0015](docs/dev/adr/0015-mlflow-tracking.md) |
| ケース・データ・候補 | ケース adapter、データの取得・検査・分割・EDA、候補の固定、リネージ、Model Card | `src/mlops_factory/cases/`、`src/mlops_factory/data/`、`src/mlops_factory/lineage/`、`src/mlops_factory/interfaces/` | [04-cases-data](docs/design/04-cases-data.md)、[ADR-0016](docs/dev/adr/0016-candidates-lineage-model-cards.md)、[ADR-0034](docs/dev/adr/0034-m3-case-interfaces.md) |
| 推論・配備 | 1 候補のオンライン推論、推論 backend、ローカル runtime（supervisor・router）、Blue-Green、バッチ、A/B、人の承認 | `src/mlops_factory/serving/`、`src/mlops_factory/backends/`、`src/mlops_factory/tabular/`、`src/mlops_factory/runtime/`、`src/mlops_factory/release/`、`src/mlops_factory/batch/`、`src/mlops_factory/abtest/`、`src/mlops_factory/approval/`（いずれも `src/mlops_factory/` の下） | [07-serving](docs/design/07-serving.md)、[16-serving-backends](docs/design/16-serving-backends.md) |
| 監視・説明・人のフィードバック | ドリフト検知、遅延ラベル、人手レビュー、説明（診断）、観測ダッシュボード、最終受入の報告 | `src/mlops_factory/monitoring/`、`src/mlops_factory/feedback/`、`src/mlops_factory/labeling/`、`src/mlops_factory/explain/`、`src/mlops_factory/obs/`、`src/mlops_factory/report/`（いずれも `src/mlops_factory/` の下） | [12-drift-detection](docs/design/12-drift-detection.md)、[13-explainability](docs/design/13-explainability.md) |
| 管理コンソール | 閲覧と既存 policy を通す操作の画面。開発・実験・推論の記録（quick、MLflow、評価の報告、データと記録、実行の時系列）は読み取りだけ。backend（FastAPI）と frontend（TypeScript） | backend: `src/mlops_factory/console/`。frontend: リポジトリ直下の `console/` | [17-management-console](docs/design/17-management-console.md)、[ADR-0071](docs/dev/adr/0071-management-console.md)、[ADR-0073](docs/dev/adr/0073-console-usability.md) |
| CLI | `factory` の入口（Typer）。利用と開発のコマンドを区別して表示する | `src/mlops_factory/cli/`（`main.py`、`panels.py`）と各パッケージの `cli.py` | [11-commands](docs/design/11-commands.md)、[ADR-0074](docs/dev/adr/0074-claude-code-first-and-console-i18n.md) |
| 外部接続の口・adapter・plugin | 外部とつなぐ口（ports）の型、その実装（local、S3 互換の ObjectStore、container と remote の ComputeRunner）、口ごとに adapter を選ぶ composition root、人が持つ許可一覧で入れる plugin の host（quick のモデル族、本体の外の case） | `src/mlops_factory/ports/`、`src/mlops_factory/adapters/`（`src/mlops_factory/adapters/local/`、`src/mlops_factory/adapters/s3/`、`src/mlops_factory/adapters/container/`、`src/mlops_factory/adapters/remote/`）、`src/mlops_factory/composition.py`、`src/mlops_factory/plugins/`。plugin の配布物はリポジトリ直下の `plugins/`、許可一覧は `contracts/plugins/allow-list.yaml` | [19-ports-and-plugins](docs/design/19-ports-and-plugins.md)、[ADR-0079](docs/dev/adr/0079-ports-adapters-plugins.md)、[ADR-0083](docs/dev/adr/0083-plugin-project-environment.md)、[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md) |
| agent の操作面 | agent に依存しない tool 呼び出しの判定（guard protocol。schema は factory.guard/v1）、agent ごとの adapter（Claude Code・Codex・OpenCode）と process の監督、使用量と agent 別の予算、使い捨ての作業 tree、指示の正本からの生成、型つき操作の broker（MCP） | `src/mlops_factory/agents/`（`guard.py`、`adapter.py`、`supervisor.py`、`usage.py`、`worktree.py`、`render.py`、`broker.py`、`mcp_broker.py`）。指示の正本は `src/mlops_factory/agents/instructions/contract.md`。OS の境界は `src/mlops_factory/isolation/agent_boundary.py` | [20-agent-interfaces](docs/design/20-agent-interfaces.md)、[ADR-0080](docs/dev/adr/0080-agent-neutral-operation.md)、[ADR-0082](docs/dev/adr/0082-agents-and-tiers-in-user-docs.md) |

層どうしの**段階の流れ**を示します（矢印は、データと証拠が次の段階へ進む順序です）。依存の向きではありません。`cli` と `console` から出る矢印は、呼び出しです。

```mermaid
flowchart LR
    CLI[cli] --> CTRL[control 台帳・policy]
    CLI --> ORCH[orchestration Temporal]
    ORCH --> PIPE[pipelines stage]
    PIPE --> CASES[cases・data]
    CASES --> LIN[lineage 候補の固定]
    LIN --> EVAL[evaluation 受入評価器]
    EVAL --> APP[approval permit]
    APP --> REL[release・runtime]
    REL --> SRV[serving・backends]
    SRV --> MON[monitoring・feedback・labeling]
    CONS[console FastAPI] --> CTRL
    CONS --> REL
```

層を次のまとまりに分けた全体図です（まとまりは説明のための区分）。矢印は、主な流れの向きです。依存の厳密な向きは、2.2 と各パッケージのコードを見てください。

```mermaid
flowchart TB
    subgraph ENTRY["入口"]
        CLI["cli（factory の入口。Typer）"]
    end
    subgraph CTRLEV["制御と証拠"]
        CONTR["contracts・canonical（契約と SHA-256）"]
        CTRL["control・policy（台帳・予算・操作の判定）"]
        EVAL["evaluation（受入評価器。保護 path）"]
        LIN["lineage（候補の固定）"]
    end
    subgraph EXEC["実行"]
        ORCH["orchestration（Temporal）"]
        PIPE["pipelines・tuning（学習の工程と Optuna）"]
        CASES["cases・data（ケースとデータ）"]
        TRK["tracking（MLflow の記録と Registry）"]
    end
    subgraph OPS["推論と運用"]
        SERV["serving・backends（1 候補の推論と推論 backend）"]
        REL["runtime・release・approval（supervisor・router・Blue-Green・permit）"]
        BATCH["batch・abtest（バッチ推論と A/B）"]
        MON["monitoring・feedback・labeling（診断・遅延ラベル・人手レビュー）"]
    end
    subgraph CONS["管理コンソール"]
        CSRV["console（FastAPI の backend）"]
        CFRONT["console/（TypeScript の frontend）"]
    end
    CLI --> CTRL
    CLI --> ORCH
    ORCH --> PIPE
    PIPE --> CASES
    PIPE --> TRK
    CONTR -->|"digest で識別"| LIN
    CASES --> LIN
    LIN --> EVAL
    EVAL -->|"permit を経て"| REL
    REL --> SERV
    SERV --> BATCH
    SERV --> MON
    CFRONT --> CSRV
    CSRV --> CTRL
    CSRV --> REL
```

図は層の分け方の簡単な絵です。`src/mlops_factory/` の各パッケージは、3.1 の表にあります。承認（permit）は、2.1 の表と同じく推論・配備の層に置いています（図では、評価から配備へ、permit を経て進みます）。

### 2.2 依存の向き（開発 → 製品だけ）

上の図は依存の向きを示しません。依存の規則は、開発用と製品用の分類で、`tests/unit/test_architecture_boundaries.py` が検査します。製品のコードの中の層の規則は、下の箇条にあります（M14 で足した）。個々のモジュールの import の向きは、それぞれのパッケージのコードを見てください（例：評価は `lineage` の関数を読み、承認は評価と `lineage` を読みます）。

- 分類が `dev`（開発用）のモジュールは、製品のモジュール（`shared`）を import できます。**製品のモジュールは `dev` のモジュールを import しません。** 例外は理由つきの一覧だけで、`tests/unit/test_architecture_boundaries.py` の `ALLOWED` にあります（例：`src/mlops_factory/cli` が `src/mlops_factory/harness`・`src/mlops_factory/loops`・`src/mlops_factory/testing` を読む。`src/mlops_factory/console/e2echeck.py` が `src/mlops_factory/testing` を読む。`src/mlops_factory/report/coverage.py` が `src/mlops_factory/harness` を読む）。使われなくなった例外は検査が失敗するので、一覧は腐りません。
- モジュールの分類の正本は [docs/dev/materials.yaml](docs/dev/materials.yaml) です（上から順に最初に当たった規則が決めます）。読み込みは `mlops_factory.testing.materials` が行い、`tests/unit/test_materials.py` が分類の漏れと未使用の規則を検査します。
- 製品の分類（`shared`）には `src/**`、`console/**`、`contracts/**`、`pipelines/**`、`assets/**`、`fixtures/**`、`docs/design/**` が入ります。`dev` は `docs/dev/**`、`tasks/**`、`tests/**`、`scripts/dev/**`、`.claude/**`、`src/mlops_factory/harness/**`（ただし `src/mlops_factory/harness/claude_adapter.py` は共有）、`src/mlops_factory/testing/**`、`src/mlops_factory/loops/factory/**` と、`src/mlops_factory/loops/` 直下の `*.py`（ただし `src/mlops_factory/loops/__init__.py` と `src/mlops_factory/loops/refusals.py` は共有）です。
- 製品のコードの層（kernel・ports・domain・ml・application・adapters・periphery と、開発用の dev）は `mlops_factory.layout.LAYERS` が決め、許す import の向きは `mlops_factory.layout.LAYER_MAY_IMPORT` にあります。`tests/unit/test_p02_layer_boundaries.py` が検査します（[19-ports-and-plugins](docs/design/19-ports-and-plugins.md)）。agent の操作面（`src/mlops_factory/agents/`）は application、口の実装（`src/mlops_factory/adapters/`）と plugin の host（`src/mlops_factory/plugins/`）は adapters の層です。adapter を import してよい周辺のモジュールは composition root（`src/mlops_factory/composition.py`）だけで、ほかは口の型（`src/mlops_factory/ports/`）を通して使います。
- 共有の面は `src/mlops_factory/interfaces/` にあり、並列開発の間で変えない約束です（`src/mlops_factory/interfaces/batch.py`、`cases.py`、`evaluation.py`、`labeling.py`、`predictor.py`、`tracking.py`）。推論の `Predictor` は、オンラインとバッチで同じものを使います（[07-serving](docs/design/07-serving.md)）。
- 管理コンソールの backend は、判定を再実装しません。操作は既存の policy に委ねます（`src/mlops_factory/console/actions.py`、[17-management-console](docs/design/17-management-console.md) の 4 章）。
- 管理コンソールの読み取り（`src/mlops_factory/console/readmodels/`）は、制御台帳、`.factory` の記録のファイル、MLflow の専用の SQLite などを読みます。`mlflow` は import せず、読み取り専用の接続で読みます。経路の絞り込みの分類は `src/mlops_factory/console/readmodels/scope.py` にあります（[17-management-console](docs/design/17-management-console.md) の 8 章、[ADR-0077](docs/dev/adr/0077-console-visibility.md)）。

## 3 ディレクトリとプロセス

### 3.1 `src/mlops_factory/` のパッケージ

次の表は、`src/mlops_factory/` の直下にあるディレクトリ（パッケージ）です。各行の役割は、各パッケージの冒頭の説明と、対応する ADR・仕様から取りました。冒頭の説明が古い場合は、仕様と ADR を正本にしてください（[10 限界](#10-限界)）。

| パッケージ | 役割 | 分類 |
|---|---|---|
| `src/mlops_factory/abtest/` | A/B の計画、安定 hash による割付、記録、固定期間の解析（[ADR-0049](docs/dev/adr/0049-ab-design-and-analysis.md)、[ADR-0053](docs/dev/adr/0053-online-ab.md)） | 共有 |
| `src/mlops_factory/adapters/` | 口（ports）の実装。今のコードを包む local の実装（`src/mlops_factory/adapters/local/`）、S3 互換の ObjectStore（`src/mlops_factory/adapters/s3/`。SDK なし。V07）、container の ComputeRunner（`src/mlops_factory/adapters/container/`。手元の監督プロセスが job ごとに container を動かす。image は `python -m mlops_factory.adapters.container.image build` で作る。V09）、remote の ComputeRunner（`src/mlops_factory/adapters/remote/`。SDK なし。V12）。組み立ては `composition.py` だけが行い、local 以外は運用者の設定ファイルで選んだときだけ使う（[ADR-0079](docs/dev/adr/0079-ports-adapters-plugins.md)、[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md)、[設計19](docs/design/19-ports-and-plugins.md)） | 共有 |
| `src/mlops_factory/agents/` | agent に依存しない操作面。tool 呼び出しの判定（guard protocol。schema は factory.guard/v1。`guard.py`）、Claude Code・Codex・OpenCode の adapter と入力の変換（`claude_code.py`、`claude_code_adapter.py`、`codex.py`、`opencode.py`、口は `adapter.py`）、process の監督（`supervisor.py`）、使用量の記録（`usage.py`）、使い捨ての作業 tree と二段の取り込み（`worktree.py`）、指示の正本（`src/mlops_factory/agents/instructions/contract.md`）からの生成（`render.py`。`factory agents render`）、型つき操作の broker（`broker.py`、`mcp_broker.py`。`factory agents broker`）（[ADR-0080](docs/dev/adr/0080-agent-neutral-operation.md)、[設計20](docs/design/20-agent-interfaces.md)）。保護 path・共有 path（G06） | 共有 |
| `src/mlops_factory/approval/` | 人の配備許可（permit）の発行・失効・照合、審査画面（`:8200`）、承認の監査（[ADR-0027](docs/dev/adr/0027-release-permits.md)） | 共有 |
| `src/mlops_factory/backends/` | 推論 backend（sklearn・xgboost・lightgbm・numpy・torch・onnx）の登録と検査（[ADR-0070](docs/dev/adr/0070-tabular-models-and-serving-backends.md)） | 共有 |
| `src/mlops_factory/batch/` | バッチ推論。chunk の checkpoint と、原子的な公開（[ADR-0028](docs/dev/adr/0028-batch-inference.md)） | 共有 |
| `src/mlops_factory/bench/` | 性能・資源・再現性の測定の道具（[ADR-0063](docs/dev/adr/0063-benchmarks-and-reproducibility.md)） | 共有 |
| `src/mlops_factory/cases/` | ケースごとの adapter（`anomaly_demo`・`fraud_demo`・`forecast_demo`・`recommendation_demo`・`vision_demo`・`nlp_demo`）。共有のコードはここを入口にする（[ADR-0034](docs/dev/adr/0034-m3-case-interfaces.md)） | 共有 |
| `src/mlops_factory/cli/` | `factory` の CLI（Typer）。`panels.py` が利用と開発の区分を決める | 共有 |
| `src/mlops_factory/console/` | 管理コンソールの backend（FastAPI）。読取りと操作の経路、静的配信、security 検査（[ADR-0071](docs/dev/adr/0071-management-console.md)） | 共有 |
| `src/mlops_factory/contracts/` | 型付き契約、manifest、event、task 定義（Pydantic。v1 は不変で、新しい版を追加する。`candidate.v3` は V08）。case の記述子（`case_descriptors.py`。組み込みの 6 ケースは `BUILTIN_CASES`、plugin の case はそのプロセスの間だけ登録する。V10） | 共有 |
| `src/mlops_factory/control/` | 制御台帳（SQLite）、予算、executor、照合と再起動からの回復（[ADR-0009](docs/dev/adr/0009-control-plane.md)）。保護 path | 共有 |
| `src/mlops_factory/data/` | データの取得、検査、分割、EDA、独自の合成取引の生成（[ADR-0010](docs/dev/adr/0010-data-assets-and-fraud-generator.md)、[ADR-0011](docs/dev/adr/0011-splits-and-point-in-time.md)） | 共有 |
| `src/mlops_factory/discovery/` | 目的から始める開発の砂場（dev の評価だけ。受入・permit・配備・Registry に接続しない。[ADR-0088](docs/dev/adr/0088-goal-driven-discovery.md)）。`goal.py`（`goal.json`。各項目は `confirmed` か `unknown`で、unknown は埋めない）、`profile.py`（目的変数なしの列の集計。データの値を出さない）、`store.py`（ファイルと監査イベント）、`cli.py`（`factory discover init`・`profile`）、`errors.py`、`ids.py` | 共有 |
| `src/mlops_factory/evaluation/` | dev 評価の道具と、固定版の受入評価器（[ADR-0024](docs/dev/adr/0024-acceptance-evaluator.md)）。評価器の版 2（V11）は、保存した予測（`saved.py`）の読み戻しから指標を計算し、独立の再計算（`recheck.py`）を持つ（[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md)）。保護 path | 共有 |
| `src/mlops_factory/explain/` | 固定候補の説明（診断。忠実性の検査つき。[ADR-0043](docs/dev/adr/0043-explanation-library.md)） | 共有 |
| `src/mlops_factory/feedback/` | 遅延ラベルの受付、訂正の ledger、成熟した cohort と snapshot（[ADR-0050](docs/dev/adr/0050-delayed-labels-and-snapshots.md)） | 共有 |
| `src/mlops_factory/harness/` | 開発の harness。タスク検証と証拠、hook、並列開発、trace、失敗の登録（[ADR-0014](docs/dev/adr/0014-parallel-subagents.md)、[ADR-0032](docs/dev/adr/0032-harness-observability.md)）。保護 path | 開発（`claude_adapter.py` だけ共有。製品の実験 loop も使う） |
| `src/mlops_factory/interfaces/` | 並列開発の間で共有する interface（オーケストレータが管理する） | 共有 |
| `src/mlops_factory/isolation/` | `isolated` 評価 profile（Docker）と、その security 検査（[ADR-0062](docs/dev/adr/0062-security-and-isolation.md)）。agent の呼び出しを包む macOS の Seatbelt の OS の境界（`agent_boundary.py`。G10、[ADR-0080](docs/dev/adr/0080-agent-neutral-operation.md)） | 共有 |
| `src/mlops_factory/labeling/` | 人手レビューの queue、審査、監査、ラベル dataset（[ADR-0054](docs/dev/adr/0054-human-review-queue.md)） | 共有 |
| `src/mlops_factory/lifecycle/` | 保持期限、削除、tombstone（[ADR-0062](docs/dev/adr/0062-security-and-isolation.md)、[保持と削除](docs/user/runbooks/retention.md)） | 共有 |
| `src/mlops_factory/lineage/` | 候補の固定、リネージ文書、OpenLineage、Model Card（[ADR-0016](docs/dev/adr/0016-candidates-lineage-model-cards.md)） | 共有 |
| `src/mlops_factory/loops/` | 有界ループ。開発（`src/mlops_factory/loops/dev.py`）、実験（`src/mlops_factory/loops/experiment/`）、運用（`src/mlops_factory/loops/operations/`）、工場改善（`src/mlops_factory/loops/factory/`）。保護の検査は `src/mlops_factory/loops/protected.py` | 開発と共有が混在（[materials.yaml](docs/dev/materials.yaml) の規則を参照） |
| `src/mlops_factory/monitoring/` | ドリフト検知（`src/mlops_factory/monitoring/drift/`）と監視のシナリオ（`src/mlops_factory/monitoring/scenarios/`）（[ADR-0019](docs/dev/adr/0019-drift-detection.md)、[ADR-0020](docs/dev/adr/0020-drift-usecases.md)） | 共有 |
| `src/mlops_factory/obs/` | 観測の補助。読取り専用の集計ダッシュボード（`src/mlops_factory/obs/dashboard/`）と log（[ADR-0057](docs/dev/adr/0057-observability-dashboard.md)） | 共有 |
| `src/mlops_factory/orchestration/` | Temporal による pipeline、バッチ、非同期推論、探索の workflow と activity（[ADR-0068](docs/dev/adr/0068-temporal-orchestration.md)）。stage cache（`stagecache.py`。鍵の版 3 は OS・arch・container の image の digest を含む。V09） | 共有 |
| `src/mlops_factory/pipelines/` | stage の処理本体と runner。`factory pipeline run` の経路（Temporal が呼ぶ） | 共有 |
| `src/mlops_factory/plugins/` | plugin の manifest・配布物の digest・人が持つ許可一覧の照合と、別 process での実行（dev だけ。受入評価には使わない。[ADR-0079](docs/dev/adr/0079-ports-adapters-plugins.md)）。manifest の実行の環境は `stdlib`（既定）か `project`（本体の固定済みの venv の site-packages を path の末尾に足す。torch の plugin が使う。V06、[ADR-0083](docs/dev/adr/0083-plugin-project-environment.md)） | 共有 |
| `src/mlops_factory/policy/` | 操作ポリシーと判定関数（[ADR-0005](docs/dev/adr/0005-operation-policy.md)）。保護 path | 共有 |
| `src/mlops_factory/ports/` | 外部とつなぐ口の型と約束（Protocol・値の型・例外だけで、実装を持たない。[設計19](docs/design/19-ports-and-plugins.md) §3） | 共有 |
| `src/mlops_factory/quick/` | Quick modeling（表形式データの dev の評価だけの砂場）。`cli.py`（`factory quick` の 4 つの命令）、`pipeline.py`（10 手順の統合）、`intake.py`（取り込みの安全）、`profile.py`（列の理解と screen）、`split.py`（quick 専用の分割）、`features.py`、`models.py`、`families.py`（族の宣言。V05）、`torch_family.py`（plugin の族 `torch_mlp`。V06）、`boosters.py`、`metrics.py`、`tune.py`（探索）、`final.py`（test は 1 回）、`record.py`（MLflow と台帳）、`report.py`、`charts.py`、`manifest.py`、`steps.py`（checkpoint と再開）、`asset.py`（`--asset hf:<id>` の入力の解決と検証。取得はしない。D06）、`text_embed.py`（`--text-column`・`--encoder`：固定した取得済みの encoder と plugin `text-embed` で文章の列を埋め込む。D07）、`guard.py`（排他・kill switch・監査）、`errors.py`、`results.py`、`request.py`、`limits.py`、`ids.py`（いずれも `src/mlops_factory/quick/` の下）。[ADR-0076](docs/dev/adr/0076-quick-modeling.md)、[設計18](docs/design/18-quick-modeling.md) | 共有 |
| `src/mlops_factory/release/` | Blue-Green の配備。Green の起動と検査、route の切替、drain、rollback、復旧（[ADR-0030](docs/dev/adr/0030-blue-green-release.md)） | 共有 |
| `src/mlops_factory/report/` | 最終受入の道具。coverage 表、Model Card と Data Card、報告（[ADR-0064](docs/dev/adr/0064-final-acceptance-tooling.md)） | 共有 |
| `src/mlops_factory/runtime/` | ローカル runtime。supervisor（`make demo`）、router、review、release の記録、排他（[ADR-0029](docs/dev/adr/0029-local-runtime.md)） | 共有 |
| `src/mlops_factory/serving/` | 1 候補のオンライン推論。loader、FastAPI の app、worker、推論記録、job（[ADR-0023](docs/dev/adr/0023-online-serving.md)、[ADR-0025](docs/dev/adr/0025-prediction-records.md)） | 共有 |
| `src/mlops_factory/tabular/` | XGBoost・LightGBM の学習と native 形式の保存・読込（[ADR-0070](docs/dev/adr/0070-tabular-models-and-serving-backends.md)） | 共有 |
| `src/mlops_factory/testing/` | test 補助（fixture、double、test kit、smoke の駆動）。製品から import しない | 開発 |
| `src/mlops_factory/tracking/` | MLflow Tracking と Model Registry の adapter、loopback の server（[ADR-0015](docs/dev/adr/0015-mlflow-tracking.md)） | 共有 |
| `src/mlops_factory/tuning/` | Optuna の study。探索空間、目的関数（dev だけ）、報告（[ADR-0069](docs/dev/adr/0069-optuna-tuning.md)） | 共有 |

トップレベルのモジュールは次のとおりです。`src/mlops_factory/canonical.py`（canonical JSON と SHA-256）、`src/mlops_factory/objects.py`（内容で識別する保管）、`src/mlops_factory/paths.py`（project root と `.factory` の配置）、`src/mlops_factory/caseargs.py`（コマンドの`--case`引数の検査。旧名は新しいidを示して拒否する。typerの関数とargparseの関数。M20、V17）、`src/mlops_factory/layout.py`（文書とタスクの場所の定数、層の表）、`src/mlops_factory/caseids.py`（組み込みの6ケースの、使用中の`<case>_demo`のid（`ACTIVE_CASES`）と旧名の対応。旧名は、過去の記録を読むときとholdout識別だけに使い、新しい入力としては拒否する。M20、[ADR-0086](docs/dev/adr/0086-rename-demo-cases.md)）、`src/mlops_factory/composition.py`（adapter を組み立てる唯一の場所）、`src/mlops_factory/pathrules.py`（hook・policy・snapshot が共有する path 照合）、`src/mlops_factory/profiles.py`（資源 profile の値）、`src/mlops_factory/snapshot.py`（ソースの snapshot と digest）、`src/mlops_factory/doctor.py`（`make doctor` の診断。標準ライブラリだけ）、`src/mlops_factory/skops_io.py`（torch を読まずに skops を import する補助）、`src/mlops_factory/spike.py`（初期の CPU の検証）、`_psutil_compat.py`（psutil の互換）。

### 3.2 リポジトリ直下

| 場所 | 中身 | 分類 |
|---|---|---|
| `contracts/` | ケース契約（`contracts/cases/<case>/`。`<case>`はcase id。旧名の`contracts/cases/anomaly/`などはv1の固定として残る）、policy（`contracts/policy/budgets.yaml`・`contracts/policy/operations.yaml`）、JSON Schema（`contracts/schemas/v1/`）、人が持つ plugin の許可一覧（`contracts/plugins/allow-list.yaml`）、byte を固定した file の承認済みの変更の表（`contracts/pins/accepted-changes.yaml`） | 共有（保護） |
| `plugins/torch_tabular/`、`plugins/toy/` | plugin の配布物（`factory-plugin.toml` と entry の file）。`plugins/torch_tabular/` は quick の族 `torch_mlp` の torch の plugin（環境 `project`）、`plugins/toy/` は plugin host の試験が使う合成の plugin。製品は import しない（保護） | 共有（torch_tabular）・開発（toy） |
| `.codex/`、`.opencode/` | Codex の hook と guard の shim、OpenCode の guard の plugin（`factory agents render` の生成物で、手で編集しない。指示の `AGENTS.md` と設定の `opencode.json` とともに保護） | 開発 |
| `docs/en/user/`、`docs/en/design/` | 文書の英語版（M18）。ほかに `README.en.md`、`docs/en/MLOPS_FACTORY.md`、`docs/en/DEVELOPMENT.md`、この文書の英語版 `docs/en/ARCHITECTURE.md`、`docs/en/CONTRIBUTING.md`、規則と対訳表の `docs/en/README.md`。元の文書の sha256 を先頭に持ち、`scripts/dev/doc_i18n.py` が鮮度と対応を検査する | 利用・共有 |
| `pipelines/<case>/` | ケース別の `pipeline.yaml`（`pipeline.spec.v1`）と `params.yaml` | 共有 |
| `assets/` | 出典・ライセンス・revision の台帳（`assets.yaml`、`assets.lock.json`）、`audit-exceptions.yaml`（保護） | 共有 |
| `fixtures/` | 小さな非機密の固定入力（smoke と test が読む） | 共有 |
| `console/` | 管理コンソールの frontend（TypeScript。`console/src/`、`console/e2e/`、`console/scripts/`、`console/package-lock.json`） | 共有 |
| `tasks/` | タスク定義（`tasks/<ID>.yaml`）と完了証拠（`tasks/evidence/<ID>.json`）（保護） | 開発 |
| `tests/` | `tests/unit/`、`tests/property/`、`tests/integration/`、`tests/scenarios/`、`tests/security/` | 開発 |
| `docs/design/` | 仕様の正本 | 共有 |
| `docs/dev/` | 計画（`docs/dev/plan/`）、ADR（`docs/dev/adr/`）、引継ぎ（`docs/dev/handoff/`）、報告（`docs/dev/report/`）、調査（`docs/dev/research/`）、開発の runbook（`docs/dev/runbooks/`） | 開発 |
| `docs/user/` | 利用者の手順書（`docs/user/guides/`）、runbook（`docs/user/runbooks/`）、Data Card（`docs/user/cards/`） | 利用 |
| `scripts/dev/`、`scripts/user/` | 開発の補助（lock の検査、materials の表の生成、英語版の鮮度と対応の検査 `scripts/dev/doc_i18n.py`）と利用の補助 | 開発・利用 |
| `.claude/` | hook、subagent、設定（保護） | 開発 |

検査の階層は `tests/unit/` と `tests/property/`（速い検査）、`tests/integration/`（プロセスをまたぐ）、`tests/scenarios/`（故障注入）、`tests/security/` です（[DEVELOPMENT.md](DEVELOPMENT.md)）。

### 3.3 実行時の `.factory/`

`.factory/` は Git の対象外です。主な場所は `mlops_factory.paths.FactoryPaths` が決めます（[paths.py](src/mlops_factory/paths.py)）。Temporal、探索、非同期推論、バッチの場所は、それぞれの module が決めます（`src/mlops_factory/orchestration/runtime.py`、`src/mlops_factory/tuning/study.py`、`src/mlops_factory/serving/jobs.py`、`src/mlops_factory/batch/steps.py`）。

| 場所 | 中身 |
|---|---|
| `.factory/control.sqlite` | 制御台帳（予算、承認、状態、監査の連鎖）。監査の正本 |
| `.factory/mlflow/` | MLflow の専用 SQLite と artifact |
| `.factory/data/raw/`、`.factory/data/manifests/`、`.factory/data/derived/` | 取得データと manifest |
| `.factory/work/<case>/` | 学習と予測の作業場所。`pipeline-run.json` と stage cache |
| `.factory/objects/sha256/` | 固定した候補と評価報告（内容の digest で識別する、不変の保管） |
| `.factory/events/predictions/` | 推論イベントの export |
| `.factory/lineage/`、`.factory/reports/`、`.factory/evidence/` | 由来、報告（EDA、評価、dashboard、case run）、証拠 |
| `.factory/runtime/`、`.factory/locks/` | 配備の記録と経路、排他のロック |
| `.factory/jobs/`、`.factory/inference-jobs/`、`.factory/batch-inputs/` | pipeline の job の log、非同期推論の job の状態、バッチ推論の入力の snapshot |
| `.factory/operator/` | 操作者の登録と受入データに関わる鍵（agent に見せない）。adapter を選ぶ運用者の設定（`.factory/operator/object_store.yaml`、`.factory/operator/compute_runner.yaml`）と、adapter が名前で読む秘密もここに置く |
| `.factory/temporal/`、`.factory/tuning/` | Temporal dev server の永続 DB、Optuna の study（[DEVELOPMENT.md](DEVELOPMENT.md) の実行時の作業領域） |

## 4 データと証拠の流れ

### 4.1 契約と成果物

6 種類の契約（業務、データ、実験、評価、配備、自律性）を、Pydantic と JSON Schema で検証します。主な成果物と、参照の向きは次のとおりです（[05-contracts-evidence](docs/design/05-contracts-evidence.md)）。

| 成果物 | 中身の要点 | 作られる段階 |
|---|---|---|
| `DataManifest` | 出典、ライセンス、ファイルの digest、schema、分割、変換、除外行と理由 | データの取得と検査 |
| `TrialSpec`・`RunRecord` | 反証可能な仮説、基準、変更、seed、予算の予約、失敗の分類 | 実験の試行 |
| `CandidateManifest`（`candidate.v1`・`candidate.v2`・`candidate.v3`） | source snapshot、`uv.lock`、データ・分割・変換・モデルの digest、推論 backend（v2）、由来（v2）、case の開いた ID・device・実行先・plugin の参照（v3） | 候補の固定（`factory candidate freeze`） |
| `EvaluationReport` | 対象の候補、評価契約・評価器・データの digest、指標、CI、判定（pass・fail・inconclusive） | 受入評価（運用の決まりで人が実行） |
| `ReleasePermit` | 候補と評価証拠、配備対象、期限、取消状態 | 人の承認 |
| `ReleaseManifest` | 候補束、前処理、閾値、Blue/Green の slot、route の世代、復旧先 | 配備 |
| `PredictionEvent` | request ID、候補と release、route の世代、入力参照、出力、遅延、状態 | 推論 |
| `FeedbackEvent` | 予測の ID、ラベル、出典、観測時刻と記録時刻、reviewer、訂正先 | 遅延ラベル、レビュー |

**候補の形式 v2 の扱い。** `candidate.v2`（XGBoost・LightGBM の候補。`fraud_demo` と `forecast_demo` だけ）は、固定と推論の読取りを新しい形式に対応させていますが、評価・説明・配備の読取りは v1 だけを扱います（`src/mlops_factory/lineage/freeze.py` の `require_intact` と `load_candidate` の説明。`src/mlops_factory/explain/report.py` の `refuse_v2` と、`src/mlops_factory/release/controller.py` が読む `load_candidate` が v2 を拒否します）。そのため、現在のコードでは v2 の候補の受入評価、説明、permit を要する配備は通りません（コードの読取りによる判断で、実行の記録はありません）。推論の起動（`require_intact_any`）は v2 を読みます。

**候補の形式 v3 の扱い。** `candidate.v3`（V08）は、case の開いた ID（形と予約語）、device、実行先（local・container・remote）、plugin の参照（id・種類・配布物の digest）を持ちます。v1 と v2 は変えていません。v3 を読むのは `mlops_factory.contracts.registry.parse_candidate_any` で、v1 と v2 の読み手（`mlops_factory.contracts.registry.parse_candidate`）は v3 を検証の前に拒否します。固定・受入・配備の読み手は v3 をまだ読みません（[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md) の決定 1）。

**評価器の版 2。** 受入評価器（`src/mlops_factory/evaluation/`）は版 2 です（[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md) の決定 6、`src/mlops_factory/evaluation/bundle.py` の説明）。

- 各モデルの予測を先に保存し（`src/mlops_factory/evaluation/saved.py`）、保存した file から読み戻した値で指標を計算します。返った値と読み戻した値が違えば報告を作りません。
- 候補の読み込みの経路（`src/mlops_factory/serving/loader.py` と予測器の interface）は、評価器の digest から外しました。候補の側のコードとして、候補ごとの source snapshot と照合します。
- 版 1 の評価器に固定した holdout は、枠を使う前に「再固定が要る」と明示して拒否します（`evaluator_changed`）。再固定は evaluation_owner の人が、独立の再計算（`src/mlops_factory/evaluation/recheck.py`。既存の報告を保存した予測から再計算し、何も書かない）の後に行います（`mlops_factory.evaluation.acceptance.repin_evaluator`）。古い版の評価器の束と、その下で作った報告は書き換えません。M5 の候補は今までどおり拒否されます。

**stage cache の鍵と lock。** `uv.lock` に Linux arm64 の環境を足し（macOS で入るものは変えない）、stage cache の鍵を版 3（OS・arch・container の image の digest を含む。`src/mlops_factory/orchestration/stagecache.py`）にしました。そのため、それまでの stage cache の記録はすべて外れ、固定した候補の provenance の照合（`uv.lock` の digest）は以後一致しません（受け入れた無効化。[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md)）。

### 4.2 参照の向き（循環させない）

- **候補を先に固定します。** 評価報告は候補の digest を参照します。配備の許可は候補と評価報告の両方を参照します。循環する digest は作りません（[05-contracts-evidence](docs/design/05-contracts-evidence.md)）。
- **識別子は canonical JSON と SHA-256 で作ります。** 規則は [canonical.py](src/mlops_factory/canonical.py) にあり、文字列の形は `sha256:<64 桁の小文字の 16 進>` です（[ADR-0004](docs/dev/adr/0004-contracts-and-canonical-json.md)）。内容で識別する保管は `src/mlops_factory/objects.py` が行い、`.factory/objects/sha256/` に置きます。
- **変更は新しい版として追加します。** 旧い版（`candidate.v1` など）の文書、schema、digest は変えません。M5 の候補は `candidate.v1` のまま検証でき、推論 backend は `legacy` として扱います（[16-serving-backends](docs/design/16-serving-backends.md)）。
- **評価器は保存された予測から指標を再計算します。** 候補の自己申告は証拠にしません。証明が足りないときは `inconclusive` とします（[06-evaluation](docs/design/06-evaluation.md)）。
- **受入の規則**は、1 候補につき 1 回、1 改善要求につき最大 2 候補、同じ holdout の累計で 10 候補までです（[06-evaluation](docs/design/06-evaluation.md)）。受入データは、実装・検査・探索に使いません。

参照の向きを図にします。矢印は、前の証拠から、それを参照する後の証拠への向きです。候補を先に固定し、評価報告は候補の digest を、permit は候補と評価報告の両方を参照します。循環はありません。

```mermaid
flowchart LR
    CAND["候補（CandidateManifest）"]
    REP["評価報告（EvaluationReport）"]
    PERM["permit（ReleasePermit）"]
    REL["配備（ReleaseManifest）"]
    PRED["推論（PredictionEvent）"]
    FB["フィードバック（FeedbackEvent）"]
    CAND --> REP --> PERM --> REL --> PRED --> FB
    CAND -.->|"permit も候補を参照"| PERM
```

### 4.3 証拠の所在

| 証拠 | 所在 | 性質 |
|---|---|---|
| 制御台帳と監査の連鎖 | `.factory/control.sqlite`（`factory db verify` で検査） | 監査の正本。Temporal の履歴は実行の記録で、監査の正本ではありません（[temporal runbook](docs/user/runbooks/temporal.md)） |
| 開発タスクの完了証拠 | `tasks/evidence/<ID>.json`（`factory verify` が書く） | 開発用。`tasks/` は保護 path |
| 実行時の詳細ログ | `.factory/evidence/`（Git の対象外） | 実行時 |
| 由来と Model Card | `.factory/lineage/`（由来の文書。`factory lineage trace` で辿る）、`factory report cards --out` で作る Model Card | 候補ごと |
| 受入評価の報告 | `.factory/reports/evaluation/reports/` と、候補の保管 `.factory/objects/sha256/` | 固定した候補と結びつく |
| 開発の検証の記録 | 作業ツリーの snapshot digest（`factory snapshot`）と、`tasks/evidence/` | 検証の対象を同定する |

ソースの同定には Git の SHA に加えて、snapshot の SHA-256 を使います（[ADR-0001](docs/dev/adr/0001-project-boundary-and-storage.md)）。未追跡のファイルは黙って除外せず、除外の理由とともに記録します。

### 4.4 因果の流れ

`prediction → release → candidate → run → split → raw data` と、`feedback → review → 新しい snapshot → 次の run` を、両方向に辿れることを検査の対象にします（[05-contracts-evidence](docs/design/05-contracts-evidence.md)）。MLflow のモデル由来だけで全リネージが揃うとは扱いません。

## 5 状態機械

### 5.1 製品の改善要求

改善要求は次の状態を持ちます（[state-machines.md](docs/dev/plan/state-machines.md) の図が正本）。

| 状態 | 入る条件（主な遷移） |
|---|---|
| Contracted | 改善要求の契約が決まる。予算を予約すると Exploring へ |
| Exploring | dev で改善する（自己遷移）。候補を固定すると Frozen へ。予算・停滞・取消で Stopped へ |
| Frozen | 候補の固定。受入を申請すると Evaluating へ |
| Evaluating | 受入評価。fail で Rejected、証拠不足で Inconclusive、pass で WaitingHuman |
| WaitingHuman | DB の状態として保持し、プロセスを占有しない。有効な permit で Deploying へ |
| Deploying | Green の準備と route の確定で Operating へ。切替の失敗で Restored へ |
| Operating | ガードレール違反で Restored へ。新しい改善要求で Contracted へ |
| Restored | 既知の安全な release へ戻した状態 |
| Rejected・Inconclusive・Stopped | 再挑戦は新しい trial または candidate にする。要求全体の予算と受入の照会履歴は引き継ぐ |

停止、取消、期限切れ、評価の失効は、すべての活動状態に適用します。

上の表を状態機械として描いたものです。状態機械の正本は [state-machines.md](docs/dev/plan/state-machines.md) の図です。停止・取消・期限切れ・評価の失効は、すべての活動状態に適用しますが、図には描いていません。Rejected・Inconclusive・Stopped からの再挑戦は、新しい trial または candidate にします。WaitingHuman は、プロセスを占有せず DB の状態として保持します。

```mermaid
stateDiagram-v2
    [*] --> Contracted
    Contracted --> Exploring : 予算を予約
    Exploring --> Exploring : dev で改善
    Exploring --> Frozen : 候補を固定
    Exploring --> Stopped : 予算切れ 停滞 取消
    Frozen --> Evaluating : 受入を申請
    Evaluating --> Rejected : fail
    Evaluating --> Inconclusive : 証拠不足
    Evaluating --> WaitingHuman : pass
    WaitingHuman --> Deploying : 有効な permit
    Deploying --> Operating : route の確定
    Deploying --> Restored : 切替の失敗
    Operating --> Restored : ガードレール違反
    Operating --> Contracted : 新しい改善要求
```

### 5.2 ループの停止規則

有界ループの停止と再開の規則は [state-machines.md](docs/dev/plan/state-machines.md) の表にあります。開発ループは最大 3 回の修正、同一の失敗 2 回、15 分、予算、保護版の変更、仕様の不明で止まります。実験ループは、上限、改善停滞 3 回、評価申請の上限で止まります。運用ループは、ラベル不足、権限外、原因の不明で止まります。Factory 改善ループは、回帰、予算、評価集合の不足で止まります（[08-harness-loops](docs/design/08-harness-loops.md)）。

開発ループの agent は `factory loop dev --agent` で選びます。Claude Code 以外は `--isolation worktree` と、OS の境界のもとで段 T2 に届く adapter が要ります。使い捨ての作業 tree の変更は、許可の外・保護 path・bytecode・link・衝突がひとつも無いときだけ取り込みます（`src/mlops_factory/agents/worktree.py`）。Codex と OpenCode は今は段 T0（対話・助言）だけなので、開発ループでは動かず、提案役でも拒否されます。loop の中と工場が起動した agent の中では、guard が知らない tool・読めない入力・guard の失敗を拒否します（[20-agent-interfaces](docs/design/20-agent-interfaces.md)、[ADR-0080](docs/dev/adr/0080-agent-neutral-operation.md)）。

### 5.3 ジョブ、タスク、推論の状態

- **ジョブ**（台帳の job）：`planned → reserved → running → succeeded / failed / cancelled / lost`。`lost` の予算の保留は、人が解放するまで数えます（[08-harness-loops](docs/design/08-harness-loops.md)、[15-orchestration-and-tuning](docs/design/15-orchestration-and-tuning.md) の 3 章）。
- **タスク**（`tasks/<ID>.yaml`）：`todo`、`in_progress`、`waiting_human`、`blocked`、`done`。完了は `factory task done` が証拠と照合して記録します（[task-contract.md](docs/dev/plan/task-contract.md)）。
- **非同期の推論**（`/v1/jobs`）：202 と job ID を返し、取消と期限切れを状態に残します（[16-serving-backends](docs/design/16-serving-backends.md)）。
- **container の job**（V09）：台帳の job の状態と遷移は local の job と同じです。job ごとに手元の監督プロセス（`mlops_factory.adapters.container.supervise`）を起動し、その pid と開始時刻を台帳に記録します。監督プロセスが container を動かし、lease を更新し、出力を link を辿らずに調べてから job の出力のディレクトリへ移します。そのため、`factory stop`・kill switch・`factory reconcile` は local の job と同じく効きます（`src/mlops_factory/adapters/container/compute.py` の説明）。監督プロセスが lease の期間を超えて止まると、container の中の watchdog が job を終えます。container で実行してよい操作（`CONTAINER_OPERATIONS`）は空で、宣言は人の決定です。今は製品の設定で container を選ぶと、理由つきで拒否されます。
- **remote の job**（V12）：remote は実行するだけで、job の状態・予算の予約・kill switch・permit は手元の台帳に残ります。遷移は local と同じで、出力は手元で digest を再検証してから `succeeded` にします（`src/mlops_factory/adapters/remote/compute.py` の説明）。

### 5.4 配備と停止

- **Blue-Green**：route は世代（generation）を持ち、切替は compare-and-swap で行います。世代は必ず増えます（`src/mlops_factory/runtime/router.py`、[07-serving](docs/design/07-serving.md)）。
- **旧い slot**：in-flight の処理を drain してから保持し、復旧の期間の間だけ残します（[ADR-0030](docs/dev/adr/0030-blue-green-release.md)）。
- **kill switch**：`factory stop` が印を立て、`factory resume --reason "…"` が解除します。解除は監査に残ります（[operations runbook](docs/user/runbooks/operations.md)）。

### 5.5 再試行の規則

再試行は、activity の種類ごとに決まっています。学習・評価・配備は自動 retry しない方針です（[15-orchestration-and-tuning](docs/design/15-orchestration-and-tuning.md) の 1 章）。再試行の責任は層ごとに値を固定し、増やしません（controller の再実行は最大 2 回、Temporal の activity は試行回数で数えます。[state-machines](docs/dev/plan/state-machines.md)）。

- **学習などの pipeline stage**（validate・split・features・train・predict_dev）は `maximum_attempts=1` で、Temporal は自動で retry しません（`src/mlops_factory/orchestration/activities.py` の `STAGE_RETRY_POLICY`）。学習を再び動かすのは、自動の retry ではなく、台帳と controller が決める新しい開始です（`src/mlops_factory/orchestration/activities.py` の冒頭の説明、[state-machines](docs/dev/plan/state-machines.md)）。評価と配備は、この stage の activity ではありません。受入評価は人が実行し、配備は release の controller が行います。
- **台帳と停止の印、計画の読込み。** `src/mlops_factory/orchestration/workflows.py` の `SHORT_RETRY`（試行は 3 回まで）。対象は `RECORD_OUTCOME`（台帳への結果の書込み。冪等）、`CHECK_KILL_SWITCH`、`LOAD_PLAN` です。
- **推論ジョブの確定。** `src/mlops_factory/orchestration/inference.py` の `SETTLE_RETRY`（試行は 3 回まで）。
- **非同期推論の `run`。** 要求の `attempts` の回数まで retry します（`src/mlops_factory/orchestration/inference.py`。既定は 4 回の試行、つまり再試行は 3 回まで。要求は冪等です）。[state-machines](docs/dev/plan/state-machines.md) は、controller 側の再実行を一時障害に限り最大 2 回、Temporal の activity のうち冪等な書込みと読取りを最大 3 試行と書いています。非同期推論の既定 4 試行は、その中で最も多いので、既定値は人が決めます。
- **バッチ。** 読取りは `src/mlops_factory/batch/workflow.py` の `READ_RETRY`（試行は 3 回まで）。台帳またはファイルを変える activity と解放の activity は `NO_RETRY` です（同じファイルの `activity_options` と `give_up`）。

## 6 プロセスとポート

すべて `127.0.0.1` に束縛します。ポートが使用中なら、他のプロセスには触れずに失敗します（[07-serving](docs/design/07-serving.md)）。

| 名前 | 起動 | 既定のポート | 役割 |
|---|---|---|---|
| MLflow | `factory mlflow start`、`make demo` の supervisor | 5001 | 実験の記録と Registry（`src/mlops_factory/runtime/supervisor.py`、`src/mlops_factory/tracking/server.py`） |
| review（審査画面と permit の API） | `factory permit serve`、`make demo` の supervisor（`src/mlops_factory/runtime/review.py`） | 8200 | 人の承認の画面。permit の発行と失効は人が行う（[ADR-0027](docs/dev/adr/0027-release-permits.md)） |
| router | `make demo` の supervisor（`src/mlops_factory/runtime/router.py`） | 8000 | 推論の入口。ケースの route を、現在の release の worker へ向ける |
| Blue（worker） | `make demo` の supervisor（`src/mlops_factory/runtime/supervisor.py`）が起動し、`src/mlops_factory/serving/worker.py` を実行する | 8101 | 現在の release の候補の推論 |
| Green（worker） | `release deploy` が切替先として起動する（`src/mlops_factory/release/cli.py`） | 8102 | 切替先の候補の推論 |
| 1 候補の推論 | `factory serve --candidate <digest> --port <番号>` | 指定した値（例：8101） | 固定した候補を、permit なしで試す |
| Temporal dev server | `factory temporal start`、`pipeline run` | gRPC 17233、UI 17234 | 学習・バッチ・探索の workflow（[runtime.py](src/mlops_factory/orchestration/runtime.py)）。Temporal の既定の 7233・8233 は、Docker などが使うことが多いため、既定では拒否します |
| 管理コンソール | `factory console serve`（`src/mlops_factory/console/app.py`） | 8300 | 閲覧と既存 policy を通す操作。ログインは無い（[ADR-0073](docs/dev/adr/0073-console-usability.md)） |

プロセスとポートの関係です。すべて 127.0.0.1 に束縛します。枠の supervisor は `make demo` が起動する部品で、MLflow → review → worker → router の順に、前の部品が ready になってから次を起動します。permit が無いときは、MLflow と review だけを起動して waiting_human で待ちます。枠の外の四つ（Green、Temporal dev server、管理コンソール、1 候補の推論）は、線で結んでいません。それぞれ別の経路で起動するためです。

```mermaid
flowchart TB
    subgraph SUP["supervisor"]
        MLF["MLflow（5001）"]
        REV["review：審査画面と permit の API（8200）"]
        BLU["Blue：worker（8101）"]
        RTR["router：推論の入口（8000）"]
        MLF --> REV --> BLU --> RTR
    end
    GRN["Green：worker（8102。release deploy の切替時に起動）"]
    TMP["Temporal dev server（gRPC 17233・UI 17234）"]
    CSL["管理コンソール（8300）"]
    ONE["1 候補の推論：factory serve（指定した port）"]
```

- `make demo` の supervisor は、MLflow → review → worker → router の順に、前の部品が ready になってから次を起動します。permit が無いときは、MLflow と review だけを起動して `waiting_human` で待ちます（[supervisor.py](src/mlops_factory/runtime/supervisor.py)）。
- 起動時の検査は、ポートの衝突、二重起動、kill switch、候補の検証を含みます（[supervisor.py](src/mlops_factory/runtime/supervisor.py)、[operations runbook](docs/user/runbooks/operations.md)）。
- 推論記録は、同期の書込みで永続化してから成功を返します。記録が不能なら 503 を返します（[07-serving](docs/design/07-serving.md)）。
- ポートを持たないプロセスもあります。container の ComputeRunner の job は、手元の監督プロセス（`mlops_factory.adapters.container.supervise`）がこの Mac の Docker の container を動かします（network なし）。型つき操作の broker（`factory agents broker`）は、MCP の tool を stdio で出します。quick の torch の族と plugin は、plugin host が別プロセス（`python -I -S -B`）で起動します。

## 7 保護 path

評価基準、承認 policy、保護された評価器、予算上限は、実験候補の合格のために変えません。次の path は保護 path で、場所も動かしません（[CLAUDE.md](CLAUDE.md) の 6 章と、[ADR-0066](docs/dev/adr/0066-separate-dev-and-user-materials.md)）。

- `tasks/`、`contracts/`、`.claude/`、`src/mlops_factory/evaluation/`、`src/mlops_factory/policy/`、`src/mlops_factory/harness/`、`src/mlops_factory/control/`、`assets/audit-exceptions.yaml`。

開発ループは、起動時に保護版の hash を取り、各ステップの前に照合します（[loops/protected.py](src/mlops_factory/loops/protected.py)）。変わったものがあれば `waiting_human`（理由 `protected_changed`）で止まります。保護の群は次のとおりです。

| 群 | 対象 |
|---|---|
| `prompts` | `CLAUDE.md`、`.claude/agents/**`、`.claude/commands/**`、`.claude/skills/**`、`src/mlops_factory/loops/prompts/**`、他のagentの指示（AGENTS.md、AGENTS.override.md、.agents 以下。G06） |
| `hooks` | `.claude/**`、`src/mlops_factory/harness/hooks.py`、`src/mlops_factory/harness/parallel.py`、`src/mlops_factory/pathrules.py`、`src/mlops_factory/policy/**`、`src/mlops_factory/agents/**`、`src/mlops_factory/plugins/**`、`plugins/**`、他のagentの設定（.codex・.opencode 以下、opencode.json。G06）、guard が判定の前に import するもの（`src/mlops_factory/__init__.py`、`src/mlops_factory/contracts/__init__.py`、`src/mlops_factory/contracts/base.py`、`src/mlops_factory/_psutil_compat.py`。G07） |
| `tasks` | `tasks/**` |
| `harness` | `src/mlops_factory/loops/**`、`src/mlops_factory/harness/**`、`src/mlops_factory/layout.py`、`src/mlops_factory/control/**`、`src/mlops_factory/interfaces/**`、`src/mlops_factory/ports/**`、`src/mlops_factory/obs/**`、`src/mlops_factory/snapshot.py`、`src/mlops_factory/canonical.py`、`src/mlops_factory/paths.py`、`contracts/**`、`tests/conftest.py`、`pyproject.toml`、`uv.lock`、`Makefile`、`docs/dev/materials.yaml` など |
| `evaluator` | `src/mlops_factory/evaluation/*.py`、評価と予測器の interface、`src/mlops_factory/serving/loader.py`（評価器の版 2 の digest は候補の読み込みの経路を含まないが、開発ループは引き続きそれも保護する） |
| `acceptance` | 受入の検査が名指すファイルと、その経路の `conftest.py` |
| `git` | Git の制御ファイル（`.git/config`、`.git/hooks/**`、`.git/info/**` など） |

並列開発では、`src/mlops_factory/harness/parallel.py` の `SHARED_PATHS` が共有ファイルを決めます。`tasks/**`、`src/mlops_factory/cli/main.py`、`pyproject.toml`、`uv.lock`、`tests/scenarios/catalog.yaml`、`tests/conftest.py`、`CLAUDE.md`、`docs/dev/PLAN.md`、`docs/dev/materials.yaml`、`.claude/**`、`contracts/**`、`assets/assets.lock.json`、`src/mlops_factory/interfaces/**`、`src/mlops_factory/ports/**`、guard・adapter・pluginのコード（`src/mlops_factory/agents/**`、`src/mlops_factory/plugins/**`、`plugins/**`）、他のagentの指示と設定（AGENTS.md、.agents・.codex・.opencode 以下、opencode.json。G06）が含まれます。これらは主セッションが、編集が止まった状態で統合します（[parallel-development](docs/dev/runbooks/parallel-development.md)）。

`factory verify`・`factory task done`・`make verify`・`make done` は、オーケストレータだけが実行します（hook が実装役のサブエージェントを拒否します）。

**byte を固定した file の承認済みの変更。** byte の固定の検査（I10・I11・P05・P07・P08）は、固定した file が変わったとき、保護 path の表 `contracts/pins/accepted-changes.yaml` に task と人の決定とともに記録した正確な sha256 と一致する変更だけを受け入れます。表に項目を足すのはオーケストレータの主セッションだけで、`tests/unit/test_accepted_pins.py` が表を検査します（古くなった項目は失敗します。[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md) の決定 2）。`uv.lock` の承認済みの digest は、この表ではなく I10 の検査が履歴とともに持ちます。

**plugin の許可一覧。** plugin host は、manifest の id と配布物の digest の両方が人の持つ許可一覧 `contracts/plugins/allow-list.yaml`（保護 path）に載ったものだけを入れます。plugin のコードか manifest を変えると digest が変わり、人が承認し直すまで使われません（[ADR-0083](docs/dev/adr/0083-plugin-project-environment.md)）。

hook（`.claude/` と `src/mlops_factory/harness/hooks.py`。判定は agent に依存しない guard の `src/mlops_factory/agents/guard.py`。Codex は `.codex/hooks.json`、OpenCode は `.opencode/plugins/factory-guard.js` から同じ guard を呼ぶ）は**補助**です。`bash -c` などで迂回でき、誤検知もあります。そのため、重要な制約は controller 側でも検査します（[CLAUDE.md](CLAUDE.md) の 3 章、[管理コンソール](docs/design/17-management-console.md) の 6 章）。

保護 path と hook の関係です。hook は補助で、迂回や誤検知があります。そのため、重要な制約は controller 側でも検査します。

```mermaid
flowchart LR
    PROT["保護 path：tasks・contracts・.claude・evaluation・policy・harness・control・assets/audit-exceptions.yaml"]
    CHG["変更（実装役や開発ループ）"]
    HOOK["hook（補助。迂回や誤検知がある）"]
    CTRL["controller 側の検査（保護版の hash の照合・task done の証拠との照合）"]
    OK["通る：証拠として保存"]
    NG["止まる：waiting_human（protected_changed など）"]
    CHG --> HOOK --> CTRL
    PROT -.->|"照合の対象"| CTRL
    CTRL --> OK
    CTRL --> NG
```

## 8 拡張の入口

| 追加するもの | 入口 | 注意 |
|---|---|---|
| 新しいケース | `src/mlops_factory/cases/<case>/`（`src/mlops_factory/cases/__init__.py` の冒頭に入口の規則。`<case>`は`<case>_demo`のcase id）、`contracts/cases/<case>/`、`pipelines/<case>/`、`src/mlops_factory/testing/<case>.py`（smoke）、`docs/user/guides/cases/<name>.md`（手順書のfile名だけは旧名の短い形。`anomaly.md`など）。記述子は `src/mlops_factory/contracts/case_descriptors.py` の `BUILTIN_CASES` に足す | ケースの一覧 `CASES`（`<case>_demo` の id。実体は `src/mlops_factory/caseids.py` の `ACTIVE_CASES`）は `src/mlops_factory/cases/__init__.py` にあり、共有の面です。記述子と一致させる一覧は `tests/unit/test_v10_case_descriptors.py` が縛ります。契約を変えるときは新しい版と ADR が要ります（[ADR-0034](docs/dev/adr/0034-m3-case-interfaces.md)） |
| 本体の外のケース（plugin の case） | manifest の種類が `case` の plugin（`plugins/` の下）と、`src/mlops_factory/contracts/case_descriptors.py` の `CaseRegistry.register`（許可一覧に id と digest があるものだけ、そのプロセスの間だけ登録） | 製品の呼び出し元はまだありません。プロセスの中では import せず（`mlops_factory.cases.case_module` が拒否）、契約 v1 の閉じた case には入りません。固定・受入・配備に通すには、契約・固定・受入の新しい版が要り、人の決定です（[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md) の決定 5） |
| quick の新しいモデル族 | `src/mlops_factory/quick/families.py` の `FamilyDescriptor` を `src/mlops_factory/quick/models.py` の `BUILTIN_FAMILIES` に足す（課題・特徴量の形・探索の範囲・実行の形・保存の形・availability の門） | 名前は M11 の語か、`_` でつないだ修飾した語です。保存は pickle・joblib を拒否します。使えない族は `family_unavailable` として記録します（[18-quick-modeling](docs/design/18-quick-modeling.md)） |
| quick の plugin の族 | `plugins/<id>/factory-plugin.toml`（`environment = "project"` なら本体の venv の package を読める）と entry の file、記述子の実行の形 `plugin` と `PluginFamilyBackend`、門 `plugin:<id>`（例：`src/mlops_factory/quick/torch_family.py`） | 人が `contracts/plugins/allow-list.yaml` に id と digest を載せた project の run だけで候補になります。plugin は sandbox ではなく、同じ OS ユーザーのプロセスです（[ADR-0083](docs/dev/adr/0083-plugin-project-environment.md)） |
| 外部接続の adapter | 口の型は `src/mlops_factory/ports/`、実装は `src/mlops_factory/adapters/` の下、選ぶのは `src/mlops_factory/composition.py` だけ（運用者の設定ファイルの `kind`） | 既定は local のままにします。資格情報は SecretProvider の名前で受け取り、記録・log・例外に出しません。口の適合試験を偽の転送で通します（[19-ports-and-plugins](docs/design/19-ports-and-plugins.md)） |
| 別の coding agent | `src/mlops_factory/agents/` の adapter と入力の変換（guard protocol への変換）、指示は正本 `src/mlops_factory/agents/instructions/contract.md` から `factory agents render` で生成 | 能力は正直に申告し、段は能力で決まります。実 agent の試験は明示の marker（`real_codex`・`real_opencode`）だけで実行します（[20-agent-interfaces](docs/design/20-agent-interfaces.md)、[ADR-0080](docs/dev/adr/0080-agent-neutral-operation.md)） |
| 文書の英語版 | 元と同じ相対 path で `docs/en/` の下（`README.md` は `README.en.md`）。先頭に元の sha256 | code block・inline code・URL は元と一字一句同じにし、相対 link は解決させます。`scripts/dev/doc_i18n.py` の `status` が鮮度と対応を示します（公開の前は `--strict`）。英語の文章は人が確認します（[ADR-0081](docs/dev/adr/0081-english-documents-and-comments.md)、規則は [docs/en/README.md](docs/en/README.md)） |
| 新しい推論 backend | `src/mlops_factory/backends/`（`registry.py` に登録し、`InferenceBackend` を実装する） | 任意の module path は拒否します。候補は `inference_backend` を記録します（[ADR-0070](docs/dev/adr/0070-tabular-models-and-serving-backends.md)） |
| 新しい CLI コマンド | `src/mlops_factory/cli/main.py`（共有）に `app.command` または `app.add_typer` を足す。実装は各パッケージの `cli.py` に置く | 既存のコマンド名と終了コードは変えません（[ADR-0074](docs/dev/adr/0074-claude-code-first-and-console-i18n.md)）。利用と開発の区分は `src/mlops_factory/cli/panels.py` の `DEV_COMMANDS` |
| 新しいタスク | `docs/dev/plan/m<数字>.md` の節と `tasks/<ID>.yaml`（`tasks/` は保護） | 契約は [task-contract.md](docs/dev/plan/task-contract.md)。並列の batch は `factory task plan`、範囲は `factory task claim` |
| 新しい管理コンソールの画面 | backend: `src/mlops_factory/console/routes/`（読取りは `read.py`、操作は `operations.py`）と `src/mlops_factory/console/readmodels/`。frontend: `console/src/views/<View>.tsx` とテスト、`console/src/routes.tsx`（`VIEW_ROUTES`）、`console/src/nav.ts` | API の型は `console/src/api/generated/` に生成されます（`console/scripts/api.mjs`）。OpenAPI の drift 検査があります（[17-management-console](docs/design/17-management-console.md)）。経路の分類（`src/mlops_factory/console/readmodels/scope.py`）、画面の地図（`console/src/gettingStarted/content.ts`）、用語集（`console/src/glossary/entries/`）、図の一覧（`console/src/charts/placement.ts`）にも登録します |
| 管理コンソールの文言（英語・日本語） | `console/src/i18n/messages/en/` と `console/src/i18n/messages/ja/`（views は `console/src/i18n/messages/en/views/<View>.ts` と、その `index.ts`） | キーの一致は型で強制します。画面に文言を直接書かず、走査（`console/src/i18n/scan.ts`）と描画検査（`mixed.ts`）が通ること（[ADR-0074](docs/dev/adr/0074-claude-code-first-and-console-i18n.md)） |
| 新しい契約の版 | `contracts/schemas/v1/` を変えず、新しい版を追加する。`factory schema export` と `factory schema check` | 旧い版の digest を変えません（[ADR-0004](docs/dev/adr/0004-contracts-and-canonical-json.md)） |
| 新しいファイルの分類 | `docs/dev/materials.yaml` に規則を足し、`uv run --frozen python scripts/dev/render_materials.py` で表を生成する | 規則が無いと `tests/unit/test_materials.py` が失敗します（[materials.md](docs/dev/materials.md)） |
| 新しい開発の検査 | `tests/unit/`、`tests/integration/`、`tests/scenarios/`、`tests/security/` | 受入シナリオの node ID と、タスク自身のテストだけを verify で実行します（[ADR-0033](docs/dev/adr/0033-task-scoped-verification.md)） |

## 9 設計判断の索引

### 9.1 仕様（`docs/design/`）

| ファイル | 内容 |
|---|---|
| [01-purpose.md](docs/design/01-purpose.md) | 目的と成功の定義 |
| [02-mac-runtime.md](docs/design/02-mac-runtime.md) | Mac の実行条件と資源の方針 |
| [03-stack.md](docs/design/03-stack.md) | 採用する構成 |
| [04-cases-data.md](docs/design/04-cases-data.md) | データセット、モデル、ケース別の契約 |
| [05-contracts-evidence.md](docs/design/05-contracts-evidence.md) | 契約、証拠、リネージ |
| [06-evaluation.md](docs/design/06-evaluation.md) | 評価の不変条件 |
| [07-serving.md](docs/design/07-serving.md) | 推論、配備、A/B |
| [08-harness-loops.md](docs/design/08-harness-loops.md) | ハーネスとループ |
| [09-feedback-human.md](docs/design/09-feedback-human.md) | フィードバック、人、責任の境界 |
| [10-security.md](docs/design/10-security.md) | セキュリティと保証の限界 |
| [11-commands.md](docs/design/11-commands.md) | コマンドの契約と引継ぎ |
| [12-drift-detection.md](docs/design/12-drift-detection.md) | ドリフト検知 |
| [13-explainability.md](docs/design/13-explainability.md) | 説明可能性 |
| [14-threat-model.md](docs/design/14-threat-model.md) | 脅威モデル |
| [15-orchestration-and-tuning.md](docs/design/15-orchestration-and-tuning.md) | Temporal と Optuna |
| [16-serving-backends.md](docs/design/16-serving-backends.md) | モデル族ごとの推論 backend と非同期推論 |
| [17-management-console.md](docs/design/17-management-console.md) | 管理コンソール |
| [18-quick-modeling.md](docs/design/18-quick-modeling.md) | 表形式データの素早い検証（quick）。dev の評価だけの砂場 |
| [19-ports-and-plugins.md](docs/design/19-ports-and-plugins.md) | 外部接続の口、adapter、plugin、層の境界、版を上げる変更 |
| [20-agent-interfaces.md](docs/design/20-agent-interfaces.md) | agent に依存しない操作面（guard protocol、段、Codex・OpenCode） |
| [21-discovery.md](docs/design/21-discovery.md) | 目的から始める開発（KPIの整理・データの調査・案・人の選択・devの評価・報告。devだけ。M22） |

### 9.2 設計判断（`docs/dev/adr/`）

| テーマ | ADR |
|---|---|
| 境界、保存、snapshot | [0001](docs/dev/adr/0001-project-boundary-and-storage.md) |
| 契約と canonical JSON | [0004](docs/dev/adr/0004-contracts-and-canonical-json.md) |
| 操作ポリシー、Claude Code の adapter と hook | [0005](docs/dev/adr/0005-operation-policy.md)、[0006](docs/dev/adr/0006-claude-adapter-and-hooks.md) |
| 制御台帳、executor、予算 | [0009](docs/dev/adr/0009-control-plane.md) |
| 固定分割と時点の整合性 | [0011](docs/dev/adr/0011-splits-and-point-in-time.md) |
| 並列開発のハーネス | [0014](docs/dev/adr/0014-parallel-subagents.md) |
| MLflow | [0015](docs/dev/adr/0015-mlflow-tracking.md) |
| 候補の固定、リネージ、Model Card | [0016](docs/dev/adr/0016-candidates-lineage-model-cards.md) |
| ドリフト検知 | [0019](docs/dev/adr/0019-drift-detection.md)、[0020](docs/dev/adr/0020-drift-usecases.md) |
| ケース adapter と共通の入口 | [0021](docs/dev/adr/0021-anomaly-adapter.md)、[0034](docs/dev/adr/0034-m3-case-interfaces.md)、[0035](docs/dev/adr/0035-acceptance-for-all-cases.md) |
| 評価のゲート、受入評価器 | [0022](docs/dev/adr/0022-evaluation-gates.md)、[0024](docs/dev/adr/0024-acceptance-evaluator.md) |
| オンライン推論、推論記録 | [0023](docs/dev/adr/0023-online-serving.md)、[0025](docs/dev/adr/0025-prediction-records.md) |
| 人の配備許可（permit） | [0027](docs/dev/adr/0027-release-permits.md) |
| ローカル runtime、Blue-Green | [0029](docs/dev/adr/0029-local-runtime.md)、[0030](docs/dev/adr/0030-blue-green-release.md) |
| 有界の開発ループ、タスク単位の検証 | [0031](docs/dev/adr/0031-bounded-dev-loop.md)、[0033](docs/dev/adr/0033-task-scoped-verification.md) |
| 説明可能性 | [0042](docs/dev/adr/0042-explainability.md)、[0043](docs/dev/adr/0043-explanation-library.md)、[0046](docs/dev/adr/0046-online-explanations.md) |
| 遅延ラベル、人手レビュー | [0050](docs/dev/adr/0050-delayed-labels-and-snapshots.md)、[0054](docs/dev/adr/0054-human-review-queue.md) |
| 実験ループ、運用ループ、工場改善ループ | [0051](docs/dev/adr/0051-experiment-loop.md)、[0055](docs/dev/adr/0055-operations-loop.md)、[0056](docs/dev/adr/0056-factory-improvement-loop.md) |
| 観測、ハーネスの強化、crash 試験、隔離 | [0057](docs/dev/adr/0057-observability-dashboard.md)、[0060](docs/dev/adr/0060-harness-hardening.md)、[0061](docs/dev/adr/0061-crash-matrix.md)、[0062](docs/dev/adr/0062-security-and-isolation.md) |
| 開発用と利用用の資料の分離 | [0066](docs/dev/adr/0066-separate-dev-and-user-materials.md) |
| M7：Temporal、Optuna、表形式モデル、推論 backend | [0067](docs/dev/adr/0067-m7-plan.md)、[0068](docs/dev/adr/0068-temporal-orchestration.md)、[0069](docs/dev/adr/0069-optuna-tuning.md)、[0070](docs/dev/adr/0070-tabular-models-and-serving-backends.md) |
| 管理コンソール（閲覧は認証なし、ログインなし） | [0071](docs/dev/adr/0071-management-console.md)、[0072](docs/dev/adr/0072-console-open-read.md)、[0073](docs/dev/adr/0073-console-usability.md) |
| Claude Code を主な入口にする、コンソールの英日切替 | [0074](docs/dev/adr/0074-claude-code-first-and-console-i18n.md) |
| 表形式データの素早い検証（quick）の砂場 | [0076](docs/dev/adr/0076-quick-modeling.md) |
| 管理コンソールで開発・実験・推論の記録を読む（読み取りだけ） | [0077](docs/dev/adr/0077-console-visibility.md) |
| 外部接続の口・adapter・plugin | [0079](docs/dev/adr/0079-ports-adapters-plugins.md) |
| agent に依存しない操作面（Codex・OpenCode）と、利用者への示し方 | [0080](docs/dev/adr/0080-agent-neutral-operation.md)、[0082](docs/dev/adr/0082-agents-and-tiers-in-user-docs.md) |
| 文書の英語版とコードコメントの英語化 | [0081](docs/dev/adr/0081-english-documents-and-comments.md) |
| plugin の実行の環境 `project` | [0083](docs/dev/adr/0083-plugin-project-environment.md) |
| M17：版を上げる変更（candidate v3、Linux の lock と container、case の記述子、評価器の版 2、remote の実行） | [0084](docs/dev/adr/0084-m17-versioned-changes.md) |
| M20：6ケースのidを `<case>_demo` に改める（旧名は過去の記録を読むためだけに残す） | [0086](docs/dev/adr/0086-rename-demo-cases.md) |

ADR の全体は `docs/dev/adr/` にあります。計画の判断は [design-decisions.md](docs/dev/plan/design-decisions.md)、状態機械は [state-machines.md](docs/dev/plan/state-machines.md)、故障の表は [failure-scenarios.md](docs/dev/plan/failure-scenarios.md)、要求と検証の対応は [traceability.md](docs/dev/plan/traceability.md) にあります。マイルストーンの計画は `docs/dev/plan/m0.md` から `m18.md` にあり、結果は [m7-results.md](docs/dev/report/m7-results.md)、[m8-results.md](docs/dev/report/m8-results.md)、[m9-results.md](docs/dev/report/m9-results.md)、[m10-results.md](docs/dev/report/m10-results.md)、[m14-results.md](docs/dev/report/m14-results.md)、[m15-results.md](docs/dev/report/m15-results.md)、[m16-results.md](docs/dev/report/m16-results.md)、[m17-results.md](docs/dev/report/m17-results.md)、[m18-results.md](docs/dev/report/m18-results.md) にあります。実装の状況は [status.md](docs/dev/plan/status.md)（開発者向け・生成物）で確認してください。

## 10 限界

- **検証用です。** 本番の業務、設備の制御、医療の判断、個人への処分には接続しません。ローカルの再生が成功しても、実業務での有効性や因果効果の証明ではありません（[01-purpose](docs/design/01-purpose.md)）。
- **実測の範囲。** 実測は Apple M5 Max（RAM 128 GiB、macOS）の 1 台だけです。Intel Mac、`standard`・`extended` の profile、MPS は未確認です（[MLOPS_FACTORY.md](MLOPS_FACTORY.md) の 6 章）。
- **コンソールは認証なしで操作を受けます。** 停止、解除、取消、review の保留・却下は、起動時に解決した主体の権限で行われ、同じ Mac の任意のプロセス（agent の `curl` を含む）が解決済みの主体として実行できます。これは受け入れた限界です（[ADR-0073](docs/dev/adr/0073-console-usability.md) の D-3、[17-management-console](docs/design/17-management-console.md) の 6 章）。permit の発行と失効はコンソールに置いていません。
- **native の隔離は論理分離です。** 同じ OS ユーザーのプロセスは、登録ファイルや監査の記録を読めます（[10-security](docs/design/10-security.md)）。
- **Temporal は開発用です。** dev server は loopback だけで、HA と耐障害性はありません（[15-orchestration-and-tuning](docs/design/15-orchestration-and-tuning.md) の 4 章）。
- **ブラウザ検査。** 実ブラウザの検査は chromium だけです。Firefox と WebKit は未確認です（[ADR-0074](docs/dev/adr/0074-claude-code-first-and-console-i18n.md)）。
- **日本語の訳文と用語集。** 機械的な検査はキーの一致と英語の混入を覆いますが、訳文の自然さは人が確認します（[ADR-0073](docs/dev/adr/0073-console-usability.md)、[ADR-0074](docs/dev/adr/0074-claude-code-first-and-console-i18n.md)）。
- **Claude Code への依頼の型。** 文書の依頼例は書き方の型で、Claude Code の応答は確認していません（実 Claude の記録が無い限り）。
- **文書と冒頭の説明の食い違い。** `src/mlops_factory/pipelines/stage.py` と `src/mlops_factory/cases/` の各ケースの冒頭の説明に、退役した DVC の説明が残っています。これらは stage cache のキーに入るので、説明だけのためには編集していません。DVC は退役済みです（[15-orchestration-and-tuning](docs/design/15-orchestration-and-tuning.md) の J04）。正本は仕様と ADR です。
- **表形式データの quick。** 6 ケースとは別の dev の評価だけの砂場です。受入評価、permit、配備、Registry には接続しません。結果は標本の中の記述です（利用者向けの限界は [quick の手順書](docs/user/guides/quick-modeling.md) の 8 章、仕様は [18-quick-modeling](docs/design/18-quick-modeling.md) の 11 章）。
- **他の agent。** Codex と OpenCode は段 T0（対話・助言）だけです。Codex を段 T2 に上げるには、人が project を信頼し、canary を実行して記録する必要があり、使い捨ての作業 tree での信頼は未解決です。OpenCode での動作はすべて未確認です（導入していない）。同じ OS ユーザーで動く agent に対する限界は残ります（[ADR-0080](docs/dev/adr/0080-agent-neutral-operation.md)、[m15-results.md](docs/dev/report/m15-results.md)）。
- **外部接続の adapter。** S3 互換の ObjectStore と remote の ComputeRunner は、偽の転送と loopback で試験しただけで、本物の S3・cloud・HTTPS での実行は未確認です。ObjectStore の口を使う製品のコードはまだありません（候補の固定などは `src/mlops_factory/objects.py` を使う）。container で実行してよい操作は空で、宣言は人の決定です（[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md)、[m16-results.md](docs/dev/report/m16-results.md)、[m17-results.md](docs/dev/report/m17-results.md)）。
- **plugin は sandbox ではありません。** plugin は同じ OS ユーザーのプロセスで、自分で `site` を呼べば工場の package も読めます。統制は、人が確認したコードを digest で許可一覧に載せることです（[ADR-0083](docs/dev/adr/0083-plugin-project-environment.md)）。本体の外の case を登録する製品の呼び出し元はなく、固定・受入・配備には通りません（人の決定）。
- **評価器の版 2 と holdout。** 版 1 に固定した holdout の再固定と、M5 の候補の扱いは人の決定です（evaluation_owner）。それまで受入評価は「再固定が要る」と拒否します（[ADR-0084](docs/dev/adr/0084-m17-versioned-changes.md)）。
- **英語版。** 正本は日本語の文書です。英語の文章は機械では確かめず、人が確認します（2026-12-05 に依頼者が確認した）。anchor（`#…`）は検査しません。元の文書が変わると英語版は「古い」と一覧に出るだけで、通常の検査は失敗にしません（[ADR-0081](docs/dev/adr/0081-english-documents-and-comments.md)、[m18-results.md](docs/dev/report/m18-results.md)）。
- **未決の運用。** `stage cache` の `owner_dead` の印を解除する CLI はありません（[temporal runbook](docs/user/runbooks/temporal.md)）。`lost` の予算の保留の解放は人が判断します（[15-orchestration-and-tuning](docs/design/15-orchestration-and-tuning.md) の 7 章）。
