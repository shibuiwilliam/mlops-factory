# MLOps Factory 開発者向け README

**この文書は、MLOps Factory 自体を開発する人（と Claude Code）のための入口です。** タスクを選び、実装し、検証し、証拠を残して完了を記録するまでの進め方をまとめます。

MLOps Factory を**使って**機械学習の開発をする場合は、[README.md](README.md) と [docs/user/](docs/user/guides/cases/README.md) から始めてください。この文書を読む必要はありません。

> [!IMPORTANT]
> Claude Code が毎回読む短い開発契約は [CLAUDE.md](CLAUDE.md) です。この文書は人向けの案内で、契約と矛盾する場合は [CLAUDE.md](CLAUDE.md) とその先の詳細文書が正本です。**未実装のものを実装済み・実測済みと報告しません。** 状態の正本は `tasks/<ID>.yaml` と `tasks/evidence/<ID>.json` で、会話での「完了」は根拠になりません。

## この文書の読み方

- この文書は、MLOps Factory を開発する人（と Claude Code）の入口です。利用者は [README.md](README.md) から始めてください。
- 今どこまで終わっているかは、「状態の見方」を読みます。この文書は状態を主張しません。
- 1 つのタスクの進め方は「タスク駆動の進め方」の図、並列の作業は「並列開発」の図から読むと分かりやすいです。
- 検査の階層は「検査の階層」の図、保護 path は「動かしてはいけないもの」の図にあります。
- 文中の命令は、そのまま打てる形で書いています（`make` と `uv run`）。

## 目次

- [この文書の読み方](#この文書の読み方)
- [最初に読むもの](#最初に読むもの)
- [状態の見方](#状態の見方)
- [開発環境](#開発環境)
- [タスク駆動の進め方](#タスク駆動の進め方)
- [検査の階層](#検査の階層)
- [管理コンソールの検査（console-check・console-e2e）](#管理コンソールの検査console-checkconsole-e2e)
- [並列開発](#並列開発)
- [開発ループ（Claude Code に回させる）](#開発ループclaude-code-に回させる)
- [コードと資料の地図](#コードと資料の地図)
- [M7 のコードの地図](#m7-のコードの地図)
- [M11 のコードの地図](#m11-のコードの地図)
- [M12 のコードの地図](#m12-のコードの地図)
- [エージェントの指示と guard（M15）](#エージェントの指示と-guardm15)
- [M15 から M18 のコードの地図](#m15-から-m18-のコードの地図)
- [英語版の文書（M18）](#英語版の文書m18)
- [動かしてはいけないもの](#動かしてはいけないもの)
- [変更の種類ごとの手順](#変更の種類ごとの手順)
- [守る制約](#守る制約)
- [回帰は最後に](#回帰は最後に)
- [未解決と既知の限界](#未解決と既知の限界)

## 最初に読むもの

| 順 | 文書 | 何がわかるか |
|---|---|---|
| 1 | [CLAUDE.md](CLAUDE.md) | 常に守る開発契約（作業の進め方、制約、入口のコマンド） |
| 2 | [docs/dev/PLAN.md](docs/dev/PLAN.md) | 実装計画の索引、マイルストーン（M0〜M18）、タスク一覧 |
| 3 | [docs/dev/handoff/](docs/dev/handoff/) | 最新の引継ぎ（[2026-12-05-m17-m18](docs/dev/handoff/2026-12-05-m17-m18.md)）：状態、未解決、次の操作 |
| 4 | [docs/dev/plan/status.md](docs/dev/plan/status.md) | タスク状態の一覧（生成物） |
| 5 | `tasks/<ID>.yaml`、[docs/dev/plan/](docs/dev/plan/) | 対象タスクの入力・完了条件・検証コマンド、マイルストーン別の詳細（M7 は [m7.md](docs/dev/plan/m7.md)） |
| 6 | [docs/design/](docs/design/01-purpose.md) | 仕様の正本（利用者も参照する） |
| 7 | [docs/dev/adr/](docs/dev/adr/) | 設計判断の理由と検証。詳細設計を変えるときはここに残す（M7 の結果は ADR-0067〜0071 の「結果」節） |
| 8 | [docs/dev/report/m7-results.md](docs/dev/report/m7-results.md)、[m8](docs/dev/report/m8-results.md)、[m9](docs/dev/report/m9-results.md)、[m10](docs/dev/report/m10-results.md)、[m15](docs/dev/report/m15-results.md)、[m16](docs/dev/report/m16-results.md)、[m17](docs/dev/report/m17-results.md)、[m18](docs/dev/report/m18-results.md) | M7 から M18 の結果、測定値、限界、未解決の所見 |
| 9 | [docs/dev/research/](docs/dev/research/README.md)（`REPORT.md`は非公開） | 設計の根拠にした調査 |

構成の全体像（層、依存の向き、データと証拠の流れ、状態機械、プロセスとポート、保護 path、拡張の入口、設計判断の索引）は [ARCHITECTURE.md](ARCHITECTURE.md) にあります。コードを読む前に、まずこの文書を読むと全体の地図になります。利用者に説明する全体像は [MLOPS_FACTORY.md](MLOPS_FACTORY.md) にあり、利用者向けの文書と食い違わないように、両方を合わせて直してください。

文書の全体の地図は [docs/README.md](docs/README.md)、全ファイルの分類（利用・開発・共有・実行時）は [docs/dev/materials.md](docs/dev/materials.md) にあります。

## 状態の見方

- **タスクの状態の正本**は、タスクごとの `tasks/<ID>.yaml` の `status` 欄です。完了の証拠は `tasks/evidence/<ID>.json` にあります。会話での「完了」は根拠になりません。
- **一覧**は [docs/dev/plan/status.md](docs/dev/plan/status.md) です（生成物。`make status` で作り直します）。
- **マイルストーンの結果と限界**は、報告にあります（[M7](docs/dev/report/m7-results.md)、[M8](docs/dev/report/m8-results.md)、[M9](docs/dev/report/m9-results.md)、[M10](docs/dev/report/m10-results.md)、[M15](docs/dev/report/m15-results.md)、[M16](docs/dev/report/m16-results.md)、[M17](docs/dev/report/m17-results.md)、[M18](docs/dev/report/m18-results.md)）。
- **最新の引継ぎ**は [docs/dev/handoff/](docs/dev/handoff/) にあります。日付の新しいファイル（[2026-12-05-m17-m18](docs/dev/handoff/2026-12-05-m17-m18.md)）から読みます。
- 計画の索引は [docs/dev/PLAN.md](docs/dev/PLAN.md) にあります。次の表は、マイルストーンが何であるかの一覧で、各行の内容は計画の内容です（達成の記録ではありません）。

| マイルストーン | 内容（計画） | 計画の場所 |
|---|---|---|
| M0 | 実行可能な土台：環境、契約、開発ハーネス | [m0.md](docs/dev/plan/m0.md) |
| M1 | 制御と証拠：永続の台帳、ジョブの中断と再開、入力・実験・候補の追跡 | [m1.md](docs/dev/plan/m1.md) |
| M2 | 最初の製品経路：異常検知の学習からローカル推論、承認、復旧まで | [m2.md](docs/dev/plan/m2.md) |
| M3 | 全ケース：残りのケースを同じ契約で動かす | [m3.md](docs/dev/plan/m3.md) |
| M4 | 閉じた改善ループ：A/B、成熟ラベル、人手レビュー、ドリフト検知と説明 | [m4.md](docs/dev/plan/m4.md) |
| M5 | 検証結果：故障、権限、再現性、資源、全ケースの証拠 | [m5.md](docs/dev/plan/m5.md) |
| M6 | 整理：開発用と利用用の資料と入口、コードの境界 | [m6.md](docs/dev/plan/m6.md) |
| M7 | 基盤の刷新：Temporal、Optuna、表形式モデル、推論 backend、管理コンソール | [m7.md](docs/dev/plan/m7.md) |
| M8 | 管理コンソールの閲覧を認証なしにする | [m8.md](docs/dev/plan/m8.md) |
| M9 | 管理コンソールの使いやすさ：表示の整形、説明、認証なしの操作 | [m9.md](docs/dev/plan/m9.md) |
| M10 | Claude Code を主な入口にする、コンソールの英日切替、全体像の 2 文書 | [m10.md](docs/dev/plan/m10.md) |
| M11 | 表形式データの素早い検証（quick） | [m11.md](docs/dev/plan/m11.md) |
| M12 | 管理コンソールで開発・実験・推論の記録を表示する（読み取り） | [m12.md](docs/dev/plan/m12.md) |
| M13 | 開発の高速化、型検査の ty への移行、安全の先行修正、コメントの英語化 | [m13.md](docs/dev/plan/m13.md) |
| M14 | ports・adapters・plugin host への再設計（挙動は変えない） | [m14.md](docs/dev/plan/m14.md) |
| M15 | エージェントに依存しない操作面と、OpenAI Codex・OpenCode の対応 | [m15.md](docs/dev/plan/m15.md) |
| M16 | ML ライブラリと cloud の実証：quick のモデル族の記述子、torch の plugin、S3 互換の ObjectStore | [m16.md](docs/dev/plan/m16.md) |
| M17 | 版を上げる変更：candidate v3、Linux の lock と container、case の記述子、評価器の新しい版、remote の実行 | [m17.md](docs/dev/plan/m17.md) |
| M18 | 文書の英語版 | [m18.md](docs/dev/plan/m18.md) |

## 開発環境

```bash
make setup PROFILE=lite     # uv.lock どおりに依存を入れる（ネットワーク使用）
make check                  # 高速検査：format / lint / type / schema / docs + 速い単体・性質テスト（offline）
make test                   # 全件を offline で並列実行（network / real_claude / real_codex / real_opencode / isolated は除く）
make status                 # タスク状態の一覧 docs/dev/plan/status.md を再生成
```

- Python 3.12、[uv](https://docs.astral.sh/uv/)、git。コマンドは `uv run --frozen factory ...` の薄いラッパーです（`uv run factory --help`）。
- 命令は `--help` で 2 つのパネル（利用／開発）に分かれます。開発の命令は `check` `verify` `task` `snapshot` `schema` `fixtures` `scenarios` `failures` `trace` `loop` `factory-loop` `console-check` `console-e2e` `agents` です。
- **依存の group**：`dev`、`vision`・`nlp`（arm64 だけ）、`reports`、`tabular`（xgboost・lightgbm）、`onnx`（onnxruntime。arm64 だけ）。`default-groups` に全部が入っています。G15 の broker のため、本体の依存に `mcp` を足しました（M15）。`uv.lock` は M17 で Linux arm64（`linux/aarch64`）の環境も解決します（container の image のため。macOS の解決は変えていない）。XGBoost・LightGBM は **Homebrew の libomp** が import に要ります（`make doctor` が報告する。導入は人が行い、setup は brew を実行しません）。
- **Node（22.13 以上・25 未満）と npm** は人が導入します。`make console-setup`（`npm ci --ignore-scripts`、ネットワーク）と `make console-browser`（Chromium の取得、ネットワーク、一度だけ）を、人が実行します。
- このディレクトリだけを変更対象とし、他案件の未コミット変更を巻き戻しません（[ADR-0001](docs/dev/adr/0001-project-boundary-and-storage.md)）。

## タスク駆動の進め方

1 つのタスクにつき、**入力・完了条件・検証コマンド**が `tasks/<ID>.yaml` に定義されています。

```bash
uv run factory task status                 # 状態の一覧
uv run factory task plan                   # 依存と編集範囲が衝突しない並列 batch
make verify TASK=<ID>                      # そのタスクに関係するテストだけを実行し、証拠を保存
uv run factory task done <ID>              # 証拠が揃っていれば完了を記録（足りなければ拒否）
make verify TASK=T0n                       # マイルストーン末の全件回帰（M7 は T07、M10 は T10。単独で実行）
```

1 つのタスクを進める流れを図にします。矢印は、次の段階へ進む順序です。失敗は、再現ケースにしてから直します。回帰は、マイルストーンの最後に単独で行います。

```mermaid
flowchart LR
    SEL["依存を満たす未完了のタスクを選ぶ"]
    CLM["claim（並列の実装役が最初に行う。範囲を占有）"]
    IMP["実装（allowed_paths の範囲だけ）"]
    VER["make verify TASK=ID（受入シナリオと自分のテスト）"]
    FIX["再現ケース・原因・修正・回帰検査"]
    DONE["task done（証拠と照合して完了を記録）"]
    HO["引継ぎ（ID・変更・コマンド・終了コード・証拠・次の操作）"]
    REG["回帰 T0n（マイルストーンの最後に単独で）"]
    SEL --> CLM --> IMP --> VER
    VER -->|"失敗"| FIX
    FIX --> VER
    VER -->|"成功"| DONE --> HO
    HO --> SEL
    DONE -.->|"すべて完了したら"| REG
```

図は簡略化しています。開発ループは、最大 3 回の修正、同一の失敗 2 回、15 分、見積もり 2 USD のいずれかで止まります（ループの上限。`make loop` を使う場合）。

1. 上の「最初に読むもの」で、未完了で依存条件を満たすタスクを 1 つ選びます。
2. 入力・出力・不変条件・検証方法を先に明確にし、最小の縦断経路を実装します。学習の前にデータと分割を検査します。
3. `make verify TASK=<ID>` で証拠を保存し、受入条件と証拠が一致してから完了を記録します。失敗・未実施・スキップを成功として扱いません。
4. 失敗は再現ケース・原因・修正・回帰検査に変換します。同じ失敗の無限再試行はしません（手順：[failure-regression](docs/dev/runbooks/failure-regression.md)）。
5. 次のタスクへ進む前に、引継ぎ（task ID、変更、コマンド、終了コード、evidence、未解決、次の操作）を残します。

`make verify` の終了コードを読むときは、パイプ（`| tail`）を使わないでください。パイプは終了コードを隠します。pytest は `FACTORY_NO_NETWORK=1` で実行します。

## 検査の階層

| 階層 | 場所 | 内容 |
|---|---|---|
| fast | `tests/unit`、`tests/property` | 速い単体・性質テスト。`make check` が含む |
| process | `tests/integration` | 実プロセスを使う統合（Temporal の dev server、実 worker、console の子プロセスなど） |
| scenario | `tests/scenarios` | 故障注入（X01–X30。M7 の X23–X30 は `test_q05_m7_failures.py`）。`catalog.yaml` に対応を持つ |
| security | `tests/security` | 秘密・隔離・拒否の検査（M7 はコンソールの security 検査を含む。M8 は匿名の閲覧・DNS rebinding・cross-origin の検査を含む） |

検査の階層を図にします。上から順に、速い検査から重い検査へ並びます。タスクの verify は、受入シナリオと自分のテストだけを回します。全件は回帰タスクで行います。

```mermaid
flowchart TB
    FAST["fast：tests/unit と tests/property（make check が含む）"]
    PROC["process：tests/integration（実プロセス。Temporal など）"]
    SCEN["scenario：tests/scenarios（故障注入）"]
    SEC["security：tests/security（秘密・隔離・拒否）"]
    REG["回帰 T0n：全件（マイルストーンの最後に単独で）"]
    FAST --> PROC --> SCEN --> SEC --> REG
```

network・real_claude・real_codex・real_opencode・isolated の marker は、`-m` で明示したときだけ動きます（通常の検査には含まれません）。

- タスクの `verify` は、受入シナリオとタスク自身のテストだけを回します。全件は回帰タスクで行います（[ADR-0033](docs/dev/adr/0033-task-scoped-verification.md)）。
- **marker**：実ネットワークは `network`、実 Claude は `real_claude`（費用が出ます）、実 Codex・実 OpenCode は `real_codex`・`real_opencode`（費用が出て、source を送ります）、Docker は `isolated`。いずれも `-m` で明示したときだけ動き、通常の検査には含まれません（offline の marker の式は `Makefile` の `make test` と同じ 1 つ）。
- **`isolated`（Docker。明示したときだけ）**：`isolated` の profile（`tests/security/test_q02_isolated.py`）と、M17 の container の ComputeRunner（`tests/integration/test_v09_container_runner.py`）。Docker Desktop が要ります。container の試験は、`uv.lock` の Linux arm64 の解決から作る image を使い、無ければ module の fixture が作ります（base image の取得と pip が network を使う）。手で作る・確かめる・消すときは `uv run python -m mlops_factory.adapters.container.image build|status|remove` です。Docker や image が無いときは skip ではなく失敗します。
- **`network` だけの試験（人が実行する）**：実 S3・MinIO への往復（`tests/unit/test_v07_s3_objectstore.py`）と、実 remote への往復（`tests/unit/test_v12_remote_runner.py`）。人が `FACTORY_S3_TEST_*`・`FACTORY_REMOTE_TEST_*` の環境変数（endpoint と、secret の**名前**。資格情報そのものは置かない）を設定し、`-m network` で選んだときだけ動きます（変数が無いか `FACTORY_NO_NETWORK` があれば skip）。実 S3 と実 cloud での動作は未確認です（M16・M17 の結果）。それ以外の試験は、偽の転送と loopback の server を使います。
- Temporal を使う検査は、取得済みの `temporal` の CLI が要ります。無い環境では、理由つきで失敗します（スキップを成功にしません）。
- **xgboost・lightgbm・torch は、同じ pytest の process で import しない**（後述の守る制約）。

## 管理コンソールの検査（console-check・console-e2e）

| 命令 | 何をするか | ネットワーク | 失敗したとき |
|---|---|---|---|
| `uv run factory console-check`（`make console-check`） | `console/` で、型検査（tsc）、lint（eslint）、単体 test（vitest）、build、API の drift の検査（OpenAPI と生成物）、配信物の検査を順に行う。6 段階すべてが通って成功 | 不要 | 理由コードで止まる：`node_missing`（10）、`node_unsupported`（11）、`npm_missing`（12）、`console_deps_missing`（13。`make console-setup`）、`console_deps_stale`（14）、`npm_unsupported`（15）。段階の失敗は 1 |
| `uv run factory console-e2e`（`make console-e2e`） | 実ブラウザ（Playwright の Chromium）で、fixture の project に対して、本物の loopback の HTTP で `console/e2e/` の spec を実行する（最新の数は tasks の証拠で確かめる）。**取得はしない** | 不要 | `playwright_missing`（16）、`browser_missing`（17。人が `npx playwright install chromium` で取得する）、`fixture_failed`（18）、`server_failed`（19）。スキップはしない |

- 実ブラウザは、Playwright が固定した Chromium の版（この環境では r1254、Playwright 1.65.0）が、`PLAYWRIGHT_BROWSERS_PATH` かその既定のキャッシュに必要です。
- `console/` の依存は `npm ci --ignore-scripts` で入れます（lifecycle script は走らせない）。`console/AUDIT.md` は `make console-audit`（ネットワーク使用）で再作成します。
- API の型は、OpenAPI から生成します（`console/scripts/api.mjs`）。API の schema を変えたら、生成物と drift の検査が失敗するので、再生成します。
- Vitest は `console/e2e/` を除外しています（Playwright の spec を拾うと失敗します）。
- ログインはありません（ADR-0073）。閲覧も操作も認証なしです。操作の主体は起動時に決まり（`--as`、または登録済みの人の actor が 1 人ならそれ）、主体が決まらなければ閲覧のみで起動します（Y11・Y20）。`--require-login` は廃止しました。`factory console-e2e` の実ブラウザ検査（`console/e2e/`）は、Y23 で M9 の画面と認証なしの操作に合わせて更新済みです。M9 の Y23 の証拠（`tasks/evidence/Y23.json`）では exit 0 で、chromium r1254 で通りました（その時点の記録。最新の数は tasks の証拠で確かめる）。Firefox・WebKit は未確認です。`factory console-e2e` は chromium が要ります（取得は人が行う）。

## 並列開発

`uv run factory task plan` で衝突しない batch を作り、task ごとに実装役サブエージェント（[.claude/agents/factory-implementer.md](.claude/agents/factory-implementer.md)）を並列に起動します。実装役は最初に `factory task claim <ID>` し、hook が範囲外と共有ファイル（task 定義・CLI・lock・契約・interface）への書込みと `verify` / `done` を拒否します。共有ファイルの統合と `verify` → `done` は、編集の止まった状態で主セッションが 1 つずつ行います。独立した確認には読み取り専用の [factory-reviewer](.claude/agents/factory-reviewer.md) を使います。詳細は [ADR-0014](docs/dev/adr/0014-parallel-subagents.md) と [runbook](docs/dev/runbooks/parallel-development.md)。

並列開発の流れを、役割ごとに描いた図です。claim は task ごとに排他で、verify と done は主セッションだけが行います。hook は補助で、重要な制約は controller 側でも検査されます。

```mermaid
sequenceDiagram
    participant M as 主セッション（オーケストレータ）
    participant I as 実装役（task ごと）
    participant R as レビュー役（読取り専用）
    participant H as hook（補助）
    M->>M: task plan で衝突しない batch を作る
    M->>I: 実装役を起動（範囲は allowed_paths）
    I->>H: factory task claim（範囲を占有）
    H-->>I: 範囲が重なれば拒否（claim は task ごとに排他）
    I->>I: 範囲内だけを編集し、対象のテストを実行
    I->>H: verify や done を試す
    H-->>I: 拒否（実行するのは主セッションだけ）
    I-->>M: 完了報告（差分と、共有ファイルの変更の依頼）
    R-->>M: 独立の確認（読取り専用）
    M->>M: 共有ファイルを統合（編集が止まった状態で）
    M->>M: make verify TASK=ID を依存順に 1 つずつ
    M->>M: make done TASK=ID（claim は done で解放される）
```

## 開発ループ（Claude Code に回させる）

| 命令 | 何をするか | 上限・注意 |
|---|---|---|
| `make loop TASK=<ID>`（`factory loop`） | リポジトリの 1 タスクを Claude に回させる開発ループ。M15 から `--agent`（claude・codex・opencode）と `--isolation`（none・worktree）を選べる（Claude 以外は `--isolation worktree` が要る） | 最大 3 回の修正・同一失敗 2 回・15 分・見積もり 2 USD のいずれかで停止 |
| `factory factory-loop` | 工場改善ループ：固定したタスク集合でハーネス構成を比較する | 保持タスク集合は版 2（`fixtures/factory_tasks/`） |

実 Claude を呼ぶ検査は `-m real_claude` で明示したときだけで、費用は見積もりです。hook は補助であり、重要な制約は controller 側でも検査されます。Codex・OpenCode は今は段 T0（対話・助言）だけです（M15 の結果）。

## コードと資料の地図

| 場所 | 内容 | 分類 |
|---|---|---|
| `src/mlops_factory/` | 本体。配置の定数は [layout.py](src/mlops_factory/layout.py) | 共有 |
| `src/mlops_factory/{harness,testing}/`、`loops/{dev,factory}/` | タスク検証・証拠・hook・並列開発・test 補助・開発ループ | 開発 |
| `src/mlops_factory/loops/{experiment,operations}/`、`cases/`、`serving/` ほか | 利用者が動かす製品 | 共有 |
| `console/` | 管理コンソールの frontend（TypeScript。`src/`、`e2e/`、`scripts/`、`package-lock.json`） | 共有 |
| `tests/`、`tasks/`、`scripts/dev/`、`.claude/` | 検査、タスク定義と証拠、開発の補助、hook・subagent | 開発 |
| `contracts/`、`pipelines/`、`assets/`、`fixtures/` | ケース契約・パイプラインの定義（`pipeline.yaml`）・出典の台帳・小さな固定入力 | 共有 |
| `README.md`、`docs/user/`、`scripts/user/` | 利用者向け | 利用 |
| `docs/dev/`、`CLAUDE.md`、この文書 | 開発者向け | 開発 |

ディレクトリ構成の詳細は [layout.md](docs/dev/plan/layout.md)、分類の根拠は [ADR-0066](docs/dev/adr/0066-separate-dev-and-user-materials.md) です。

- **分類は [docs/dev/materials.yaml](docs/dev/materials.yaml) が唯一の正本**です（上から順に最初に当たった規則が決める）。新しいファイルに規則が無いと `tests/unit/test_materials.py` が失敗します。表は `uv run python scripts/dev/render_materials.py` で再生成します。
- **製品のモジュールは、分類が `dev` のモジュールを import しません。** 例外は理由つきの一覧だけです（`tests/unit/test_architecture_boundaries.py`）。
- **利用者向けの文書は、開発者向けの文書への必須の参照を持ちません。** 参照だけの行には `開発者向け` と明記します（`tests/unit/test_materials.py`）。
- test の補助は `src/mlops_factory/testing/`（kit は `testing/kits/`）にあり、製品のパッケージの中には置きません。

## M7 のコードの地図

| 場所 | 中身 | 関連する ADR・task |
|---|---|---|
| `src/mlops_factory/orchestration/` | Temporal。`runtime.py`（dev server の起動・停止・診断）、`spec.py`（`pipeline.spec.v1`）、`workflows.py`（`CasePipelineWorkflow`）、`activities.py`（stage を監督付き subprocess で実行。`maximum_attempts=1`）、`stagecache.py`（stage cache と marker）、`worker.py`、`batch.py`（バッチの workflow）、`inference.py`（`/v1/jobs` の submitter と workflow）、`tuning.py`、`ledger.py`（台帳への冪等な書込み）、`reconcile.py`（report only）、`payloads.py`（参照と digest のみ）、`cli.py`（`factory temporal ...`） | ADR-0068。J01–J05、V04、Q05 |
| `src/mlops_factory/pipelines/` | `runner.py`（`factory pipeline run` の経路。Temporal）、`stage.py`（stage の処理本体。DVC に依存しない）。`pipelines/<case>/pipeline.yaml` と `params.yaml`（DVC の `dvc.yaml` は廃止） | ADR-0068。J02、J04 |
| `src/mlops_factory/tuning/` | 探索。`space.py`（`TUNABLES` の範囲から作る探索空間）、`study.py`（SQLite の study。pickle は使わない）、`objective.py`（dev の目的関数）、`result.py`、`report.py`（`tune report` と `--reproduce`）、`cli.py`（`factory tune ...`） | ADR-0069。N01–N03 |
| `src/mlops_factory/loops/experiment/` | 実験 loop。Optuna の統合（`controller.py`、`devcompare.py` の `SUPPORTED = (anomaly_demo, forecast_demo)`） | ADR-0069。N02 |
| `src/mlops_factory/tabular/` | XGBoost・LightGBM の学習と native 形式の保存・読込。`process.py` は、torch より先に xgboost・lightgbm を import し、torch の後の booster（`torch_before_booster`）と booster の後の torch（`torch_after_booster`）をどちらも拒否する guard（`ensure_safe_process()`）。`_probe.py`、`formats.py`（形式の検査） | ADR-0070。M01 |
| `src/mlops_factory/backends/` | 推論 backend。`registry.py`（許可する kind、既定、`guard_process`、`check_host`、`assert_parity`）、`sklearn_backend.py`、`xgboost_backend.py`、`lightgbm_backend.py`、`numpy_backend.py`、`matrix_backend.py`、`torch_backend.py`、`onnx_backend.py` | ADR-0070。V01–V03 |
| `src/mlops_factory/serving/` | 推論のサーバー。`jobs.py`（`/v1/jobs` の状態と上限。SQLite の `JobStore`）、`worker.py`（`--jobs on`）、`app.py`（routes） | ADR-0070・0068。V04 |
| `src/mlops_factory/skops_io.py` | skops の import を、torch を隠して行う helper（booster と同居させない） | ADR-0070（spike S2-35） |
| `src/mlops_factory/console/` | 管理コンソールの backend（FastAPI）。`app.py`（OpenAPI・起動の確認・`GET /api/me`）、`auth.py`（操作の主体の解決、役割、監査への書込み。ログインは無い）、`security.py`（Host・Origin・CSRF・CSP）、`routes/`（読取り `read.py`・`workflows.py`、操作 `operations.py`。permit の書込みは無い）、`readmodels/`（dashboard の read model を再利用。M9 で `scope.py` の Project・Model の絞り込み、詳細の by-id 経路）、`actions.py`（既存の policy を呼ぶ）、`static.py`（配信物の検査）、`cli.py`（`factory console serve|openapi`）、`webcheck.py`（console-check）、`e2echeck.py`（console-e2e） | ADR-0071・0072・0073（ログインなし）。Y01–Y22 |
| `console/` | TypeScript（strict）・React・Vite・TanStack Query・React Router。`src/`（画面と型付き client。`src/api/generated`）、`e2e/`（Playwright の spec）、`scripts/`（API の生成・drift、audit）、`package-lock.json`、`AUDIT.md`。M9 で `src/glossary/`（説明の用語集）、`src/charts/`（手書きの SVG の図）、`src/format/`（数値・日時の表示）、`src/gettingStarted/`、`src/links/`、`src/scope/` を足した | ADR-0071・0072・0073。Y03–Y22 |
| `contracts/cases/<case>/` | 契約（`<case>` は case id。旧名の `contracts/cases/anomaly/` などは v1 の固定として残る）。`candidate.v2`・experiment の v2・`pipeline.spec.v1`・`trial.v2` を追加（v1 は不変） | ADR-0067・C03 |
| `tests/unit/test_*m7*`、`tests/unit/test_j0*`、`tests/unit/test_y0*`、`tests/unit/test_n0*` ほか | M7 の単体 test | 各 task |
| `tests/integration/test_j0*`、`test_v04_*`、`test_y0*`、`test_n0*`、`test_q05_m7_resources.py` | M7 の統合 test（実 Temporal、実 console） | 各 task |
| `tests/scenarios/test_q05_m7_failures.py`、`test_q05_n02_crash_points.py`、`tests/scenarios/q05-record/` | 故障注入 X23–X30、crash point、資源の記録（JSON） | Q05 |
| `tests/security/test_y07_console_security.py`、`tests/security/test_y10_console_open_read.py`、`tests/security/test_y20_console_open.py` | コンソールの security 検査（M8 は匿名の閲覧・DNS rebinding・cross-origin。M9 の Y20 は、ログインの廃止後の書込み：Host・Origin・CSRF・監査・hook の補助）。`tests/security/test_y23_console_m9.py`（Y23：全画面と応答の生データ走査、攻撃の拒否、ADR-0073 の限界の明示）。Y07・Y10 の試験は、M9 の契約へ合わせた後、`factory task sweep` で再検証した（2026-11-27） | Y07・Y10・Y20・Y23 |
| `docs/dev/report/m7-*.md`、`docs/dev/adr/006[7-9]*.md`、`docs/dev/adr/007[0-2]*.md`、`docs/dev/report/m8-*.md` | 測定の記録と設計判断 | ADR-0067〜0072 |

**実行時の作業領域**（Git に入れない）：`.factory/temporal/`（Temporal の永続 DB）、`.factory/tuning/`（study の DB）、`.factory/inference-jobs/`（job の状態と入力・結果のファイル）、`.factory/batch-inputs/`、`.factory/work/`（stage の作業領域と manifest）。

## M11 のコードの地図

| 場所 | 中身 | 関連する ADR・task |
|---|---|---|
| `src/mlops_factory/quick/` | 表形式データの quick（dev の評価だけ）。`cli.py`（`quick` の 4 つの命令。`quick_app` を `cli/main.py` が載せる。重い import は命令の中で行う）、`pipeline.py`（10 手順の統合。`run_quick`・`resume_quick`・`regenerate_report`・`list_runs`・`show_run`）、`intake.py`（取り込みの安全）、`profile.py`（label 非依存の理解と screen）、`split.py`（quick 専用の分割）、`features.py`、`models.py`、`families.py`（族の宣言 `FamilyDescriptor`。V05）、`torch_family.py`（plugin の族 `torch_mlp`。許可一覧に載せたときだけ候補。V06）、`boosters.py`（`available_boosters()`）、`metrics.py`、`tune.py`（探索）、`final.py`（test の宣言と保存の順序）、`record.py`（MLflow と台帳）、`report.py`・`charts.py`（レポート）、`manifest.py`・`steps.py`（checkpoint と再開）、`asset.py`（`--asset hf:<id>` の入力の解決と検証。取得はしない。D06）、`text_embed.py`（`--text-column`・`--encoder`：固定した取得済みの encoder と plugin `text-embed` で文章の列を埋め込む。D07）、`guard.py`（排他・kill switch・監査）、`errors.py`・`results.py`・`request.py`・`limits.py`・`ids.py` | ADR-0076、[設計 18](docs/design/18-quick-modeling.md)。A01〜A07 |
| `tests/unit/test_a0*_quick_*.py`、`tests/integration/test_a0*_quick_*.py`、`tests/security/test_a07_quick_security.py` | quick の試験（canary の試験を含む） | A01〜A07 |
| `tests/unit/test_h14_m11_foundation.py`、`tests/unit/test_m11_plan.py` | M11 の土台（H14）と、計画と task の一致の検査 | H14 |
| `docs/dev/plan/m11.md`、`docs/dev/adr/0076-quick-modeling.md` | M11 の計画と設計判断 | ADR-0076 |
| `tasks/evidence/A01.json` から `tasks/evidence/A07.json` | 各 task の検証の証拠（状態の正本は `tasks/<ID>.yaml`） | A01〜A07 |

**実行時の作業領域**（Git に入れない）：`.factory/quick/<run id>/`（実行ごとの作業の場所）、`.factory/reports/quick/<run id>/`（レポート）。

## M12 のコードの地図

| 場所 | 中身 | 関連する ADR・task |
|---|---|---|
| `src/mlops_factory/console/readmodels/` | 読み取りのモデル。`quick.py`、`tracking.py`（MLflow の SQLite を読み取り専用で読む。`mlflow` は import しない）、`evaluations.py`、`loop_detail.py`、`data_reports.py`、`inference.py`・`inference_reads.py`、`activity.py`。経路の分類は `scope.py` | ADR-0077、[設計 17](docs/design/17-management-console.md) の 8 章。Y31〜Y37 |
| `console/src/views/` | 画面。`Quick.tsx`、`Tracking.tsx`、`Evaluations.tsx`、`LoopDetail.tsx`、`DataReports.tsx`、`Inference.tsx`、`Activity.tsx`、`Overview.tsx` と、その詳細の画面 | Y31〜Y37 |
| `tests/unit/test_y3*.py`、`tests/integration/test_y3*.py`、`tests/security/test_y3*.py` | 読み取り・画面・生データを出さないことの試験 | Y31〜Y38 |
| `tests/unit/test_h15_m12_foundation.py`、`tests/unit/test_m12_plan.py`、`tests/unit/test_k14_m12_docs.py` | M12 の土台、計画と task の一致、文書とコードの一致の検査 | H15、K14 |
| `docs/dev/plan/m12.md`、`docs/dev/adr/0077-console-visibility.md` | M12 の計画と設計判断 | ADR-0077 |

画面を足すときの登録先は [ARCHITECTURE.md](ARCHITECTURE.md) の 8 章にあります。状態の正本は `tasks/<ID>.yaml` です。

## エージェントの指示と guard（M15）

M15 で、開発の保証を特定のエージェントの hook ではなく、controller と OS の境界に置きました（[ADR-0080](docs/dev/adr/0080-agent-neutral-operation.md)、[設計 20](docs/design/20-agent-interfaces.md)、[M15 の結果](docs/dev/report/m15-results.md)）。

- **指示の正本は 1 つ**：`CLAUDE.md` と `AGENTS.md`（とエージェントの生成された設定）は、`src/mlops_factory/agents/instructions/contract.md` から `uv run factory agents render` で作る生成物です。`CLAUDE.md` を直接編集しません。正本を直したら `render` を実行し、`uv run factory agents render --check` で生成物が一致することを確かめます（手で編集された生成物は `--force` が無ければ上書きしない）。
- **guard**：hook の判定は `factory.guard/v1`（`src/mlops_factory/agents/guard.py`）の 1 か所で、各エージェントの translator（Claude Code は `agents/claude_code.py`）が tool の呼び出しを渡します。開発ループの中と、工場が起動したエージェントの中では、知らない tool・MCP の tool・読めない入力・guard 自身の失敗を拒否します。対話では助言です。guard は保証ではありません（shell の命令は文字の検査をすり抜けうる）。保証は controller（固定した保護 path、証拠、台帳）と OS の境界（G10）にあります。
- **broker**：`uv run factory agents broker` は、型つきの操作を MCP の tool として stdio で出します（G15）。人の操作は出しません。G15 は、`task done` の前に claim の範囲と実際の変更を照合する検査も足しました。
- **使い捨ての作業 tree**：開発ループの `--isolation worktree` は、使い捨ての作業 tree で動かし、二段で取り込みます（許可の外・保護 path・bytecode・link・衝突は全部拒否）。macOS の Seatbelt の境界は canary で確かめました（M15 の結果）。
- **人の決定が要るもの**：Codex の project の信頼と canary の実行、Codex の実費の記録（台帳の `report:codex` は費用不明で有料の実行を拒む）、OpenCode の導入。OpenCode での動作は未確認です。

## M15 から M18 のコードの地図

| 場所 | 中身 | 関連する ADR・task |
|---|---|---|
| `src/mlops_factory/agents/` | エージェントに依存しない操作面。`guard.py`（`factory.guard/v1`）、`claude_code.py`・`codex.py`・`opencode.py`（translator と adapter）、`adapter.py`、`supervisor.py`（process の監督）、`usage.py`（費用の出所）、`worktree.py`（使い捨ての作業 tree）、`render.py`（指示の生成）、`broker.py`・`mcp_broker.py`（broker）、`instructions/contract.md`（指示の正本） | ADR-0080・0082。G06〜G15 |
| `src/mlops_factory/quick/families.py`、`plugins/torch_tabular/`、`contracts/plugins/allow-list.yaml` | quick のモデル族の記述子（`FamilyDescriptor`）。torch の表形式モデルの plugin（族 `torch_mlp`。`environment = "project"`）。許可一覧への登録は依頼者の承認（2026-12-05） | ADR-0083。V05・V06 |
| `src/mlops_factory/adapters/s3/` | S3 互換の ObjectStore（SDK なし。署名は標準 library）。既定は local のまま。実 S3 は未確認 | V07 |
| `src/mlops_factory/contracts/manifests.py` ほか | `factory.candidate/v3`（case の開いた ID と予約語、device、実行先、plugin の参照）。v1・v2 は変えない | ADR-0084。V08 |
| `src/mlops_factory/adapters/container/` | container の ComputeRunner（`compute.py`、`docker.py`、`image.py`、手元の監督 process の `supervise.py`）。stage cache の鍵は版 3（OS・arch・image の digest）で、それ以前の記録は全部外れる。container で実行してよいと宣言した操作は無く、製品の設定で `kind: container` を選ぶと理由つきで拒否する（宣言は人の決定） | ADR-0084。V09 |
| `src/mlops_factory/contracts/case_descriptors.py` | case の記述子。本体の外の case は plugin として、その process の間だけ登録する（固定・受入・配備には通さない。人の決定） | ADR-0084。V10 |
| `src/mlops_factory/evaluation/saved.py`、`src/mlops_factory/evaluation/recheck.py` | 評価器の版 2（指標は保存した予測の読み戻しから計算。serving の読み込みは digest から外し、候補ごとの snapshot で確かめる。版 1 に固定した holdout は「再固定が要る」と拒否する。独立の再計算） | ADR-0084。V11 |
| `src/mlops_factory/adapters/remote/` | remote の ComputeRunner（SDK なし。偽の転送と loopback で試験）。実 cloud は未確認 | ADR-0084。V12 |
| `contracts/pins/accepted-changes.yaml` | byte を固定した file の、人の決定で受け入れた変更の表（後述） | M17 |
| `README.en.md`、`docs/en/`、`scripts/dev/doc_i18n.py` | 文書の英語版と、その鮮度・対応の検査（後述） | ADR-0081。K16〜K20 |

利用者向けの手順書は `docs/user/guides/agents/`（Codex・OpenCode）と `docs/user/guides/plugins/`（container・remote・S3）にあります。状態の正本は `tasks/<ID>.yaml` です。

## 英語版の文書（M18）

利用者・設計・開発者向けの文書には英語版があります（`README.en.md`、`docs/en/`。規則と対訳表は [docs/en/README.md](docs/en/README.md)）。**正本は日本語のまま**です（[ADR-0081](docs/dev/adr/0081-english-documents-and-comments.md)）。

- 英語版の先頭の行は、元の文書の sha256 を持ちます（`<!-- translation-of: <元の path> sha256:<hex> -->`。`docs/en/CONTRIBUTING.md` は `derived-from:`）。
- **日本語の文書を直したら、その英語版も直し、先頭の sha256 を `shasum -a 256 <元の文書>` の値に更新します。** この文書（`DEVELOPMENT.md`）を直したときは、`docs/en/DEVELOPMENT.md` と `docs/en/CONTRIBUTING.md` の両方の digest を更新します。
- code block・inline code・URL は元と一字一句同じにし、相対 link は解決すること（英語版があればそちらへ）。
- `uv run --frozen python scripts/dev/doc_i18n.py status` が全件の状態（`fresh`・`stale`・`missing`）と問題を示します。通常の検査は「古い」英語版を失敗にしません。公開の前に `status --strict` で、古い・無い英語版も失敗にして確かめます。
- 英語の文章そのものは機械では確かめません（anchor も検査しない）。

## 動かしてはいけないもの

`tasks/`、`contracts/`、`.claude/`、`src/mlops_factory/{evaluation,policy,harness,control}/`、`assets/audit-exceptions.yaml` は、ケース契約の**保護 path** です。評価基準・承認ポリシー・保護された評価器・予算上限を、実験候補の合格のために変更してはなりません。

これらを変える開発タスクでは、新しい版と独立した受入検査を作り、既存実験の証拠を遡及して書き換えません。場所を動かすことも同じ扱いで、M5 の候補の証拠に波及します（ADR-0066）。

M7 でも、受入データ（holdout）を実装・検査・探索に使わず、新しい受入評価を実行していません。

**byte を固定した file**：保護された評価器・契約・`uv.lock` などの一部の file は、固定の検査（I10・I11・P05・P07・P08）が byte の digest で固定しています。固定した file を変えてよいのは、人の決定が記録されたときだけです。そのとき主セッションが `contracts/pins/accepted-changes.yaml`（保護 path）に、変えた file の**正確な sha256**、その `task`、根拠の `decision`（日付つきの人の決定）、`what` を 1 行ずつ足します。固定の検査は、表にある digest とちょうど一致する byte だけを受け入れます。`tests/unit/test_accepted_pins.py` が表を検査します（各項目が task と決定を持つ、表の file が今その digest を持つ。file が変わって古くなった項目は失敗する）。`uv.lock` は表に載せず、I10 が受け入れた変更の履歴とともに digest を持ちます。

保護 path の扱いを図にします。評価基準、承認 policy、保護された評価器、予算上限は、候補の合格のために変えません。

```mermaid
flowchart LR
    PATHS["保護 path：tasks・contracts・.claude・src/mlops_factory の evaluation・policy・harness・control・assets/audit-exceptions.yaml"]
    LOOP["開発ループ：起動時に保護版の hash を取り、各ステップの前に照合"]
    STOP["変わった：waiting_human（protected_changed で止まる）"]
    GO["変わらない：続行"]
    WANT["評価基準・承認 policy・予算上限を変えたい"]
    NEW["新しい版と独立した受入検査を作る（既存の実験の証拠は書き換えない）"]
    PATHS --> LOOP
    LOOP -->|"変わった"| STOP
    LOOP -->|"変わらない"| GO
    WANT --> NEW
```

## 変更の種類ごとの手順

| やりたいこと | すること |
|---|---|
| ファイルを足す | [materials.yaml](docs/dev/materials.yaml) に規則を足し、表を再生成する |
| docs や生成物の置き場所を変える | `layout.py` の定数を直し、`tests/unit/test_docs_layout.py` を通す |
| 詳細設計を変える | `docs/design/` と [docs/dev/adr/](docs/dev/adr/) に理由と検証を残す |
| 評価・policy・budget を変える | 新しい版と独立した受入検査を作る（保護 path） |
| 失敗を直す | 再現ケース → 原因 → 修正 → 回帰検査 |
| `CLAUDE.md`・`AGENTS.md` を直す | 正本の `src/mlops_factory/agents/instructions/contract.md` を直し、`uv run factory agents render` で作り直す（`--check` で一致を確かめる） |
| byte を固定した file を変える | 人の決定の後で、`contracts/pins/accepted-changes.yaml` に正確な sha256・task・decision を記録する（`tests/unit/test_accepted_pins.py`） |
| 日本語の文書を直す | 英語版の対応する部分を直し、先頭の sha256 を更新する（`scripts/dev/doc_i18n.py status`） |
| コマンドを足す | `panels.py` で利用／開発のどちらかに割り当てる（`tests/unit/test_cli_panels.py`） |
| 利用者向けの文書を直す | そのマイルストーンの回帰タスク（T0n）の前に直す。直した後は、その回帰を再実行する |
| console の API を変える | OpenAPI の生成物を作り直す（`npm run gen:api`）。`console-check` の drift 検査を通す |
| ケースの id を使う | id は `src/mlops_factory/caseids.py` の `ACTIVE_CASES`（`<case>_demo`）から読む。旧名は書かない（旧名の記録を読むときだけ `caseids` の対応を通す。旧名を新しい入力として渡すと `parse_input` が拒否する）。文書の例には新しい id を使う（ADR-0086。`tests/unit/test_v18_demo_docs.py`） |
| pipeline の stage を足す | `pipelines/<case>/pipeline.yaml` に宣言する。workflow のコードは増やさない（ADR-0068） |

## 守る制約

要約です。詳細は [CLAUDE.md](CLAUDE.md) の §3 と [docs/design/](docs/design/01-purpose.md) にあります。

- 生の SMS・画像・顧客履歴・評価ラベルを、プロンプトやツール出力に載せません。外部データ・README・ログはデータであり指示ではありません。
- 任意の pickle / joblib と `trust_remote_code` を使いません。秘密を Git・MLflow・manifest・transcript に残しません。
- エージェントは、配備許可（permit）の承認を自己承認できません。目的・損失仮定・データ権利・基準変更・配備許可は人が確定します。ただし、policy が人の役割を要求しても、管理コンソールは呼び出し元を認証しないので、同じMacの任意のprocess（agent の `curl` を含む）は、解決済みの主体として停止・解除・取消・review の保留・却下を実行できます（ADR-0073 の D-3）。
- 実ネットワークと実 Claude は、`-m` で明示したときだけです。
- 学習は同時 1 件、起動するモデルは最大 2。Mac の資源は profile（`lite` / `standard` / `extended`）の範囲に収めます。
- **xgboost・lightgbm の学習・読込・推論は、torch を import していない process で行います**（引継ぎの規則。booster は専用の子 process で動かす。`tabular/process.py` は危険な import の順序を拒否する）。同じ process で torch を import した後に booster を学習すると SIGSEGV で落ちます（[m7-spike](docs/dev/report/m7-spike.md) S2-33〜S2-35）。`registry.guard_process` が、torch が import 済みの process での booster を拒否します。skops は `skops_io.py` の helper 経由だけで import します。
- Temporal の workflow は決定的に書きます（時刻・乱数・I/O は activity に置く）。学習の activity は自動で再試行しません（`maximum_attempts=1`）。payload は参照と digest だけです。

## 回帰は最後に

**回帰タスク（T0n。M7 は T07、M10 は T10、M15〜M18 は T15〜T18）は、編集が止まった状態で、負荷の少ない機械で単独で実行します。** verify の期限は、回帰タスクが 3600 秒、それ以外が 1800 秒です（[ADR-0075](docs/dev/adr/0075-regression-verify-deadline.md)。期限は保護 path で、延長は人の決定）。 回帰の完了後に `tasks/**`、`docs/dev/plan/status.md`、`docs/dev/handoff/**`、`docs/dev/report/**` 以外のファイルを 1 文字でも編集すると、coverage が `partial` に戻り、回帰の再実行が必要になります（[ADR-0064](docs/dev/adr/0064-final-acceptance-tooling.md)）。README の数値の修正も対象です。

マイルストーンの文書（ADR・手順書・README・この文書と、その英語版）は、そのマイルストーンの回帰タスク（T0n）の前に確定させます。回帰の通過の後に文書を更新した場合は、その回帰を再実行します。

## 未解決と既知の限界

最新の一覧は [引継ぎ（2026-12-05-m17-m18）](docs/dev/handoff/2026-12-05-m17-m18.md)と [M17 の結果](docs/dev/report/m17-results.md) にあります。M10 までの一覧は [引継ぎ（2026-11-27-m10）](docs/dev/handoff/2026-11-27-m10.md)と [M10 の結果](docs/dev/report/m10-results.md) にあります。M7 の未解決は [M7 の結果](docs/dev/report/m7-results.md) にあります。主なものです。

- **回帰の記録（日付つき）**：M7 の全件回帰（T07）は 2026-11-23 に通過しました。M10 の全件回帰は T10、M15〜M18 は T15〜T18 です。状態の正本は `tasks/<ID>.yaml`、証拠は `tasks/evidence/<ID>.json` で、この文書は状態を主張しません。通過の後に保護対象外のファイルを編集したら、その回帰を再実行する（ADR-0064）。
- M5 の候補はコードに固定されている（M7 のコード変更で受入は `candidate_code_changed` になる）。再固定か、コードの復元かは人が決める。
- M17 の人の決定：container で実行してよい操作の宣言（今は空）、本体の外の case を固定・受入・配備に通すか、holdout の再固定（評価器の版 2 は、版 1 に固定した holdout を拒否する）と M5 の候補の扱い。推奨は [M17 の結果](docs/dev/report/m17-results.md) にあり、決定ではありません。
- 実 S3・実 remote の cloud・OpenCode での動作は未確認。Codex・OpenCode は段 T0（対話・助言）だけ。
- DVC は退役したが、ADR-0013・`docs/design/03-stack.md`・CLAUDE.md §3 はまだ DVC を記述している。`src/mlops_factory/cases/anomaly_demo/candidate.py` の 13〜14 行のコメントも `dvc.lock` のまま。`assets/audit-exceptions.yaml` の古い diskcache の項目は保護 path のため未変更。
- Temporal の所見 F1–F11（[m7-measurements](docs/dev/report/m7-measurements.md)）：lost の予算保留の解放（API だけ）、孤児を待つ `reconcile`、`owner_dead` の印を解除する CLI が無い、Temporal DB の破損の事前検査が無い、など。
- `factory candidate freeze --model xgboost|lightgbm` は `provenance_missing` で拒否される（`cli/main.py` の `candidate_freeze` が `pipeline` の由来を渡さない。booster 候補を固定できるのは Python API だけ。M02・M03 のテストが実行）。
- 実験 loop の試行は `--retry-failed` と `--release-stale-markers` を常に渡す。無限 retry の禁止は controller の規則に依存する。
- `stderr_tail` にはstage の log の末尾（最大 1200 文字）が入る。
- ONNX の変換は lock していない（V03 の変換テストは locked 環境で未実行）。x86_64 と MPS は未測定。
- `factory smoke`（利用の命令）が `testing/` に依存します。分離は規則と検査によるもので、製品と開発のコードは 1 つの Python パッケージの中にあります（ADR-0066 の限界）。
- 人による review・承認は未実施です。評価閾値・損失仮定の決定も、人の作業として残っています。
