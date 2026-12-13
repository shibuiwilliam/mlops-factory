# コマンド契約と引継ぎ

> CLAUDE.md §12 から分割（2026-11-14）。目的・制約の正本の一部であり、要約はCLAUDE.mdにある。

以下は`docs/dev/PLAN.md`のタスクで実装する公開インターフェースであり、現時点では存在しない。

| コマンド | 約束する動作 |
|---|---|
| `make setup PROFILE=lite` | このprojectのlockから環境を構築。ネットワーク利用を明示 |
| `make doctor PROFILE=lite` | 機種、依存、容量、port、device、Claude CLIを診断。秘密を出さない |
| `make check` | format/lint/type/schema/短いunit・property検査。ネットワーク不要 |
| `make fetch CASE=anomaly_demo` | 許可した公開資産だけを取得しmanifest化 |
| `make smoke CASE=anomaly_demo PROFILE=lite` | 小さなfixtureで縦断検査。通常はClaude不要 |
| `make demo CASE=anomaly_demo PROFILE=lite` | 取得済み実データ/合成データで学習からローカル起動までを実践 |
| `make verify TASK=H01` | taskのDoDと対象シナリオを検査し証拠を出力 |
| `make loop TASK=U02` | 上限付きClaude開発ループを一つ実行 |
| `make stop` | このFactoryが所有するプロセスだけを停止し状態を保存 |
| `make acceptance CASE=anomaly_demo` | 固定候補の受入評価。配備許可は別に必要 |

`CASE`と`--case`が受けるのは`<case>_demo`のidだけである（`CASE`の既定は`anomaly_demo`）。旧名を渡すと、新しいidを示して拒否する（`factory evaluation refreeze`だけは旧名・新名のどちらも読む）。

`make demo`は人の承認待ちがあればreview URLと再開方法を出して`waiting_human`へ遷移する。待機を成功した配備として扱わない。全6ケースの実行と人の実操作による受入は最終タスクで行う。

引継ぎにはtask ID、変更、実行コマンド、終了コード、evidence参照、未解決事項、次の操作を残す。実装計画と受入シナリオの正本は[PLAN.md](../dev/PLAN.md)と`docs/dev/plan/`、タスク状態の正本は`tasks/<ID>.yaml`。

**M7で追加した入口（実装済み）**：`factory temporal start｜stop｜status｜worker｜run｜reconcile｜workflow`（`workflow`は`status`・`cancel`）、`factory pipeline init｜run`（実行基盤はTemporal。`pipeline status`・`cancel`は作っていない）、`factory tune run｜status｜records｜report`（anomaly_demoとforecast_demoだけ）、`factory console serve｜openapi`、`factory console-check`・`factory console-e2e`（開発用。`make console-check`・`make console-e2e`も同じ）、`factory batch submit｜purge-inputs`（workflowで実行）。非同期推論API（`/v1/jobs`）は`--jobs on`で起動したserving worker（`python -m mlops_factory.serving.worker`）だけが提供し、`factory serve`からは指定できない。未実装の入口は、明示的にnonzeroを返す。詳細は[m7-results](../dev/report/m7-results.md)と[m7.md](../dev/plan/m7.md)。

**M11で追加した入口（コードあり。検証の記録は`tasks/evidence/A06.json`）**：`factory quick run｜list｜show｜report`。表形式データの dev の評価だけで、受入評価・permit・配備には接続しない（[設計18](18-quick-modeling.md)）。終了コード：0 成功（`--resume` で成功済みの実行の結果を返す場合を含む）、1 入力の拒否・実行の失敗（`reason` つき。`not_ready` は、最終の評価の前に `report` を実行したとき）、3 project の外（`outside_project`）、64 使い方の誤り（必須の欠落・範囲外・列が無い・組合せ・run が無い）、73 学習の排他が取れない（別の学習が実行中。run の場所は作らない）、75 kill switch による停止（状態 `stopped`。`--resume` で続けられる）。利用者の手順は[quick の手順書](../user/guides/quick-modeling.md)。


**M15で足した命令**

| 命令 | 内容 |
|---|---|
| `factory agents render [--check] [--force]` | 1つの正本（`src/mlops_factory/agents/instructions/contract.md`）から`CLAUDE.md`・`AGENTS.md`・Codexのhook・OpenCodeのplugin・`opencode.json`を作る。`--check`は差分で失敗し、何も書かない。手で変えた生成物は`--force`なしでは上書きしない |
| `factory agents broker [--agent <名前>]` | brokerの型のある操作を、stdioのMCPのtoolとして提供する（G15）。人の操作は提供しない。`--agent`はagentの名前で、記録に残す |
| `factory loop run <ID> --agent claude\|codex\|opencode --isolation none\|worktree` | 開発loopのagentと隔離を選ぶ（既定は`claude`・`none`）。Claude Code以外は隔離と段T2の能力が要る |

**M17・M18で足した入口**

| 入口 | 内容 |
|---|---|
| `python -m mlops_factory.adapters.container.image build\|status\|remove [--group G]` | containerのComputeRunnerのimage（V09）。`build`は`uv.lock`のLinux arm64の解決からhashを確かめて作る（base imageの取得とpipにnetworkを使う。人が実行する）。`status`はrefとdigestを示し、`remove`はこの工場のlabelと名前の接頭辞の両方を持つものだけを消す。containerで実行してよい操作は今は無い |
| `uv run python scripts/dev/doc_i18n.py status [--strict]` | 開発用（M18、K16）。英語版の一覧と状態（`fresh`・`stale`・問題）を示し、元とのcode block・inline code・URLの一致とlinkの解決を検査する。`--strict`は`stale`と欠けた英語版でも失敗する |

S3互換のObjectStore（V07）とremote・containerのComputeRunner（V09・V12）は命令を持たず、人が書くcomposition rootの設定（`.factory/operator/object_store.yaml`・`.factory/operator/compute_runner.yaml`）で選ぶ（設定が無ければ今までのlocal）。評価器の再固定と独立の再計算（V11）もPythonの関数で、`factory`の命令は無い（[設計19](19-ports-and-plugins.md)、[設計06](06-evaluation.md)）。
