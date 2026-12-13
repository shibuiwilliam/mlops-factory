# 応用的な使い方（Temporal・探索・表形式モデル・バッチ・非同期推論・管理コンソール・配備・運用）

基本の手順（[はじめての手順](getting-started.md)）と[サンプル](samples.md)を一通り済ませた人が、個別の機能を深く使うための手順です。各節は「目的・前提・コマンド・期待される結果・落とし穴」の順に書きます。

> [!IMPORTANT]
> 検証用の手順です。本番の取引・設備・医療・個人への処分には使いません。配備の許可（permit）、受入評価の閾値、損失の仮定は**人が決めます**。Claude Code は代行しません。

## 0. 印と記録の範囲

印は、[管理コンソール](console.md)・[探索](tuning.md)・[Temporal](../runbooks/temporal.md)の手順書と同じです。

| 印 | 意味 |
|---|---|
| ◎ | リポジトリのテスト、または記録された検査の結果が、そのコマンドまたは同じ経路を実際に実行した |
| ○ | 利用者向けの実機確認、または以前の記録（M2〜M5 の記録など）に、そのコマンドを実際に実行した記載がある。リポジトリのテストでは再実行していない。記録の出どころを表の中で示す。実機確認は 2026-11-22 に行った（開発者向け：[M7 の実機確認](../../dev/report/m7-usage-check.md)） |
| △ | コードと `--help` からの記述だけで、実行の記録は無い。仕組みの検査（テスト）だけがある場合もここに含める。理由を併記する（ネットワークが要る、受入評価・配備が要る、費用がかかる、など） |

記録の範囲（大事な前提）：

- ○ の記録は、**合成データの fixture project**（小さな合成の project）で行いました。`make fetch` で取得した実データでの `pipeline run`、受入評価、配備の成功、rollback、A/B、drift check は**未確認**（△）です。
- `make setup`・`make fetch` などネットワークを使うコマンドは、この記録の範囲外です。
- 時間の値は、共有された Mac（Apple M5 Max、128 GiB）での目安です。
- ケースの ID は `anomaly_demo` などです。旧名（`anomaly` など）は入力として拒否されます（[ケース別の手順書](cases/README.md)）。○ の記録は改名の前に旧名で行ったものを含みます。コマンドと出力のケース名は新しい ID に直しましたが、新しい ID で再実行した記録ではありません。

## 使えるエージェントと段

工場が起動して任せる仕事は段（T0 対話・T1 提案・T2 限定loop・T3 並列）に分かれ、どの段を任せるかは、agentの能力（構造化した答え・使用量の報告・guard・OSの境界など）で決まる。足りなければ、理由を示して拒否する（[設計20](../../../docs/design/20-agent-interfaces.md)）。

| agent | 任せられる段 | 手順書 |
|---|---|---|
| Claude Code | T0〜T3（主な入口。T1の提案は今の提案役が行い、adapterの能力の判定（toolなしの実行）の外にある。T2・T3の判定はOSの境界の中で通る） | この文書 |
| OpenAI Codex | T0だけ（助言。guardの動作は未確認） | [codex.md](../../../docs/user/guides/agents/codex.md) |
| OpenCode | T0だけ（助言。sandboxではない。この工場では導入していない） | [opencode.md](../../../docs/user/guides/agents/opencode.md) |

できないこと：CodexとOpenCodeには、提案（T1）・限定loop（T2）・並列（T3）を任せられない。人が版を決め、guardが働くことを実行で確かめて記録するまで、工場はそれらを足りない能力を理由に拒否する。対話でCodexやOpenCodeを使うときは、`AGENTS.md`が契約で、保護pathへの書込みを止めるものは無い（助言だけ）。

開発loopでagentを選ぶ：`uv run factory loop run <ID> --agent codex --isolation worktree`。Claude Code以外は、使い捨ての作業treeとOSの境界の中でだけ、段T2の能力が揃ったときに動く。揃わなければ、足りない能力を示して開始しない。

## 1. Temporal で学習を回す（常駐・再開・確認）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「ワークフロー基盤（Temporal）を常駐させて設備の異常検知を学習し、最後まで進んだか、実行した工程と再利用した工程を報告して。止めるときは、実行を担う側、基盤本体の順に止めて。」

**目的**：`pipeline run` と `temporal run` は、Temporal の workflow で学習を実行します。server と worker を常駐させると、同じ request を何度でも開始・確認でき、途中で止まっても続きから再開できます。

**前提**：

- `temporal` の CLI（Homebrew の 1.6.1 で確認。`brew install temporal`）が PATH にあること。無いと `temporal_missing` で止まります。Factory は取得も導入もしません。
- 空いている port（既定は gRPC 17233、UI 17234）。既定の 7233・8233 は Docker などが使うことが多いため、使いません。

### 1.1 常駐させて学習する

```bash
uv run factory temporal start
uv run factory temporal worker --detach
uv run factory temporal status
uv run factory temporal run anomaly_demo
```

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `uv run factory temporal start` | ◎ | 17233・17234 で起動する。既に動いていれば何もせず成功する |
| `uv run factory temporal worker --detach` | ◎ | 別のセッションで worker を起動する。ログは `worker.log` |
| `uv run factory temporal status` | ◎ | running・stopped・stale・unknown、pid、port、RSS を表示する |
| `uv run factory temporal run anomaly_demo` | ◎ | 1 ケースの workflow を開始して結果を待つ。worker が要る。worker が無いと待たずに拒否される（終了 1、`worker_not_running`） |
| `uv run factory pipeline run --case anomaly_demo` | ○ | server と worker を自動で起動し、終わると止める（fixture で exit 0、約 13 秒） |

**期待される結果**：`temporal run` と `pipeline run` は JSON を出します。初回は `state: succeeded` になり、`ran` に validate・split・features・train・predict_dev が並び、`cache_hits` は空です。同じ入力で再実行すると `disposition: revalidated` になり、`ran` は空、5 つの stage がすべて `cache_hits` に入ります（約 2.5〜4 秒。○）。

**落とし穴**：

- `pipeline run` は、その実行のためだけに server と worker を起動し、終わると止めます。常駐させたいときは `temporal start` と `temporal worker --detach` を使います。
- `temporal run` は、worker が無いと学習を始めずに拒否されます（終了 1、`[worker_not_running]`。◎：J03 のテストが確かめる。待ち続けることはありません）。先に `temporal worker --detach` を実行してください。
- `--case all` は使えません。1 回の `pipeline run` は 1 ケースだけです。
- M7 の後の最初の `pipeline run` は、すべての stage を再実行します（○）。

### 1.2 止める（後始末）

```bash
uv run factory temporal worker --stop
uv run factory temporal stop
```

上の 2 つは、工場が記録した worker と server だけを止めます（◎ 統合検査）。DB（`.factory/temporal/temporal.db`）は残ります。

**落とし穴**：`make stop` と `factory stop` は、常駐の Temporal server と worker を**止めません**（○：停止の後も `temporal status` は running のままでした）。常駐の Temporal を止めるときは、必ず上の 2 つを使います。

### 1.3 止まった後の再開

以下は、[Temporal の運用手順](../runbooks/temporal.md)の 5 章の故障注入で確かめた挙動です（◎：自動テストで確認。利用者の手での再現は未確認）。

| 止まり方 | 起きること | 次にやること |
|---|---|---|
| server が止まっている間に学習を開始した | `temporal run` は `temporal_not_running` で拒否され、待ち続けない。台帳は無傷 | 同じ DB・同じ port で `temporal start` する。同じ request が完走し、学習は 1 回だけ |
| server を kill した（学習の途中） | 途中の開始は失敗として返る。同じ DB で再起動すると workflow は残り、worker が再接続する | `temporal start` の後、そのまま待つ。学習は二重にならない |
| server の停止中に学習が終わり、結果の配送が失われた | workflow は heartbeat の timeout（60 秒）の後に `failed`（`worker_lost`）で終わる。自動では再試行しない | `uv run factory temporal run anomaly_demo`（`--retry-failed` は付けない）。完了済みの stage は cache hit になる |
| worker を kill した（子の stage process は残った） | `uv run factory reconcile` が孤児を監督する。lite では上限の 10 分まで止まることがある | 人が孤児を止める。`--retry-failed` は、worker が死んだ印（owner_dead）が残っていると拒否される。印を解く CLI は無い |
| 学習が失敗した | 失敗の原因を分類して記録する | 原因を直してから `uv run factory temporal run anomaly_demo --retry-failed`。盲目的に再実行しない |

**落とし穴**：同じ workflow id に内容の違う request を送ると、`request_conflict`（409 相当）で拒否されます。何も起動しません。

### 1.4 pipeline-run.json を読む

最後の `pipeline run` の結果は、`.factory/work/<case>/pipeline-run.json` に書かれます（実行のたびに上書き）。stage ごとの cache の記録は `.factory/work/<case>/.stage-cache/<stage>.json` にあります。

| キー | 意味 |
|---|---|
| `exit_code` | 0 は成功。1 は失敗（理由は `stderr_tail`） |
| `state`・`disposition` | workflow の状態と、この実行の受け方（`revalidated` は再確認だけ、`existing_finished` は既に終わった run） |
| `ran` | 今回実行した stage |
| `cache_hits` | 変わらなかったので再利用した stage |
| `stale_before` | 実行の前に古かった stage |
| `stage_cache_keys` | stage ごとの cache key |
| `training_runs` | 学習を実行した回数（cache hit は数えない） |
| `workflow_id`・`attempt` | workflow の識別と、試行の番号 |
| `wall_seconds` | 実行時間 |
| `stderr_tail` | 失敗したときの末尾（最大 1500 字）。エラーの文言が入る。共有する前に目で確認する |

**落とし穴**：stage cache を消すと（例：`rm -rf .factory/work/<case>`）、次の `pipeline run` は stage を再実行します（△：記述）。消す前に、何を消すのかを確認してください（[保持期間と削除](../runbooks/retention.md)）。

**もっと詳しく**：[Temporal と探索の設計](../../design/15-orchestration-and-tuning.md)。

## 2. パラメータ探索（Optuna。anomaly_demo と forecast_demo だけ）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「設備の異常検知の探索を、試行の上限を 1 にして回し、最終の結果と、dev の値に『楽観的』と表示されたかを報告して。」

**目的**：契約で許された範囲の中から、パラメータの点を選んで dev の評価で比べます。探索の結果は**候補ではなく、受入評価でもありません**。

**前提**：

- 対象は `anomaly_demo` と `forecast_demo` だけです。他のケースは終了 64 で拒否されます。
- 対象のケースで `pipeline run` が成功していること（○：fixture）。
- 既定の提案者（`deterministic`）は費用がかかりません。`--proposer claude` は費用がかかります（§8）。

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `uv run factory tune run anomaly_demo --request <request-id> --max-trials 1 --trials-per-range 1` | ○ | fixture で exit 0（約 29 秒）。`final.outcome: incumbent_kept`、`reason: trial_cap` |
| `uv run factory tune run anomaly_demo --request <request-id>` | ○ | fixture で exit 0（約 51 秒）。改善が止まって `reason: stagnation`。3 試行とも `failed`（`evidence_insufficient`） |
| `uv run factory tune run fraud_demo --request <request-id>` | ○ | 終了 64（`case_not_supported`）。仕様どおり |
| `uv run factory tune status --request <request-id>` | ◎ | 最新の loop と study の検査 |
| `uv run factory tune records --request <request-id>` | ◎ | 型のある試行の記録（台帳から。study は作業用） |
| `uv run factory tune report --request <request-id>` | ○ | JSON。`dev_values_are_optimistic_after_selection: true` と「探索で選んだ値であり楽観的」の表示を確認 |
| `uv run factory tune report --request <request-id> --reproduce` | ◎ | 終了 0（一致）・1（不一致）・2（再現できない）の規則は、テスト（N03・Q05、関数レベル）が確かめる。CLI で終了 0 を出す経路は実機の記録には無い（下の注を参照） |

**期待される結果**：`tune run` は loop の結果を JSON で返します。`final.outcome` が `incumbent_kept`（現職を維持。改善なし）なら、何も固定されません。改善があれば、最大 1 つの候補が固定されます（まだ評価されていません）。

**落とし穴**：

- `--max-trials 1` で実行した記録では、完了した試行が 0 件だったため、`tune report --reproduce` は必ず終了 2 になりました（○：`no trial was told a value: there is nothing to reproduce from`）。再現の検査が要るときは、`--max-trials` を付けずに試行を増やします。
- 再現の検査（`--reproduce`）には、dev の値を受け取って完了した試行が**少なくとも 1 件**必要です。完了した試行が 0 件（試行がすべて `failed` の場合を含む）なら、終了 2 になります（○）。fixture の dev の陽性は 11 件で、契約の最小の 50 件に届かず、3 試行とも `failed` になりました（○）。実データでの挙動は未確認です（△）。
- dev の値は**楽観的**です。多くの試行から最良を選ぶと、実際より良く見えます。dev の値を成果として単独で報告しないでください。
- 途中で止めても、同じ `--request` で `tune run` を実行すると続きから再開します。
- 探索の範囲は契約で決まっています。範囲や閾値は、探索の結果を見て変えないでください。

注（`--reproduce` の終了 0）：この検査の終了 0 は、テストが関数の呼出しで確かめたものです（N03・Q05）。実機の記録では、CLI で終了 0 を出す経路は確かめていません。

**もっと詳しく**：[探索の手順書](tuning.md)。

## 3. 表形式モデル（XGBoost・LightGBM。fraud_demo と forecast_demo）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「取引の不正検知を学習して、学習された候補の一覧を報告して。勾配ブースティング（booster）の候補を固定する操作が拒否されるかを確かめて報告して。booster の固定は、§3 の手順を人が確かめて行うので、あなたは行わないこと。」

**目的**：fraud_demo と forecast_demo では、XGBoost・LightGBM の候補を学習できます。`pipeline run` が学習します。候補の固定は、現在の CLI では fraud_demo の XGBoost・LightGBM だけ拒否されます（下を参照）。

**前提**：`pipeline run --case fraud_demo` が成功していること。`libomp` が要ります（`make doctor` で確認）。

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `uv run factory pipeline run --case fraud_demo` | ○ | 約 16 秒。`baseline`・`hgb`・`logreg`・`lightgbm`・`xgboost` が学習された |
| `uv run factory candidate freeze --case fraud_demo --model xgboost --request-id <request-id> --reservation-id <reservation-id>` | ○ | 拒否される：終了 1、`provenance_missing`。CLI は pipeline の由来を渡さない |
| `uv run factory candidate freeze --case fraud_demo --model hgb --request-id <request-id> --reservation-id <reservation-id>` | ○ | 終了 0。v1 の候補（booster ではない）は CLI で固定できる |
| `uv run factory candidate verify <digest>` | ○ | 候補の bundle を検査する（anomaly_demo の候補で確認。booster の候補は未確認） |
| `uv run factory explain local --candidate <digest> --input <record.json>`（candidate.v2 の候補） | △ | 未実行。コードが candidate.v2 の説明を拒否する（`explanations of a candidate.v2 are not supported yet`） |

**XGBoost・LightGBM の候補を固定する方法**：現在、booster の候補を得る方法は Python の関数呼び出しだけです。プロジェクトのディレクトリで、次のスクリプトを実行します。

スクリプトの例（`~/factory-scripts/freeze_booster.py` のように、プロジェクトの外に保存します）：

```python
from mlops_factory.cases.fraud_demo.candidate import freeze_candidate
from mlops_factory.lineage.freeze import pipeline_provenance
from mlops_factory.paths import FactoryPaths, find_project_root
from mlops_factory.tracking.mlflow_adapter import MlflowTracking

# root は、プロジェクトのルート（pathlib.Path）。カレントディレクトリから上へ探す
root = find_project_root()
tracking = MlflowTracking.local(FactoryPaths(root).mlflow)
fc = freeze_candidate(
    root,
    "xgboost",  # または "lightgbm"
    tracking,
    request_id="<request-id>",
    budget_reservation_id="<reservation-id>",
    pipeline=pipeline_provenance(root, "fraud_demo"),  # pipeline run が作った由来を、事実から読む
)
print(fc.digest)
```

実行は、プロジェクトのディレクトリで次のように行います。

```bash
cd <プロジェクトのディレクトリ>
uv run --frozen python -I ~/factory-scripts/freeze_booster.py
```

（△：この断片の実行は未確認です。M7 の記録（C22）は、同じ関数と同じ引数の形で、記録用のスクリプトにより `sha256:78df...` の候補を得ました。そのスクリプトの本文は記録に含まれません。`-I` は、スクリプトの置かれたディレクトリを `import` の検索に入れないための指定です。）

**期待される結果**：`candidate.v2` の候補の digest（`sha256:...`）が表示されます（△）。

**落とし穴**：

- `pipeline_provenance` は、`pipeline run` の結果と stage cache の記録が揃っていないと拒否されます（`provenance_missing`）。先に `pipeline run` をやり直してください。
- forecast_demo の booster は、M7 の記録に固定の実行がありません（△）。
- candidate.v2 の候補は、説明（`explain`）の対象になりません。
- smoke（`make smoke`）には XGBoost・LightGBM は含まれません（○）。booster の確認は `pipeline run` から行います。

**もっと詳しく**：[推論 backend の設計](../../design/16-serving-backends.md)。

## 4. バッチ推論と非同期推論（/v1/jobs）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「設備の異常検知の入力（Parquet）でバッチ推論を、終わるまで待って実行し、処理した区画の数と、入力のうち予測できた割合を報告して。非同期の job の認証は人が行うので、あなたは扱わないこと。」

**目的**：大量の入力をまとめて推論する（バッチ）、または推論の job を作って後から結果を取る（非同期）。どちらも、オンラインの推論と同じ Predictor・release・記録を通ります。

### 4.1 バッチ推論

**前提**：入力は Parquet で、`row_id` と入力の列を持つこと。候補の digest は `candidate freeze` の出力のものを使うこと。

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `uv run factory batch submit --case anomaly_demo --candidate <digest> --input <parquet> --wait` | ◎ | 結果を JSON で返す：`chunks_run`・`coverage`・`failed_rows`・`job_key`（記録では 20 行、`coverage` 1.0、`failed_rows` 0） |
| `uv run factory batch status <job_key>` | ○ | job・chunk の状態と履歴。行の値は出ない |
| `uv run factory batch cancel <job_key>` | △ | 未実行。`cancel_requested` は、実行中の job が結果を出さずに終わる |
| `uv run factory batch purge-inputs` | △ | 未実行。入力の複製を消す（`--dry-run` で一覧だけを出せる） |

**落とし穴**：`batch submit` は、入力の**複製**を `.factory/batch-inputs/` に残します。複製は、`purge-inputs` で消すまで残ります。終わった job の複製を、`batch purge-inputs` で消してください（△：記述）。

### 4.2 非同期推論（/v1/jobs）

**前提**：

- `--jobs on` を付けた serving worker を起動すること（記録 ○）。Temporal の dev server が動いていること。
- 結果を得るには、**release 済みの router** が要ります。router が無いと、job は `failed`（`upstream_unavailable`、503）で終わります（○）。router は permit と受入評価の後の release で起動するため、M7 の記録では確認していません（△）。
- actor token（`permit actor-add` で作る。非同期 job の Bearer に使う。[管理コンソール](console.md)は token を使わない）。

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `uv run python -m mlops_factory.serving.worker --candidate <digest> --port 8101 --jobs on` | ○ | job の受付（202）と、router が無いときの失敗（503）まで確認 |
| `curl -X POST http://127.0.0.1:8101/v1/jobs -H "Authorization: Bearer <actor token>" -H "Content-Type: application/json" -d @<request.json>` | ○ | 202。`job_id`、`state: queued`、`status_url: /v1/jobs/<job_id>` を返す。agent の token でも通った |
| `curl http://127.0.0.1:8101/v1/jobs/<job_id> -H "Authorization: Bearer <actor token>"` | ○ | job の状態を読む。router が無い記録では、`failed`・`upstream_unavailable`・503 |
| `curl -X DELETE http://127.0.0.1:8101/v1/jobs/<job_id> -H "Authorization: Bearer <actor token>"` | △ | 未実行。終わっていない job は `cancelled`、成功した job は結果を消して `deleted`、失敗・期限切れは 409 `job_final` |

`<request.json>` の中身は `{"records": [<record>, <record>]}` の形です（`/v1/predict` と同じ）。

**Idempotency-Key**：`/v1/jobs` の `POST` に `Idempotency-Key` を付けると、同じ key と同じ入力は同じ job を返します（終わった job への再送は 200）。同じ key で入力が違うと `409 idempotency_key_reused`。key を付けないと、重複は取り除かれません。key は 1〜128 文字の英数字と `._:-` だけです（それ以外は 400）。

**落とし穴**：

- `/v1/jobs` の全経路に `Authorization: Bearer <actor token>` が要ります。無いと `401 unauthorized`（○）。
- 同じ推論の記録（`.factory/control.sqlite`）が残るため、job の結果も保持期間の対象です（[保持期間と削除](../runbooks/retention.md)）。
- token は画面・ログ・プロンプトに出さないでください。

**もっと詳しく**：[推論 backend の設計](../../design/16-serving-backends.md)。

## 5. 管理コンソール

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「管理コンソールは、起動し続ける操作なので別の端末で私が起動し、止めるのも私が行う。あなたは、起動の行に出る操作の主体、または読み取り専用の表示の確認だけを担当して。」

**目的**：ブラウザで、Getting Started・モデル・候補・配備・推論・監視・台帳・pipeline・探索を見ます。quick の実行、MLflow の記録、評価の報告、データと記録、実行の時系列も読めます（これらは読み取りだけです）。停止・解除・取消・review の操作を、起動時に決まる操作の主体の権限で行えます。permit の発行・失効は、コンソールではなく CLI と審査画面（:8200）で行います。**状態の正本は台帳と証拠で、コンソールは表示と操作の入口にすぎません。**

> [!CAUTION]
> **ログインはありません。閲覧も操作も認証なしです。** `127.0.0.1:8300` に届く、このMacの任意のプロセス（agent の `curl` を含む）が操作できます。安全な仕組みではなく、受け入れた限界です（[管理コンソールの手順書](console.md) の 3 章（操作の限界））。ポートを外へ転送しないでください。（開発者向け：[ADR-0073](../../dev/adr/0073-console-usability.md) の決定の記録 D-3）

**前提**：

- Node 22.13 以上・25 未満（人が導入する）。`console/dist` のビルド（下の表）。
- `make setup` が済んでいること（台帳 `.factory/control.sqlite` がある）。
- 閲覧だけなら、actor の登録は**不要**です。**操作する**ときは、人の role の actor が 1 件あるか、`--as <actor-id>` で指定した actor が要ります（登録は `uv run factory permit actor-add --actor-id <id> --role <role>`。対話端末で実行）。登録は起動時に読まれるので、登録の後はコンソールを再起動します。

`console serve` は、台帳が無い・actor の登録ファイルが壊れている（権限が 0600 でないなど）・`--as` が未登録か agent・service を指すと起動せず、終了コードで止まります。人の actor が無い・複数あるだけなら閲覧のみで起動し、操作は理由と直し方つきで無効になります（[管理コンソールの手順書](console.md) 2 章）。

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `make console-setup` | △ | 依存の取得（ネットワーク。`npm ci --ignore-scripts`）。人が行う |
| `make console-build` | △ | `console/dist` を作る（Node が要る）。実行の記録は無い。dist が無いと画面は出ない（下の注意） |
| `uv run factory console serve` | ◎ | `http://127.0.0.1:8300/` で起動する（loopback だけ）。台帳が無い・登録ファイルが壊れていると起動せず、終了 4 で止まる。人の actor が無い・複数あるときは閲覧のみで起動する（コードの記述による△。2 章の表） |
| `uv run factory console serve --as <actor-id>` | △ | 操作の主体を固定する。未登録・agent・service の id は、起動を拒否する（終了 4）。実機の記録は無い（開発者向け：`tests/integration/test_y20_console_open.py`） |
| `uv run factory console serve --port 8310` | ○ | 別の port で起動する。同じ port が使用中なら、何も変えずに終了 5（`port_busy`）（記録 C19） |
| `uv run factory permit actor-add --actor-id <actor-id> --role business_owner` | ○ | 非対話の実行は終了 64 で拒否（記録）。人の actor が登録済みなら、登録済みの人の操作者 token で認証する（最初の 1 件は対話端末の確認だけ）。token は一度だけ表示され、対話端末でだけ作れる。同じ actor に既存の token があると、`create a new token for <id> (<role>)? an existing one stops working [y/N]` と確認される。yes にすると既存の token は使えなくなる（記録の表示文言。○）。コンソールはこの token を使わない |

**期待される結果**：ブラウザで開くと、ログインなしで Getting Started と概要の画面が出ます。画面の上の帯が、操作の主体を示します（「Operations are open: they run as …」、または「Read-only」と、理由と直し方）。

**注意**：

- `console/dist`（ビルド済みの画面）が無いと、`http://127.0.0.1:8300/` は HTML ではなく `{"error":"not_found","reasons":["no such resource"]}` の 404（JSON）を返し、画面は出ません。先に `make console-build` で作ります（△：実行の記録は無い）。
- **agent と service の role は主体になれません**（起動を拒否します）。ただし、agent の `curl` を含む任意のローカルプロセスは、解決済みの主体として操作できます（[管理コンソールの手順書](console.md) の 3 章）。
- 履歴（M7 の記録。トークンでログインする時代の結果で、M9 で廃止したため現在の動作ではありません）：agent の token で kill switch の停止を送ると 403 `read_only_role` になった。
- 操作の主体の役割：停止・解除・取消は `model_operator` または `factory_admin`、review の保留・却下は `reviewer`。役割の表（`contracts/policy/operations.yaml`）は変えていません。
- **`--role business_owner` で登録した actor は、コンソールの主体として解決されますが、5 つの操作はすべて 403 になります**（`business_owner` は permit の審査の役割です）。コンソールで操作するには、`model_operator`・`factory_admin`（停止・解除・取消）または `reviewer`（review）の人の actor を登録してください。

**画面**：ナビの順に、はじめに（Getting Started）、概要（Overview）、ケース（Cases）、モデル／候補（Models）、release／配備（Release）、推論（Inference）、監視・人（Monitoring and review）、台帳（Ledger）、操作（Operations）、pipeline（Pipelines）、探索（Search）、開発（Development）、非同期 job（Inference jobs）、クイック（Quick）、トラッキング（Tracking）、評価（Evaluations）、データとレポート（Data & Reports）、活動（Activity）の 18 画面です。操作は「操作」の画面だけにあります。Project（ケース）と Model の選択は、画面の上部にあり、URL の問い合わせだけに保存されます。クイックから活動までの 5 画面の使い方は、[管理コンソールの手順書の 4.9](console.md#49-開発実験推論の記録を読む)にあります。

**表示する・表示しないもの**：

| 表示する | 表示しない |
|---|---|
| 状態、件数、digest、時間、RSS、停止・拒否の理由コード | SMS の本文、画像、顧客の履歴、評価のラベル |
| 未測定の値（理由つき）。未測定を 0 と表示しない | 秘密、token |
| 探索の dev 値（「楽観的」と常に表示） | 受入データ（holdout） |
| quick の判定と値、記録された評価の判定、manifest の SHA-256 と件数 | データの行と特徴量の値、仮説の文、カードの本文、要求ごとの推論の記録 |

**操作**：kill switch の停止と解除、job の取消、workflow の取消、review の保留・却下。操作の前に確認の段があり、確認の段の説明は操作ごとのチップで読めます。permit の発行・失効は、コンソールに無く、`uv run factory permit issue`・`uv run factory permit revoke`（CLI）と、`uv run factory permit serve` の審査画面（:8200）で行います。

**もっと詳しく**：[管理コンソールの手順書](console.md)、[管理コンソールの設計](../../design/17-management-console.md)。

## 6. 配備（release）と kill switch

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「設備の異常検知のデモの入口は、別の端末で私が起動する。あなたは、配備の許可が無いので人の承認を待つ状態で止まっていることの確認だけを担当して。配備の許可の発行と配備の切替は人が行うので、依頼しない。」

**目的**：人が permit を出した候補を、推論の経路（router）へ配備します。緊急に止めることもできます。

**前提**：受入評価の結果を人が読んでいること（△：M7 では受入評価を実行していません）。permit を出すのは人だけです。

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `make demo CASE=anomaly_demo PROFILE=lite` | ○ | permit が無いので配備せず、`waiting_human`（終了 75）で止まる。review が 8200、MLflow が 5001 で起動する。router（8000）は起動しない |
| `uv run factory release status --case anomaly_demo` | ○ | 配備の前は `deployed: null`、`consistent: false` |
| `uv run factory release deploy --case anomaly_demo --candidate <digest> --permit <permit-id> --shadow-input <parquet>` | ○ | 最初の配備の前に実行すると、終了 64 で拒否される（最初の配備は `make demo`）。2 回目以降の切替は △ |
| `uv run factory permit show --report <digest> --card <path>` | △ | 審査資料（評価報告と候補の digest、Model Card）を表示する。未実行 |
| `uv run factory permit issue --report <digest> --review <digest>` | △ | 人が operator token で permit を発行する。未実行。token の渡し方は [ケース別の手順書](cases/README.md) の 4.3 章 |
| `uv run factory permit verify` | ○ | 承認の監査の連鎖と、各 permit の検査（記録では ok） |
| `uv run factory permit revoke <permit-id> --reason "<理由>"` | △ | permit を取り消す。未実行 |
| `uv run factory release rollback --case anomaly_demo --reason "<理由>"` | △ | 置き換える前の release へ戻す（Blue-Green の切替は未確認） |
| `uv run factory release reconcile --case anomaly_demo` | △ | 途中で止まった operation を終わらせ、route を記録済みの release に合わせる |
| `uv run factory stop --reason "<理由>"` | ○ | kill switch を立てる。所有する process と推論 job を止め、新しい予約を拒否する |
| `uv run factory resume --reason "<理由>"` | ○ | kill switch を解除する（監査に残る）。原因を確認してから人が行う。人の操作者 token が要り、agent のセッションの中では拒否する |

**手順の順序**：

1. 受入評価は、人が閾値と損失の仮定を決めた後に、人が実行します。Claude Code は実行しません（△：人が実行した記録は M7 には無い）。
   - 実行は `uv run factory acceptance --case <case> --candidate <digest> --request-id <id> [--baseline <digest>]` です。人の操作者 token（`model_operator` か `evaluation_owner`）で認証し、記録の実行者は認証した人の id になります。`make acceptance` も同じように認証します。
   - 固定する候補は、**現在のコードで**固定されたものを使います。M5 の候補はコードに固定されています。M7 でコードを変えたため、今の受入評価は M5 の候補を `candidate_code_changed` で拒否する見込みです（△：コードの記述による。M7 では受入評価を実行していません）。再固定（新しい候補。各ケースの holdout の枠は約 8 件残る）か、固定したコードの復元かは、人が決めます（[受入評価の手順](../runbooks/acceptance-walkthrough.md)）。
   - 評価閾値と損失の仮定を、評価の基準に合わせて変えないでください。
2. 評価報告と Model Card を読み、人が permit を出します（`permit show` → `permit issue`）。
3. 最初の配備は `make demo CASE=<case>` です。permit を見つけて、supervisor が配備します。
4. 2 回目以降は `release deploy` で切り替え、`release status` で確認します。戻すときは `release rollback`。

**期待される結果**：`make demo` は、permit が無いと次の JSON 理由を出して待機します（○）：`no release permit for anomaly_demo yet`。その後 `waiting_human: no servable release for anomaly_demo; review at http://127.0.0.1:8200/` と表示します。

**落とし穴**：

- `waiting_human` は故障ではありません。permit を出すまで、配備されないことを示します。
- `release status` の `consistent: false` は、配備していない状態では正しい表示です（○：配備の前の記録。コードの定義による）。
- 終了 75 は、`make demo` の停止（`waiting_human`）と、`factory serve` の port 使用中、と同じ値です。
- 停止中（kill switch）は、次の step を始めず止まります。終了コードは、探索（`tune`・`experiment` の loop）は 75、`report case` は 77 です。解除は原因を確認してから行います。
- `make stop` は常駐の Temporal を止めません（§1.2）。

**もっと詳しく**：[運用の手順書](../runbooks/operations.md)、[人の承認の手順書](../runbooks/human-review.md)。

## 7. 説明・ドリフト・ダッシュボード・閾値案

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「1 件の記録の説明を取り、『因果ではない』と表示されたかを報告して。説明は合否の根拠にしないこと。」

**目的**：候補の振る舞いを確かめる材料を作ります。どれも、合否や配備の根拠にはなりません。

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `uv run factory explain local --candidate <digest> --input <record.json>` | ○ | 1 件の記録の説明を返す（保存しない）。`method: exact_shapley`、`stored: false`、「因果ではない」と表示 |
| `uv run factory explain report --candidate <digest>` | △ | 全体の説明（dev の標本）を作って添付する。未実行 |
| `uv run factory drift init --case anomaly_demo --reference <parquet> --split dev` | ○ | ドリフトの基準を作る（記録では dev の標本で作成） |
| `uv run factory drift check --case anomaly_demo` | △ | 配備された release の online の記録が要る。未実行 |
| `uv run factory dashboard build` | ○ | HTML と CSV・JSON を `.factory/reports/dashboard/` に作る |
| `uv run factory eval propose-thresholds --case anomaly_demo` | ○ | dev の予測だけから閾値の下書きを作る（`status: draft`）。決めるのは evaluation_owner |
| `uv run factory feedback submit --file <json>` | △ | 遅れて届いたラベルを入れる。予測の記録と認証が要る。未実行 |
| `uv run factory review request --case anomaly_demo --kind random_audit --ids <ids.txt> --reason label_shortage` | △ | 人手レビューの依頼。未実行 |
| `uv run factory ops run --case anomaly_demo --stream <stream> --observations <observations.jsonl>` | △ | 運用ループ（観測の処理）。未実行 |

**落とし穴**：

- `explain` の結果は、因果・合否・個人への処分の根拠ではありません。candidate.v2（booster）は説明の対象外です（§3）。
- drift は診断の起点です。drift だけで再学習や昇格はしません。
- 閾値の下書きは、契約（`contracts/`）を書き換えません。値を決めて新しい契約の版にするのは、人の決定です。

## 8. 実験ループ（決定的な提案者と Claude）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「設備の異常検知の改善の実験を、決定的な提案者で試行 1 件まで回し、最終の結果と見積もりの費用を報告して。Claude に提案させるときは、費用の見積もりを先に確かめること。」

**目的**：パラメータの候補を、有限の回数だけ試します。提案者は、決定的なもの（費用なし）と Claude（費用あり）から選びます。

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `uv run factory experiment run anomaly_demo --request <request-id> --proposer deterministic --max-trials 1` | ○ | fixture で約 25 秒。`incumbent_kept`（`trial_cap`） |
| `uv run factory experiment status --request <request-id>` | ○ | 最新の experiment loop |
| `uv run factory experiment search --case anomaly_demo --outcome kept` | ○ | 記録を検索する（`--outcome` は `adopted`・`kept`・`failed`・`refused`・`frozen`・`halted` など） |
| `uv run factory experiment clean --request <request-id>` | ○ | 終わった loop の作業領域を消す。出力・ログ・台帳の記録は残る |
| `uv run factory experiment run anomaly_demo --request <request-id> --proposer claude --max-trials 1` | △ | Claude CLI を呼ぶので費用がかかる（見積もり。上限は 1 要求あたり推定 2 USD、15 分）。M7 では実行していない |

**落とし穴**：

- `--proposer claude` は、Claude が仮説（調整するパラメータと期待）だけを提案します。学習と判定は Factory が行います。
- 費用は見積もりで、請求額ではありません。初めて使うときは `--max-trials 1` で始めてください。
- `experiment run` は、`fraud_demo` などの対象外のケースでは拒否されます（`case_not_supported`、終了 64）。

## 9. 保持期間・削除（retention）

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

型：「期限切れの記録の監査をして、残っている件数を報告して。削除は人が判断して行うので、あなたは削除しないこと。」

**目的**：期限を過ぎた記録（推論の記録は 30 日、入力の payload は 7 日）を消し、消したことを記録に残します。

| コマンド | 印 | 根拠・注意 |
|---|---|---|
| `uv run --frozen python -m mlops_factory.lifecycle ttl` | ○ | 期限切れの件数を表示して消す。二度目は何もしない（記録では tombstone 0） |
| `uv run --frozen python -m mlops_factory.lifecycle audit` | ○ | まだ到達できる期限切れの記録を探す（あれば終了 1。記録では残存 0、終了 0） |
| `uv run --frozen python -m mlops_factory.lifecycle restore <backup.sqlite>` | △ | backup から台帳を戻す。人の操作。未実行 |
| `uv run factory db verify` | ○ | 台帳の監査の連鎖を検査する（記録では ok） |
| `uv run factory db backup` | △ | 台帳のオンラインの複製を `.factory/backups/` に作る。未実行 |
| `uv run factory events export` | ○ | 予測の記録を JSONL に書き出す。再実行しても二重に出ない（記録では 3 件） |

**落とし穴**：

- Temporal の経路で作った stage の出力と cache は、`ttl` の対象ではありません（[保持期間と削除](../runbooks/retention.md)）。消すときは人が `rm -rf .factory/work/<case>` を行います。
- 削除は、Time Machine などの `.factory/` の外のコピーや、SSD のブロックの上書きには届きません。
- 削除した予測から作った学習済みモデルや評価は、削除ではなく**失効**として記録されます。モデル自体は消えません。

## 10. 資源の目安（lite）

以下は、M7 の測定の記録です（○。fixture の規模）。

| 項目 | 値 | 意味 |
|---|---|---|
| Temporal server・pipeline worker・console・推論 worker の peak RSS の和 | 約 883 MiB（0.862 GiB） | lite の目標 2 GiB の約 43％ |
| 4 つが同時に生きている間の合計の peak | 約 767 MiB | 同時の値の目安 |
| 6 ケースの学習の stage の peak（fixture） | 最大は nlp_demo の minilm で約 713 MiB（server と合わせて約 857 MiB） | 実データの量では大きくなる可能性がある（未測定） |
| 導出した見積り（測定ではない） | 学習中に約 1.44 GiB | MLflow・router・supervisor は測っていないため、目標に収まるかは分からない |
| `.factory` の大きさ（fixture、pipeline 1 回の後） | 約 1.45 MiB | 上限の目安は lite で 3 GiB |

**限界**：MLflow・router・supervisor は起動していない。x86_64（Intel Mac）と MPS は未測定。長時間（時間単位）の増加は未測定。

**もっと詳しく**：[Mac の実行環境の設計](../../design/02-mac-runtime.md)。（開発者向け：[M7 の測定](../../dev/report/m7-measurements.md)）

## 11. 困ったとき（実際に出た文言）

以下の文言と終了コードは、実際に出たもの（○：M7 の実機確認）か、テストが確かめたもの（◎）か、コードの記述（△）です。行末の印で区別します。

| 状況 | 実行 | 終了 | 出た文言 | 対処 |
|---|---|---|---|---|
| uv が無い | `make doctor PROFILE=lite` | 2 | `/bin/bash: uv: command not found`、`make: *** [doctor] Error 127` | uv を入れる。`make doctor` も uv を使う |
| temporal が無い | `uv run factory temporal start` | 1 | `[temporal_missing] no temporal binary on PATH` で始まる（省略）。Factory は導入しない | `brew install temporal` |
| Temporal の port が使用中 | `uv run factory temporal start --port 8105` | 1 | `[port_in_use] gRPC port 127.0.0.1:8105 is already in use; not starting` | 別の port にする。既定の 7233・8233 は Docker が使うことが多い |
| worker が無いのに学習を開始 | `uv run factory temporal run anomaly_demo` | 1 | `[worker_not_running] no worker is running; factory temporal worker --detach`（◎） | `uv run factory temporal worker --detach`（§1.1） |
| serve の port が使用中 | `uv run factory serve --candidate <digest> --port 8105` | 75 | `serving: refused to start: port 8105 on 127.0.0.1 is already in use` | 別の `--port`。75 は `waiting_human` と同じ値 |
| console の port が使用中 | `uv run factory console serve`（2 つ目） | 5 | `console refused: reason=port_busy: 127.0.0.1:8300 is already in use; nothing was changed` | `--port 8310` |
| console に人の actor が無い | `uv run factory console serve` | 0（閲覧のみで起動） | 起動の行に `READ-ONLY: no operating subject` と出る。操作の画面の部品は無効で、理由と直し方が出る | 操作したいなら `uv run factory permit actor-add --actor-id <id> --role <role>`（対話端末で）を実行し、`uv run factory console serve --as <id>` で起動し直す |
| console の `--as` が未登録（または agent） | `uv run factory console serve --as <id>` | 4 | `subject_unknown`（または `subject_not_human`）。起動を拒否する | 登録済みの人の actor の id を指定する |
| console の台帳が無い | `uv run factory console serve` | 4 | `ledger_missing`（台帳が無い）（△：コードの記述） | `make setup PROFILE=lite` を実行してから、もう一度 |
| 取得していないデータ | `uv run factory pipeline run --case nlp_demo` | 1 | `pipeline request invalid: PipelineSpecError: .factory/data/manifests/model-all-minilm-l6-v2.manifest.json does not exist` | `make fetch CASE=nlp_demo`（ネットワーク）の後に `uv run factory data split --case nlp_demo` |
| `--case all` | `uv run factory pipeline run` に `--case all` を渡す | 1 | `pipeline request invalid: PipelineSpecError: case 'all' has no default params; give a params file` | 1 ケースずつ実行する（`--help` の `all` という表記は誤解を招く） |
| booster の CLI 固定 | `uv run factory candidate freeze --case fraud_demo --model xgboost --request-id <request-id> --reservation-id <reservation-id>` | 1 | `{"refused": "provenance_missing", ...}` | §3 の Python の呼出し |
| 綴りの誤り | `make smoke CASE=foo` | 2 | `factory smoke --case foo is not implemented yet (planned in task U02–U06)`（未知のケースなのに未実装と出る） | ケースの綴りを直す |
| `smoke --case all` | `uv run factory smoke --case all` | 69 | `not implemented yet` | 1 ケースずつ実行する |
| digest の代わりに別名 | `uv run factory serve --candidate anomaly-latest --port 8101` | 65 | `refused to start: 'anomaly-latest' is not a candidate digest (sha256:<64 hex>); aliases and paths are not resolved` | `candidate freeze` の出力の `sha256:...` を使う |
| 対象外のケースの探索 | `uv run factory tune run fraud_demo --request r1` | 64 | `{"detail": "no dev comparison for fraud_demo yet", "reason": "case_not_supported", "state": "refused"}` | `anomaly_demo` と `forecast_demo` だけ |
| 最初の配備を `release deploy` で行う | `uv run factory release deploy --case anomaly_demo --candidate <digest> --permit <permit-id> --shadow-input <parquet>` | 64 | `anomaly_demo has no recorded release: the first release is served by the supervisor` | `make demo CASE=<case>`（permit の後） |
| permit が無い demo | `make demo CASE=anomaly_demo` | 75 | `waiting_human: no servable release for anomaly_demo; review at http://127.0.0.1:8200/` | 仕様。人が permit を出す |
| 非対話で actor を作る | `uv run factory permit actor-add --actor-id <actor-id> --role business_owner`（パイプ経由など） | 64 | `actor-add shows a token once and needs an interactive terminal` | 自分の端末で実行する |
| `/v1/jobs` に token が無い | `curl -X POST http://127.0.0.1:8101/v1/jobs` | 401 | `{"error":"unauthorized","detail":"a valid actor token is required (Authorization: Bearer ...)"}` | `Authorization: Bearer <actor token>` を付ける |
| router が無いのに job の結果を得る | `curl http://127.0.0.1:8101/v1/jobs/<job_id>` | 200（状態は failed） | `failed`・`upstream_unavailable`・HTTP 503 | release 済みの router が要る（§4.2） |
| console の画面が出ない | ブラウザで `http://127.0.0.1:8300/` | 404 | `{"error": "not_found", "reasons": ["no such resource"]}`（`console/dist` が無い） | `console/dist` を作る（`make console-build`、§5） |
| 探索の再現が成り立たない | `uv run factory tune report --request <request-id> --reproduce` | 2 | `not_reproducible`、`no trial was told a value: there is nothing to reproduce from` | 完了した試行を 1 件以上作る。`--max-trials 1` では必ず 2（§2） |
| 常駐の Temporal が残る | `uv run factory stop --reason "<理由>"` の後 | 0 | `temporal status` が running のまま | `uv run factory temporal worker --stop` と `uv run factory temporal stop`（§1.2） |

## 12. やってはいけないこと

- **受入評価と permit を、Claude Code や agent に任せない。** 閾値と損失の仮定は人が決めます。permit は人の token で、人が出します。
- **生のデータを Claude のプロンプトやツール出力に貼らない。** SMS の本文、画像、顧客の履歴、評価のラベルは、会話に出さないでください。
- **外から受け取った pickle・joblib のファイルを読み込まない。** 工場の候補は、native 形式（bundle の中の検査済みの形式）で保存されます。
- **`.factory/` を手で編集・削除しない。** 台帳と監査の連鎖が壊れ、後から検証できなくなります。消すときは [保持期間と削除](../runbooks/retention.md) の手順で行います。
- **kill switch を、原因を確認せずに解除しない。** `resume` は監査に残ります。
- **探索の dev の値を、成果として単独で報告しない。** 楽観的な値です。
- **`make stop` だけで止めたと思わない。** 常駐の Temporal は残ります（§1.2）。
- **`--proposer claude` を、費用の見積もりを確かめずに回さない。**
- **同じ request id で内容を変えて送り直さない。** 409 で拒否されます。新しい request id を使います。

## 13. 次に読むもの

- [はじめての手順](getting-started.md)と[サンプル](samples.md)（基本）。
- [ケース別の手順書](cases/README.md)（構築から削除まで）。
- [探索の手順書](tuning.md)、[管理コンソールの手順書](console.md)、[Temporal の運用手順](../runbooks/temporal.md)。
- [運用の手順書](../runbooks/operations.md)、[人の承認](../runbooks/human-review.md)、[受入評価の手順](../runbooks/acceptance-walkthrough.md)。
- もっと詳しく：[M7 の実機確認の記録](../../dev/report/m7-usage-check.md)、[M7 の測定](../../dev/report/m7-measurements.md)、[M7 の結果](../../dev/report/m7-results.md)。（開発者向け）
