# Runbook：Temporal（パイプラインの実行）の運用・停止・復旧

対象：単一の Mac の loopback で動く、**Temporal の dev server（検証用）**。`factory pipeline run`・`factory temporal run`・バッチ推論（`factory batch submit`）・非同期の推論 job（`/v1/jobs`）が、この workflow で実行されます。HA・複数 host・本番向けではありません。

**正本の分担**：予算・承認・permit・状態遷移は**制御台帳（`.factory/control.sqlite`）が正本**です。Temporal の履歴は実行の記録で、監査の正本ではありません。stage の結果は台帳へ冪等に書きます（outbox）。

確認状況は[末尾](#8-確認状況)にあります（◎ テストまたは記録が実行、○ 手作業の記録（M7）で確認、△ 記述のみ）。

## 1. 起動・停止・状態

```bash
uv run factory temporal start                 # dev server を起動（loopback。既定 gRPC 17233、UI 17234。永続 DB は .factory/temporal/temporal.db）
uv run factory temporal status                # running / stopped / stale / unknown、pid、port、RSS、gRPC の応答
uv run factory temporal stop                  # 自分が起動したものだけを止める（pid と開始時刻と token が一致したときだけ。DB は残る）
```

- 既定の port（7233・8233）は Docker などがよく使うため、既定では使いません。どうしても使うときは `--allow-default-ports`。
- port が使用中なら、そのプロセスには触れず失敗します。
- `temporal` の CLI は、Homebrew の版（1.6.1 を測定済み）が PATH にある（無ければ人が置いた `.factory/tools/temporal`）必要があります。無い、古い、読めないときは理由コードつきで拒否します（別の道具に黙って切り替えません。ダウンロードもしません）。
- `start` は、既に動いていれば何もせず成功します（冪等）。
- **`factory stop` と `make stop` は、この server と worker を止めません**（記録 ○：停止の後も `temporal status` は running のままでした）。止めるのは `uv run factory temporal worker --stop` と `uv run factory temporal stop` です。

確認：◎ `start`・`status`・`stop` の統合検査（J01 の evidence pass）。（開発者向け：`tests/integration/test_j01_temporal_runtime.py`）

## 2. worker（学習の実行者）

学習の工程は、worker が 1 件ずつ実行します。

```bash
uv run factory temporal worker --detach       # 別のセッションで起動し、ログは worker.log（場所は --status が示す）
uv run factory temporal worker --status       # 記録された worker の状態
uv run factory temporal worker --stop         # 記録された worker だけを止める（猶予 90 秒）
```

- worker が無いと、`factory temporal run` は待たずに拒否されます（終了 1、`[worker_not_running]`）。worker を先に起動してください。
- `factory pipeline run` は、server と worker が無ければ、その実行のために両方を起動し、終わると止めます。常駐させたいときは `temporal start` と `temporal worker --detach` を使います。

確認：◎ `temporal worker --detach` と `temporal run`（worker が無い場合の拒否も同じ試験で確認）。（開発者向け：`tests/integration/test_j03_pipeline_workflow.py`）

## 3. 学習を走らせる

```bash
uv run factory pipeline run --case anomaly_demo            # 1 ケース（validate → split → features → train → predict_dev）
# `--case all` は使えません（pipeline run は 1 回に 1 ケース。6 ケースは 1 ケースずつ実行する）
uv run factory temporal run anomaly_demo                   # 常駐の server と worker がある場合：workflow を開始して結果を待つ
```

- 変わらない stage は **cache hit** として記録され、学習は再実行されません。cache hit は「新しい学習」として数えません。
- 失敗した実行を新しい試行として再開するには、`--retry-failed` を付けます。この再試行は、失敗の原因を分類したうえで行うものです（学習を盲目的に再実行しません）。
- **M7 の後の最初の `pipeline run` は、全 stage を再実行します**（cache の体系が変わったため）。

確認：◎ `temporal run`（J03）、`pipeline run` の runner（J04・Q05）。○ `pipeline run` の CLI を fixture project で実行（記録 C1・C1b：初回は exit 0・約 13 秒、同じ入力の再実行は cache hit で約 4 秒）。実データでの実行は未確認（△）。

## 4. 状態と突合（reconcile）

```bash
uv run factory temporal reconcile             # 台帳と workflow を突き合わせて、食い違いを分類する（報告のみ。何も再開しない・取り消さない）
uv run factory reconcile                      # 台帳の job・プロセス・成果物・予算の保留を、クラッシュ後に整える
uv run factory temporal workflow status <workflow_id>
```

`temporal reconcile` は、食い違いが 1 つでもあると終了 1 を返します。分類と原因の例：

| 分類（`kind`） | 意味 | 次の操作 |
|---|---|---|
| `consistent` | 台帳と workflow が同じ | なし |
| `worker_lost` | worker が無い、または heartbeat が古い。stage は途中で止まっている | 人が原因を確かめる（後の節） |
| `ledger_ahead` | 台帳が workflow より先に進んでいる（例：workflow の履歴が失われた） | 人が判断。同じ request を再実行すると全 stage が cache hit になり、学習は行われない（5.8） |
| `workflow_ahead` | workflow は終わったが、台帳に記録が無い（応答の喪失など） | 人が確認する |
| `orphan_workflow` | 台帳に痕跡が無い workflow | 人が判断 |
| `workflow_task_failing` | workflow の task が何度も失敗する（コードや payload の誤り） | 人が workflow を終了させる |

確認：◎ 各分類の検査（Q05 の X23〜X29）。（開発者向け：`tests/integration/test_j03_pipeline_workflow.py`）

## 5. 障害別の手順（Q05 で実際に確かめたもの）

以下の結果は、試験（実 Temporal server・実 worker）で確認したものです（2026-11-22）。（開発者向け：`tests/scenarios/test_q05_m7_failures.py`）

### 5.1 server が止まっている間に学習を開始した（X23a）

- `temporal run` は理由 `temporal_not_running` で拒否されます（終了 1。待ち続けません）。`temporal reconcile` は拒否し、`factory reconcile` は「not checked」と表示して `consistent` を出しません。
- 台帳には job も pipeline の記録も残りません（台帳は無傷）。
- **同じ DB と同じ port で server を起動すると、同じ request が完走します。** 学習は 1 回だけ。

### 5.2 学習の途中で server を強制終了した（X23b）

- 途中の開始は `RPCError` で失敗し、成功とはなりません。
- 同じ DB で server を再起動すると、workflow は `RUNNING` のまま履歴が残り、worker が自分で再接続します。`train` の学習は 1 回だけ。台帳は整合します（`consistent`）。

### 5.3 学習は終わったが、結果の配送が失われた（X23c）

- server の停止の間に学習が終わり、worker が完了の配送を諦めた場合、workflow は heartbeat の timeout（60 秒）の後に `failed/worker_lost` で終わります。自動では再試行されません。
- `temporal reconcile` は `worker_lost` を出します。
- **再開は `factory temporal run <case>`**（この場合は `--retry-failed` を付けない。新しい試行として走る）。完了済みの stage は cache hit になり、学習は二重になりません（`training_runs` は増えない）。

### 5.4 worker を強制終了した（子プロセスは残った）（X24）

- Temporal は学習の stage を再試行しません（`maximum_attempts=1`）。
- `factory reconcile` は孤児のプロセスを `adopted` にして、終了まで監督します（**この待ちは、profile の上限（lite で 10 分）まで続くことがあります**。未解決の所見 F2）。
- 人が孤児を止めます。`--retry-failed` は、`owner_dead` の印（worker が殺されたことの記録）があると、孤児を止めた後でも拒否されます（Q05 の X24 で確認）。
- **注意：stage cache の `owner_dead` の印を解除する CLI はありません。** 解除は実験 loop の controller だけが、監査の記録とともに行います（`factory pipeline run` の通常の実行は解除しません）。したがって、この状態からの復旧は、人が一度止まって判断する必要があります（未解決）。

### 5.5 worker と子プロセスを全部強制終了した（X25）

- `factory reconcile` は job を `lost` にします。**予算の保留（reserved）は、そのまま残ります。** 解放の操作は API にだけあり、CLI にはありません（F1）。
- 半端な出力（`model.json.partial`）は隔離されず残りますが、cache の記録には入りません。
- 再開では、validate・split・features は再実行されず、`train` だけが 1 回追加で走ります（台帳の job は `lost` と `succeeded` の 2 件）。

### 5.6 学習の結果が配送されたのに、run が失敗と記録された（X26a）

- `--retry-failed` で再開すると、`train` は cache hit になります（`training_runs` は増えない）。
- 台帳への書込みの応答が失われた場合（X26b）も、同じ activity を二重に記録しません（冪等な outbox）。

### 5.7 同じ request を二度送った（X27）

- 同じ内容は、同じ workflow を返します（request id と attempt が違っても同じ）。
- **内容が違うのに同じ workflow id で送ると、409 相当の `request_conflict` で拒否されます**（何も起動しません）。

### 5.8 Temporal の DB が壊れた・無くなった（X28a）

- **壊れた DB**：server は起動に失敗します（`server_exited` または `start_timeout`。理由の区別は `server.log` を読むまで分かりません。F9）。DB は上書きも修復もされません。**バックアップを人が戻します。** その後 `factory temporal reconcile` で確かめます。
- **無くなった（終了済みの run）**：空の server が起動し、`workflow status` は `workflow_not_found` を返します。`reconcile` は差異を出しません（F3）。
- **無くなった（実行中の run）**：`reconcile` は `ledger_ahead`（`workflow_missing`）を出します。同じ request を再実行すると、全 stage が cache hit で完了します（学習は再実行されない）。失われた Temporal の履歴そのものは戻りません。

### 5.9 巨大な payload、生の本文を workflow に渡そうとした（X29）

- 送信の前に `PayloadRefused` で拒否されます（理由コード）。workflow は作られません。
- 例外、worker と server のログ、台帳に、本文は出ません。
- 外部の client が生の本文を送った場合は、worker が復号を拒否して何も起動しません。その本文は Temporal の履歴に残るため、人が workflow を終了させます。

### 5.10 探索の study の DB が壊れた（X28b）

- 途中の探索を再開すると、loop は `halted` で終わります（終了 1）。台帳の試行数は変わらず、新しい試行は始まりません。
- 理由コードは `step_error`（`errors.log` に `corrupt_db`）。試行が無い依頼では `study_refused`・`corrupt_db`。
- study の DB は人が戻します。試行の上限は台帳の数で守られ、study の数が 0 に戻っても超えません。

### 5.11 kill switch（緊急停止）

- `factory stop --reason "<理由>"` は、進行中の workflow を取り消し、状態を保存します（`stopped`）。ただし、`temporal start`・`temporal worker --detach` で常駐させた server と worker は止めません（記録 ○：C34）。それらは `temporal worker --stop` と `temporal stop` で止めます。
- 再開は、人が `factory resume --reason "<理由>"`（操作者 token が要ります）を実行した後に、同じ request で `temporal run` を実行します（cache hit の stage は再実行されません）。

確認：5.1〜5.10 は ◎（13 件、2026-11-22 の evidence Q05 S1 13/13）。5.11 は ◎（J03 の S2）。（開発者向け：`tests/scenarios/test_q05_m7_failures.py`）

## 6. 進まない・止まらないとき

| 症状 | 確認 | 対応 |
|---|---|---|
| `temporal run` が `worker_not_running`（終了 1）で拒否される | `factory temporal worker --status`、`factory temporal status` | worker を起動する（`temporal worker --detach`）。学習は待たずに拒否されるため、止まって見えることはない |
| `temporal run` が `temporal_not_running` で拒否される（server が無い）。`pipeline run` は自分で server と worker を起動するので、この理由では止まらない | `factory temporal status` | `factory temporal start` |
| 孤児のプロセスが残る | `ps`、`factory reconcile` の出力 | 人が確認して止める。工場が所有するものだけを `factory temporal worker --stop` と `factory temporal stop` で止める（`factory stop` は常駐の server と worker を止めない） |
| 学習の保留（予算）が戻らない | `factory reconcile` の出力 | 解放は API だけ（F1）。人が判断する |
| server が起動しない | `factory temporal status` の出力と、`.factory/temporal/` の log | port の衝突、DB の破損（バックアップを戻す）、版の不一致を確かめる |

## 7. この dev server の限界

- 単一プロセスの検証用です。HA も耐障害性も無く、本番向けではありません。
- Mac がスリープしている間は進みません。
- 実データ（`make fetch` の後）での `pipeline run` は、M7 では確認していません。合成の fixture でだけ確認しました。
- 履歴の SQLite は、同じ OS ユーザーが書き換えられます（`native` の限界。[10-security](../../design/10-security.md)）。
- x86_64（Intel Mac）と、長時間（時間単位）の RSS と DB の増加は未測定です。

## 8. 確認状況

印の意味：◎ 実行、○ 記録、△ 記述（定義は README の「確認状況の印」）。

| 手順 | 印 | 根拠 |
|---|---|---|
| `temporal start`・`status`・`stop` | ◎ | J01 の統合検査 |
| `temporal worker --detach`・`temporal run`・`temporal reconcile`・`temporal workflow status` | ◎ | J03 の統合検査、Q05 の故障注入 |
| `temporal run` の worker が無い場合の拒否（終了 1、`worker_not_running`） | ◎ | J03 の統合検査（`test_j03_pipeline_workflow.py`） |
| `temporal workflow cancel` | △ | 記述（この CLI の直接の検査は無い。取消そのものは J03 のテストが Temporal の client で確認） |
| `temporal worker --status`・`--stop` | ◎ | J03 の統合検査（`test_j03_pipeline_workflow.py`が CLI で実行） |
| `factory pipeline run --case anomaly_demo`（fixture） | ○ | 実機の記録（C1・C1b）：exit 0。実データでの実行は未確認（△） |
| `factory stop` が常駐の Temporal を止めない | ○ | 実機の記録（C33・C34） |
| `temporal worker --stop` と `temporal stop`（常駐の後始末） | ◎ | J01・J03 の統合検査。実機の記録（C13）も exit 0 |
| 5.1〜5.10 の障害 | ◎ | Q05 の evidence（13 件、2026-11-22） |
| `factory reconcile`（台帳の整理） | ◎ | Q05・J03 の検査 |
| 実機の長時間運用 | — | 未測定 |
