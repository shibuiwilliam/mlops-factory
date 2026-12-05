# remote の ComputeRunner（実 cloud では未確認）

> この手順書は、台帳の job を、手元の Mac ではなく remote の実行基盤（cloud の VM・GPU の計算機・社内の実行 service など）で実行する adapter の設定と限界をまとめます。仕様は[設計 19](../../../design/19-ports-and-plugins.md)の §3（ComputeRunner の口）・§5（手元に残すもの）・§6（検査）です。**実際の cloud では動作を確かめていません（未確認）。** 人が `network` を明示して実接続の試験を実行し、[8 章](#8-確認状況)に記録するまで、cloud での実行は「未確認」です。

## 1. 位置づけ

- 手元の ComputeRunner（`.factory/jobs/` の下で子 process を起動するもの）と同じ口（`submit`・`poll`・`cancel`・`collect`・`reap`）を、remote の HTTP の JSON の service の上で提供します。remote は**実行するだけ**です。job の状態、予算、kill switch、permit は手元に残ります（[5 章](#5-手元に残すものと手元で確かめること)）。
- 特定の cloud の SDK は使いません。Python の標準ライブラリだけで、[4 章](#4-remote-の-service-の約束)の約束（protocol）を HTTPS で話します。依存は増えません。どの cloud・どの service でも、この約束を実装すれば接続できますが、**この約束を実装した実物の service はまだありません**。
- この手順書は `plugins` の下にありますが、この adapter は別の process で動く plugin ではありません。工場の process の中で動く adapter で、工場の composition root（`mlops_factory.composition`）だけがそれを読み込みます。SDK が要らないことと、remote のトークンを子 process へ渡さないためです。
- 既定は今までどおり手元の ComputeRunner です。設定ファイルが無ければ、何も変わりません。
- **今の工場の処理は、ComputeRunner の口をまだ通っていません。** case の pipeline の実行は、これまでどおり手元の実行の仕組みが直接行います。remote を選んでも、それらの実行先は変わりません。この adapter を使うのは、composition root（`mlops_factory.composition.compute_runner`）に ComputeRunner の口を求めるコードだけです。
- 受入評価、holdout、permit の発行・失効、Registry、管理コンソールには接続しません。

## 2. 選び方（人が行う）

job を remote で実行することは、job の引数と入力の digest を Mac の外へ送り、その計算機で処理させることです（入力の byte そのものは送りません。[4 章](#4-remote-の-service-の約束)）。**remote を選ぶかどうか、どの operation を remote に送るかは人の決定です。** Claude Code などの agent に選ばせないでください。人が、操作者の領域に設定ファイルを書きます。

```text
.factory/operator/compute_runner.yaml
```

```yaml
schema_version: factory.compute-runner/v1
kind: remote
endpoint_id: lab-gpu-1                 # remote の名前（小文字・数字・'.'・'_'・':'・'-'）。台帳と候補に残るのはこの名前だけ
endpoint: https://compute.example.internal/api   # service の基底の URL
target:
  os: linux                            # linux か darwin
  arch: x86_64                         # x86_64 か arm64
device: cpu                            # cpu・mps・cuda
operations:                            # remote に送ってよい、登録済みの operation（1 つ以上）
  - pipeline.repro
credentials:                           # secret の「名前」だけ。値は書かない
  token: remote.compute-token
```

| 項目 | 内容 |
|---|---|
| `kind` | `remote` で remote の実行基盤、`local` で手元の ComputeRunner（ほかの項目は書けません）。ファイルが無いときも手元です |
| `endpoint_id` | 実行先の名前です。台帳の job の結果の remote の記録と、候補の契約の実行先（`ExecutionTarget` の `endpoint_id`）に残ります。URL や資格情報は残しません。実行中の job がある間に変えないでください（[7 章](#7-限界と前提)） |
| `endpoint` | `https` の URL です。`http` は loopback（`127.0.0.1`・`::1`・`localhost`）にだけ使えます。利用者情報・query・fragment は書けません。path は英数字と `.`・`_`・`~`・`-` の区切りだけです |
| `target` | remote の計算機の OS と architecture です。job と一緒に remote へ送ります |
| `operations` | ここに書いた operation だけを remote に送ります。工場に登録されていない名前は拒否します。ここに無い operation の job は `Unsupported` で拒否し、何も送りません |
| `credentials` | SecretProvider の名前です（[3 章](#3-トークン人が置く)）。値を書くと設定の検査で拒否されます。拒否のメッセージは書かれた値を引用しません |

- 設定ファイルは、利用者自身が所有する通常のファイルで、group と others が書き込めない mode（例：`0600`）にします。そうでなければ拒否します。symlink も拒否します。
- 未知の項目、未知の `kind`、違う `schema_version` は拒否します（手元に戻すことはしません）。
- 設定の誤りのメッセージは、どの項目がどの規則に反したかだけを示し、書かれた値を引用しません。
- Claude Code などの agent のファイル操作は `.factory/` の下への書込みを拒否されます。ただし、これは同じ macOS のユーザーの中の論理的な分離で、強制ではありません。
- コードからは、`composition.compute_runner(paths, settings)` で、設定の文書を直接渡すこともできます（ファイルより優先します）。

## 3. トークン（人が置く）

remote の service への認証は bearer トークン 1 つです。トークンは設定にも環境変数にも置きません。工場の SecretProvider（`.factory/operator/secrets/`）から、操作のたびに名前で読みます。用途（purpose）は `remote_compute` です。

```text
.factory/operator/secrets/            # mode 0700、利用者自身の所有
  remote.compute-token.json           # mode 0600
```

```json
{"schema_version": "factory.operator-secret/v1", "purposes": ["remote_compute"], "value": "<値>"}
```

- `purposes` に `remote_compute` が無い secret は使えません（拒否し、要求は送りません）。
- トークンの値は `Authorization: Bearer` の header に入れるだけです。表示（repr）、例外のメッセージ、log、環境変数、子 process には出しません。adapter は process を起動しません。実際の通信では、要求ごとに時間切れを見張る thread を 1 つ使い、その要求が戻る前に止めます。誤りの応答は送った header を含むことがあるので、応答の本文は表示せず、HTTP の status だけを表示します。
- トークンは改行や空白を含まない ASCII の文字列にします（header を分割できないようにするためです）。
- remote が受け取る資格情報は、このトークンだけです。台帳の path、予算の予約、permit、job の所有を示す手元の token、操作者の鍵は送りません。
- トークンの発行・更新・失効は人が行います。ファイルを置き換えれば、次の操作から新しい値を使います。権限は、この service の job の投入・参照・取消と出力の取得だけに絞ります。

## 4. remote の service の約束

remote の service（人または提供者が用意する）は、次の HTTP の JSON の約束を実装します（版 1）。path は `endpoint` の下です。すべての要求に `Authorization: Bearer <トークン>` が付きます。

| 要求 | 意味 | 応答 |
|---|---|---|
| `PUT /v1/jobs/{job_id}` | job の投入。job id が冪等の鍵です | 200 または 201 と job の状態。同じ job id で別の要求（`owner` か `request_digest` が違う）、または取消の記録（tombstone）がある job id なら 409 |
| `GET /v1/jobs/{job_id}` | job の状態 | 200 と状態。知らない job なら 404 と型付きの答え（下記） |
| `POST /v1/jobs/{job_id}/cancel` | job の停止（猶予ののち強制） | 200 と状態。知らない job id なら 404 と型付きの答えで、その id の tombstone を残し、あとから届いた投入を 409 で拒否します。`owner` が違えば 409 |
| `GET /v1/jobs/{job_id}/result` | 成功した job の結果の manifest | 200 と `{"schema_version": "factory.remote-result/v1", "job_id": ..., "files": {名前: digest}}`。成功していなければ 409 |
| `GET /v1/blobs/sha256/{hex}` | 出力 1 つの byte（内容の SHA-256 で指す） | 200 と byte。無ければ 404 と `{"error": "unknown_blob"}` |

**「無い」は型付きの答えで示します。** 知らない job には、HTTP 404 と `{"error": "unknown_job", "job_id": "<job id>"}` を返します。本文にこの答えの無い 404（途中の proxy の誤り、path の誤りなど）は「無い」の証拠にしません。adapter は結果を不明（`PortUnavailable`）として扱い、job を `lost` にせず、あとで尋ね直します。

投入の本文（`factory.remote-job/v1`）の項目は次のとおりです。

| 項目 | 内容 |
|---|---|
| `schema_version` | `factory.remote-job/v1` |
| `job_id` | 台帳の job id |
| `operation` | 登録済みの operation の名前 |
| `args`・`positional` | job の引数（台帳の job の payload と同じもの） |
| `inputs` | 入力の名前と内容の digest。remote は byte を、共有する保存先（S3 互換の ObjectStore など）から digest で取り出し、自分で検証します。adapter は入力の byte を送りません |
| `env_digest` | 実行環境の digest（無ければ `null`） |
| `limits` | 時間・メモリ・log・出力の上限（`wall_seconds`・`rss_bytes`・`log_bytes`・`output_bytes`・`heartbeat_timeout_s`・`grace_seconds`）。remote が守ります |
| `target` | 実行先（`kind: remote`・`os`・`arch`・`endpoint_id`） |
| `device` | `cpu`・`mps`・`cuda` |
| `owner` | job の所有の印。手元の token の digest で、token そのものではありません。remote はこれを状態に含めて返します |
| `request_digest` | `owner` と `request_digest` を除いた本文の canonical JSON の digest。同じ job id の再送は同じ値です |

状態の応答（`factory.remote-job-status/v1`）は、`job_id`、`state`（`queued`・`running`・`succeeded`・`failed`・`cancelled`・`lost`）、`owner`、`request_digest`、任意の `remote_job_id`・`exit_code`・`failure_class` を持ちます。取消の本文は `factory.remote-cancel/v1`（`job_id`・`owner`・`grace_seconds`）です。未知の項目は無視します。

## 5. 手元に残すものと手元で確かめること

- **台帳**：job の状態（`reserved`→`running`→`succeeded`・`failed`・`cancelled`・`lost`）は手元の台帳が正本です。remote の状態は、手元の台帳へ写すための報告にすぎません。
- **予算と kill switch**：予算の予約は手元の台帳のままで、adapter は予約を読み書きせず、送りもしません。kill switch が入っていれば `submit` を拒否し、実行中の remote の job には、次に状態を見たときに停止を求めます。
- **permit**：permit の発行・失効と審査は手元に残ります。adapter は permit・受入評価・holdout・承認 policy のコードを読み込みません（試験で確かめています）。
- **所有**：job の所有の印（token）は手元で作り、その digest（`owner`）と要求の digest を、job の remote の記録として台帳に残します。remote には `owner` だけを送ります。remote の状態が記録の `owner` と `request_digest` を返さない job は「自分のもの」と証明できないので、停止を求めず `lost` にします。
- **予算の精算**：remote の job の予約も、手元の job と同じく `factory reconcile` が精算します（`succeeded`・`failed`・`cancelled` の job。`lost` の job は精算しません）。

| 操作 | 確かめること |
|---|---|
| `submit` | 台帳の job が `reserved` であること、要求が job の payload（operation・引数）と、前に送った要求の digest（入力・上限・実行環境）と一致すること、operation が設定の一覧にあり引数が登録どおりであること、kill switch が入っていないこと。送る前に、所有の token と remote の記録（`endpoint_id`・`owner`・`request_digest`。台帳の job の結果に置きます）を台帳に書きます。`external_run_id`（MLflow の run の id）には触れません。remote が受け取った job が自分のものと確かめてから `running` にします |
| `poll` | 台帳の状態を答えます。その前に remote に状態を尋ね、終わっていれば台帳に記録します（remote に届かなければ台帳の答えのままです） |
| `cancel` | 取消の要求を台帳に**先に**書き、自分のものと確かめた job にだけ remote へ停止を求め、remote が終わりを報告してから `cancelled` を記録します。取消の要求のあとに remote が成功を報告しても採らず、出力を取り出しません |
| `collect` | remote が成功を報告したら、結果の manifest を取り、出力を 1 つずつ digest で取り出し、**手元で SHA-256 を計算し直します**。名前の検査（相対 path、`..` なし、`result.json` なし、macOS で 1 つのファイルになる名前の組なし）と、出力の合計の大きさ（`output_bytes`）も確かめます。全部が合ってから `out/` に書き、`succeeded` を記録します。そのあとの `collect` でも毎回 `out/` を hash し直し、変わっていれば `CorruptData` です |
| `reap` | 実行中の job、投入の途中の job、台帳で `lost` になっているが remote の終わりがまだ分からない job の状態を remote に尋ねます。remote が型付きの答えで知らないと答えた・自分のものでない・`lost` と報告した実行中の job を `lost` にして返します。remote に届かなかった job は、そのままにします |

remote が報告した成功を採らないときは、job を `failed` にし、`out/` には何も書きません。

| 状況 | 失敗の分類 |
|---|---|
| 出力が digest と合わない（remote の中、または通信の途中で壊れた） | `implementation_bug` |
| 結果の manifest が無い・読めない・危険な名前（区切りの 1 つが 255 byte を超える名前、改行などの制御文字を含む名前を含む）を含む、出力が remote に無い、出力の名前がこの Mac のファイルシステムに書けない | `implementation_bug` |

台帳の記録（理由）では、出力を manifest の中の番号で示し、remote が付けた名前は書きません。ディスクが一杯・書込みの権限が無いなど、この Mac の状態による書込みの失敗は job を失敗にせず（`PortUnavailable`）、次に状態を見たときに取り出し直します。
| 出力の合計が `output_bytes` を超える | `compute_resource` |
| remote が `failed` と報告した | remote の分類（工場の分類に無いものは `implementation_bug`） |

## 6. 誤りの対応

| 状況 | 口の例外 | 意味 |
|---|---|---|
| 時間切れ（`timeout_s`） | `PortTimeout` | 結果は不明。同じ `submit` を送り直すか、`poll` で確かめます（remote の job は 1 つのままです） |
| 通信の失敗、5xx、429、形の崩れた状態の応答 | `PortUnavailable` | 結果は不明。同上 |
| 3xx（redirect には従いません）、400、401、403、405、413、422 | `Refused` | 何も適用されていません。最初の投入が拒否されたときは、台帳の token と印を消すので、直してから送り直せます |
| 投入への 409 | `IdempotencyConflict` | remote が同じ job id で別の要求を持っています |
| 501 | `Unsupported` | その service がその要求を提供していません |
| トークンが読めない | `Refused`（読み取りの時間切れは `PortTimeout`） | 要求は送りません |
| 台帳に無い job | `NotFound` | |
| 取消した job の `collect` | `Cancelled` | |
| 失敗・`lost` の job の `collect` | `WorkFailed` | 失敗の分類を示します |

## 7. 限界と前提

- **実際の cloud では未確認です。** 試験は、メモリの中の偽の remote（約束を実装し、通信の故障を注入できるもの）で行いました。実際に通信する部分（`HttpTransport`：`http.client` による要求）は、この Mac の中だけの loopback（`127.0.0.1`）の HTTP server を偽の remote の前に置いて、平文の `http` でだけ動かしました。HTTPS（TLS）と実物の service の応答では動かしていません。人が実接続の試験を実行して記録するまで、cloud での実行は「未確認」です。
- **約束を実装した実物の service はありません。** 使うには、人または提供者が [4 章](#4-remote-の-service-の約束)の service を用意します。どの cloud を使うか、費用、資格情報は人が決めます。
- **remote の job を手元で見張るものはありません。** 終わりは、誰かが `poll`・`collect`・`cancel`・`reap` で状態を見たときに台帳へ記録します。kill switch も、次に状態を見たときに remote へ届きます。
- **上限を守るのは remote です。** 時間・メモリ・log の上限は job と一緒に送り、remote が守ります。adapter が手元で確かめるのは、取り出す出力の合計の大きさだけです。
- **中断のあとの照合（`factory reconcile`）は、remote の job がある台帳でも実行できます。** 照合は、手元に process の無い実行中の remote の job を `lost` にし、投入の応答を失った job の token を消します。adapter はどちらも取り戻します。`lost` の job は次に状態を見たときに remote に尋ね、remote が成功・失敗を報告すればその終わりを記録します（台帳は `lost` から `succeeded`・`failed` への移りだけを許します）。まだ動いていれば終わるまで待ち、取消の要求か kill switch があれば remote に停止を求めます。token を消された job は、記録した `owner` で送り直すので、remote では同じ job のままです。ただし、remote が取り消し・失った job は台帳では `lost` のままで、`lost` の job の予約は照合が精算しません。手元の ComputeRunner の `reap` は、remote の記録のある job には触れません。
- **`endpoint_id` を変えると、前の実行先の job は取り残されます。** adapter は自分の `endpoint_id` の job だけを見ます。設定の `endpoint_id` を変えると、前の実行先で実行中の job は、設定を前の名前に戻すまで誰も見ません（予約も残ります）。前の実行先に送った投入の途中の job を新しい実行先へ送ることは拒否します。実行中の job が無いことを確かめてから変えてください。
- **投入の途中の取消**：投入の応答を待つ間に取り消した job は、台帳では `cancelled` になり、remote には tombstone を残します。tombstone を保たない service では、遅れて届いた投入がその後に始まりうります。
- **出力はメモリに置きます。** 出力を 1 つずつ丸ごとメモリに読み、hash し直してから書きます。
- **時間の上限は操作ごとに 1 つです。** 各要求には残り時間を渡し、上限を過ぎたら次の要求を送りません。実際の通信では、接続・送信・応答の先頭・本文の塊の前ごとに socket の上限を残り時間に設定し直し、上限の時刻に socket を閉じる見張りもあるので、1 byte ずつ遅れて送ってくる相手でも上限を延ばせません。ただし、接続の前の DNS の名前解決には上限が効きません。台帳の 1 つの文は、操作が台帳を開いたときの残り時間まで待ちます。
- HTTP の proxy の環境変数は使いません。redirect には従いません。
- トークンの保護は、同じ macOS のユーザーの中の論理的な分離です。同じユーザーで動く process（agent を含む）は、secret のファイルを読めます。
- remote での計算と転送には、提供者の料金がかかります。工場の予算はこの費用を数えません。

### 実接続の試験（人が行う）

実際の remote での確認は、job を Mac の外で実行することを人が決め、約束を実装した service を用意したうえで、人が実行します。試験は既定では選ばれず、`network` を明示し、次の環境変数をすべて設定したときだけ動きます。環境変数には endpoint・名前と、secret の**名前**だけを書きます（トークンの値は書きません。値は[3 章](#3-トークン人が置く)の SecretProvider から読みます）。

| 環境変数 | 内容 |
|---|---|
| `FACTORY_REMOTE_TEST_ENDPOINT` | service の基底の URL（`https`、または loopback への `http`） |
| `FACTORY_REMOTE_TEST_ENDPOINT_ID` | 実行先の名前 |
| `FACTORY_REMOTE_TEST_TOKEN_SECRET` | トークンの secret の名前（用途 `remote_compute`） |
| `FACTORY_REMOTE_TEST_OPERATION` | remote で実行する operation の名前（引数なしで実行し、出力を 1 つ以上作るもの） |
| `FACTORY_REMOTE_TEST_OS` | `linux` か `darwin` |
| `FACTORY_REMOTE_TEST_ARCH` | `x86_64` か `arm64` |
| `FACTORY_REMOTE_TEST_PROJECT`（任意） | secret を置いた project の root（既定はこの checkout） |

開発者向け：試験は `tests/unit/test_v12_remote_runner.py` の `test_v12_network_a_job_round_trips_on_a_real_remote` で、`uv run pytest -m network tests/unit/test_v12_remote_runner.py` で実行します。

- 試験は一時的な台帳に job を 1 つ作り、`submit`→`collect` を行い、出力を手元で hash し直します。
- `FACTORY_NO_NETWORK` が設定されていれば動きません。通常の検査（`network` を除く選択）では選ばれません。skip は成功ではありません。

## 8. 確認状況

| 項目 | 状況 |
|---|---|
| ComputeRunner の口の適合試験（timeout・重複・応答の喪失・取消・壊れた byte・基本） | 偽の remote で確認 |
| remote の中や通信の途中で壊れた出力、危険な名前、上限を超える出力の拒否 | 偽の remote で確認 |
| 台帳・予算・kill switch が手元に残り、台帳・予約・permit を送らないこと | 偽の remote で確認 |
| トークンが表示・例外・log・環境変数に出ないこと、子 process を起動しないこと | 偽の remote で確認 |
| composition root の設定による選択と、`submit`→`collect` | 偽の remote で確認 |
| 実際に通信する部分（`HttpTransport`） | loopback の `http` で確認（往復と、遅れて送る相手への時間切れ）。HTTPS は**未確認** |
| 実際の cloud での実行 | **未確認**（実接続の試験は書いたが、人が実行して記録していない） |
| 工場の既存の処理（case の pipeline の実行）からの利用 | **無い**（[1 章](#1-位置づけ)） |

### 実 cloud での実行の記録

記録が無い間、cloud での実行は「未確認」です。記録は、実接続の試験を実行した人が、日付・`endpoint_id`・実行した試験・結果・記録した人を書いて追加します。この節と上の表の「未確認」は検査で固定してあるので、記録を足すときは、その検査の規則も人が見直して同じ変更で改めます（記録の形は、その見直しで決めます）。
開発者向け：固定しているのは `tests/unit/test_v12_remote_runner.py` の `test_v12_s2_the_guide_says_unverified_until_a_network_run_is_recorded` です。

- （記録なし）
