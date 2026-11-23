# ADR-0025: 推論の予約・durable記録・冪等な再送とPredictionEventのexport

- 状態：採用（2026-11-15、S02）
- 実装：`src/mlops_factory/serving/{records,events}.py`、`serving/app.py`への結合（予約・再送・失敗記録）、`serving/worker.py`（記録storeを開いて提供）、`control/migrations/0005_prediction_records.sql`
- 検査：`tests/integration/test_prediction_records.py`（S02-S1〜S3・S5〜S7と追加2件）、`tests/scenarios/test_x07_x08_prediction_retry.py`（X07・X08、S02-S2・S4）
- 前提：S01のオンラインworkerと記録の継ぎ目（ADR-0023）、制御台帳とcrash point（ADR-0009）、canonical JSON（ADR-0004）、`PredictionEvent`契約（C01）
- 共有interface・契約は変更していない（`interfaces/predictor.py`、`contracts/`、`PredictionEvent`/`Assignment`/`InputRef`/`ModelRef`）

## 背景

S01のworkerは成功した推論を`recorder.record(InferenceOutcome)`へ渡してから応答する継ぎ目だけを持っていた。設計（docs/design/07-serving.md）は、推論前にrequestの冪等key・入力digest・選択release/route・割付を予約し、成功予測は短い同期書込みでdurableにしてから応答し、記録基盤が使えなければ未記録の成功を返さず503とし、完了結果を保存して再送に返し、再送途中の配備切替で別releaseへ移さないことを求める。長文・画像・顧客履歴は本文に保存せず、入力参照と最小限の特徴量要約だけを残す（10-security.md）。

## 決定

### 予約（推論前、`PredictionStore.reserve`）

- 記録は`.factory/control.sqlite`（W01のdb）にmigration 0005で追加した`prediction_requests`（冪等keyごとに1行）と`prediction_events`（PredictionEventの追記専用表、UPDATE禁止trigger）に置く。
- clientは`Idempotency-Key`を送る（素のtokenまたはRFC 8941のquoted string、`[A-Za-z0-9][A-Za-z0-9._:-]{0,127}`）。無ければserverが`ik-<uuid>`を生成し、応答headerで返す。形式違い・複数指定は400 `invalid_idempotency_key`（予約も推論もしない）。
- 推論threadで、`predict`の前に1つのIMMEDIATE transactionで次を予約する：key、入力digest（strictなJSON検査と`{"records": [...]}`形の検査を通った要求recordsのcanonical JSON。S01の`InferenceOutcome.input_digest`と同じ）、件数、release（release id、candidate、model名・数値version・artifact digest、bundle）、route世代、割付、試行番号と試行id、所有者（token・pid・プロセス開始時刻）とlease（`timeout_s + record_timeout_s + 1`秒）。
- S05まではworkerの単一固定release：release idはcandidate digestから`rel-<64 hex>`、route世代0、割付は空（`Assignment()`）。`ModelRef.artifact_digest`は提供しているbundleのobject digest。
- 既存keyの扱い（`_try_reserve_tx`、上から順に判定）：

| 既存の行 | 結果 |
|---|---|
| 入力digestか件数が違う | 409 `idempotency_key_reused`（推論しない、行は変えない） |
| `ok` | 保存した200 bodyをbyte単位でそのまま返す（`Idempotent-Replayed: true`、推論しない） |
| `expired` | 409 `idempotency_key_expired` |
| 予約したreleaseをこのworkerが提供していない | 409 `release_mismatch`（別モデルで実行しない） |
| `reserved`で試行が実行中（このプロセス：メモリ上の実行中表、他プロセス：生存かつlease内） | 最大`timeout_s / 2`待ち（20 msのpolling）、完了すれば再送として返す。待ち切れば409 `request_in_progress`（`Retry-After: 1`） |
| `failed`、または放棄された`reserved`（所有プロセス死亡・lease切れ・このプロセスで実行していない） | 同じ予約の次の試行として引き継ぐ（試行番号+1、同じrelease） |

### 完了（応答前、S01の継ぎ目`record`）

- 成功は1つのtransactionで`ok`・status・latency・応答bodyを保存し、recordごとに1件のPredictionEventを追加して、commitの後にだけ200を返す。eventは記録時に契約modelで構築・検証する（構築できない出力は記録できないので503）。
- 更新は(key, 試行id, `reserved`, 所有token)のcompare-and-swap。引き継がれた古い試行は成功を記録できない。
- どの失敗（他のwriterによるlock、`SQLITE_FULL`、COMMITの失敗、切れた接続、引継ぎ）も`RecordUnavailable`→503 `record_unavailable`で予測を返さない。予約の書込みができなければ推論もしない。
- 記録不能のときは追加の書込みをせず、予約を`reserved`のまま残す。同じプロセスへの再送は直ちに引き継ぎ、他プロセスはlease後に引き継ぐ。
- 書込みの時間上限`record_timeout_s`（既定2秒、`timeout_s`未満、worker option `--record-timeout-s`）：プロセス内lockの待ち、SQLiteの`busy_timeout`、progress handlerによる文の打切りが1つの期限を共有する。
- COMMITの失敗もrollbackする（**実装時の不具合**：COMMITがtransactionの外で失敗すると接続がtransaction内に残り、以後の全要求が503になった。回帰：`test_record_failure_returns_503`の4）。
- timeout・predictorの失敗・拒否は継ぎ目に届かないので、予約側（`fail`）に記録する。`failed`、`last_status`（`error`/`rejected`）、`last_error`（`timeout`/`inference_failed`/`invalid_prediction`/`invalid_input`）、latencyを書き、出力を持たないeventをrecordごとに追加する（`output={"error": <code>}`、`feature_summary={}`）。
- 504の判定はS01のticketで行う。例外が504の後に出た場合もticketで判定し、clientが見た`timeout`として記録する。最善努力の書込みで、失敗しても予約は再開可能なまま残る。
- crash point（`FACTORY_CRASH_AT`、`os._exit(137)`）：`prediction_after_reserve`、`prediction_before_record`、`prediction_after_commit`。
  - commit後・応答前に終了した場合、再送は保存した予測を返し、eventは増えない。
  - 記録前に終了した場合、成功は残らず`reserved`の予約だけが残り、再送で引き継げる。

### bundleの参照と期限

- `reserved`と`failed`の予約は予約したreleaseで再開され得るので、そのcandidateとbundleを消してはならない。
- `inflight_references(paths)`はそれらを列挙し、`ensure_not_referenced(paths, digest)`は参照中なら`BundleInUse`で削除を拒否する。今後のGC・TTL処理（Q02）は削除前に必ずこれを呼ぶ。
- `expire_stale(older_than_s=24h)`は、更新されずに再開windowを過ぎた未完了予約（lease内のものを除く）を`expired`にして参照を外す。以後の再送は409。

### PredictionEventのexport（`serving/events.py`）

- `python -m mlops_factory.serving.events`（`export_events`）は`prediction_events`を`seq`順に、内容を変えずに`.factory/events/predictions/<after>-<last>.jsonl`へ書く。ファイルは`after < seq <= last`のeventをちょうど持つ。
- high-water mark（`prediction_exports.last_seq`）を進めるのは、一時名で書いてfsync・rename・directoryのfsyncをした後だけ。
- renameとmarkの間で終了した場合（crash point `prediction_export_after_file`）、次回は`<hwm>-*.jsonl`がprediction idの列までDBと一致することを確かめて採用する。一致しなければ`ExportError`で止め、推測で直さない。
- exporterはlock file（`flock`）で1つずつ動く。再送の応答はeventを作らない。

### eventに載せるもの（全ケース共通の規則）

- `input_ref`：`digest`はrecordのcanonical JSONのdigest、`uri`は`urn:mlops-factory:online-input:<試行id>:<index>`。S02ではpayload自体を保存しない。
- `feature_summary`（`records.feature_summary`、成功したrecordだけ。**統合時の追加3で、宣言された数値fieldだけに変更した**）：
  - top-levelのfieldに限り、keyはIdentifierへ正規化（`Air temperature [K]`→`air_temperature_k`）、整列して最大32件。正規化後に衝突したkeyは捨てる。
  - 有限の数値は有効数字6桁に丸める。真偽値はそのまま。
  - 文字列は長さ（`<key>.chars`）だけ、配列も長さ（`<key>.items`）だけを残す。SMS本文・カテゴリ値・ID・画像・履歴は写さない。
  - objectとnullは何も残さない。
  - predictorが受理したrecordだけが対象なので、keyはclientの任意文字列ではなく入力schemaのfieldである。
- `output`：成功は応答したrecordの予測。失敗は公開した誤りcodeだけ。
- その他の項目：status、latency、`event_at`（試行の予約時刻）、`recorded_at`、release・candidate・model・route世代・割付・request id・冪等key。
- 記録しないもの：生のrecord、文字列・配列の値、header（`Authorization`・`Cookie`を含む）、predictorの誤り文。logはS01と同じくクラス名と件数だけ。
- `X-Request-ID`はIdentifier（`[a-z0-9][a-z0-9_.:-]{0,127}`）に限定し、それ以外はserverが生成する。S01は大文字も受けていた。
- 応答には`Idempotency-Key`と、成功時に`X-Prediction-ID`（試行id。recordのeventは`<id>.<index>`）を付ける。

## 検討した代替案

- **失敗応答もkeyに固定して再送へ返す**（Stripe型）：timeoutや一時的な失敗のたびに新しいkeyが必要になる。そこで失敗は試行として記録し、再送は同じreleaseで次の試行を実行することにした。各試行の失敗eventは残す（clientが受け取った5xxの事実）。
- **完了時だけ記録する（予約なし）**：同時再送を検出できず、推論前にreleaseを固定できない。
- **requestごとに1 event**：FeedbackEventはprediction_idごとに1つのlabelを持つので、record単位のidとeventにした。
- **exportしたファイルを正本にする**：保存期限で古いファイルを消すと再exportが起きる。DBのhigh-water markと、crash窓だけのファイル採用を組み合わせた。
- **leaseだけで所有を判定する**：同じプロセスで記録できずに終わった試行を、lease切れまで再送できない。自プロセスはメモリ上の実行中表で判定し、他プロセスはpid・開始時刻とleaseで判定する。
- **predictorで正規化したrecordのdigest**：正規化はモデル依存で、別releaseでは結果が変わり得る。S01の継ぎ目とも一致しない。clientが送った（strict検査済みの）recordsを同一性の基準にした。
- **記録transactionの中でJSONLへ直接書く**：fileの書込みはDBのcommitと原子的にならず、応答も遅くなる。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_prediction_records.py tests/scenarios/test_x07_x08_prediction_retry.py`（12件）。

integration（実app・実SQLite、観測は別接続でcommit済みだけを見る）：

- S1：推論中に別接続から予約（key、入力digest、件数、release、route世代0、割付、bundle）が見える。記録のcommitから0.3秒後にしか応答が届かず、応答時点で別接続から`ok`・同じbody・latency・3件のok eventが見える。keyの生成・quoted key、形式違い・複数keyの400（推論0回・行なし）も確かめる。
- S2：呼ぶたびに出力が変わるpredictorで検査する。
  - 同じkeyと同じ入力（key順・空白違いを含む）は、同じbody・同じ`X-Prediction-ID`を返し、推論は1回だけ。
  - 入力違い・件数違いは409で、行もeventも変わらない。
  - 別のkeyなら新しく推論する。
- S3（`record_timeout_s=0.3`、各応答5秒未満）：
  - 要求前に他のwriterがlockを持つ場合、推論0回で503、行は残らない。
  - 推論中にlockを持たれた場合、503で予測を返さず、`reserved`のまま残る。再送は試行2として記録される。
  - 推論中に`max_page_count`で`SQLITE_FULL`を起こした場合も503で、再送は成功する。
  - 接続local（temp）の遅延制約でCOMMITを失敗させた場合も503で、再送は成功する。
  - 接続を閉じた場合も503。
  - 最後に、clientが受けた200がすべて同じbodyで記録済みであることを確かめる。
- S5：
  - releaseの固定：C1の実workerを推論中にSIGKILLする。C2のappは409 `release_mismatch`を返して推論せず、新しいkeyはC2で答える。C1のappは試行2としてC1で完了する。eventはすべてC1・R1。
  - pin：推論中はbundleとcandidateが参照され削除を拒否、完了後は解放。`failed`も参照し続け、成功で解放する。拒否で`failed`になった予約は、48時間後の時計で`expire_stale`すると`expired`になって参照が外れ、再送は409。
- S6：
  - 文字列・配列・入れ子objectにmarkerを入れ、`Authorization`/`Cookie`にもmarkerを付けて送る。
  - 拒否（predictorの誤り文がrecordを引用）と失敗（例外文がrecordを引用）も送る。
  - exportしたファイル、DBの全table・全列、logのどれにもmarkerが出ない。
  - summaryは期待どおり（丸め、`.chars`/`.items`、正規化key、32件上限）で、`input_ref.digest`はrecordのdigestと一致する。
- S7：
  - 2回目のexportは0件で、ファイルも増えない。
  - 追加分だけをexportし、再送はeventを作らない。
  - 実プロセスのexporterをファイル確定後・mark前で終了させても、次回は3件を採用して重複しない。
  - 採用候補のファイルを欠けさせると`ExportError`、戻せば採用する。
  - 4 threadの同時exportでも1回だけ書く。
  - 最終的に18件がDBの順と一致し、重複しない。
- 追加：
  - `test_timeouts_and_errors_are_recorded_on_the_reservation`：
    - 504は`failed/timeout`で、latencyは504までの時間、出力なしのeventになる。
    - 再送は試行2として成功する。
    - 推論失敗は`inference_failed`、504の後に出た例外は`timeout`として記録する。
    - 実行中の重複は約`timeout_s/2`待って409 `request_in_progress`（`Retry-After`）になり、推論は1回だけ。
  - `test_worker_main_serves_only_with_prediction_records`：本番の`worker.main`がproject rootの台帳に記録するstore（単一release）を渡す。記録の時間上限が要求timeout以上なら64、台帳を開けなければ74で起動しない。

scenario（実workerプロセス、`FACTORY_CRASH_AT`）：

- X07：2つのworker（同じ台帳）に同じkeyを6本同時に送ると、推論は合計1回、200が6本でbyte同一（5本は再送）。実行中に別入力で同じkeyを送ると409。後の再送も推論しない。
- X08（commit後）：応答前に137で終了すると、行は`ok`で3件のeventがある。再起動したworkerは推論0回で同じbodyを返し、exportは3件をちょうど1回だけ出す。
- X08（記録前）：
  - 推論後・記録前の終了と予約直後の終了を、2つのworkerで同時に起こす。新しい台帳への同時migrationも、ここで検査される。
  - どちらも成功もeventも残さず、bundleを参照する`reserved`の予約になる。
  - 再起動したworkerは前者を試行2として同じreleaseで完了する。後者は期限切れにすると参照が外れ、再送は409になる。

mutation確認（一時的に実装を壊して戻した）。どれも対応する検査が失敗した。

| 壊した箇所 | 失敗した検査 |
|---|---|
| `ok`の再送を返さない | S2 |
| release照合を外す | S5 |
| 記録の失敗を無視して200を返す | S3 |
| exportの採用を外す | S7 |
| summaryに文字列を写す | S6 |
| 記録を応答の後に遅らせる | S1 |
| `failed`をpinから外す | S5のpin |
| 実行中判定を常に偽にする | X07（200以外が出た） |
| COMMIT失敗のrollbackを外す | S3の4 |

## 限界

- fsync自体は打ち切れない。`record_timeout_s`はlock・busy・文の実行を区切るが、遅いdiskのfsyncは区切らない。
- 逆向きの不一致はあり得る。COMMITが成功したのに誤りとして返る稀なI/O誤りでは、503の後にDBが`ok`を持つ。このときも再送は保存した予測を返すので、未記録の200は生じない。
- timeoutは計算を止めない（ADR-0023）。lease切れの後に他プロセスが同じkeyを引き継ぐと、止まらない古い計算と並んで走り得る。記録できるのは1試行だけ（試行idのCAS）。待っている重複要求は推論slotを1つ占める。
- 放棄された試行（crash）にはeventを作らない。clientは接続断を見ており、誤り率にはS04の監視で別に数える。
- 冪等keyは台帳全体で一意で、case・releaseごとの名前空間を持たない。keyはそのまま保存・exportされるので、clientは推測できないrandom tokenを使う必要がある。
- 同一性はcanonical JSONで決めるので、`1`と`1.0`は別の入力として409になる。
- `input_ref.digest`は、推測できる低エントロピーの入力（短い定型SMS等）なら当てて確かめられる。payloadの保存（再生成可能な入力7日、アクセス制限付き）は未実装なので、uriは参照先を持たない名前である。
- 数値fieldは丸めた値が残る。数値でも秘匿すべき項目（口座番号等）を持つケースでは、入力契約側でsummaryから除くallowlistが必要（未実装）。
- 保存期限（eventと応答bodyの30日）と削除の追跡は未実装（Q02）。
  - `prediction_events`はUPDATEだけを禁止し、DELETEは残す。
  - `expire_stale`を定期的に呼ぶ主体（S04のsupervisorかGC）はまだない。
- S05では、routerが未完了keyの再送を予約したreleaseのslotへ送る必要がある（今は`release_mismatch`で拒否するだけ）。
- 単一ホストのSQLiteでの「at-least-onceの再送を1つの論理結果へ収束」であり、分散のexactly-onceではない（ADR-0009）。
- 共有の`control/db.py`の`migrate`は、適用済みversionをIMMEDIATE transactionの前に読む。そのため2プロセスが新しい台帳を同時にmigrateすると、遅い方が同じmigrationを再適用して失敗する（"table jobs already exists"）。X08の2 worker同時起動で再現した。
  - `records.migrate_control`は再読込して再試行することでこれを回避している。
  - 正しい修正はtransaction内での再確認で、主セッションへ依頼した。

## 再現

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_prediction_records.py tests/scenarios/test_x07_x08_prediction_retry.py
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_serving.py tests/integration/test_serving_anomaly.py
uv run --frozen mypy src/mlops_factory/serving
uv run --frozen ruff check src/mlops_factory/serving tests/integration/test_prediction_records.py tests/scenarios/test_x07_x08_prediction_retry.py
```

## 統合時の追加（2026-11-15）

独立reviewの再現（`scratchpad/s02/probe_s02.py`）で見つかった3件を直し、それぞれに回帰検査を加えた。核となる不変条件（未記録の200がない、二重推論・二重eventがない、予約したreleaseで再開する）は保たれていた。

1. **storeのreleaseと実際に答えるモデルを照合していなかった**（MEDIUM）。
   - 現象：C1に結び付いたstoreをC2のpredictorで提供すると、200のbodyはC2なのに、eventはC1のcandidate・releaseで記録された（誤帰属）。worker.pyは同じ`info`から両方を作るので今は起きないが、S05のrelease切替で起き得る。
   - 修正：
     - `PredictionStore.bind(info)`は、candidate・case・model id・数値versionのどれかが違えば`ReleaseMismatch`（ValueError）で拒否する。`create_app`が構築時に呼び、`serve`経由では起動拒否（64）になる。
     - appは要求ごとに`predictor.info`を1回だけ読み、それを`reserve(served=)`・応答body・`InferenceOutcome`に使う。
     - `reserve`は答えるモデルがreleaseでなければ、何も書かずに503 `record_unavailable`を返す。
     - `record`は、outcomeのcandidate・versionがreleaseと違えば成功として記録せず503にする。予約は`reserved`のまま残り、正しいworkerが再開できる。
   - 回帰：`test_store_refuses_a_model_that_is_not_its_release`。
     - 構築時の拒否（別candidate・別version）。
     - 稼働中のappでpredictorを差し替えると、503で推論0回・行なし。
     - 別モデルのoutcomeは`RecordUnavailable`で、行は`reserved`のまま、eventなし。台帳にC2が一切現れない。
2. **起動時の検査が空の出力でeventを作っていた**（LOW）。
   - 現象：出力keyを検査しないので、出力に`Score`を持つpredictorがreadyになり、その後の全要求が503 `record_unavailable`になった。
   - 修正：
     - `PredictionStore.check_outputs`は、出力がeventの`output: dict[Identifier, Any]`になれなければValueErrorとする。契約と同じpydantic型で検査する。
     - warm-upでは、`warmup()`が呼ぶ`self.predict`の戻り値を捕らえて検査する（`_capturing_warmup`）。固定interfaceの`warmup()`は何も返さないので、warm-up中だけinstanceの`predict`を包み、終われば外す。readyになる前なので要求は走らない。
     - 検査に通らなければwarm-up失敗としてreadyにならず、`on_fatal`→workerは`EXIT_WARMUP`（70）で終了する。
     - warm-upが`predict`を呼ばない場合は警告だけを出し、要求ごとの検査に任せる。
     - 要求ごとにも、ticketの確定前に検査する。違反は500 `invalid_prediction`（503ではない）で予測を返さず、予約に`failed/invalid_prediction`として記録する。
   - 回帰：`test_unrecordable_output_keeps_the_worker_unready`。
     - warm-upありでは一度もreadyにならず、`on_fatal`が1回呼ばれ、予測は`not_ready`。warm-up後にinstance属性が残らない。
     - warm-upなしでは要求ごとに500で、`failed`が記録される。
     - 正しい出力のpredictorは検査を通ってreadyになる。
3. **summaryのkeyがclientのrecordから来ていた**（PLAUSIBLE）。
   - 現象：余分なfieldを受理する寛容なpredictorでは、clientが選んだkey名とその数値がsummaryへ入り得た。
   - 修正：`ReleaseRef.summary_fields`（releaseの入力schemaが数値と宣言したfield）だけを要約する。
     - workerは検証済みbundleの`schema/input.json`から`bundle_summary_fields`で取り出す。使われている2形式、`fields`/`columns`の`{name, dtype}`の数値dtypeを読む。読めなければ要約しない。
     - 値は有限の数値だけ（真偽値は除く）を有効数字6桁で残す。最大32件。
     - 文字列・配列の長さを残す規則はやめた。宣言されていても文字列・配列・真偽値は何も残さない。
     - anomalyでは5つの数値列が対象で、`Type`は含まない。
   - 回帰：
     - `test_summary_uses_only_declared_fields_with_a_permissive_predictor`。宣言外のkey（marker入り）・口座番号様の数値・文字列はeventに現れない。anomalyとtoyのschemaから宣言fieldを取り出せ、壊れた・無いschemaは空になる。
     - S6の期待値も、宣言fieldだけに改めた。

mutation確認（一時的に壊して戻した）。どれも新しい回帰検査が失敗した。

| 壊した箇所 | 失敗した検査 |
|---|---|
| `create_app`での`bind`を外す | 1 |
| `reserve`の照合を外す | 1 |
| `record`の照合を外す | 1 |
| warm-upの捕捉を空にする | 2 |
| 要求ごとの出力検査を外す | 2 |
| summaryにrecordのkeyを加える | 3 |

限界の追加：

- 出力の捕捉は、predictorが`warmup()`の中で`self.predict`を呼ぶことに依存する（ToyPredictorとanomalyは呼ぶ）。呼ばないpredictor、またはinstance属性を受け付けないpredictorでは、要求ごとの検査（500）だけになる。
- 宣言fieldの読み取りは、今の2つのschema形式に限る。新しいケースのschema形式は、ここへ追加するまで要約されない（安全側）。

## 追補（2026-11-15、S07・ADR-0047）

- 限界に挙げていた「`input_ref.digest`は推測できる」を解消した。要求・record単位の入力digestは、operator領域の鍵によるHMAC-SHA256になった。
- 冪等keyが別の鍵（または鍵付き以前）の記録に当たると、409 `idempotency_key_digest_changed`を返す。
- 制御DBのWALへの切替は、`control.db.connect`で短く再試行する。新しいDBを2つのprocessが同時に開くと、片方が即座に`database is locked`になるためである（X08の間欠的な失敗の原因）。
