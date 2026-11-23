# ADR-0028: バッチ推論のjob key・chunk checkpoint・再開と原子的な公開

- 状態：採用（2026-11-15、S03）
- 実装：`src/mlops_factory/batch/{job,run,cli}.py`、`src/mlops_factory/control/migrations/0007_batch_jobs.sql`
- 検査：`tests/integration/test_batch.py`（S03-S1・S2・S3・S5、追加1件、レビュー修正の回帰7件）、`tests/scenarios/test_x09_batch_resume.py`（X09、S03-S4）
- 共有interface：`src/mlops_factory/interfaces/batch.py`（`BatchRequest`・`BatchResult`・`BATCH_RUNNER`）を変更せずに実装した。S04（supervisor）とO02（drift）は`resolve_runner()`で呼ぶ（ADR-0014）
- 前提：検証済み束からのPredictor（S01、ADR-0023）、推論記録とrelease参照（S02、ADR-0025）、制御台帳とcrash point（W01/W04、ADR-0009）、canonical JSON（ADR-0004）、deployment契約の`batch_max_failed_row_rate`（C02）

## 背景

設計（docs/design/07-serving.md）は、バッチが入力snapshot・candidate・設定からjob keyを作り、chunkごとのcheckpointと行IDを持ち、出力を一時領域へ書いて検査済みmanifestの原子的確定で公開し、再開時に行を重複させず、失敗行とcoverageを明示することを求める。オンラインとバッチは同じPredictorを共有し、同一入力の一致を検査する。失敗行の許容率はケースのdeployment契約（anomalyは`0.0`）で決まる。生の入力値（SMS本文など）をツール出力・記録に載せない（10-security.md）。

## 決定

### 入力とjob key（`batch/job.py`）

- 入力はParquetで、一意・非空・非nullの文字列`row_id`とケースの入力列を持つ。1行以上、列名の重複なし。違反は`BatchRequestError`で、jobを作らない。誤り文は件数だけを示し、row idの値を出さない。
- ファイルは1回だけ読み、そのbyte列のdigestを入力digestにして同じbyte列を解析する（読取り中の差替えでdigestと内容がずれない）。
- job key = `bj-` + 次のcanonical JSONのSHA-256：
  - 入力digest、candidate digest、`release_id`、`chunk_rows`
  - Predictorの同定（model id、数値version、入力/出力schema digest、前処理版）
  - 束のobject digest
  - deployment契約のdigestと`batch_max_failed_row_rate`
  - 行を採点・符号化するコードのdigest（`run.code_digest`）：batch packageの全module、`LOADERS[case]`が指すpackageの全module（anomalyならPredictorと特徴量の符号化）、Predictorのclassのmodule、変換表（`OUTPUT_KINDS`・`ARROW_TYPES`・`ERROR_CODES`）。pathではなくファイル内容をhashする。
- 同じ要求は常に同じjobになる（パスが違っても内容が同じなら同じkey）。入力・モデル・release・chunk分割・許容率・採点コードのどれかが変われば別のjobになる。別のコードで採点されたchunkを再利用することはない。
- 許容率をkeyに含めたのは、jobの最終判定がそれに依存するため。契約の新版で判定を変えるときは新しいjobになり、既存jobの証拠を書き換えない。
- 行はファイル順のまま、chunk `i`は行`[i*chunk_rows, (i+1)*chunk_rows)`。各chunkの行ID列のdigestを台帳に記録する。

### 台帳（migration 0007、`BatchStore`）

- `.factory/control.sqlite`に3つの表を置く。
  - `batch_jobs`：keyごとに1行。
  - `batch_chunks`：chunkごとに1行。jobと同じtransactionで作る。
  - `batch_events`：経過の追記専用表（UPDATE/DELETE禁止trigger）。
- 書込みはすべて短いIMMEDIATE transactionで行う。
- jobの状態：
  - `running`は1プロセスが所有する（token・pid・プロセス開始時刻・lease 600秒）。leaseはchunkの開始とcommitで延長する。
  - 終状態は`completed`・`tolerance_exceeded`・`cancelled`。`failed`は再開できる。
  - 所有者が死んだ`running`、leaseが切れた`running`、`failed`は、同じ要求の次の実行が引き継ぐ（attempt+1、`resumed=True`）。
  - 生きた所有者がlease内で実行中なら`BatchInProgress`（CLIは75）で拒否し、同じjobを二重に動かさない。
  - 取消を受け付けた（`cancel_requested`）jobは必ず`cancelled`で終わる。所有者は次のchunkの前に止まる。最後のchunkの後でも、`finish`が完了（または許容率超過・失敗）を記録するのと同じtransactionでflagを確かめ、`cancelled`を記録する。flag付きのjobを引き継いだ実行は、claimの時点で`cancelled`にする。
- chunkの状態：
  - `pending`：出力なし。
  - `written`：chunkのParquetを一時名に書き、fsyncしてrenameし、directoryもfsyncし、ファイル名とdigestを記録した。
  - `committed`：ファイルを読み直し、記録したdigestと一致した。
- chunkとjobの更新は、所有token＋`running`を条件にする。引き継がれた古いrunnerは何もcommitできない（`LostOwnership`）。
- chunkファイル名はattemptごとのtagを含み、台帳が指すファイルだけがそのchunkの出力になる。古い所有者が後から書いたファイルは採用されない。
- 台帳に置くのは、digest・件数・失敗行のrow idと誤りcodeだけ。入力値は置かない。

### 実行と再開（`batch/run.py`）

1. 要求を検査し、入力を読む。candidateは`serving.loader.load_predictor`で束を検証してPredictorを作り、warm-upする（オンラインと同じ`Predictor.predict`、再fitなし）。許容率はケースの`contracts/cases/<case>/deployment.yaml`から読む。
2. jobをclaimする（作成、終状態ならそのまま返す、または引継ぎ）。
3. 再開時の照合（所有者だけが行う）：
   - 一時ファイルと、台帳が指さないファイルを消す。
   - `written`のchunkは捨てて`pending`へ戻す。
   - `committed`のchunkは、ファイルが記録digestと一致する場合だけ再利用する。欠損・不一致は`pending`へ戻し、eventに理由を残す。
   - 以前のattemptのstaging directoryを消す（台帳が決定していない一時物）。
   - このjob（終わっていない）の公開directoryや却下directoryがあれば`.factory/quarantine/batch/`へ移す（完了したjobだけが公開されるので、それは完了物ではない）。
4. 未commitのchunkを順に処理する：
   - 行をrecord（`to_pylist`、`row_id`を除く）にし、`info.max_batch`ごとの部分batchで`predict`する。
   - `InvalidInput`でindexの付いたrecordは採点しない。失敗行としてrow id、入力schemaが宣言するfield（それ以外は`*`）、誤りcodeを残す（`unexpected_field`・`missing_field`・`missing_value`・`not_finite_number`・`unknown_category`・`not_an_object`・`wrong_type`・`invalid_input`）。残りをもう一度predictする。
   - 誤りcode `not_finite_number`は、recordの値の型で補正する。数値でない値（文字列・真偽値など）は`wrong_type`、値がない場合は`missing_value`にする。predictorの文面ではこれらを区別できない。
   - indexのない`InvalidInput`、その他の例外、不正な出力はjobを`failed`にする。不正な出力は、件数違い、宣言と違うfieldの集合（どの部分batchでも）、宣言と違う型の値。記録はcode（`invalid_prediction:<field>`など）とクラス名だけで、predictorの誤り文は残さない。
   - 出力の列と型は束の`schema/output.json`の宣言（float/int/bool/string）だけで決める（`output_spec`）。次の場合は`PredictorLoadError`（CLIは65）でjobを作らない。型は推定しない。
     - ファイルがない、読めない、fieldがない、fieldが重複する、`row_id`を使う
     - 宣言されたdtypeが変換なしで保存できない（listなど）
   - 値は変換しない（`_strict`）。floatの列はPythonのfloat（有限）、intの列はint（bool以外、int64の範囲）、boolの列はbool、stringの列はstrだけを受ける。numpyのscalarはオンラインと同じく`.item()`で外す。`None`はnullのまま保存する。bool→数値、float→int（2.0を含む）、int→floatの変換をしないので、オンラインのJSONと値・型が食い違うことはない。
5. 全chunkがcommitされた後の判定：
   - 失敗行数/行数が`batch_max_failed_row_rate`を超えると`tolerance_exceeded`（`Fraction`で厳密に比較し、ちょうど等しい場合は超過ではない）。失敗行manifestだけを`.factory/reports/batch-rejected/.staging-<job_key>-<tag>/`に書き、台帳の決定の後で`.factory/reports/batch-rejected/<job_key>/failed_rows.json`に書き、出力も最終manifestも公開しない。
   - 超えなければ、staging directory（`.factory/reports/batch/.staging-<job_key>-<tag>/`）に次の3つを書いてfsyncする。
     - `output.parquet`：commit済みchunkを台帳順に連結したもの。読む前に各chunkのdigestを再確認する。
     - `failed_rows.json`
     - `manifest.json`
   - その後、1つの台帳transaction（`finish`）が終状態を決める。取消を受け付けていれば`cancelled`、そうでなければstagingしたファイルのdigestを付けて`completed`（または`tolerance_exceeded`）にする。
   - commitの後にだけ、`settle`がstaging directoryを1回のrenameで`.factory/reports/batch/<job_key>/`（または`batch-rejected/<job_key>/`）へ移す。
- **不変条件**：`reports/batch/<job_key>/`が存在するのは、台帳の状態が`completed`のjobだけ。
  - このdirectoryを作るのは`settle`だけで、台帳の書込みlockの下で、completedのjobについて、manifest・出力・失敗行のdigestが台帳と一致するstagingからだけ作る。
  - `settle`は、completedでないjobの公開directoryをquarantineへ移す（証拠として残し、消さない）。
  - `settle`は次のときに走る：毎回の実行の終わり、再開した実行の始め、`run_batch`（終状態のjob）、`cancel_batch`、`describe_job`。そのため次の2つが後で処理される。
    - commitとrenameの間で終了した場合のrename
    - 終状態のjobに残ったcheckpoint・staging（冪等に消す）
  - `finish`が失敗した場合（例：SQLITE_BUSY）は、何もrenameされず`failed`（または取消済みなら`cancelled`）になり、完了らしいものは残らない。
- 完了済みjobの再実行は、`verify_published`で照合してから同じ結果を返す。公開後に改変されていれば`BatchIntegrityError`とし、黙って作り直さない。
- `verify_published(paths, job)`は「このjobは完了し、公開ファイルは無傷」を判定する正本の検査である（O02が使う）。
  - jobを台帳から読み直し、`completed`で同じmanifest digestであることを要求する。
  - `reports/batch/<key>/`のmanifest digestを確かめる。manifestと台帳（key・状態・candidate・入力digest・行数・失敗行数・出力digest）が一致し、出力と失敗行のdigestがmanifestと一致することを確かめる。
  - 完了していないjob、quarantineへ移された・欠けた・変わったdirectoryは`BatchIntegrityError`で拒否する。
- 最終manifest（`factory.batch.manifest/v1`、canonical JSON）の内容：
  - job key、ケース、candidate、`release_id`
  - model id・数値version、`model`（name・version・artifact digest＝束のobject digest。オンラインのPredictionEventの`model`と同じ形）、束
  - 前処理版、入力/出力schema digest
  - 入力digest、行ID列digest
  - 行数・採点行数・失敗行数・失敗率、許容率と契約digest
  - 出力digest・列、失敗行manifestのdigest、chunk digest列、`code_digest`、attempt数、作成時刻
- `release_id`は要求の値をそのまま記録する。`None`はcandidateだけに帰属するjobを表す（S05がreleaseを持つまで、オンラインworkerの単一releaseは`rel-<candidate hex>`）。
- crash point（`FACTORY_CRASH_AT`、`os._exit(137)`）：
  - `batch_mid_chunk`：chunkファイルの半分をfsyncした後
  - `batch_before_commit`：`written`の後
  - `batch_after_commit`
  - `batch_before_publish`：すべてstaging済みで、台帳はまだ決定していない
  - `batch_after_publish`：台帳が`completed`（または`tolerance_exceeded`）を記録した後、stagingを移す前
- 例外の扱い：
  - claim後の例外はjobを`failed`にして返す（再開可能、`last_error`にcode）。
  - SIGINTは`failed`（`interrupted`）にしてから再送出する。
  - 不正な要求は`BatchRequestError`、束の拒否は`PredictorLoadError`のまま送出する。
- `cancel_batch`の戻り値：
  - `"cancelled"`：所有者のいない未完了jobは直ちに取り消す（取消済みのjobも同じ）。
  - `"cancel_requested"`：生きた所有者が実行中。jobは必ず`cancelled`で終わり、何も公開しない（上記の台帳の規則）。
  - `"completed"`・`"tolerance_exceeded"`：遅すぎた。jobは変わらない（CLIは「too late」で終了コード1）。
  - `None`：jobがない。
  - どの場合もjobのファイルを`settle`する。

### CLI（`batch/cli.py`）

- `factory batch run --case anomaly --candidate <digest> --input <parquet> [--release-id] [--chunk-rows]`（`python -m mlops_factory.batch.cli`でも起動できる）、`factory batch status <job_key>`、`factory batch cancel <job_key>`。
- `run`は結果のJSON（job key・状態・行数・失敗行数・resumed・project相対のmanifest path）を出力する。
- 終了コード：
  - 0：完了
  - 1：失敗（同じコマンドで再開できる）、または公開物の改変
  - 3：project境界の誤り
  - 4：許容率超過
  - 5：取消
  - 64：不正な要求
  - 65：candidateの拒否
  - 75：他プロセスが実行中
- `cli/main.py`への登録は主セッションが行う（共有ファイル）：`from mlops_factory.batch.cli import batch_app`と`app.add_typer(batch_app, name="batch")`。

## 検討した代替案

- **chunkを`pending → committed`の2状態にする**：rename済みファイルのdigestを記録した時点と、読み直して一致を確かめた時点を区別できない。`written`を挟み、再開時には未確認のものを捨てることにした（再計算は決定的で安い）。
- **未commitのchunkを再開時に検査して採用する**：一時名からrenameまでは完全でも、記録とファイルの対応が未確認のまま採用することになる。committedだけを再利用する単純な規則にした。
- **出力をファイル単位でrenameして公開する**：出力とmanifestの2ファイルは同時にrenameできず、片方だけの状態が「完了らしく」見える。staging directoryの1回のrenameにした。
- **renameしてから台帳を`completed`にし、再開時に公開directoryを採用する**（当初の実装）：renameとcommitの間に、完了していないjobの完了らしいdirectoryが存在する。`finish`の失敗や、その間の取消で、それが残り続けた（レビュー指摘1）。台帳の決定を先にし、renameはcommitの後に`settle`だけが行う順序に改めた。
- **出力の型を最初の行から推定する**：最初の行にないfieldが落ちる。また、宣言された型へのArrowの変換は1.5→1、True→1.0のように値を変える（レビュー指摘2・5）。宣言を必須にし、値は変換しない。
- **失敗行をoutputに`status`列として含める**：完了出力を読む側が失敗行を予測と誤用し得る。失敗行は別manifestにし、row idと誤りcodeだけを残す。
- **許容率をjob keyに含めず判定だけ変える**：同じkeyの終状態が契約の変更で変わり、証拠を遡及的に書き換えることになる。契約digestと許容率をkeyに含めた。
- **最初の失敗行で打ち切る**（許容率0のとき）：coverage（どの行が何の理由で失敗したか）を示せない。全行を処理してから判定する。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_batch.py tests/scenarios/test_x09_batch_resume.py -n 4`。一時project（合成fixtureで学習したanomalyのiforest/baseline候補）を使い、構造の検査だけを行う。性能の証拠ではない。学習済みprojectはsessionで1つ作り、xdist workerで共有する。各testはそれをcopyする。

- S1 `test_job_key_and_chunk_state`：
  - 120行・25行chunkで5 chunk（first_row・件数・行ID digest・committed・attempts 1）、出力の行IDが入力順。
  - 同じ内容の別pathの入力を`resolve_runner()`で再実行すると同じkey・再計算なし・jobは1つ。
  - chunk_rows・release・candidate・入力内容の変更はそれぞれ別のjob。
  - 重複・null・非文字列・空の行ID、行ID列なし、0行、chunk_rows 0、alias、Identifierでないrelease idはjobを作らずに拒否する。
- S2 `test_only_complete_outputs_are_published`（BatchToy、実プロセスのlauncher）：
  - `batch_before_publish`で終了させると、公開directory・完了manifestがなく、stagingだけが残り、`verify_published`は拒否する。再実行で`resumed`・attempt 2・chunkの再利用・3ファイルだけの公開・digest一致・checkpoint削除を確かめる。
  - `batch_after_publish`で終了させると、台帳は`completed`で、公開directoryはまだない。遅すぎた取消は`"completed"`を返し、そこで`settle`がstagingと同じbyteのmanifestを移す。再実行は同じ結果を返す。
  - 許容率超過のjobは`reports/batch/`に何も出さない。
  - 公開後に出力を1bit改変すると、再実行も`verify_published`も`BatchIntegrityError`になる。
- S3 `test_failed_rows_manifest_and_tolerance`：
  - 未知のType・NaN・null（missing value）の3行を入れる。anomaly契約（0.0）では`tolerance_exceeded`になり、失敗行manifestが3件を入力順に、row idとfield・codeだけで示す。
  - 契約の新版0.02は超過、0.025（=3/120）は完了で、keyはすべて異なる。
  - 完了時は117行が採点され、失敗行は出力に含まれない。
  - 入力の目印文字列はmanifest・台帳のどこにもない。
- S4（X09）`test_resume_after_crash_mid_chunk_and_after_commit`：実プロセスを次の順に終了させ、最後に同じ要求で再開する。
  1. chunk 0のcommit直後：chunk 0だけcommitted、何も公開されない。
  2. chunk 1の書込み途中：chunk 0のファイルはinode・mtimeとも不変で、読めない半端な一時ファイルが残る。
  3. chunk 1の`written`後・commit前。
  4. 再開：chunk 1は捨てて作り直す（attempts 3、`chunk_discarded`）。他は1回ずつで、commitは各chunk 1回。
  - 中断なしで同じ要求を別copyで実行した結果と比べて、job keyが同じ、出力Parquetがbyte単位で同じ、chunk digestと失敗行が同じ。
  - 採点行118は重複なし・欠落なし・入力順で、失敗行2との和集合が入力の全行ID、交わりは空。
- S5 `test_online_and_batch_outputs_match`：
  - 実workerにdevの120件を1要求で送る。同じrecordをバッチ（32行chunk、オンラインのrelease idを指定）で処理すると、全recordの予測値が一致する（float比較）。
  - candidate・数値version・model id・前処理版・入出力schemaが`/readyz`と、release id・`model`（artifact digest）・束が推論記録（`prediction_requests`/PredictionEvent）と一致する。
  - workerが422で拒否するrecord（未知Type）は、バッチでは同じfield `Type`の失敗行（`unknown_category`）になる。目印文字列はworker logにも失敗行manifestにもない。
- 追加 `test_running_job_is_not_run_twice_and_cancel_publishes_nothing`（BatchToy）：同じプロセスがlease内で所有するjobの実行を`BatchInProgress`で拒否する。所有者が`failed`を記録しようとしても、受け付けた取消が勝って`cancelled`になる。取消要求で所有者は次のchunkに進まない。取消済みjobの再実行は`cancelled`を返し、何も公開しない。

## 限界

- 入力は全体をメモリに読む（digestと解析のため）。liteのRAMに収まる大きさを前提とし、巨大な入力の分割読みは未実装。
- `native`では同一OSユーザーが台帳・checkpoint・公開物を書き換えられる。digestの照合で検出できるのは、記録と合わない変更だけ。checkpointの不一致は再計算で直し（出力は決定的）、公開物の不一致はエラーにする。
- 一致の検査はanomaly（スカラー出力）で行った。list型などスカラーでない出力を宣言する束（推薦など）は、`output_spec`が拒否する（未対応）。入力の日時などJSONにない型は、オンラインでは文字列、バッチではParquetの型になる。
- 生きたままleaseを過ぎた古い所有者が、取消・引継ぎの後にchunkファイルを書くことがある。そのファイルは採用されず、次の`settle`（再実行・status）で消える。
- `settle`は`describe_job`（status）でも台帳の書込みlockを取り、ファイルを移す・消す。statusは読取り専用ではない。
- `code_digest`はpackage単位のファイル内容で、import先の別package（numpy・sklearn・`interfaces`など）は含まない。依存の版は`uv.lock`と候補の環境記録に任せる。
- leaseは600秒固定。生きたままchunk処理が600秒を超えると、他の実行に引き継がれ得る。古い実行はcommitできず停止するが、計算は無駄になる。
- 推論記録（PredictionEvent）はバッチでは作らない。バッチの記録は台帳のjob/chunkと最終manifestで、オンラインの監視（O02）とは別系統である。
- `make demo`での起動・停止との結合（S04）、releaseの解決（S05）は未実装。`release_id`は呼出し側が与える。

## レビュー修正（2026-11-15）

S03レビューの指摘への対応。回帰testは`tests/integration/test_batch.py`にあり、BatchToy（ToyPredictorのtest double、モデルなし）と`run.load_predictor`の差替えを使う。crashはlauncherの実プロセスで行う。

1. **未完了jobの完了らしい公開**（高）：上記の順序（stage→台帳の決定→`settle`がrename）と不変条件にした。取消・`finish`の失敗・crashのどこでも、`completed`でないjobに`reports/batch/<key>/`は残らない。外から置かれたものはquarantineへ移す。
   - 回帰：`test_published_dir_exists_only_for_completed_jobs`、`test_only_complete_outputs_are_published`
2. **宣言型への暗黙の変換**（中）：`_strict`で型の一致を要求し、違えばjobを`failed`（`invalid_prediction:<field>`）にする。行単位の失敗にしなかったのは、predictorの契約違反をデータの失敗として許容率に数えないため。
   - 回帰：`test_output_values_are_never_coerced`
3. **受け付けた取消の無視**（中）：`finish`とclaimでflagを確かめるようにした。戻り値`"cancel_requested"`は`cancelled`で終わることを保証し、遅すぎた取消は`"completed"`を返す。
   - 回帰：`test_accepted_cancel_always_ends_cancelled`。次の3つを確かめる。
     - 最後のchunkの採点中の取消
     - 許容率超過になるjobの取消
     - 生きた所有者が取消を受け付けた後に`batch_before_publish`で終了した場合
4. **採点コードの記録**（低）：`code_digest`をjob keyとmanifest・失敗行manifestに入れた。
   - 回帰：`test_code_digest_names_the_scoring_code`。v1で途中終了したjobはv2では再利用されず、新しいjobになる。
5. **出力schemaの推定**（低）：宣言を必須にした（`PredictorLoadError`）。すべての出力（部分batchをまたいでも）で宣言と同じfield集合を要求する。
   - 回帰：`test_output_schema_is_required_and_fields_are_consistent`
6. **残るcheckpoint**（低）：終状態のjobの`settle`がcheckpoint・stagingを冪等に消す（再実行・status・取消）。
   - 回帰：`test_leftover_checkpoints_of_final_jobs_are_removed`。完了と許容率超過の両方で、`batch_after_publish`で終了させて確かめる。
7. **誤りcode**（低）：`not_finite_number`を値の型で`wrong_type`・`missing_value`に補正した。
   - 回帰：`test_wrong_type_errors_are_reported_as_wrong_type`

公開interfaceへの影響：
- `read_manifest(path)`・`verify_published(paths, job)`・`describe_job(paths, job_key)`の名前と引数は変えていない。`BatchManifest`には`code_digest`を追加しただけで、既存のfieldは変えていない。
- `verify_published`は台帳を読み直し、completedでないjobやquarantine済みのjobを拒否する。
- `describe_job`には`code_digest`・`cancel_requested`・`published`を追加した。
- `cancel_batch`は生きた所有者の場合に`"cancel_requested"`（以前は`"running"`）を返す。
- `plan_job`は`code_digest`引数を必須にした。
- crash point `batch_after_publish`は「rename後・台帳更新前」から「台帳の決定後・rename前」に意味が変わった。
- migration 0007は変更していない。

## 再現

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_batch.py tests/scenarios/test_x09_batch_resume.py -n 4
uv run --frozen mypy src/mlops_factory/batch
uv run --frozen ruff check src/mlops_factory/batch tests/integration/test_batch.py tests/scenarios/test_x09_batch_resume.py
```

## 追補（2026-11-15、U04・ADR-0038）：一覧型の出力

- U04で、出力dtypeに`list[str]`・`list[float]`を加えた（Arrowの`list<string>`・`list<double>`）。
- 一覧の値はPythonのlistでなければならない。listの水準ではarrayを展開しない（0次元のobject arrayに包んだlistも拒否する）。
- 各要素は、宣言した要素型と完全に一致しなければならない。要素のNoneは認めない。一覧全体がNoneなら、scalarのnullと同じくnullとして保存する。
- batchは型だけを検査する。一覧の制約（item重複なし、itemとscoreの長さの一致、scoreの非増加、fallbackの値）は、Predictor自身（`check_ranking`）と信頼側の評価器（G04）が検査する。
- 型の表（`OUTPUT_KINDS`・`ARROW_TYPES`）はjob keyのcode digestに入るため、この変更で全batch jobのkeyが変わった。既存の証拠は書き換えない。
