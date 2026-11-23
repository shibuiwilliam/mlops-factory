# ADR-0023: 共通Predictorのロードとオンライン推論worker

- 状態：採用（2026-11-15、S01）
- 実装：`src/mlops_factory/serving/{loader,app,worker}.py`
- 検査：`tests/integration/test_serving.py`（S01-S1〜S6、および推論記録の継ぎ目と出力検査）。S01-S7（anomaly候補のHTTP提供、`tests/integration/test_serving_anomaly.py`）はU01の統合後にオーケストレータが追加する
- 共有interface：`src/mlops_factory/interfaces/predictor.py`（`Predictor`・`PredictorInfo`・`InvalidInput`・`PredictorLoadError`・`resolve_loader`・`LOADERS`・`ToyPredictor`。変更していない。ADR-0014）
- 前提：候補束とその検証（R02、ADR-0016）、object store（ADR-0013）、canonical JSON（ADR-0004）

## 背景

固定済みの候補（R02）をHTTPで提供する最小の縦断経路が必要である。設計（docs/design/07-serving.md）は、起動前のdigest検査、`/livez`とwarm-up後の`/readyz`、loopback限定、衝突時に他プロセスを止めずに失敗すること、開発用auto-reloadを使わないこと、オンラインとバッチが同じPredictorを使うことを求める。S01はU01（anomalyのケースアダプタ）とpipelinedで並行開発したので、`ToyPredictor`と固定interfaceで開発し、`mlops_factory.cases.*`をimportしない。

## 決定

### loader（`serving/loader.py`）

`load_predictor(paths, digest, warmup=True)`は次の順で進み、どこで失敗しても`PredictorLoadError`になる（workerは起動しない）。

1. 候補はdigest（`sha256:<64 hex>`）でだけ受ける。alias・path・model URIは解決しない。
2. R02の`require_intact`で束を再hashする：候補文書の自己検証、全memberのdigest、余分なfileがないこと、loader別のfile検査（pickle禁止、skopsの型allowlist）。digest違い・artifact欠損・pickleの混入・候補文書の改変はすべて拒否。`verify_candidate`の外で起きた例外（壊れた`OBJECT_MANIFEST.json`等）も拒否に変換する。
3. loaderは`interfaces.predictor.LOADERS[manifest.case]`だけから解決する。CLIの引数・環境変数からmodule pathを受けない。import失敗・未登録caseも拒否。
4. 戻り値は`Predictor`を満たし、`info`が固定候補とちょうど一致しなければならない：candidate digest、case、model_id、数値のregistry version（`manifest.run.mlflow_model_version`）、input/output schemaのdigest（`manifest.input_schema`/`output_schema`）。不一致は「signature mismatch」として列挙して拒否する。数値versionを持たない候補は提供しない（後続のrelease・推論記録がversionを固定するため）。
5. `warmup()`を1回実行する（既定）。オンラインworkerは`warmup=False`でロードし、warm-upをサーバ起動後に背景で行う（下記）。

warm-upの失敗は例外のクラス名だけを報告する。warm-up用の例はbundle内の実レコード（例：SMS本文）であり得るためである。loaderの失敗はartifactに関するメッセージを600字までに切って含める。

### app（`serving/app.py`）

`create_app(predictor, *, timeout_s, max_concurrency, max_body_bytes, warm_up=True, warmup_timeout_s, on_fatal, recorder)`。

- `GET /livez`はプロセスが動いていれば200（warm-up中も）。`GET /readyz`はwarm-up完了までと失敗後は503、完了後は200でcandidate digest・数値model version・schema digest・上限・`in_flight`を返す。
- `POST /v1/predict`（`{"records": [...]}` → `{"candidate", "model_version", "predictions"}`）は次の順に判定し、最初の失敗で応答する。

| 判定 | 応答 |
|---|---|
| warm-up未完了・失敗 | 503 `not_ready`（`Retry-After`） |
| Content-Typeが`application/json`でない | 415 |
| bodyが`max_body_bytes`超（Content-Lengthを読む前に、chunkedは読みながら） | 413 `payload_too_large` |
| UTF-8でない、JSONでない、NaN/Infinity、floatのoverflow（`1e999`）、int64範囲外の整数、重複key | 400 `invalid_json` |
| `{"records": [<object>, ...]}`でない（空、他のtop-level key、objectでないrecord） | 422 `invalid_input` |
| `info.max_batch`を超えるrecord数 | 413 `too_many_records` |
| 実行中の推論が`max_concurrency`件 | 503 `overloaded`（`Retry-After`）。queueに積まない |
| `predict`が`InvalidInput` | 422 `invalid_input`（`errors`を`{index, field, error}`・各200字・最大50件に縮約） |
| `timeout_s`以内に終わらない | 504 `timeout` |
| 出力がrecordごとの有限なJSON objectでない（件数違い、NaN、型） | 500 `invalid_prediction` |
| recorderが記録できない（S02の継ぎ目） | 503 `record_unavailable`、予測は返さない |

- JSONは自前で解析する。Pythonの`json`は既定でNaN/Infinityを受け、`1e999`を`inf`に、巨大な整数をそのままintにするため、`parse_constant`・`parse_float`・`parse_int`・`object_pairs_hook`で拒否する。400（JSONとして受けない）と422（JSONだが入力schemaに合わない）を分ける。
- **推論はevent loopの外**：受け付けた要求ごとにdaemon threadで`predict`（検証・推論・出力検査・JSON化、recorderがあれば記録）を実行し、結果をevent loopへ戻す。`/livez`と`/readyz`は推論中も即答する。
- **並行数の上限は実計算に対して数える**：slotはthreadが本当に終わったときに返す。504の後もtimeoutした計算はslotを占有し続けるので、遅い推論がthreadを際限なく積むことはない。Pythonのthreadは強制終了できないので、timeoutは応答の打切りであり計算の取消ではない。daemon threadなので停止時に終了を妨げない。
- **記録しないもの**：request body、record、predictorのエラー詳細はlogに出さない。logはuvicornのaccess行（method・path・status）、件数、例外クラス名だけ。FastAPI 0.162の組込みtelemetry（OpenTelemetry。body・検証エラーの値・例外メッセージを捕捉し得て、環境変数でOTLP送信を有効化できる）は明示的に全て無効にする。`/docs`・`/openapi.json`は公開しない。
- **ブラウザ経由の誤用**：Hostが`127.0.0.1`/`localhost`以外の要求は400（DNS rebinding）。`application/json`必須なので、CORSを持たないこのAPIへブラウザがcross-originの「simple request」を送れない。推論APIは認証を持たない。運用API（認証・Origin/CSRF）は別のtaskで分離する（07-serving.md）。
- **S02の継ぎ目**：`recorder.record(InferenceOutcome)`は推論後・応答前に推論threadで呼ぶ。`InferenceOutcome`はrequest id、candidate、model version、recordsのcanonical digest、件数、予測、latencyを持ち、生のrecordは持たない。記録が失敗すれば（どの例外でも）503で予測を返さない。推論前の予約（冪等key・入力digest・release/route）と再送時の再生はS02が追加する。

### worker（`serving/worker.py`）

- `python -m mlops_factory.serving.worker --candidate <digest> --port <n> [--timeout-s --max-concurrency --max-body-bytes --warmup-timeout-s]`。project rootは他のコマンドと同じく`FACTORY_PROJECT_ROOT`またはmarker付きpyprojectから解決する。**host optionもloader optionもない**（argparseが拒否する）。
- 起動順：引数 → project root → portが空いていること（接続probeとbind試行。占有者には触れない。wildcard listenerを`SO_REUSEADDR`付きの特定bindで覆い隠さないために接続probeを先に行う） → 束の検証とPredictorの構築 → `127.0.0.1:<port>`にbind・listenしたsocketをUvicornへ渡す（検査と起動の間でportを奪われない） → Uvicorn（1プロセス、`reload=False`、`workers=1`、access log、`proxy_headers=False`、server header無し、接続＋task数の上限`max(64, 8×max_concurrency)`） → 背景warm-up。
- 公開関数`serve(predictor, host, port, ...)`は`127.0.0.1`以外を`NotLoopback`、使用中portを`PortInUse`で、何もbindする前に拒否する。warm-upが失敗すると`on_fatal`でUvicornを止め、`EXIT_WARMUP`を返す（readyにならないまま終了）。
- SIGTERM/SIGINTはUvicornの穏当な停止の後に終了コード0。Uvicornは停止後に受けたsignalを再送出するので、serve中は無害なhandlerを置いてから元に戻す。
- 終了コード：0 正常停止、1 予期しない起動失敗、2 引数誤り（argparse）、3 project境界、64 不正なoption値・非loopback、65 束・loaderの拒否、70 warm-up失敗、75 port使用中。

## 検討した代替案

- **warm-upをlifespan startup内で同期実行**：Uvicornはlifespan startupが終わるまでlistenしないため、warm-up中は接続拒否になり「生きているがreadyでない」を区別できない。Blue-Green（S05）でGreenの状態を見分けるため、背景warm-upを採った。代わりに、warm-up失敗時は短時間livezが200を返した後にnonzeroで終了する。
- **ThreadPoolExecutor／anyioのthread pool**：timeout後も計算は走り続け、poolのqueueに後続が積まれるか、終了時にthreadのjoinを待つ。要求ごとのdaemon threadとslot数で上限を明示した。
- **Uvicornの`limit_concurrency`だけで上限**：接続・task数を数えるため推論数の上限にならず、`/livez`も503になる。推論slotを別に持ち、`limit_concurrency`は過大な接続の歯止めとしてだけ使う。
- **FastAPI/pydanticのbody model**：NaN/Infinityの拒否、Content-Length前の413、422の誤り形式を制御しにくく、FastAPIのvalidation errorは入力値を応答に含める。`Request`から自前で読む。
- **portを検査だけしてUvicornにbindさせる**：検査と起動の間（候補の検証・ロード中）に他プロセスがportを取り得る。検査で早く失敗し、最後に自分でbind・listenしたsocketを渡す。

## 検証

`tests/integration/test_serving.py`（実プロセス、空きport、終了時に必ずterminate）：

- S1：ToyPredictorを実プロセスで提供し、45件（丸めに敏感なfloat、subnormal、1e300、整数の正規化を含む）・1件・64件の予測がローカルの`predict`とJSON表現まで一致し、繰返しで同一。
- S2：warm-up中はlivez 200・readyz 503・predict 503、完了後にだけreadyz 200（candidate・数値version・`warmup_s`）。warm-upが失敗するworkerは一度もreadyにならず`EXIT_WARMUP`で終了する。
- S3：NaN/Infinity/-Infinity/`1e999`/int64超/重複key/途中切れ/非UTF-8/空bodyは400、text/plainは415、Content-Length超過とchunked超過は413（上限ちょうどは200）、65件は413、形・schema違い12種と混在4件は422でindexとfield付き。応答・logに値を含めない。拒否の後も正しく応答する。
- S4：toy候補を一時projectで固定し、無傷の束はLOADERS経由で検証済み束dirを受けてロード・warm-upできることを対照にする。model artifactの1byte改変（本番のworkerを実プロセスで起動し`EXIT_LOAD`、listenしない）、artifactの欠損、pickleの混入、候補文書の改変、未知digest、aliasはloaderを呼ぶ前に拒否。loaderの例外、Predictorでない戻り値、schema digest違い、candidate・version違い、import不能なloader、未登録case、数値versionなしの候補、warm-up失敗も拒否し、portを開かない。
- S5：timeout 0.5秒・推論3秒で504が推論終了前に返り、timeoutした計算がslotを占めている間は503、終了後はslotが戻る。上限2で4件同時に送ると200が2件・503が2件で、503は実行中の推論より先に返る。推論2件が実行中でもlivez/readyzは即答し（すべて推論終了前に完了）、3件目は503。
- S6：listen socketは`127.0.0.1:<port>`だけで子プロセス（reload監視・追加worker）がない。configは`reload=False`・`workers=1`。`0.0.0.0`・`localhost`・`::1`・LANアドレスは拒否、`--host`・`--loader`・`--reload`は存在しない。使用中port（実行中のworker、他プロセスのlistener）は`EXIT_PORT_IN_USE`で拒否し、相手は応答し続ける。foreign Hostは400。SIGTERMで終了コード0、access logに要求行はあるが送った値はない。
- 追加：recorderが成功すれば記録（入力digest、生recordなし）後に200、失敗すれば503で予測なし。NaN・件数違いの出力は500、predictorの例外は500で例外メッセージを返さない。

mutation確認（一時的に実装を壊して戻した）：推論をevent loop上で実行するとS5の2件が失敗、warm-up前にreadyにするとS2が、`parse_constant`を外すとS3が、束の検証を省くとS4が失敗した。

## 限界

- nativeでは同一OSユーザーが検証とロードの間にbundleを差し替え得る（10-security.md）。data lineageは起動時に再hashしない（`data=False`）。
- timeoutは計算を止めない。止まらないpredictor（無限ループ）はslotを永久に占有し、全slotが埋まればworkerは503だけを返す。S04の監視（readyz・in_flight）とプロセス再起動で回復する。
- 推論APIに認証はない。loopbackは認証の代替ではないので、運用APIと同じportに載せない。
- 記録・冪等性はS02で実装した（[ADR-0025](0025-prediction-records.md)）。S03のバッチとの一致、S04のsupervisor、S05のBlue-Green／drainは未実装。Uvicornの`timeout_graceful_shutdown`は`ceil(timeout_s)+1`秒で、S05のdrain要件で見直す。
- U01のanomaly Predictorが`info`をmanifestと一致させること（上記4.）を前提とする。S01-S7で確認する。

## 再現

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_serving.py -n 4
uv run --frozen mypy src/mlops_factory/serving
uv run --frozen ruff check src/mlops_factory/serving tests/integration/test_serving.py
```

## 統合時の追加（2026-11-15）

レビューの再現（実worker＋lone surrogateのkey、timeout＋recorder）で見つかった2件を直し、回帰検査を加えた。

1. **要求の内容がserver logに出た**（MEDIUM）。strictなparserが`\ud800`のようなlone surrogateのescapeを受け、422の応答をUTF-8で描画するときに`UnicodeEncodeError`が出て、Uvicornが連鎖traceback（`InvalidInput: [0] \ud800MARKER…: unexpected field`）をlogに書き、plain textの500を返した。
   - keyと文字列にlone surrogateを含む要求は400 `invalid_json`にする（strictなUTF-8 decodeの後は、surrogateはescapeからしか生じないので、`\u`を含むbodyだけ反復的に走査する）。正しいsurrogate pairはそのまま受ける。
   - エラー応答は`ensure_ascii=True`のASCII JSONで描画し、失敗しない（失敗時は固定body）。predictorのエラー文字列は信用せず、文字列化も失敗しないように縮約する。応答は要求元にだけ返し、logには出さない。
   - 応答は`except`節の外で組み立て、`/v1/predict`には外側の保護を置いて、例外はクラス名だけをlogに出す。連鎖tracebackがlogに出る経路をなくした。
   - access logの要求行から、client側が選ぶ文字列（query string、未知のpathは`/<other>`）を除く（`worker.AccessRouteFilter`）。
   - 回帰検査：`test_request_content_never_reaches_logs`（実worker。lone surrogateを含むkey・top-level key・値・入れ子の文字列はJSONの400、markerをkeyに置けば422がfieldとして示す、値を引用しlone surrogateを含むpredictorのエラー文は422のASCII JSON、recordを引用する例外は500、queryと未知のpath。停止後のlogにmarker・`Traceback`・`InvalidInput`がない）。
2. **timeoutした要求が成功として記録された**（MEDIUM）。timeoutは応答を打ち切るだけで推論threadは続き、その後でrecorderが`predictions`付きのoutcomeを受け取っていた。S02はこの継ぎ目にdurableな記録を作るので、clientが受け取っていない成功を記録してはならない。
   - 要求ごとのticketを置き、lockの下で「推論threadが記録を始める」か「要求がtimeoutする」かの一方だけが成立するようにした。**timeoutした要求は記録しない（skip）**。`status=timeout`で記録する案は採らなかった。timeout・失敗の記録は、S02が推論前の予約（冪等key、入力digest、release/route）とその更新として加える。
   - 記録が始まった後でtimeoutの時刻を過ぎた場合は、要求は記録の結果を待ち、記録されたものをそのまま返す（記録に失敗すれば503）。記録された成功は、接続断を除けば必ずclientに届く（接続断はS02の冪等な再送で扱う）。recorderは自分の書込みを有限時間で終える必要がある。
   - timeoutで捨てたfutureは取り消し、asyncioの「Future exception was never retrieved」（例外のreprがlogに出る）も起きない。
   - 回帰検査：`test_timed_out_request_is_never_recorded`（推論1秒・timeout 0.2秒で504、thread終了後も記録0件。推論は間に合い記録がtimeoutより遅い場合は200で、記録されたとおりの予測。timeout前後に推論時間を散らした30件で、記録されたrequest idは200を返したidと一致し、重複がない）。

実行：`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_serving.py -n 4`（10件）、`uv run --frozen mypy src/mlops_factory/serving`、`uv run --frozen ruff check src/mlops_factory/serving tests/integration/test_serving.py`。
