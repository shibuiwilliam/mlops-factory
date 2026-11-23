# ADR-0015: MLflow Tracking・Model Registryのadapterとloopback server

- 状態：採用（2026-11-14、R01）
- 実装：`src/mlops_factory/tracking/{env,server,mlflow_adapter,testkit}.py`
- 検査：`tests/integration/test_tracking.py`（R01-S1〜S4・S6・S7）、`tests/scenarios/test_mlflow_recovery.py`（R01-S5 / X05）
- 共有interface：`src/mlops_factory/interfaces/tracking.py`（`TrackingStore`、変更していない。ADR-0014）

## 決定

### 責任の分担

- **制御台帳が正本、MLflowは投影**。jobの事実（状態・失敗分類・終了時刻）は`.factory/control.sqlite`にあり、MLflowが止まっても失われない。MLflowへの記録は`TrialRecord`として送り、送れなければ台帳のoutbox（kind `tracking.record`）に残し、`reconcile`が後で再生する（docs/dev/plan/design-decisions.md「MLflowが停止してもジョブ事実は制御台帳に保持」）。
- **MLflowのDBは専用**：`.factory/mlflow/mlflow.db`（tracking＋registry）。制御DBとは別ファイルで、互いに書き込まない。artifactは`.factory/mlflow/artifacts/`にserver経由（`mlflow-artifacts:/`）で置く。
- **workerはserver経由**：通常の書込みは`http://127.0.0.1:5001`のserverへ送る。`MlflowTracking.local()`（SQLite直結）はserverを起動しないオフライン道具・テスト用で、serverと同時に同じDBへは使わない。

### 冪等性と「1論理trial = 1 run、1 candidate = 1 version」

- runの同一性はtag `factory.trial_key`。`ensure_run`は**検索してから作成**し、作成後に再検索する。`record`（差分適用）全体をtrial keyごとのhost-wide file lock（`lock_dir`、全writerで共有）の中で行うので、同時再送でもrunもmetric履歴も増えない。
- `record`は差分適用：paramは不変（違う値は`TrackingConflict`＝409相当）、metricは最新値が違うときだけ記録、tagは違うものだけ。**終了したrunは凍結**：同じ内容の再送はno-op、違う内容・違う終了状態は拒否、遅れて届いた`RUNNING`の途中経過は無視（終了記録が勝つ）。
- lockを迂回したwriterが同じtrialにrunを作った場合は、最も早いrunを正とし、他は`factory.duplicate_of`をtagしてKILLED・soft deleteする（削除ではなく復元可能、理由はtagに残る）。
- versionの同一性はversion tag `factory.candidate_key`。`ensure_model_version`は同じ規則で数値versionを返す。同じkeyで別run・別sourceは拒否。登録できるのは**FINISHEDのrunの、そのrun自身のartifact**だけ。重複versionは削除せず、最小versionを正として他に`factory.duplicate_of`を付ける（数値versionは外部から参照され得るため）。
- **stageは使わない**。aliasは可変の参照で、`resolve_alias`は「今」指す数値versionを返す。release等は数値versionを固定し、aliasの後日変更は固定versionに影響しない（検査済み）。artifact digestは`factory.bundle_digest`等のversion tagに置けるが、改ざん検出はR02の候補digest照合が担う。

### 記録内容（R01-S4）

| 項目 | MLflow上の表現 |
|---|---|
| parameters | param（bool→`true`/`false`、floatは`repr`） |
| metrics | metric（NaN/Infは拒否） |
| dataset参照 | `log_inputs`（name、context＝`mlflow.data.context`、full digestをinput tag `factory.digest`）＋run tag `factory.dataset.<name>=sha256:…`。データ本体は送らない |
| baseline | tag `factory.baseline=true/false` |
| 資源 | metric `resource.wall_seconds`・`resource.cpu_seconds`・`resource.peak_rss_mib`（`contracts.manifests.Resources`） |
| 失敗分類 | tag `factory.failure_class`（`FailureClass`のみ。FAILED/KILLEDで必須、FINISHEDでは禁止） |
| 終了状態 | FINISHED / FAILED / KILLED（取消＝KILLED、failure class `cancelled`） |
| signature | `mlflow.models.infer_signature`の`to_dict()`をartifact `model/signature.json`、canonical digestをtag `factory.signature_digest`。schemaだけで値を含まない（検査済み） |
| 由来 | tag `factory.job_id`・`factory.case_id`・`factory.request_id` |

### 照合（`reconcile`、X05）

1. outboxの`TrialRecord`を古い順に再生（冪等）。衝突は`failed`にして監査eventを残す。
2. trial keyを持ち`external_run_id`が空のjobに、tag検索で見つけたrun idを**1回だけ**記録（`Ledger.update_fields`のCAS、監査eventは1件）。
3. failed/cancelledのjobのrunが`RUNNING`のまま残っていれば、FAILED/KILLEDと失敗分類で閉じる。**succeededなのに結果が届いていないrunはFINISHEDにしない**（`incomplete`として報告。証拠なしのFINISHEDはR02の凍結を誤らせる）。
4. MLflowがまだ止まっていれば`unavailable`を返して何も書かない。

### server（`tracking/server.py`）

- `127.0.0.1`以外のhostは起動前に拒否。MLflowのsecurity middlewareをちょうど`127.0.0.1:<port>`・`localhost:<port>`へ絞る（既定はprivate IP帯も許可していた）。
- 使用中portは、接続とbindの両方で検出して**相手に触れずに**失敗する。起動後も、/healthに答えたのが自分のプロセス群のlisten socketかを確認する。
- `start_new_session`で独立したprocess groupにし、pid・プロセス開始時刻・ownership tokenを`server.json`へ原子的に書く。停止はtokenが環境変数に一致するプロセスだけ（SIGTERM→猶予→SIGKILL）。pid再利用などで一致しない記録は、何も送らず削除する。
- 環境はallowlist（PATH/LANG/LC_ALL/TMPDIR/TZ）＋私有HOME。クラウド資格情報・SSH agentを渡さない。`--dev`（auto-reload）は使わない。workerは1。

## MLflow 3.18.0で確認した事実

- テレメトリ：`MLFLOW_DISABLE_TELEMETRY=true`または`DO_NOT_TRACK=true`で無効（`mlflow/telemetry/utils.py::is_telemetry_disabled`）。clientは`import mlflow`時に決まるため、adapterはimport前に設定し、既にimport済みならtelemetry clientを作り直す。serverのUI telemetry設定取得も同じ判定で、`/ajax-api/3.0/mlflow/ui-telemetry`は`disable_ui_telemetry: true`を返した（テストで確認）。client/serverの経路で外部URLはtelemetryのconfig/ingestionのみだった（ソース検索）。**パケット観測による無通信の実証はしていない**。
- `mlflow server`は既定で**job execution**（huey runnerの追加プロセス）を有効にする（`MLFLOW_SERVER_ENABLE_JOB_EXECUTION`既定true）。無効にした。
- serverはCLIの親プロセス＋uvicorn子プロセスの2つ。CLIがDB migrationを済ませてからuvicornを起動するので、/healthが`OK`ならDBは使える。起動は約22秒、RSSは各約260 MiB（合計約520 MiB、共有ページを重複計上）。負荷はload average 30–35/18 CPU。ADR-0003の見積り（約230 MiB）より大きく、lite（2 GiB目標）の余裕はさらに小さい。S04/Q03の実測で再評価する。
- clientの既定のHTTP再試行は7回・backoff係数2・timeout 120秒で、停止したserverの検出に数分かかる。`MLFLOW_HTTP_REQUEST_MAX_RETRIES=2`・`BACKOFF_FACTOR=1`・`TIMEOUT=60`を既定値として入れる（環境変数で上書き可）。
- CreateRun・CreateModelVersion等の非冪等POSTは、サーバに届いた可能性のある失敗（read error）では再送されない（`_non_idempotent_write_retry_kwargs`）。X05で、応答を落としたregistration後にversionが1つだけであることを確認した。応答喪失はadapterの検索先行で吸収する。
- 存在しないaliasは`RESOURCE_DOES_NOT_EXIST`ではなく`INVALID_PARAMETER_VALUE`。adapterは`TrackingNotFound`（`KeyError`）に変換する。
- dataset digestは36文字まで：MLflow上は32桁hexの接頭辞、完全なdigestはinput tagとrun tag。
- `log_inputs`は同じdataset・tagなら冪等、同値の`log_param`は許され別値は`INVALID_PARAMETER_VALUE`、`log_metric`は常に履歴を追加する（adapterが差分だけ送る理由）。
- client側の`ModelVersion.version`はint。`current_stage`は`"None"`のまま（stage未使用）。

## 限界

- lockはhost内のfile lock：単一Macの前提でのみ有効。adapterを迂回したwriterは重複を作り得る（収束処理はあるが防止ではない）。
- nativeでは同一OSユーザーがMLflow DB・artifactを直接編集できる。tag・aliasは改ざん防止ではない。配備はR02の候補digestとartifact digestの照合を必須にする。
- MLflow UIはJavaScriptのSPAで、ブラウザでの描画は検査していない。テストはHTMLの殻とUIが使うajax API（runs/search・runs/get・artifacts/list・model-versions/get・get-artifact）を検査する。
- MLflowのDB・artifactはbackupではない（runbook参照）。DVC cacheと同様に、正本は制御台帳・object store・資産manifest。
- テストのserver共有（`testkit.SharedServer`）は、moduleの全テストが終わった時点で停止し、残りが他workerにある場合は最大180秒待って引き継ぐ。runを中断した場合はその後に停止する。

## 再現

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/integration/test_tracking.py tests/scenarios/test_mlflow_recovery.py -n 4
uv run --frozen mypy src/mlops_factory/tracking
```

## 追補（2026-11-15、S04レビューからの申し送り）

serverの所有判定（`tracking.server.is_owned`）はpid・起動時刻・tokenだけを見ていたため、`cp -R`やbackupの復元で`.factory/mlflow/server.json`ごと複製したprojectで`factory mlflow stop`を実行すると、元のprojectのserverを止め得た。`read_state`が記録を読んだdirectoryの専用HOME（`<root>/.factory/mlflow/home`）を`ServerHandle.home`へ入れ、所有判定はそのHOMEで動いているprocessだけを自分のものとする（記録に書かれたHOMEは使わない）。directoryに束ねられていないhandleは所有と見なさない。回帰検査は`tests/integration/test_tracking_ownership.py`（MLflowを起動しない代役process）。S04のsupervisorも同じ照合をserverの停止前に行う（ADR-0029）。
