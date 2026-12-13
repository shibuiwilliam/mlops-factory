# 19. ports・adapters・plugins（実行環境とMLライブラリの抽象化）

> **この文書は仕様であり、実装済みの状態を主張しない。** 2026-11-30に、[ADR-0079](../dev/adr/0079-ports-adapters-plugins.md)に基づいて書いた。実装の状況の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`である。名前（package・class・method）は案で、実装の時点で確かめて直す。

## 1. 目的と、分けるもの

コア機能・周辺機能・外部接続の口・plugin機能を分け、それぞれを疎結合に、独立して開発・検査できるようにする。実行環境（手元のMac、container、cloud）とMLライブラリを、コアを変えずに足せることを目指す。

| 区分 | 役割 | 今のpackage（目安） |
|---|---|---|
| kernel | 契約と正規化。何にも依存しない | `contracts`・`canonical` |
| domain（コア） | 台帳の意味、予算、承認の判定、評価、系譜 | `control`・`policy`・`evaluation`・`lineage`・`objects`・`snapshot`・`paths` |
| application | 手順の組み立て | `pipelines`・`orchestration`・`tuning`・`release`・`runtime`・`serving`・`batch`・`abtest`・`approval`・`feedback`・`labeling`・`monitoring`・`explain`・`lifecycle` |
| ML（case・backend） | caseと推論backend | `cases`・`backends`・`tabular`・`data`・`skops_io` |
| 周辺 | 表示・報告・診断・素早い検証 | `console`・`quick`・`report`・`obs`・`bench`・`isolation`・`cli`・`tracking`・`doctor` |
| 開発用 | 製品はimportしない | `harness`・`testing`・`loops`の一部・`spike` |

## 2. 層と依存の向き

```text
kernel ← domain ← application → ports ← adapters / plugins
CLI・console は入口。adapter を import するのは composition root だけ。
```

- 新しい置き場（案）：`src/mlops_factory/ports/`（標準library・pydantic・`contracts`・`canonical`だけに依存）、`src/mlops_factory/adapters/local/`と`adapters/<vendor>/`、`src/mlops_factory/composition.py`、`src/mlops_factory/plugins/`（manifest・host・適合試験）、第三者のpluginは root の`plugins/<name>/`（自分の環境とlock）。
- 今のfileは動かさない。adapterは、今の実装を包むところから始める。
- 境界の検査：層の表、理由つきの許可一覧（使われなくなった項目は失敗）、循環の数の上限（減らす方向にだけ変える）、vendorのSDKは`adapters/<vendor>/`とpluginだけ、MLライブラリは名前を挙げたpackageだけ、portsは純粋（実装を持たない）。

## 3. 口（port）の一覧

| 口 | 主な操作（案） | 今の実装 |
|---|---|---|
| ObjectStore | `put(files, meta) -> digest`・`verify(digest)`・`materialize(digest, dir)`・`exists` | `objects.py`（digestの方式は変えない） |
| StateStore（job・予算・監査・outbox） | `submit`・`transition(expected_version)`・`request_cancel`・`reserve/settle/release`・`record/verify_chain`・`put/pending/done` | `control/ledger.py`・`budget.py`（口だけ。remoteの実装は作らない） |
| Orchestrator | `start(plan, key) -> handle`・`describe`・`cancel(reason)`・`result` | `pipelines`・`orchestration`（Temporal） |
| ComputeRunner | `submit(operation, input digests, env digest, limits, token)`・`poll`・`cancel(grace)`・`collect`・`reap` | `control/executor.py`（編集しない） |
| ExperimentTracker | `ensure_experiment/run`・`record`・`get_run`・`find_runs` | `tracking`（MLflow） |
| ModelRegistry | `ensure_version(key)`・`get(name, n)`・`set/resolve_alias` | `release`の`AliasRegistry` |
| ServingTarget | `start`・`find`・`ready`・`stop`・`switch_route(expected_generation)` | `release/slots.py`・`runtime/router.py` |
| DataSource | `resolve(asset)`・`fetch(spec, dir, limits) -> digests` | `data/fetch.py` |
| SecretProvider | `get(ref, purpose) -> 直列化できないsecret`（adapterだけが使う。子processへ渡さない） | 操作者のfile（holdoutとpermitの鍵は手元のまま） |
| AgentProvider | `probe`・`run(request)`・`cancel(call)` | `harness/claude_adapter.py`（[設計20](20-agent-interfaces.md)） |

全ての口の約束：時間の上限、同じ要求の再送で二重に実行しない、応答を失った場合の確かめ方、取消、壊れたbyteの拒否。値は閉じた型で返し、vendorの例外は口の例外に変える。

## 4. plugin

- **manifest**（dataだけ。importせずに読む）：id、版、APIの版、種類（backend・case・storage・compute・agent）、対応する課題と形式、device、networkの要否、決定性、隔離の要件、実行の環境（`environment`：`stdlib`（既定）または`project`。V06、[ADR-0083](../dev/adr/0083-plugin-project-environment.md)）、配布物のdigest。`environment`は既定の`stdlib`のときはdigestの対象に含めない（V06の前のmanifestのdigestは変わらない）。`project`はdigestに含まれるので、切り替えると人の許可一覧の承認をやり直す。
- **発見と許可**：entry pointの群`mlops_factory.plugins`で見つけても、読み込むのは、人が持つ許可一覧にあるidと配布物のdigestだけ。許可一覧は`contracts/`の下に置く（保護path）。
- **実行**：別process（`python -I -S -B`）、環境変数の許可一覧、fileでの受け渡し（JSON・Parquet・npz）。pickle・joblib・`trust_remote_code`・候補のdataに書かれたmodule名の読込みは使わない。
- **実行の環境**：`stdlib`のpluginの既定のpathは標準libraryだけである。`project`のpluginには、hostが自分のinterpreterから求めた、工場の固定された環境（本体の`uv.lock`のvenv）のsite-packagesを、標準libraryの後ろに1つ足す（manifestや環境変数からは取らない。venvの中で、hostと同じinterpreterのときだけ。用意できなければ読み込む前に拒否する）。子は`-S`のままなので、そのdirectoryの`.pth`は自動では動かず、工場自身のパッケージ（editableの`.pth`）は既定のpathに無い。**これは既定のpathで、強制ではない**：子は同じOSのユーザーのprocessでsandboxは無く、pluginが自分で`site.main()`や`site.addsitedir()`を呼べば、どちらの環境でも工場のパッケージを含め、そのinterpreterが読めるものを読める。統制は、人が確認したcodeを許可一覧にdigestで載せることである。
- **残る限界（P09の実装と独立レビュー、2026-12-03）**：pluginの子processは本体と同じOSのユーザーで動くので、利用者のfile・鍵・`.factory`・台帳・MLflowを読め、socketを開け、同じユーザーの他のprocessに触れられる。manifestの`network`は宣言で、遮断ではない。session・環境・作業directoryをすべて抜け出す子processは、監視の間隔の間に取り逃しうる。venvに入れた配布物の`.pth`はinterpreterの起動時に実行されるので、子は`-I -S -B`で起動し、発見は`sys.path`の外の明示した場所に限り、`RECORD`に`.pth`がある配布物は拒否する（自動で動く`.pth`は無い。pluginの既定のpathは、`stdlib`なら標準libraryだけ、`project`なら工場の固定された環境のsite-packagesも。どちらも既定で、強制ではない：上の「実行の環境」）。Parquetとnpzは、metadataと各memberのheaderだけを検査する。OSのsandboxが無い限り、これらは除けない。
- **証拠**：source snapshotは`site-packages`を含まないので、候補がpluginを使う場合は、pluginのidと配布物のdigestを候補の契約に入れる（新しい版。M17）。それまで、pluginはdevだけの経路（quick）に限り、受入評価に使わない。

## 5. 手元に残すもの

受入評価とholdoutのlabel、操作者の鍵、permitの発行・失効と:8200、正本の台帳、予算とkill switch、候補の固定とdigestの検証、認証の無いコンソール。外の部品はbyteとdigestを返し、手元で再検証する。

## 6. 検査

- 口ごとに1つの適合試験を作り、偽の実装・local・vendor（偽の転送）に同じ試験をかける。timeout・応答の喪失・二重の送信・取消・壊れたbyteを含める。
- 実cloudの試験は`network` markerで、人が実行する。skipは成功にしない。実cloudの記録があるまで、cloudの対応は「未確認」と述べる。
- cloudの実証は、保存（M16のV07：S3互換のObjectStore）と、実行（M17のV12：remoteのComputeRunner。Linuxの実行が前提）の2段である。
- localの挙動を変えないことを、golden試験（stage cacheの鍵が変わらない等）で確かめる。

## 7. 変えると無効になるもの（M17でまとめて扱う）

| 変更 | 無効になるもの |
|---|---|
| `pipeline.yaml`の`code_deps`にあるfile（82。`uv.lock`を含む） | stage cacheの鍵。再学習と`provenance_mismatch` |
| 評価器の構成file（16） | holdoutに固定した評価器のdigest（evaluation_ownerの再固定） |
| （M17のV11以降）評価器の版2の構成file（16。候補の読み込みの`serving/loader.py`・`interfaces/predictor.py`は含まない） | 同上。候補の読み込みの変更は、候補ごとのsnapshotの照合で、その候補の受入だけを無効にする |
| caseのpackage・`serving/loader.py`・`interfaces/predictor.py` | 固定した候補の受入（M5の候補はM7以降すでに拒否） |
| recommendation_demoが固定するmodule | 読込み（serving）まで拒否 |
| 契約v1のschema（caseの列挙を埋め込む） | 新しい版が要る |

## 8. M14の実装で決めたこと（2026-12-04）

状態の正本は`tasks/P02.yaml`〜`tasks/P09.yaml`と`tasks/evidence/`。この節は、実装で決めた形と、残した場所の理由を書く。

- **置いたもの**：`ports/`（§3の10の口）、`adapters/local/`（ObjectStore・DataSource・SecretProvider・ComputeRunner・ExperimentTracker・ModelRegistry・Orchestrator・ServingTarget）、`composition.py`（adapterをimportする唯一の場所。組み立ててもMLflowとTemporalをimportしない）。StateStoreとAgentProviderは口と偽の実装だけで、local adapterは作っていない。
- **口へ移した利用側**：`factory fetch`（DataSource）、quickの記録（ExperimentTracker）。`quick.guard`と`lineage.freeze`は、台帳の読み取りの部品がTemporalを読み込まなくなったので、Temporalの直接の利用の一覧から外れた（台帳のactivityは`orchestration/worker.py`へ移した。activityの名前は同じで、記録済みの履歴は再生できる）。
- **残した利用側と理由**：
  - application層（`runtime`・`release`・`approval`・`orchestration.cli`）から`composition`をimportすると、packageの循環の上限（P02）を超える。注入の口を別に作るのはM17で扱う。
  - caseのpackageはbyte固定なので、`tracking/mlflow_adapter.py`を直接使う。そのため`adapters`→`tracking`の層の例外が1つ残る（固定を解くM17まで）。
  - `console.actions`の取消は口へ移さない（応答の文言と、2回目の取消の結果が変わるため）。
  - 残る場所は、`tests/unit/test_p02_layer_boundaries.py`の理由つきの一覧（MLflowの直接の利用5か所、Temporalの直接の利用6か所）にあり、一覧は減らす方向にだけ変えられる。
- **口の意味で決めたこと**：
  - Orchestratorでは、取消の要求があった実行は`cancelled`とする（最後の段が同時に終わった場合、台帳の写しは`succeeded`になりうる。予算の精算は口の状態からしない）。同じ鍵の`start`は、Temporalが履歴を保つ間は2回目の実行を作らない。
  - 時間の上限を超えた呼び出しは、adapterの中のthreadで続きうる（結果は不明として扱い、再送は冪等）。
  - ExperimentTrackerのadapterは、最初の呼び出しで決めたserverかfileかを保ち続ける。
  - quickの記録が失敗したときに記録する例外の名前は、口の導入の前と同じである（例：`TrackingConflict`）。
- **確かめていないこと**：Orchestratorの適合試験は、試験用の小さなworkflowで実行した（pipelineのworkflowそのものには、同値の検査だけをかけた）。ServingTargetの適合試験は、workerを代役にして実行した（本物のworkerは`tests/integration/test_runtime_releases.py`が確かめる）。

## 9. M16・M17の実装で決めたこと（2026-12-05）

状態の正本は`tasks/V05.yaml`〜`tasks/V12.yaml`と`tasks/evidence/`（いずれもdone）。M17の全件回帰の結果は`tasks/T17.yaml`が正本である。決定は[ADR-0083](../dev/adr/0083-plugin-project-environment.md)と[ADR-0084](../dev/adr/0084-m17-versioned-changes.md)、結果は[m16-results](../dev/report/m16-results.md)と[m17-results](../dev/report/m17-results.md)。

- **S3互換のObjectStore（V07）**：`src/mlops_factory/adapters/s3/`。SDKを使わず、署名（SigV4）とHTTPは標準library。内容addressで不変、manifestを最後に置き、取得したbyteを手元でdigestで再検証する。composition rootの設定（`.factory/operator/object_store.yaml`の`kind: s3`）で選び、既定はlocalのまま。資格情報はSecretProviderの名前で受け取り、記録・log・子processに出さない。ObjectStoreの口を使う製品のコードはまだ無い（候補の固定などは`objects.py`を使う）。実接続（HTTPS、本物のS3）は未確認。
- **remoteのComputeRunner（V12）**：`src/mlops_factory/adapters/remote/`。汎用のHTTPのJSONのservice（SDKなし）。台帳・予算・kill switch・permitは手元に残り、remoteは実行だけをする。出力はdigestで取得し、手元で再検証してから`succeeded`を記録する。`factory reconcile`が`lost`にしたjobも、台帳に置いた持ち主の記録で回復する。設定（`.factory/operator/compute_runner.yaml`の`kind: remote`）で選ぶ。試験は偽の転送とloopbackのserverで、実cloudとHTTPSでの実行は未確認。
- **containerのComputeRunner（V09）**：`src/mlops_factory/adapters/container/`。このMacのDocker（linux/arm64）で、`uv.lock`からhashを確かめて作ったimage（`python -m mlops_factory.adapters.container.image`）を内容のdigestで指す。jobごとに手元の監督processを台帳に記録するので、`factory stop`・kill switch・`factory reconcile`が手元のjobと同じく効く。jobはuid 65534で能力なし・networkなしで動き、出力は手元でlinkを辿らずに調べてから移す。containerで実行してよい操作（`CONTAINER_OPERATIONS`）は空で、`kind: container`の設定は理由つきで拒否される（宣言は人の決定）。
- **pluginの実行の環境`project`（V06）**：§4の「実行の環境」のとおり。`torch-tabular`（`plugins/torch_tabular/`、quickのモデル族`torch_mlp`）は、依頼者の承認で本当の許可一覧（`contracts/plugins/allow-list.yaml`）に載った。用途はquickのdevの評価だけである。quickのモデル族は記述子（`src/mlops_factory/quick/families.py`、V05）で宣言する。
- **caseのplugin（V10）**：caseの記述子（`src/mlops_factory/contracts/case_descriptors.py`）に、組み込みの6caseの表がある。本体の外のcaseは、種類が`case`で許可一覧にあるpluginだけを、そのprocessの間だけ登録でき、本体のprocessではimportしない。契約v1のcaseは閉じたままで、pluginのcaseは固定・受入・配備に通らない（人の決定）。登録する製品の呼び出し元は無い。
- **候補の契約（V08）**：`factory.candidate/v3`がpluginの参照（id・種類・配布物のdigest）と実行先を持つ。受入・固定・配備の読み手はv3を明示して拒むので、§4の「pluginを使う候補の受入」はまだ無く、pluginは今もdevだけの経路（quick）に限る。
- **固定のfileの変更（§7）**：byteを固定する検査は、`contracts/pins/accepted-changes.yaml`（保護path）にtaskと人の決定とともに記録したdigestと一致する変更だけを受け入れる。stage cacheの鍵は版3（OS・arch・imageのdigest）になり、今までの記録は全て外れた（受け入れ済み）。評価器は版2（§7の表の3行目、[設計06](06-evaluation.md)）。

## 10. 未確認

cloudでの実際の実行と保存（本物のS3・remoteの実cloud・HTTPS）、このMac（Apple silicon、Docker Desktop、linux/arm64）以外でのcontainerの実行、別環境のpluginと`uv`・snapshot・materialsの規則の共存、TypeScript側の依存は未検証である。cloudのSDKは使っていない。Linuxのwheelは`uv.lock`のLinux arm64の解決とimageのbuildで、containerでの実行はこのMacのDockerでの適合試験（marker `isolated`）で確かめた（V09）が、製品の操作をcontainerで実行したことはまだ無い。
