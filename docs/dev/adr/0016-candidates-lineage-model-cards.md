# ADR-0016: 候補の固定、リネージ文書とOpenLineageイベント、Model Card

- 状態：採用（2026-11-14、R02）
- 実装：`src/mlops_factory/lineage/{docs,freeze,openlineage,graph,model_card,toy}.py`
- 前提：`interfaces/tracking.py`のTrackingStore（R01とpipelinedで並行開発、ADR-0014）、object store（ADR-0013）、canonical JSON（ADR-0004）、分割manifest（ADR-0011）

## 決定

### 候補束（immutable candidate bundle）

- **構成**：object store（`.factory/objects/sha256/…`）の1 objectに、`candidate.json`（CandidateManifestのcanonical JSON）、`schema/input.json`・`schema/output.json`、`source/snapshot.json`（source snapshotの`{schema_version, files}`）、`artifacts/<path>`（モデルと学習済み変換器のファイル）を置く。各memberのSHA-256はmanifestの該当digest（候補digest、`input_schema`、`output_schema`、`source_snapshot`、各artifactの`digest`）と一致するので、object digestはmanifestだけから計算できる（`bundle_object_digest`）。候補digestから束を引ける一方、manifestは束を参照しない（循環digestなし）。
- **候補digest**は`CandidateManifest.content_digest()`。`created_at`は生成したrunの終了時刻（`RunRecord.ended_at`）とし、壁時計を入れない。同じ内容を再度固定すると同じdigestになり、object・文書は検証だけして上書きしない（`created=False`、イベント追記0件）。
- **束ねる内容**：source snapshot digest、git HEAD（gitでなければ`null`）、`uv.lock`と`pipelines/<case>/dvc.lock`のdigest（snapshot文書のfile一覧から取る）、business/data/experiment契約のdigest、data/split manifestのdigest、特徴変換（TransformRef）、artifactとloader、入出力schemaのdigest、RunRef（job・trial・MLflow run・**数値の**registry version。aliasは受けない）、環境（固定処理を行ったプロセスのPython・platform・主要package版、deviceはrun記録から）、seed、推論設定。
- **後から結ぶ証拠**：EvaluationReport・ReleasePermit・ReleaseManifest・PredictionEvent・FeedbackEventは別文書として`attach_evidence`で保存する。参照先（候補の束が無傷であること、permitが参照するreport、releaseが参照するpermit、predictionのrelease、feedbackのprediction）を確認してから保存し、候補は変更しない。

### 固定の拒否（`FreezeRefused.reason`）

| reason | 条件 |
|---|---|
| `run_not_succeeded` / `run_not_tracked` / `run_not_finished` | RunRecordが`succeeded`でない、MLflow run idがない・trackingに存在しない、trackingのstatusが`FINISHED`でない |
| `tracking_unavailable` | trackingに到達できずrunを確認できない（確認できないものは固定しない） |
| `inconsistent_inputs` | runとtrialのtrial key・deviceの不一致（MPS→CPUは新しいtrial）、trackingの`factory.trial_key` tagの不一致、分割でないmanifest、data manifestが分割の祖先でない、重複したartifact名 |
| `model_version` | nameと数値versionが揃わない、versionが存在しない、別のrunが作ったversion |
| `source_mismatch` | 渡されたsnapshot文書のdigestがtrialのsource digestと違う（trial後のsource変更・file一覧の改変）、uv.lockがsnapshotにない |
| `data_integrity` | split manifestが解決できない、祖先が解決できない、列挙されたファイルのdigest違い・欠損 |
| `missing_artifact` | artifactがない、runが記録した出力でない、記録済み出力（checkpoint等）の欠損、artifactが0件 |
| `digest_mismatch` | artifactまたは記録済み出力のdigestがrun記録と違う |
| `disallowed_loader` | loaderが`skops|safetensors|npz|json`以外 |
| `disallowed_file` | 拡張子がloaderと不一致、`.pkl/.pickle/.joblib/.dill/.pt/.pth/.bin/.ckpt/.h5/.msgpack/.onnx/.ot/.py/.pyc/.so/.dylib`、pickle streamの先頭、厳密JSONでない、`np.load(allow_pickle=False)`で読めない・object配列、safetensorsとして全tensorを読めない、skops archiveでない・読めない |
| `untrusted_type` | skopsの型が呼出し側の承認済みallowlistの外、または常に拒否する型（`builtins.eval/exec/open/getattr`、`os.`、`subprocess.`、`importlib.`、`pickle.`、`functools.partial`、`joblib.`等） |
| `object_integrity` | 既存の束が検証に失敗（同じ内容の再固定も拒否）、計算したobject digestと不一致 |

- artifactは一時領域へcopyしてから、そのcopyのdigestとloader検査を行い、検査したbytesをそのままobject storeへ入れる（検査後の差替えを避ける）。workの出力が後で上書きされても束は変わらない。
- skopsは`get_untrusted_types`で実際の型を取り、allowlist内であることを確かめ、その型だけをtrustして読めることを確認し、実際の型の一覧を`ModelArtifact.trusted_types`に記録する。allowlist自体はケースアダプタ（U01–U06）が渡す。
- 分割manifestの`operator/`配下（acceptance行）は固定・追跡では再hashしない。`DataCheck.skipped`に列挙して隠さない（受入評価器G02が扱う）。

### リネージ文書の保存

- `.factory/lineage/docs/<kind>/<hex>.json`。中身は文書digestの計算対象そのもののcanonical JSONなので、`sha256(file) == ファイル名`で自己検証できる。一時fileからhard linkで作成し（既存なら失敗）、読取り専用にし、書き換えない。読出し時にfileのhashとparse後の`content_digest()`を両方照合する。
- 固定時にtrial spec、run record、split→rawの全data manifest、candidateを保存する。`.factory/data/manifests/`は再構築で書き換わる作業用コピーなので、候補が参照した版は保存側から解決できる（再構築・削除後も追跡できることをテストで確認）。

### OpenLineage

- インストール済みの`openlineage-python` 1.55のモデル（`event_v2`・`facet_v2`）でRunEventを作り、`Serde`でJSON化する。clientやtransportは作らず、どこにも送信しない。`.factory/lineage/openlineage.jsonl`へfile lockの下で追記する。
- 固定1回で、分割の派生（`<case>.<transform>.<asset>`、親manifest→子manifest）、学習（`<case>.train.<model>`、split→run出力、時刻はRunRecordの記録値）、固定（`<case>.freeze.<model>`、split＋run出力→candidate）をSTART/COMPLETEの組で出す。評価・releaseのイベント生成関数（`evaluation_events`・`release_events`）も用意した（実行は後続タスク）。
- run idは記録時刻と対象（manifest digest、job id、候補digest等）からの決定的なUUIDv7（`generate_static_uuid`）。file内は(runId, eventType)ごとに最初の1件を保持し、再送は追記しない。
- Datasetはnamespace `factory://local`、名前`data/<asset>`・`runs/<job>/outputs`・`candidates/<case>/<model>`等、標準の`version`（DatasetVersionDatasetFacet）に文書digestを入れる。独自facetは`factory_run`・`factory_contracts`・`factory_candidate`・`factory_evaluation`・`factory_release`・`factory_manifest`・`factory_documents`で、すべて`_producer`と`_schemaURL`を持つ。
- **検証はoffline**。1.55のpackageはPythonモデルだけでJSON Schema fileを同梱していない（site-packagesに`.json`なし）。そこで2-0-2のRunEvent・Run・Job・InputDataset・OutputDataset・BaseFacetの必須構造を手で転記した部分schema（`OL_SPEC_SUBSET`）を`jsonschema`で検査し、jsonschemaが追加packageなしでは検査しない形式（timezone付きeventTime、UUIDのrunId、絶対URIのproducer/schemaURL）を明示的に検査する。使う標準facet（DatasetVersion・JobType）は必須部分を転記したschemaで、独自facetは本moduleに同梱したschema（`FACET_SCHEMAS`、`additionalProperties: false`）で検査する。独自facetのschema URLは解決されない予約TLD`.invalid`（RFC 2606）に置き、実在組織のdomainを名乗らない。factory profileとして`eventType`を必須にし、未知のfacet schemaを不合格にする。
- 公式schemaとの完全な一致は主張しない。転記した部分以外（任意facetの詳細など）は検査していない。

### 探索（graph）

- 文書（保存側＋作業用manifest）を節点、参照（digest、およびtrial key・job id・release id・prediction id・feedback id）を辺にする。解決できない参照は`missing`節点として残し、追跡が黙って短くならないようにする。
- `trace_candidate_to_raw`（candidate→run→trial→split→raw）、`trace_to_raw`（評価・prediction・feedbackからも）、`feedback_to_next_runs`（feedback→review labels→新snapshot→次trial→次run→次candidate）、`ancestors`・`descendants`・`dependents`（例：raw資産に依存する全candidate）、`upstream_paths`・`downstream_paths`、`describe`、`Provenance.as_dict`（CLIのJSON出力用）。
- MLflowのrunはid・tag・param・metricしか持たない。分割と変換、review由来のlabel dataset、それを使ったsnapshotと次のrunの関係はこのgraphだけが表す。

### Model Card

- `collect_evidence`は候補の束を検証してから、trackingのrun（devの指標）、run record（資源・attempt）、trial、split→root manifest、`contracts/cases/<case>/`の契約を集め、`CardEvidence.check()`で整合を確認する（runが候補のものか、business/data契約のdigestが候補の参照と同じか、評価報告がこの候補をこの評価契約で評価したか、releaseがこの候補を配備したか）。不一致ならカードを作らない。
- 数値は証拠の値をそのまま（`repr`）表に出し、手で数値を書かない。識別子・digest・日時はcode spanにし、表中の数値がすべて証拠の値であることをテストで照合する。
- 用途・非適用・禁止用途（business契約）、データの限界（data契約の既知の限界、時刻・label・権利、合成データ・公開benchmark・公開事前学習モデルの注記）、devの指標（受入証拠ではないと明記）、受入評価（なければ**pending**で昇格しないと明記）、契約のunknown（所有者・解決task・止める操作）、推論設定、監視（deployment契約のSLO、driftは**pending**）、復旧（releaseがなければ**pending**）、所有者、参照した証拠のdigest。
- 出力先は`.factory/reports/model-cards/<case>/<model>-<digest先頭16桁>.md`（ローカル生成物）。

## 限界

- native profileでは同一OSユーザーがstore・objectを書き換えてdigestを再計算できる。digestは偶発的・単純な改変の検出であり、悪意ある同一ユーザーへの耐性ではない（ADR-0006・CLAUDE.md §11）。読取り専用属性も助言にすぎない。
- source snapshot文書は、trialのsource digestと一致することで自己検証するが、現在の作業treeとは再照合しない（trial時点のsourceを表す記録として扱う）。
- 環境は固定処理を行ったプロセスのもので、学習プロセスの環境はuv.lockのdigestで間接的に結ぶ。
- skopsのallowlistは呼出し側が渡す。型のallowlistとhashは実行コードの安全性全体を保証しない。
- trackingの`factory.trial_key` tagは、存在して値が違う場合だけ拒否する（R01の命名に依存しないため、不在は許す）。
- object保存後・文書保存前に終了すると、objectだけが残る。同じ入力の再固定で文書とイベントが補われる（どちらも冪等）。
- 文書storeの探索・`attach_evidence`の参照確認は全件走査で、単一Macの規模を前提にする。
- OpenLineageの検証は上記の転記部分に限る。

## 検証

`tests/integration/test_lineage.py`（束の内容と不変性・再固定の冪等性・aliasの移動とworkの上書きで候補が変わらないこと・評価報告の後付けと循環なし、欠けたartifact・未記録の出力・checkpoint欠損、artifact/source/registry version/分割fileのdigest違い、未完了・失敗・未追跡・tracking停止のrun、許可外loader・拡張子・pickle・object配列・壊れたsafetensors/skops・allowlist外の型と正例のsafetensors、candidate→rawの追跡と再構築後の解決・欠落の明示、OpenLineageイベントの検査・独自facet・dataset辺・評価/releaseイベント・不正イベントの拒否、feedback→review→snapshot→次run→次candidateと逆向き追跡、探索関数）、`tests/scenarios/test_candidate_integrity.py`（X06：raw・分割・束member・束manifest・lineage文書・model artifact・checkpointの1byte変更を検出し、固定と評価を拒否、復元後は同じ候補を再現）、`tests/unit/test_model_card.py`（数値が証拠と一致・証拠の変更で追従・不整合な証拠の拒否、限界・unknown・pendingの記載）。実データのsplit→raw連鎖（6ケース）と公開モデル2件のmanifestを、本実装の索引・再hashで読取り専用に解決・照合できることも手動で確認した（`.factory`へは書いていない）。
