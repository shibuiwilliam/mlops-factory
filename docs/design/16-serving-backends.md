# モデル族ごとの推論backendと非同期推論

> 2026-11-20に追加（M7、[ADR-0070](../dev/adr/0070-tabular-models-and-serving-backends.md)）。**2026-11-22時点で実装済み**（M01–M03・V01–V04・C03）。同期推論の規則は[07-serving](07-serving.md)のとおり。モデル族ごとの採否は測定（V01、[m7-serving-selection](../dev/report/m7-serving-selection.md)）で確定した。実装していない範囲は末尾の「5 実装状況」に書く。

## 1. 契約

- `InferenceBackend`：`load(bundle)`・`warmup()`・`predict(batch)`・`info`（ライブラリ・版・形式・スレッド制限）。
- `Predictor`の`validate`・`predict`の型は変えない。オンライン・非同期・バッチは同じ`Predictor`（同じbackend）を使う。
- 候補（`candidate.v2`）が`inference_backend`を記録し、ロード時に実際と照合する。違えば拒否。未登録のbackend・任意のmodule pathは拒否。
- M5で固定した`candidate.v1`は、`legacy` backend（現在のロード経路）で、予測digestが変わらないまま動く。

## 2. モデル族ごとの選定

選定表は`docs/dev/report/m7-serving-selection.md`（V01）。各項目は測定値と出所を持つか`not_measured`。初期の見立て（未測定）は[ADR-0070](../dev/adr/0070-tabular-models-and-serving-backends.md)の表のとおり。

- 表形式（sklearn・XGBoost・LightGBM）は各ライブラリのnative推論を既定にする。変換（ONNX等）は、測定で一致と利得が示された場合だけ。
- 画像・NLPの深層学習は、PyTorchとONNX Runtimeを測定して選ぶ。ONNXを採るときは、custom op・外部data・pickleを拒否し、変換前後の一致を検査する。MPSで失敗した試行をCPUで黙って続けない規則は不変。
- serving framework（BentoML・MLServer・Triton・Ray Serve・TorchServe・KServe）は既定で採らない（単一Mac・loopback、既存のrouter・Blue/Green・durable記録との重複）。採る場合は人の確認。

## 3. 表形式モデルのgroupと保存

dependency group `tabular`（xgboost・lightgbm）。保存はnative形式（XGBoost: UBJSON/JSON、LightGBM: text）だけで、pickle・joblibを書かず、読込も拒否する。前処理はskopsのPipeline。seed・スレッド数（profileの上限）・paramsを固定する。同一機種の同一環境でだけ予測digestの一致を主張する。groupが無い環境では、理由コードつきのnonzeroで失敗し、別のモデルで続行しない。OS側の依存（OpenMP等）の導入は人が行う（doctorが検出）。

## 4. REST・非同期・バッチ

| 経路 | 入口 | 実体 | 規則 |
|---|---|---|---|
| 同期 | `POST /v1/predict`（既存） | router→worker（backend） | 推論記録をdurable化してから応答。不能なら503 |
| 非同期（job） | `POST /v1/jobs`→202とjob id、`GET /v1/jobs/{id}`、`DELETE /v1/jobs/{id}` | Temporal workflow→routerを通す推論 | 冪等キー。取消・期限切れが状態に残る。同時job数・入力の大きさ・保持期間の上限。本文はログに残さずdigestと参照だけ。1つのjobは1つのreleaseで完結 |
| バッチ | `factory batch`（既存）／workflow | chunkのactivity | checkpoint・行ID・manifestの原子的確定。再開で行を重複・欠落させない |

3経路の結果は、同一入力で一致する（検査する）。非同期のために別のモデルを常駐させない（起動モデル最大2）。

## 5 実装状況（2026-11-22）

- 実装済み：`InferenceBackend`の契約、backendの種類（`sklearn`・`xgboost`・`lightgbm`・`numpy`・`torch`・任意の`onnxruntime`・`legacy`）、`candidate.v2`の`inference_backend`の記録と照合（違えば拒否）、dependency group `tabular`（native保存）、fraud_demoとforecast_demoのbooster候補、`/v1/jobs`（`--jobs on`のserving workerだけ）、batchのworkflow。
- 未実装・限界：CLIの`factory candidate freeze --model xgboost|lightgbm`は、workflowの由来を渡さないため`provenance_missing`で拒否する（booster候補を`candidate.v2`で固定できるのはPython APIだけ）。serving frameworkは採らない（測定していない。設計上の判断）。TF-IDF＋LogRegは測定していないため`legacy`のまま。ONNXは既定にしていない（任意）。ONNXの変換テストはlock環境で未実行。x86_64（Intel Mac）と機種をまたぐ一致は未確認。boosterはtorchをimportしていないprocessでだけ動かす（import後の学習は落ちる。[m7-spike](../dev/report/m7-spike.md) S2-33）。
