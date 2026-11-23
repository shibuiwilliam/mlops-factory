# ADR-0070: 表形式モデルのdependency groupと、モデル族ごとの推論backend

- 状態：実装済み（一部）（2026-11-22）。M01–M03、V01–V04、C03はdone。**T07（全件回帰）は2026-11-23に通過した（終了コード0、1036秒）。状態の正本は`tasks/T07.yaml`、結果は`tasks/evidence/T07.json`**。serving frameworkは採らず、ONNXは既定にしていない
- 関連：[ADR-0067](0067-m7-plan.md)、[ADR-0068](0068-temporal-orchestration.md)、ADR-0003（依存の固定）、ADR-0034（5ケース）、[07-serving](../../design/07-serving.md)、[10-security](../../design/10-security.md)
- 仕様：[16-serving-backends](../../design/16-serving-backends.md)

## 背景

現在の推論は、ケースごとの`Predictor`（`interfaces/predictor.py`）が、モデルと前処理を一体でロードする。モデルの形式は、sklearn（skopsの型allowlist）、PyTorch（safetensors）、推薦（pickle無効の数値配列）。オンラインとバッチは同じ`Predictor`を使う。表形式のモデルはsklearnのみ（IsolationForest・LogReg・HistGradientBoosting）。依頼は、(1)表形式のdependency groupにXGBoost・LightGBMを入れること、(2)REST・非同期の推論に、モデルごとに適切なライブラリを選ぶこと。

## 決定

### A. dependency group `tabular`（M01）

- `[dependency-groups] tabular = [xgboost, lightgbm]`を足し、`default-groups`へ加える。版は、Z01で両environments（arm64・x86_64）の解決を確認してから`uv.lock`へ固定する。解決しない環境は「未確認」と明記する（ADR-0003と同じ）。
- **保存はnative形式だけ**：XGBoostはUBJSON（またはJSON）、LightGBMはtextの`save_model`。**pickle・joblibを書かず、読込も拒否する。** 前処理は従来どおりskopsのPipeline、boosterはnative形式のファイルで、`Predictor`が合成する。形式・拡張子・壊れたファイルの検査を持ち、型のallowlistはコード実行の安全の全体を保証しない（10-security）ことを明記する。
- **決定的に**：seed・`n_jobs`（スレッド数はprofileの上限）・`tree_method`等のparamsを契約で固定する。同一機種の同一環境でだけ予測digestの一致を検査し、機種をまたぐ一致は主張しない。
- groupが無い環境では、理由コードつきのnonzeroで失敗する。**別のモデルで黙って続行しない。**
- OS側の依存（OpenMPのruntime等）が要るかはZ01で確認する。要る場合の導入は**人が行う**（setupは勝手にbrewしない）。doctorが検出して手順を出す。
- **モデルの追加はfraudとforecastに限る**（M02・M03）。anomalyの契約（IsolationForestと距離スコア）、recommendation・vision・nlpは変えない。禁止特徴・時点整合の分割・基準は不変で、dev評価（Average Precision／MAE）だけを使う。受入評価は実行しない。

### B. 推論backendの契約（V01）

- `InferenceBackend`（`interfaces/backends.py`）：`load(bundle)`・`warmup()`・`predict(batch)`・`info`（ライブラリ・版・形式・スレッド制限）。`Predictor`の`validate`・`predict`の型と、オンラインとバッチが同じ実装を使う規則は変えない。
- **候補に記録する。** `candidate.v2`が`inference_backend`（ライブラリ・版・形式）を持つ。ロード時に、記録と実際が違えば拒否する。未登録のbackend・任意のmodule pathは拒否する。M5で固定した`candidate.v1`は、`legacy` backend（現在のロード経路）として、そのまま検証・ロードできる。
- **選定は測定で行う**（V01）。モデル族×候補ライブラリで、遅延・RSS・予測の一致を測り、選定表に残す。測定していない値で採用を決めない（`not_measured`と書く）。

### C. モデル族ごとの初期の見立て（Z01・V01で測って確定する）

| モデル族 | 現在 | 候補 | 初期の見立て（未測定） |
|---|---|---|---|
| sklearnの木・線形（anomaly・fraud・forecastの基準） | skops＋sklearn | sklearn native / ONNX Runtime | sklearn nativeを維持。ONNXは測定で一致と利得が示された場合だけ |
| XGBoost | （新規） | native booster / ONNX | nativeのbooster（`inplace_predict`等） |
| LightGBM | （新規） | native booster / ONNX | nativeのbooster |
| 推薦（item-item・SVD） | NumPy配列 | NumPy・SciPyの疎行列 | 現行の行列演算を維持。推論専用のライブラリは不要 |
| 画像の小型CNN・MobileNet | PyTorch＋safetensors | PyTorch / ONNX Runtime | **測定で決める**（遅延・RSS・一致）。ONNXなら学習と変換はPyTorch、推論はONNX Runtime。custom op・外部dataは拒否 |
| NLP（TF-IDF＋LogReg／MiniLM） | sklearn・sentence-transformers | sklearn / ONNX Runtime＋tokenizers | TF-IDF＋LogRegは維持。MiniLMは測定で決める |

### D. REST・非同期・バッチの3経路

- **同期のREST**（既存）：FastAPIのrouterとworker。重い推論はイベントループから分離する。backendは差し替わるが、durable記録（記録できなければ503）・冪等キー・release選択は変えない。
- **非同期のREST（job方式、V04）**：`POST /v1/jobs`（202とjob id）・`GET /v1/jobs/{id}`・`DELETE /v1/jobs/{id}`。実体はTemporalのworkflowで、activityは**routerを通して**推論する（release・割付・durable記録・起動モデル数の規則を保つ。非同期のために別のモデルを常駐させない）。上限（同時job数・入力の大きさ・結果の保持期間）を超えると明示的に拒否する。入力・結果の本文はログ・イベントに残さず、digestと参照だけを持つ。
- **バッチ**（J05）：workflow。chunkのcheckpoint・行ID・manifestの原子的確定は既存の契約のまま。
- 3経路の結果が、同一入力で一致することを検査する（V04-S2）。

### E. serving frameworkは既定で採らない

BentoML・MLServer・Triton・Ray Serve・TorchServe・KServeは、V01で評価して理由を残す。却下の理由は、単一Mac・loopback、既存のrouter・Blue/Green・A/Bとの重複、推論記録をdurable化してから応答する規則、起動モデル最大2、追加のprocessとRSS。採る場合も、人の確認を要する。

## 却下した案

| 案 | 却下の理由 |
|---|---|
| 全モデルをONNXに統一 | 変換の一致が保証されない。木のモデルはnative推論で足りる見込み。測定してから決める |
| 非同期専用の常駐worker | 起動モデル最大2の規則と、release・割付を迂回する |
| joblib・pickleでboosterを保存 | 禁止（10-security）。native形式がある |
| 5ケースすべてに表形式モデルを足す | 契約・基準が異なる。必要なケースだけ（fraud・forecast）に限る |

## 影響

- **契約**：`candidate.v2`（backend記録）、experiment契約v2（許可する変更）。v1は不変（C03）。
- **M5の候補**：`legacy` backendで、予測digestが変更前と一致することを検査する（V02-S1・V03-S1）。
- **依存**：`xgboost`・`lightgbm`は`tabular`、`onnxruntime`はV03の測定で採る場合だけ別のgroupとして足す。
- **受入**：新しい候補の受入評価は、人が閾値を決めた後。同一holdoutの累計10候補を消費しない（M5は12件、各ケース残り8）。

## 未確認（Z01・V01で確かめる）

両environmentsのwheel、OpenMPの要否、スレッド制限の効き、native形式の読込の安全、各ライブラリのimport時間とRSS、推論のlatency、ONNX変換前後の一致。**設計時点で測定していない。**

## 結果（2026-11-22）

### task の状態

| task | 状態 | 主な出所 |
|---|---|---|
| M01（tabular group・native保存） | done | `tasks/evidence/M01.json` |
| M02（fraudにXGBoost・LightGBM） | done | `tasks/evidence/M02.json`（受入評価は実行していない） |
| M03（forecastにLightGBM・XGBoost） | done | `tasks/evidence/M03.json`（受入評価は実行していない） |
| V01（backendの契約と選定表） | done | `tasks/evidence/V01.json`、[m7-serving-selection](../report/m7-serving-selection.md) |
| V02（表形式・推薦・sklearnのbackend） | done | `tasks/evidence/V02.json` |
| V03（画像・NLPのbackend） | done | `tasks/evidence/V03.json` |
| V04（非同期推論API） | done | `tasks/evidence/V04.json` |
| C03（契約の新版） | done | `tasks/evidence/C03.json` |

### 実装した範囲

- dependency group `tabular`（xgboost 3.4.1・lightgbm 4.7.0。両environmentsで解決）。`default-groups`に加えた。保存はnative形式（XGBoost: UBJSON/JSON、LightGBM: text）。pickle・joblibは書かず読まない。
- `candidate.v2`が`inference_backend`（kind・library・version・format）を記録し、ロード時に照合する。未登録のbackendとmodule pathは拒否する。M5の`candidate.v1`は`legacy`で、予測のdigestが変わらないことを検査した（V02-S1、V03-S1）。
- fraudとforecastに、xgboostとlightgbmの候補（`STAGE_MODELS`）。fraudとforecastのbooster候補は、Pythonの`freeze_candidate(..., pipeline=pipeline_provenance(...))`で`candidate.v2`として固定できる（M02・M03のtest）。**CLIの`factory candidate freeze --model xgboost|lightgbm`は`pipeline`を渡さないため、`provenance_missing`で拒否する**（CLIの配線は未実装）。
- `/v1/jobs`（`--jobs on`のserving workerだけが提供）。activityはroutedの推論。`/v1/jobs`のjob状態は`queued`→`running`→`succeeded`・`failed`・`cancelled`・`expired`（成功したjobへのDELETEは結果を消し、`deleted`になる）。
- backendの登録：sklearn・xgboost・lightgbm・numpy（既定）、torch（既定：cnn・minilm）、onnxruntime（任意。arm64のみ）。

### 測定した値（出所は[m7-serving-selection](../report/m7-serving-selection.md)とm7-spike）

| 項目 | 値 | 出所 |
|---|---|---|
| XGBoost native `inplace_predict` batch-1 p50 | 0.033 ms（ONNXは0.005 ms） | spike S4-09、S4-10 |
| LightGBM native batch-1 p50 | 0.023 ms（ONNXは0.006 ms） | S4-11、S4-12 |
| LogisticRegression（sklearn native / ONNX） | 0.074 ms / 0.004 ms、RSS 194 / 58 MiB、最大差1.8e-07 | S4-02、S4-03 |
| 小型CNN（PyTorch / ONNX） | batch-1 p50 0.085 ms / 0.038 ms。RSS 344 / 146 MiB。**重みは乱数** | S4-15、S4-16 |
| MiniLM（PyTorch / ONNX） | batch-1 p50 2.287 ms / 1.520 ms。32文のbatchでONNXは遅い | S4-17、S4-18 |
| HistGradientBoosting のONNX変換 | failed（skl2onnx 1.20.0とonnx 1.23.2の組合せ） | S4-05、S2-41 |
| TF-IDF＋LogReg | **not_measured**。`legacy`のまま | S4-19 |

### 計画との違い・採らなかった・限界

- **serving frameworkは採らなかった。** BentoML・MLServer・Triton・Ray Serve・TorchServe・KServeは、インストールも測定もしていない。採らない理由は、単一Mac・loopback、既存のrouter・Blue/Greenとの重複、durable記録の規則などからの**設計上の判断**（測定の結果ではない）。
- **nativeを既定にした。** ONNXが遅延・RSSで勝つ族があっても（上の表）、既定は変えていない。理由は測定ではなく設計判断（bit一致のdigest・x86_64・変換工程の不要。[m7-serving-selection](../report/m7-serving-selection.md) 3.2）。
- ONNX Runtimeは、x86_64のmacOS wheelが1.23.2より後に無いため、arm64のmarkerを付けた。x86_64はnativeの経路だけ。
- torchと表形式boosterを同じprocessで使わない。torchをimportした後にbooster（xgboost・lightgbm）を学習するとSIGSEGVで落ちた（S2-33、S2-34）。このため、boosterは`python -I`の子processでだけ動かす（`registry.guard_process`がtorch importを検査する）。
- ONNXの変換テストは、locked環境では実行していない（[引継ぎ](../handoff/2026-11-21.md)の未解決8）。
- 機種をまたぐ学習の再現は未測定（同一機種の同一環境だけを主張する）。
- x86_64（Intel Mac）の実行は未測定。
- 推薦の行列と、TF-IDF＋LogRegの実Predictor経由の測定は未実施。
- 候補の受入評価は実行していない。M02・M03の候補は未評価として記録される。M5の候補（12件、6ケース×2）は変えていない。

## 履歴

- 2026-11-20：提案。
- 2026-11-22：結果を記録（K05）。M01–M03・V01–V04・C03はdone、当時T07は未実施（2026-11-23に通過）。
