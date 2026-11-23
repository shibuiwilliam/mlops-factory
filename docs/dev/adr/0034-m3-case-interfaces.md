# ADR-0034: M3の並列化とケース共通の入口・入出力の固定

- 状態：採用（2026-11-15、M3の開始時、オーケストレータ）
- 実装：
  - `src/mlops_factory/interfaces/cases.py`（5ケースのrequest/response契約、時刻の正規化）
  - `src/mlops_factory/cases/__init__.py`（ケースpackageの入口、`case_module`）
  - `src/mlops_factory/pipelines/{stage,runner}.py`（DVC工程の振分け、params・depsをケースpackageから読む）
  - `src/mlops_factory/interfaces/predictor.py`（6ケースのloaderを登録、未実装は`PredictorLoadError`）
  - CLIの`candidate freeze`・`eval propose-thresholds`・`smoke`
- 検査：`tests/integration/test_pipeline.py::test_unimplemented_training_is_not_success`、`tests/integration/test_harness.py::test_unimplemented_entry_points_exit_69`（どちらも、adapterのないケースを置いて確かめる形へ書き換えた）
- 関連：ADR-0014（並列開発）、ADR-0021（anomalyのadapter）、ADR-0024（受入評価器）、ADR-0033（検証の範囲）

## 背景

m3.mdは、残り5ケース（U02–U06）を直列に並べていた。理由は、ケースを追加するたびに共有fileを書き換える必要があったためである。対象の共有file：

- `pipelines/stage.py`の工程の振分け
- `pipelines/runner.py`のparamsとdeps
- `interfaces/predictor.py`のloader
- CLIの`freeze`・`smoke`・閾値草案（anomaly専用）

また、受入評価器（G02）の`CaseAdapter`は、anomalyの1行1recordの形しか持たない。fraud・forecast・recommendationの推論には、予測時点までの履歴が要る（design-decisions §2.2）。その履歴を誰がどう組むかが決まっていなかった。

## 決定

### ケースpackageの入口（共有fileを書き換えずにケースを足す）

ケースは`mlops_factory.cases.<case>`のpackageとして、決まった入口を持つ（`cases/__init__.py`のdocstring）。

| 入口 | 内容 |
|---|---|
| `__init__.py` | `STAGE_DEPS`・`PARAMS`・`PARAM_NOTES`・`MODELS`・`DEFAULT_MODEL` |
| `.pipeline` | `train`・`predict_dev`・`open_tracking` |
| `.candidate` | `freeze_candidate` |
| `.predictor` | `load` |
| `.evaldata`（任意） | `dev_inputs` |
| `mlops_factory.testing.<case>` | `run_smoke` |

共有コードはこの入口だけを使う。

- DVC工程は`case_module(case, "pipeline")`を呼ぶ。moduleがなければ従来どおり終了コード69で失敗する。
- runnerは、ケースpackageが`PARAMS`・`STAGE_DEPS`を持てばそれを使う。持たなければ既定の表を使う（anomalyは既定の表のまま。6ケースの`dvc.yaml`・`params.yaml`が変わらないことを確かめた）。
- loaderは6ケースを先に登録した。そのケースのpackageがまだなければ、`PredictorLoadError`（not implemented yet）で拒否する。別のmoduleの欠落は、従来どおり読込みの失敗として扱う。
- CLIの`candidate freeze`・`eval propose-thresholds`・`smoke`は、ケースの入口を探して呼ぶ。
  - 入口がなければ終了コード69になる。
  - `propose-thresholds`は、ケースが返す`metric_params`・`clusters`・`blocks`・`days`・`dev_row_ids`をそのままG01の草案に渡す。

### 入出力の固定（`interfaces/cases.py`）

5ケースのrequest/responseを、field・dtype・上限・履歴の規則として先に固定した。各ケースの束の`schema/input.json`・`schema/output.json`は、この文書と同一にする。

| case | request | response |
|---|---|---|
| fraud | 取引（時刻・顧客・端末・金額）と、顧客と端末それぞれの過去30日の履歴（規則H1–H3） | `fraud_score`・`threshold`・`review_recommended`・`policy` |
| forecast | 起点・horizon（1h）・対象時間の暦・過去336時間の観測（規則F1–F3） | `target_time`・`prediction`・`fallback` |
| recommendation | 顧客ID・国・as_of・k・顧客自身の過去明細（未清掃、規則R1–R3） | `items`・`scores`（一覧）・`fallback` |
| vision | 28×28・8bit灰色のPNG（base64、16 KiB以下、規則V1） | `label`・`score_0`..`score_9` |
| nlp | 本文（1〜2,000文字、規則N1） | `spam_score`・`threshold`・`label` |

**履歴はrequestに入れる**。designの「予測時点までの履歴参照」を、呼出し側が組んだ履歴としてrequestに含める。理由：

- Predictorは純粋な関数のままにできる。オンラインとbatchと受入が同じ`predict`を呼ぶ（S01・S03）。
- 漏洩の検査を両側で行える。
  - Predictorは、予測時点以後の履歴と、予測時点より後に観測されたlabelを拒否する。
  - 信頼側のbuilderは、それらをrequestに入れない。

### 誰が履歴を組むか（二つの独立な実装）

- **エージェント側**：各ケースのpackage（U02–U06）が、devの予測・batch入力・テストのためにrequestを組む。
- **信頼側**：受入評価器（G04、`evaluation/`）が、operatorの受入行から自分のコードでrequestを組む。エージェント側のコードはimportしない。

二つが同じ規則を独立に実装し、U07で、同じデータについて同一のrequestを作ることを照合する。学習時の特徴（vectorizedに計算してよい）とrequestから計算する特徴の一致は、各ケースが確かめる（devの予測fileと、requestに対するPredictorの出力の一致）。

### taskの分け方と並列化

- **batch 1**（並列6）：
  - G04：信頼側のbuilderとadapter、評価器の新版
  - U02–U06：ケースのadapter
  - `allowed_paths`は重ならない。
  - U04だけがS03の`batch/run.py`に一覧型の出力を足す。終わったらS03・S05を再検証する。
- **batch 2**：U07。5ケースの固定候補をG02+G04で受入評価する縦断と、builderの相互照合、6ケースのsmoke。
- **回帰**：T03（M3の全件）。

m3.mdの直列の依存（U02→U03→…）は、共通の入口と入出力の固定によって不要になったので外した。U05・U06は、B02のvision/nlp依存groupに依存する。

## 影響

- H01とP01のテストは、未実装の例としてfraudを使っていた。U02の完了後にも成り立つよう、adapterのないケースを置いて確かめる形に書き換えた。H01とP01は、batch 1の後に再検証する。
- 評価器のdigestは、G04が`interfaces/cases.py`を含めるため変わる。anomalyの既存の評価報告と証拠は書き換えない。新しい版として登録する。
- ケースの評価閾値（`min_improvement`等）は、anomaly以外は未決である。受入評価は機構として動くが、判定はinconclusiveになる。決定は人が行う（evaluation_owner、business_owner）。

## 検証

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_pipeline.py \
  "tests/integration/test_harness.py::test_unimplemented_entry_points_exit_69" tests/integration/test_smoke.py \
  tests/integration/test_serving.py tests/integration/test_threshold_cli.py
```

- 6ケースの`pipelines/<case>/{dvc.yaml,params.yaml}`を一時directoryへ再生成し、既存のfileと同一であることを確かめた（2026-11-15）。
- `uv run --frozen factory task plan --max-parallel 6`がbatch 1（G04・U02–U06）・batch 2（U07）・回帰T03を出すことを確かめた。
