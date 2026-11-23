# ADR-0036: 不正検知ケースのアダプタ（as-of履歴特徴・金額ルール・重み付きモデル・日次レビュー上限）

- 状態：採用（2026-11-15、U02）
- 実装：`src/mlops_factory/cases/fraud/{__init__,features,requests,models,artifacts,threshold,devmetrics,pipeline,candidate,predictor,evaldata}.py`、`src/mlops_factory/testing/fraud.py`、`pipelines/fraud/{dvc.yaml,params.yaml}`（`runner.render`で再生成）
- 前提：共有interfaceは変更していない（ADR-0014・ADR-0034）。request/responseは`interfaces/cases.py`（規則H1–H3、`input_schema("fraud")`・`output_schema("fraud")`）、loaderは`interfaces/predictor.py`の登録済み`LOADERS["fraud"]`、dev予測fileの配置と列は`interfaces/evaluation.py`。R01のMLflow adapter（ADR-0015）、R02の候補固定（ADR-0016）、P01のDVC DAG（ADR-0013）、D01の合成生成器（ADR-0010）、D02の分割と時点整合（ADR-0011）、G01の指標library（ADR-0022）を使う。構成はanomaly（ADR-0021）にそろえ、他ケースのpackageはimportしない（決定的なskops writerは`cases/fraud/artifacts.py`へ複製した）。

## 背景

fraudケース（本プロジェクトの合成取引`fraud-transactions-v1`、fraud-gen/1.0.0）は、金額ルール（現行の方法）を基準、class weight付きLogisticRegressionとHistGradientBoostingを比較とし、Average Precisionと日次レビュー上限内のrecallで比べる（docs/design/04-cases-data.md、`contracts/cases/fraud/experiment.yaml`）。ラベルは既定で7日後に開示され、一部は未到着、一部は訂正される（ラベルイベント`transaction_id, label, observed_at, version`）。データ契約は`transaction_id`・`is_fraud`・`fraud_scenario`・`label_available_at`・`label_never_arrives`を入力禁止とし、履歴特徴は予測時点より前の取引と、予測時点までに観測されたラベルだけを使うことを求める。日次レビュー容量と損失単価（`missed_fraud_cost`）はbusiness_ownerの未決事項（`business.yaml`の`loss_assumptions`が`unknown`）である。

## 決定

### 入力とラベル（`features.py`、`fraud-features/1`）

- params `features`は生の入力4列（`tx_time` time・`customer_id` group・`terminal_id` group・`amount` feature）。データ契約と照合し（`data.validate.check_feature_columns`、禁止・目的変数・id・label_meta列を足すと`LeakageError`）、契約が禁止5列のどれかを禁止から外した場合、役割が変わった場合も拒否する。禁止列は選択の前に**明示的にdrop**し、結果を再検査する。
- ラベルは真値列`is_fraud`からは読まない。split工程が`work/fraud/split/`へcopyしたラベルイベントから読み、`split.json`のdigestと照合する。イベントは、未知の取引・0/1以外・取引より前の観測・同じversionの重複・versionの順と観測時刻の順の逆転を拒否する。

### as-of履歴の集計（二つの独立な実装）

- 時刻tの取引について、顧客（端末）の履歴は`t - 窓 <= tx_time < t`の**他の**取引（H1：同時刻の取引も含めない）。履歴のラベルは、t以前に観測されたversionがあるときだけ、その最新versionで数える（H2/H3：未観測・未到着は陰性でも陽性でもない「不明」、後日の訂正は先取りしない）。
- 集計は整数：窓ごとの件数`n`、金額の合計（整数cent、`cents`）、ラベル既知の件数`labeled`、不正ラベルの件数`fraud`。件数窓は1/7/30日、ラベル窓は14/30日。
- 学習とdev予測は**vectorized**（`history_aggregates`）：顧客・端末のgroupごとに、request×履歴の密な比較を区切って整数の行列積で合計する。ラベルは「最初のversionで既知になる、後のversionで値が変わる」差分として、観測時刻`<= t`の条件付きで足す。
- Predictorは**requestから**計算する（`entry_aggregates`）：builderがas-ofで解決したラベルをそのまま使う。
- どちらも同じ`assemble`で特徴行列（float64）にする。整数の集計は二つの実装で完全に一致し、浮動小数の変換は要素ごとの演算だけ（batchの大きさで値が変わらない）。金額は`AMOUNT_CAP = 1e9`で飽和させ（特徴とcentの両方）、int64の合計と有限な特徴を保つ。
- 特徴（18列）：金額、時刻（時・夜間0–6時）、顧客の1/7日件数、7/30日平均金額、金額と平均の比（7/30日、逆比30日）、顧客の14日不正件数と14/30日不正率、端末の1/7日件数、端末の14日不正件数と14/30日不正率。30日の件数とラベル既知件数は特徴にしない：データの最初の1か月は履歴が切れているため、早いtrain行と後の行で理由なく尺度が変わる（初版のfixture・35日で観測：train行の顧客30日件数の平均22.6、dev行80.1）。

### 時点整合の漏洩検査（`check_point_in_time`）

- train工程は二つの検査を行い、どちらかが1件でも違えば`LeakageError`で、何もfitしない。
  - **切り詰め検査**（`check_point_in_time`）：決まったprobe行（train・devから等間隔に60行ずつ、分割境界の前後10行ずつ、liteで138行）について、vectorizedの集計を、**その時刻で切り詰めたデータ**（その顧客・端末の、より前の取引と、それまでに観測されたラベルversionだけ）からbuilderで組んだrequestの集計と比べる。builder自身が未来を使わないことの検査。
  - **全行の照合**（`check_request_parity`、レビュー指摘2）：**fitするtrain行すべてとdev行すべて**について、vectorizedの集計を、その行のH1–H3 requestを配信と同じparserで検証・解釈した集計と比べる。parserは予測時点以後の履歴と予測時点より後に観測されたラベルを拒否するので、一致すれば、その行の特徴はrequestが運べない情報を使っていない。requestは256件ずつ組んで捨てる（liteで12,484行、train工程全体で約60秒）。fitしない行（burn-in・ラベル不明）は特徴が使われないので照合しない。
  - probeだけでは、probe以外の行への漏洩（例：最終ラベルを端末の14日不正件数に入れる）を見逃した（fixtureで4,096行中2,901行が漏れても学習が通った）。全行の照合で止まる（テスト）。

### 学習の目的変数（`pipeline.prepare`）

- 学習のcutoffはtrainの最後の取引時刻。目的変数は、cutoffまでに観測されたラベルの最新version（as-of）。cutoffより後に届くラベル・届かないラベルの行は**除外して件数を記録**し、陰性にしない（`excluded_label_after_cutoff`・`excluded_no_label_event`、両者の和は分割manifestの`train_labels_unavailable_at_train_end`と一致）。cutoffの後に訂正された目的変数の件数も記録する（`labels_corrected_after_cutoff`）。
- 最初の7日（`burn_in_days`）の行はfitしない（履歴がデータの開始で切れているため、件数`excluded_burn_in`を記録）。fitした行のrow id集合のdigestを`train.json`とMLflow paramに残す。

### 基準と比較（`models.py`）

- `amount-rule`（`amount_threshold_rule`、json）：score＝金額（飽和後）。何もfitしない。
- `logreg-weighted`（skops）：StandardScaler＋LogisticRegression（`class_weight="balanced"`、`C=1`、lbfgs）。scoreは係数から特徴ごとに要素演算で計算した`expit(z)`（BLASの行列積を使わないので、batchの大きさで値が変わらない）。
- `hgb-weighted`（skops）：HistGradientBoostingClassifier（`class_weight="balanced"`、`learning_rate=0.05`、`max_iter=100`、`max_leaf_nodes=8`、`min_samples_leaf=40`、`l2_regularization=1`、early stoppingなし＝ラベル付きのtrain行を無作為に取り置かない、`random_state`は実験契約の`seeds[0]`）。scoreは`predict_proba[:, 1]`。最初の設定（200回・葉15・葉の最小20）は初版のfixtureでtrainのAP 1.0（過学習）、devのAPが基準を下回った（0.234対0.253）。
- scoreはすべて「大きいほど不正らしい」（`FRAUD_SCORE_DIRECTION`）。列名`FEATURE_NAMES`付きでfitし、`feature_names_in_`が入力列を強制する。skopsの承認済み型allowlistはHGBが`sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor`だけ、LRは空（Pipeline・StandardScaler・LogisticRegressionはskopsの既定で信頼される）。書いたarchiveは読み戻して同じscoreになることを確かめる。zipの日時と`__id__`を正規化し、同じtrialの再実行は同じbytesになる。
- **OpenMPを1 threadに制限**（`threadpoolctl`、scikit-learnの依存として既にlock済み）：他の実装役が並列に動く高負荷のMacで、HGBの0.4秒のfitが158秒（CPU 25秒）になった。thread数は結果を変えない（制限の有無でdevのscoreが一致、テスト）。fit・推論の両方で制限する。OpenMPのthread数はthreadごとの設定（libomp：あるPython threadの制限は別のthreadから見えない、2026-11-15に確認）なので、`OneThread`はthreadごとの参照数で管理する：最初の利用者が制限し、最後の利用者が元の値に戻す。重なった利用者がどの順に抜けても元に戻る（レビュー指摘3：独立のlimiterを交互に抜けると、processのOpenMPが1 threadのまま残った）。

### 日次レビュー上限と閾値（`threshold.py`）

- `daily_review_cap = max(1, ceil(review_share × devの1日あたり取引数の中央値))`、`review_share = 0.02`。閾値は、**どのdevの日も**`score >= 閾値`の件数が上限以下になる最小の観測値。同点は分割しない。最高値の同点群だけで上限を超える場合は、最高値の次のfloat（devの推薦0件）。ラベルは使わない。
- **`review_share`・`daily_review_cap`は提案値**（`review_cap_status: proposal_pending_business_owner`）、閾値はそこから導いた値（`threshold_status: derived_on_dev_from_the_proposed_review_cap`）。`params.yaml`に注記し、`threshold.json`・MLflow param・候補の`inference_config`へ同じ状態を記録する。
- **状態は保護された契約からだけ導く**（`pipeline.human_decisions`、レビュー指摘1）。上限の状態は`autonomy.yaml`の`human_decisions`の項目`daily-review-cap`（owner business_owner）：なければ・pendingなら提案値、decidedなら`value_ref`の`train.review_share=<値>`がparamsと一致するときだけ`approved_by_business_owner_<決定日>`（閾値は`derived_on_dev_from_the_approved_review_cap`）。paramsの`*_status`は、導いた状態と同じでなければ`TrainError`（エージェントが書けるparamsで「承認済み」を名乗れず、決定後に「pending」が残っても止まる）。`freeze`も契約から導き直し、`threshold.json`の状態と違えば`FreezeRefused`（`inconsistent_inputs`）。契約はtrainのdepsとcode digestに入るので、学習後に契約が変われば`source_mismatch`で固定を拒否する。

### 損失単価（未承認の合成仮定）

- `missed_fraud_cost = 20`（1件のレビューを1とする相対単位）、`missed_fraud_cost_status: synthetic_assumption_pending_business_owner`。train工程は`business.yaml`を読み、`unknown`のあいだは提案値として記録し、業務責任者が値を決めた後は状態を`decided_in_business_contract`とし、値がparamsと食い違えば`TrainError`で止める。
- 損失は報告するだけで、閾値・上限の選択には使わない（単価を変えても閾値は同じ、テストで確認）。`assumed_loss_per_day = (推薦件数 + 単価 × 見逃した既知の不正) / devの日数`。

### dev指標（`devmetrics.py`）

- G01の指標library：`average_precision`、`recall_at_daily_review_cap`（各日のscore上位`review_cap`件、`y_true`は`[label, day]`）、`recall_at_threshold`（凍結した閾値以上の割合、`recall_at_alert_rate`の閾値モード）。
- devのラベルは成熟後の見方（記録された最新version）。ラベルのないdev行は「不明」として指標から外し、件数を記録する（`dev_labels.unlabelled`、MLflow `dev.unlabelled_rows`）。
- 行0件・単一class・評価契約の`min_samples`（陽性50・陰性50）未満は`status="inconclusive"`・`value=None`で、0にしない（「極少class」）。inconclusiveの指標はMLflow metricにせず、tag `dev.<metric>.status`を残す。スライス（`new_customers`：予測時点より前の取引が5件未満の顧客、`high_amount`：trainの金額の90%点以上）はAPを同じ規則で記録する。
- **選択的レビューの偏り**：スライスの部分（高額/その他、新規/既存）ごとの最終的なラベル被覆率を`label_report`に記録し、差が0.1を超えれば`selective_review_suspected`（MLflow tag）。指標はレビューされた母集団を表すことを示し、レビューされなかった行は不明のまま陰性にしない。

### request builder（`requests.py`、エージェント側）

- 既知の取引とラベルイベントから、規則H1–H3どおりにrequestを組む：窓内の**すべての**取引を`tx_time`の昇順（同時刻は取引idの順、idは送らない）で並べ、t以前に観測された最新versionのラベルとその観測時刻、なければ両方null。窓内が`FRAUD_MAX_HISTORY`を超えれば`BuildError`（黙って切り詰めない）。dev予測との一致検査（S7）、batch入力、テストに使う。信頼側（G04）は同じ規則を別に実装し、U07で照合する。

### Predictor（`predictor.py`、`LOADERS["fraud"]`）

- `load`：case・model id、`candidate.json`のdigest、bundleのschemaが`interfaces/cases.py`の文書と同一であること、artifactのdigest、前処理仕様、`inference_config`（閾値・`daily_review_cap`・`score_direction`・`policy`）と`threshold.json`の一致、skopsの型を確認し、違えば`PredictorLoadError`。
- `validate`（`requests.parse_records`）：余分・欠けたfield、型違い（bool・文字列の数値・None）、NaN・Inf・負の金額、不正な時刻、65文字以上のid、256件超・5,000件超の履歴、窓の外（予測時点以後・30日より前）の履歴、昇順でない履歴、片方だけnullのラベルと観測時刻、予測時点より後に観測されたラベル（漏洩）、取引より前の観測を、record番号とfield付きの`InvalidInput`で拒否する（エラー文に値は出さない）。時刻の解釈は1回の呼出し内でcacheする。
- 出力は`{"fraud_score": float, "threshold": float, "review_recommended": bool, "policy": "score_gte_threshold"}`、同じ順・決定的。

### DVC stageとMLflow

- `STAGE_DEPS`：`train`・`predict_dev`はアダプタのmodule（`__init__`・`artifacts`・`devmetrics`・`features`・`models`・`pipeline`・`requests`・`threshold`）と、記録する値を変える共有code（`evaluation/metrics.py`・`interfaces/cases.py`（履歴の窓・時刻の解釈）・`canonical.py`（artifactのbytesとdigest）、レビュー指摘5）。`train`はさらに契約4つ（autonomy・business・data・evaluation）と`.factory/work/fraud/split.json`（ラベルイベントのdigest）、`predict_dev`は`split.json`・`features.json`。`pipeline.code_digest`（trial keyの一部）はworkのfile以外のすべてを含む。工程がimportする他のmodule（契約modelの定義・path・package marker・`InvalidInput`など）は値を変えないものとして理由つきでテストに列挙し、新しいimportが理由なく増えるとテストが失敗する。`candidate`・`predictor`・`evaldata`はDAGに入れない。
- `train`の出力は`work/fraud/model/<baseline|logreg|hgb>/`の`model.json`または`model.skops`・`preprocess.json`・`threshold.json`・`train.json`と、`model/comparison.json`（3モデルのdev指標と基準との差、dev探索の表で受入ではない）。`predict_dev`は`predictions/<model>/dev.parquet`（`row_id`・`score`、ラベル列なし）を書き、推薦件数が閾値を選んだときと違えばfailする。
- MLflow：experiment `fraud`、1モデル1 run、trial keyは入力（features・ラベルイベントのdigest）・特徴列・params（状態を含む）・前処理仕様・code digestから作る（anomalyの回帰と同じく、paramとして記録する非派生の値はすべてkeyに含める）。dataset参照はfeaturesとラベルイベント（train/dev）。signatureは作例（実データではない）から推定した。

### 候補の固定（`candidate.py`）とdev評価入力（`evaldata.py`）

- `freeze_candidate`はanomalyと同じ検査（artifact digest・code digest・分割manifest・FINISHED run）の後、registryに`fraud-<model id>`の数値versionを登録し、`inference_config`（`threshold`・`daily_review_cap`・`score_direction`・`policy`・`review_rule`・`review_share`・各状態・`dev_max_daily_reviews`・`missed_fraud_cost`・`history_days`・`preprocess_version`）で固定する。`DEFAULT_MODEL = "hgb"`。
- `evaldata.dev_inputs`（`factory eval propose-thresholds --case fraud`）：信頼側の分割file（`.factory/data/splits/fraud/`）からdevの成熟ラベル、スライス、cluster（customer_id）、日（UTC）を作り、ラベルのない行を除いて件数を返す。`metric_params`は`recall_at_daily_review_cap.review_cap`＝凍結した上限。

### 調整の経緯（devの探索）

初版（顧客60・35日のfixture）で一度学習して、次の3点を1回だけ変えた。①30日の件数とラベル既知件数を特徴から外す（履歴の切れ目による尺度の違い）、②最初の7日のburn-in、③HGBの正則化（上記）。いずれもfixture（合成、性能の証拠ではない）のtrain/devを見た後の変更で、実データのdevは変更後に1回だけ実行した（下の実測）。実データの結果を見てからの変更はしていない。

## 代替案

- **学習の目的変数に真値`is_fraud`を使う**：運用で知りえないラベル（未到着・cutoff後）を使うことになる。ラベルイベントのas-of viewにした。
- **未到着を陰性として学習・評価**：陽性の見逃しを陰性として学習し、評価では見かけの精度が変わる。除外して件数を記録した。
- **pandasのrolling（時間窓）で集計**：同時刻の取引の扱い（厳密な`<`）と、観測時刻つきのラベルの条件を表しにくく、浮動小数の累積和はrequest側の合計とbit単位で一致しない。整数の密な比較にした。
- **requestと学習で同じ集計関数を使う**：一致は自明になるが、漏洩の独立な検査にならない。集計は二つ実装し、変換（`assemble`）だけ共有した。
- **閾値をdevのラベルで最適化（損失最小など）**：損失単価が未決で、devへの過適合を招く。上限内の最小閾値はラベルを使わない。
- **HGBのearly stopping**：ラベル付きtrain行の一部を無作為に取り置き、時点の構造を壊す。固定回数にした。
- **probe行の切り詰め検査だけ**（当初の実装）：1行ごとに切り詰めたデータでbuilderを組むため全行には向かないが、probe以外の行への漏洩を見逃した（レビュー指摘2）。切り詰め検査はprobeに残し、全行は「その行のrequestとの一致」で照合する（liteで約60秒）。

## 限界

- テストは合成のfixture（`testing/fraud.FIXTURE`：顧客40・端末20・60日、侵害・乗っ取り・カードテストの頻度を上げた）で構造と振る舞いを確かめるもので、性能の証拠ではない。実データのdev指標は探索の値で、受入評価（G02/G04、U07）ではない。生成器は人工的な規則で、実在の金融不正の性能を示さない。
- `review_share = 0.02`・`daily_review_cap`・`missed_fraud_cost = 20`は未承認の提案値。決まれば新しいtrialとして学習し直す。人が決めるまで受入評価はinconclusive。
- `recall_at_daily_review_cap`はラベルのある行だけで各日の上位を数える。ラベルのない行も実際にはレビュー枠を使うので、ラベル欠損が多いと上限内のrecallを過大に見積もりうる（`recall_at_threshold`と`assumed_loss_per_day`は全dev行の推薦件数を使う）。
- 切り詰め検査（builder自身の検査）はprobe行の抽出検査である。全行の照合はbuilderが正しいことを前提にする。fitしないtrain行は照合しない。
- devの`new_customers`スライスは、データの開始から30日以上後のdev期間ではほぼ空になり、inconclusiveになる。
- requestの履歴は30日（interfaceの固定）なので、30日より古い取引は特徴に入らない。`new_customers`のスライス定義（全期間の過去取引数）とは窓が違う。
- 端末侵害の再生（fixture）では、端末の14日不正率の特徴は侵害の後半で平均0.2以上上がったが、学習したHGBのscoreは後半の方が低かった（平均0.117対0.149、2026-11-15に観測）。比較モデルが端末履歴の信号を使えているとは言えない。fixtureの値であり、実データでの評価ではない。

## 実測（2026-11-15、実データ、devのみ）

`uv run --frozen factory pipeline run --case fraud`（終了コード0、5工程すべてを実行、cache hitなし、DVCの記録で18.2秒。loopback MLflow serverは起動していなかったので`.factory/mlflow/mlflow.db`へSQLite直結）。レビュー指摘の修正後に同じcommandを再実行した：13:28Z（終了コード0、`train`・`predict_dev`を実行、`validate`・`split`・`features`はcache hit、60.2秒。code digestが変わったので3モデルとも新しいtrial keyとMLflow run。ただしdvc.yamlの再生成前）、`runner.render`でdvc.yaml・params.yamlを再生成した後の13:30Z（終了コード0、`train`・`predict_dev`を実行、34.3秒。trial keyが同じで、artifactがbyte単位で同じなので既存のMLflow runを再利用＝`mlflow_run_reused: true`）、続けてもう一度（全5工程cache hit、1.0秒）。下の値はどの実行でも同じだった。

- 学習：train 13,540行、cutoff 2026-02-05T23:59:29.576Z。fit 7,977行（陽性66、陰性7,911）。除外：最初の7日2,628行、cutoff後に届くラベル2,614行、届かないラベル321行（合計13,540）。cutoffの後に訂正された目的変数21件。時点整合の検査は、再実行ではprobe 138行の切り詰め検査と、fit行とdev行の全12,484行（7,977＋4,507）のrequestとの照合で通過。状態は契約から導かれ、上限・単価ともpending（`autonomy_contract: pending`・`business_contract: unknown`）。LRは48回で収束、HGBのfitは0.71秒（OpenMP 1 thread）。
- dev：4,507行・12日（1日の中央値373行）、成熟ラベルのある行4,408（陽性164）、ラベルのない行99（除外）。`daily_review_cap = ceil(0.02 × 373) = 8`（提案値）。ラベル被覆の差は最大0.011で、選択的レビューの兆候なし。
- 3モデル（dev探索の値、CIなし）：

| model | AP | recall（日次上限8件内） | recall（凍結閾値以上） | 閾値 | devの推薦件数（最多の日） | 仮定損失/日（単価20） |
|---|---|---|---|---|---|---|
| amount-rule（基準） | 0.1503 | 0.1402 | 0.1402 | 185.45 | 63（8） | 240.25 |
| logreg-weighted | 0.1944 | 0.1585 | 0.0305 | 0.99996 | 9（8） | 265.75 |
| hgb-weighted | 0.1693 | 0.2134 | 0.1220 | 0.8570 | 48（8） | 244.00 |

- スライス：`high_amount`はラベルのある459行・陽性46（`min_samples.positives` 50未満）、`new_customers`は0行で、どちらもinconclusive。
- 読み方：fit行の陽性率0.8%に対しdevは3.7%で、期間により不正の量が大きく違う。凍結閾値の規則は最も混んだdevの日で上限に縛られるため、他の日の推薦は上限より少ない（LRは上位の確率がほぼ1に張り付き、12日で9件）。比較の2モデルはこのdevの点推定ではAPと上限内recallで基準を上回ったが、CIも受入評価（G02/G04、U07）もまだで、仮説の支持とは言えない。実データでの候補の固定は行っていない（request id・予算予約を持つ実行経路がないため、テストの一時projectでだけ固定した）。

## 検証

`tests/integration/test_fraud.py`（U02-S1〜S9）。

- S1：手作りの履歴で窓の境界（ちょうど30日前は含む、1µs古い取引・同時刻の別取引・後の取引は含まない）とラベルの可視性（ちょうどtに観測は既知、1µs後は不明、後日の訂正は使わない）、builderのrequestとPredictor側の特徴の一致。fixture全体でvectorizedの集計とpandasの総当たり計算の一致、ある時刻より後のデータ（金額・端末・ラベル）を書き換えても、それ以前の行の特徴が変わらないこと。未来のラベル1件を見せた集計が漏洩検査で失敗し、そのrow idと列名が出ること、未来に観測される訂正をデータへ足しても特徴が変わらないこと、train工程に組み込んだ検査がfitの前に止めること、未来のラベルを持つrequestの拒否、取引より前に観測されたラベルの拒否。
- S2：fit行・陽性/陰性数・除外件数（未到着＝生成器の`label_never_arrives`、cutoff後の到着）・訂正件数・row id digestを分割fileから独立に再計算して一致、分割manifestのfactとの一致、devの指標が成熟ラベルのある行だけを数えること。未到着ラベルを「cutoff後に陰性として届く」に変えてもモデルbytesが同じで、「cutoffに陰性として届く」に変えると変わること（検査が空振りでない）。nullを0に変えたrequestでは端末の不正率が下がる（Predictorが不明と陰性を区別する）。
- S3：7日遅延の下で、builderの履歴が独立計算と一致し、ラベルのある履歴は7日以上前の取引だけ、除外がcutoffの前7日に限られること。10日遅延の再生で除外が増え、10日以内の履歴にラベルがないこと。端末侵害（14日間の全取引が不正、train/devの境界をまたぐ）で、端末の14日不正件数が独立計算と一致し、不正率が侵害の開始7日後から上がること、dev指標が予測fileと成熟ラベルからの再計算と一致すること。devの陽性3件で全指標がinconclusive（`rare class: 3 positives < min_samples.positives 50`、MLflow metricなし）、単一class・0件もinconclusive。上位30%の金額だけがレビューされる再生で、fit行がレビュー済みの行だけで、devの指標の件数がラベルのある行だけになり、`selective_review_suspected`が記録されること（通常のfixtureでは記録されない）。
- S4：上限が`ceil(0.02 × 中央値)`、dev予測fileから再計算した日ごとの推薦件数が上限以下で閾値が最小、bundle・Predictorの閾値と推薦、devのAPと上限内recallの再計算、`evaldata.dev_inputs`が凍結した閾値・上限・成熟ラベル・cluster・日を返しG01の草案（`propose_thresholds`）が作れること、基準との差の表、乱数・同点のscoreでの選択の性質。損失単価が`business.yaml`で未決のまま、params・`train.json`・MLflow・`inference_config`に提案値と状態があり、`assumed_loss_per_day`が定義どおりで、単価を変えるとtrialと損失は変わるが閾値・上限は変わらないこと、契約で値が決まった後の食い違いの拒否。
- S5：実DVCで5工程を実行し、3 runのparam・metric・dataset（featuresとラベルイベント）・artifact digest・signature・予測fileの列、2回目は全工程cache hitでrunが増えないこと。
- S6：固定候補の検証、bundleのschemaが`interfaces/cases.py`の文書とbyte単位で同一、`resolve_loader`とS01の`serving.loader.load_predictor`によるload、出力のfieldの順と型、壊したbundle・別caseのmanifest・閾値を書き換えたmanifestの拒否。不正なrequest 37種の拒否（record番号・field・理由、値を出さない、入力を変更しない）、件数超過、空の履歴とちょうど30日前・ちょうどtに観測の受理。
- S7：全dev行のrequest（H1–H3を独立計算と照合）からPredictorが計算した特徴がpipelineの特徴と完全一致し、3モデルのscoreがdev予測fileと完全一致（batch 256件と1件で同じ）。
- S8：S01の推論workerにHTTPで48件を送り、ローカルのPredictorと同じ値、S02の推論記録（requestの状態とrecordごとのevent）が残り、値（marker）がlog・eventに出ないこと。S03のbatchが同じ値を出し、serverが拒否するrecordはbatchの失敗行になること。
- S9：`factory smoke --case fraud`が一時projectで縦断し、3候補がserving loaderで読め、builderのrequestへの予測がdev予測fileと一致し、一時directoryが消えること。
- レビュー指摘の回帰（2026-11-15）：
  - `test_params_cannot_record_a_human_decision`（指摘1）：paramsが「承認済み」「決定済み」を名乗ると`TrainError`で何も書かないこと。`business.yaml`で単価、`autonomy.yaml`の`daily-review-cap`で上限が決まると、学習済みモデルの固定は`source_mismatch`で拒否、pendingのままのparamsも、決定と違う`review_share`も拒否されること。状態を省いたparamsでは、`threshold.json`・`train.json`・MLflow・`inference_config`に契約から導いた状態（`approved_by_business_owner_2026-11-16`・`decided_in_business_contract`）が入ること。`check_decisions`が契約と違う状態を拒否すること。
  - `test_a_leak_in_any_fitted_or_dev_row_stops_training`（指摘2）：probe以外のtrain行・dev行へ最終ラベルを漏らす集計は、probeの切り詰め検査を通るが、全行の照合でtrain工程を止め、何も書かないこと。
  - `test_one_thread_limits_restore_in_any_order`（指摘3）：重なった制限をどの順に抜けても、入れ子でも、別threadの制限でも、元のthread数に戻ること。制限の有無でHGBのscoreが一致し、dev予測fileと一致すること。
  - `test_time_strings_with_newlines_or_non_ascii_digits_are_rejected`（指摘4、`parse_time`はオーケストレータがASCII限定・fullmatchへ修正）：末尾の改行、アラビア・インド数字、全角数字、先頭の空白、小文字の`t`を含む`tx_time`・履歴の`tx_time`・`label_observed_at`が`InvalidInput`で、エラー文に値が出ないこと。
  - `test_stage_deps_cover_every_imported_module_that_changes_values`（指摘5）：新しいprocessで工程のmoduleをimportし、読み込まれたproject内のmoduleが、depsか理由つきの一覧のどちらかに入ること。`interfaces/cases.py`・`evaluation/metrics.py`・`autonomy.yaml`を変えるとcode digestとtrial keyが変わること。
  - 指摘6（`recall_at_daily_review_cap`はラベルのある行だけを順位づける）は限界に記載したまま。

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_fraud.py
```

初回は13件すべて成功（2026-11-15、他の実装役が並列に動きload average約50のMacで47.6秒）。レビュー指摘の修正後は18件すべて成功（75.8秒）。

既存の`tests/integration/test_threshold_cli.py::test_propose_thresholds_from_dev_predictions`は「fraudの`propose-thresholds`は未実装で終了コード69」を前提にしており、本taskの`evaldata`で成り立たなくなる（anomalyの一時projectにはfraudの契約がないため、別の理由で失敗する）。未実装の入口は`tests/integration/test_harness.py::test_unimplemented_entry_points_exit_69`が架空のcaseで確かめているので、その3行の削除を主セッションへ依頼した（本taskの書込み範囲外）。
