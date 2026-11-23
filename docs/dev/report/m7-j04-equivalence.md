# J04：DVCとTemporalの同値の測定と、DVCの退役

task J04（[ADR-0067](../adr/0067-m7-plan.md)・[ADR-0068](../adr/0068-temporal-orchestration.md)）。2026-11-21にこのMacで、DVCを消す前に測った記録である。**測ったものだけを書く。** 測定の補助scriptは使い捨ての作業領域にあり、リポジトリのテストでは実行しない。テストは、ここに記録したDVCの値（`DVC_BASELINE`・`DVC_RERUN`）をTemporalの実行と照合する（`tests/integration/test_j04_dvc_equivalence.py`）。

## 結論

| 問い | 結果 |
|---|---|
| 6ケースのstage出力のdigestは、DVCとTemporalで一致するか | **一致した**。モデル・特徴・予測・分割を含む全てのバイナリ出力（6ケース計56ファイル）が一致。JSON記録は、DVC同士（同じprojectを別々に2回）でも違う項目（run id・時刻・資源・当時のfixtureが刻んだmanifestのdigest）を除いて一致（除いた項目は下の「JSONの比較」に正確に書く） |
| 「変わったstageだけ再実行」は同じか | **params・code（stage共通・adapter専用とも）・lock・データ（目的変数）は同じ。ただし、特徴のparams変更と特徴の値の変更では、Temporalが`predict_dev`を余分に再実行する**（DVCは再利用）。**出力を消したときは、DVCが自分のcacheから復元して何も実行しないのに対し、Temporalは再訓練する。** 再実行が足りない（古い出力を残す）ケースは無かった |
| 再現測定は同じ結果か | 再現測定が使う実行（`bench.repro.run_pipeline`、`executor="temporal"`）は、新しいcopyで5 stageが全て`ran`になり、訓練記録（`train.json`）を返す（`tests/unit/test_j04_switchover.py`で確認）。比較する値（モデル・予測のバイト、metrics）は測定1で一致したstage出力から出る。`factory bench calibrate`・`reproduce`を実データで実行して、DVC版の報告と突き合わせることはしていない（未測定） |

廃止の判断：出力の同値は成り立った。再実行の粒度は「DVCより粗い（再実行が多い）方向」だけが違い、その理由は`spec.DOCUMENTED_EXTRAS`に記録済みの宣言（stageが実際に読むもの）である。DVCの`dvc.yaml`はそれを宣言しておらず、fixtureのモデルが同一バイトだったので再利用が無害だっただけである。もう一つの差は、出力を消したときにDVCが自分のcacheから復元して何も実行しないのに対し、stage cacheは再訓練することである。この差を「同値」と呼ぶかは人の判断であり、ここでは差として記録し、廃止は進めた（旧`dvc.yaml`・`dvc.lock`・`.dvc/`のバックアップを作業領域に残してある）。

## 環境

Apple M5 Max・macOS 27.0.1、`uv run --frozen`の固定環境、`temporal` 1.6.1（Homebrew）、DVC 3.x（lock）。**共有された機械**で、他の作業が同時に動いていた。時間は目安であり、判断に使わない。

## 測定1：6ケースのstage出力

方法：`mlops_factory.testing.<case>.make_project`（各ケースのテストが訓練するfixture project）を別々に3回作り、`dvc_a`・`dvc_b`はP01のDVC runner（`dvc repro`）、`temporal`は`CasePipelineWorkflow`（J03のworkflow、dev server＋worker）で実行した。各stageの宣言した出力の全ファイルのSHA-256を比べた。

| case | 出力ファイル | うちバイナリ | バイナリ DVC同士(a=b) | バイナリ DVC=Temporal | JSON | 実行時間 a / b / Temporal (s) |
|---|---|---|---|---|---|---|
| anomaly | 17 | 8 | 8/8 | 8/8 | 9 | 21.5 / 19.1 / 20.0 |
| fraud | 25 | 11 | 11/11 | 11/11 | 14 | 22.9 / 20.0 / 23.2 |
| forecast | 18 | 7 | 7/7 | 7/7 | 11 | 22.0 / 18.7 / 20.1 |
| recommendation | 22 | 10 | 10/10 | 10/10 | 12 | 16.3 / 14.1 / 13.7 |
| vision | 26 | 11 | 11/11 | 11/11 | 15 | 45.5 / 39.7 / 42.6 |
| nlp | 24 | 9 | 9/9 | 9/9 | 15 | 43.1 / 35.4 / 52.6 |

- DVCは環境変数を引き継ぎ（スレッド数の上限なし）、Temporalのstageはprofile `lite`の上限（`OMP_NUM_THREADS=2`など）で動く。それでもvision・nlpのtorchモデル（`model.safetensors`・`model.npz`・`.skops`）はバイト単位で一致した。
- JSONで違った項目：`mlflow_run_id`、`started_at`、`ended_at`、`resources`、`split_manifest`（`split.json`と`train.json`の`inputs`）、`trial_key`、`assets.online-retail`（recommendationのみ）。これらはDVC同士（`dvc_a`と`dvc_b`）でも違った。fixture builderが作る時刻入りのmanifestがprojectを作るたびに違うため（recommendationの素材は`.xlsx`で、作成時刻を含むのでバイトも違う）。モデルや予測は同じ入力から同じバイトになった。

### JSONの比較（テストが除く項目と、その検証）

- **基準の出どころ。** `DVC_BASELINE`（`tests/integration/test_j04_dvc_equivalence.py`）は、2026-11-21に`dvc repro`を実行して記録した出力のdigest（測定1の`dvc_a`、作業領域`J04-impl/out2_<case>`）である。**DVCは廃止したので、この表は再生成できない。** 不一致は「基準を直す」のではなく原因を説明する。
- **除く項目は、名前ではなくJSONの正確な位置で指定する**（`MASKED`）。`split.json:/split_manifest`、`model/*/train.json`の`/started_at`・`/ended_at`・`/resources`・`/mlflow_run_id`・`/inputs/split_manifest`・`/code_digest`・`/trial_key`、`model/comparison.json`（fraud）の`/models/*/trial_key`、recommendationだけ`validate.json:/assets/online-retail`。他の位置に同じ名前があっても除かれない。
- **なぜ除くか。** run id・時刻・資源はその実行自身の事実。`split_manifest`と`online-retail`の素材は、基準を記録した時のfixtureが作成時刻を刻んでいたので、その値は今は再現できない。`code_digest`はstageのcode自身のdigestで、他taskがstageの依存を直すと動く（基準の記録の後に実際に動いた）。`trial_key`はcode digestを含むhashなので同じく動く。
- **除いた値は検査しないままにしない。** fixtureは今は時計を固定して作る（manifestは2回の構築でバイト単位で同じ。zipの時刻も固定）。テストは、`split.json`と各`train.json`の`split_manifest`をmanifestファイルのdigestと、`validate.json`のassetのdigestをmanifestのfile一覧のdigestと、`code_digest`を`cases.<case>.pipeline.code_digest`（候補固定が照合する関数）と、`trial_key`を形（と、fraudでは`comparison.json`との一致）と照合する。これらに通った上で、残りの項目は基準と完全に一致しなければならない。
- 2026-11-21の測定時の6ケースのstage出力はDVCとの一致を測った。その後の実行（廃止後）は、Temporalの出力をこの基準と照合している。DVCそのものを再び走らせてはいない。
- DVC同士の対照（`dvc_a`と`dvc_b`）で、これらの項目が違うことを確かめた。DVCとTemporalの差は、この集合に収まる。

## 測定2：変更後に再実行されるstage（fixture case、DVC対Temporal）

方法：`fixture` case（anomalyのfixture行、`tests/integration/test_pipeline.py`と同じproject）で、1回目に全stageを実行し、変更し、2回目に再実行されたstageを記録した。

| 変更 | DVCが再実行 | Temporalが再実行 | 差 |
|---|---|---|---|
| なし | なし | なし | 同じ |
| `train`のparams | train, predict_dev | train, predict_dev | 同じ |
| `device`のparams | train, predict_dev | train, predict_dev | 同じ |
| `features`のparams（列の追加） | features, train | features, train, predict_dev | Temporalが`predict_dev`を余分に再実行 |
| 入力データ（特徴の値） | validate, split, features, train | 全stage | Temporalが`predict_dev`を余分に再実行 |
| 入力データ（目的変数） | 全stage | 全stage | 同じ |
| 出力の削除（anomalyの`model/`） | **何も再実行しない**（全stageが`cached`。DVCが自分のcacheから出力を復元した） | train, predict_dev（出力が無いので`train`を再訓練し、出力の入ったdirectoryのdigestが変わるので`predict_dev`が続く） | **違う**：stage cacheは出力の複製を持たないので再訓練する。安全な方向の差（計算が増えるだけで、古い出力も作り話の出力も出ない）。再訓練したモデルとfeaturesと予測はバイト単位で同じ |
| stageのcode（`stage.py`） | 全stage | 全stage | 同じ |
| `uv.lock` | 全stage | 全stage | 同じ |

追加：anomalyの実adapterで、`train`だけが読むcode（`cases/anomaly/threshold.py`）を変えると、DVCもTemporalも`train`と`predict_dev`を再実行し、validate・split・featuresは再利用した。`train`と`predict_dev`の両方が読むcode（`iforest.py`）も同じ（どちらも train, predict_dev）。

余分な再実行の理由：`predict_dev`は`features/`ディレクトリを読む（`spec.DOCUMENTED_EXTRAS`の`predict_dev`・`{work}/features`）。DVCの`dvc.yaml`は`features.json`を依存に書かなかったので、fixtureのモデル（目的変数の平均）がバイト単位で同じだったときに`predict_dev`を再利用した。実adapterでは、特徴を変えるとモデルも変わるので`predict_dev`は両方で再実行される。**再実行が足りない方向の差（古い出力を残す）は、どの変更でも見つからなかった。**

`stale_before`（再実行前に古いと判定されるstage）：DVCは「そのstageの依存が変わったか」を非推移的に出し、Temporalの`runner.stale_stages`も非推移的にstage cacheの記録と照合する。`train`のparams変更で`['train']`、`device`変更で`['train','predict_dev']`、変更なしで`[]`が両方で一致した。`features`のparams変更ではDVCが`['features']`、Temporalが`['features','train']`（`train`は`features`のparamsを読む宣言がある）。

## 測定3：M5の候補（v1）

12件のM5候補（6ケース×2モデル）を、`.factory/objects`と`.factory/lineage`の**コピー**（本物の`.factory`は変更していない）で`verify_candidate_any`と`verify_candidate`にかけた：12件すべて`ok`（各候補は`dvc_lock`の値を持つ）。廃止の後（`runner.py`・`freeze.py`・`workspace.py`・`repro.py`の変更後、DVC関連ファイルの削除後）に同じコピーへ同じ検査をもう一度行い、同じく12件すべて`ok`だった。

## 旧`dvc.lock`のdigest（廃止の前）

`sha256(pipelines/<case>/dvc.lock)`。`fraud`は2026-11-21のM02で`STAGE_DEPS`を変えたので古い（再生成していない）。

| case | dvc.lock のSHA-256 |
|---|---|
| anomaly | `b2ba9080abf5fb19432c44190bfdcf7f733baea55c878609adc5dbff6be484e3` |
| fraud | `d8b801882dc080eddd2304bd461e0665875312e9935f31e5d7c600a3de652929` |
| forecast | `d7c93372afb7d0fb1da2ca9bfe5763722eb1c4d317c958d96b32b700a39b0a96` |
| recommendation | `678fdfa24645d033b14435475cfeb33692aa754b28b5a8a9543f6341577903d8` |
| vision | `f04214b50391c40efbc85e31b19a3e91c4c75ffaed510535d4f0de7258e58d3f` |
| nlp | `9c1a121be856c2a600efe45f1dc0b7bd8b66d717a700fb5de422d5c2b887f8c8` |

廃止したもの：`pipelines/<case>/dvc.yaml`・`dvc.lock`（6ケース分）、`.dvc/`（`config`・`config.local`・`.gitignore`・`tmp/`）、`.dvcignore`。旧`dvc.yaml`・`dvc.lock`・`.dvc`の圧縮（22エントリ）のSHA-256は`0f0f6444fd2c2d1c572d3280da98f924dd7deba2ce3ff46c0e2cce92ad750f80`（作業領域`J04-impl/dvc-retired-backup.tgz`。復元が必要なときの材料）。

## 差異と限界

差異（DVCと同じではないこと）：

- 実験loopは、codeごとの実行cache（`.factory/experiments/dvc-cache/<code digest>`）を持たなくなった。stage cacheは1 stageにつき1件の記録で、前のparamsに戻るtrialや出力を消したtrialは、差のあるstageを再実行する（DVCは復元して実行しなかった）。過去のloopが残したcacheは`prune_caches`が消すだけ。
- 排他は、DVCのrepo全体のlockではなく、caseごとのfile lock（`pipeline-<case>.lock`）で、stage activityが1 stageごとに取る。`run()`の最初の確認は早めの拒否に過ぎない。
- stageのprocessはprofile（`lite`）のスレッド上限で動く。DVCは親の環境をそのまま引き継いでいた。測定1ではvision・nlpのtorchモデルも同じバイトだったが、他の機械・他のlibrary版では測っていない。
- 出力を消した場合のDVC対Temporalの違い（DVCはcacheから復元、Temporalは再訓練）は、anomalyだけで測った。
- DVC対Temporalのdigestの測定は、2026-11-21の1回（6ケース、`dvc_a`・`dvc_b`・Temporal）である。廃止後の再確認は、Temporalの出力を記録した基準と照合する形で6ケースとも行った（上のとおり、DVCを再び走らせてはいない）。
- 候補固定がpipelineの由来（workflow idとstage cache key）を載せるのは、**fraudのboosters（xgboost・lightgbm）と、forecastのboosters（xgboost・lightgbm、M03で追加）の`candidate.v2`だけ**である。他のケース（と、fraudのbaseline・logreg・hgb、forecastのbaseline・hgb）は今も`candidate.v1`を固定し、`dvc_lock`は`None`になる。つまりTemporalの実行の後に固定した候補でも、その多くはworkflow idもstage cache keyも持たない。他のケースを`candidate.v2`に移すのは別のtask（backendの記録が要る）。`lineage/freeze.py`の`pipeline_provenance`は、その移行で使える形にしてある。
- OpenLineageのeventにはworkflow idの面（facet）をまだ足していない（`lineage/openlineage.py`はJ04の範囲外）。由来は`candidate.v2`の文書と、台帳の`pipeline_workflow`のeventにある。

限界・既知のリスク：

- fixtureのprojectでの測定である。実データ（`.factory/data`の実取得物）では`pipeline run`していない（M5の実状態に触れない規則）。実データのstage出力が一致することは、同じstage関数・同じ入力から同じバイトになるという推論であり、測定ではない。
- 時間は共有機械の目安。`pipeline run`ごとにdev serverを起動する場合、起動に数秒かかる（`factory temporal start`で常駐させると避けられる）。この`run()`は、自分が起動したserverだけを止める（記録された別のrunのserverや、`already_running`で採用したserverは止めない）。-9で止められたrunnerのserverは、次のrunが採用する。同じprojectの2つの同時`run`は、片方の終了を待たずに互いのserverを使うことがある。
- DVCの`dvc_a`と`dvc_b`は同じ機械・同じ環境である。別の機械・別のライブラリ版での一致は測っていない。
- 実験loopの1 trial＝1 workspaceで1つのdev serverを起動し、止める。loop全体の所要時間の変化は測っていない。
- 次の`pipeline run`は、cache keyの体系が変わるため、全stageを再実行する（DVCの`dvc.lock`は引き継がない）。
- （既知のリスク）`stderr_tail`には、失敗したstageの`job.log`の末尾（最大1200文字）が入る。stageが自分で出す拒否のmessageであり、行の中身を出す設計ではないが、生の行がstageのlogに出ない保証はコードで検査していない。`test_nlp_text_never_leaks`は、正常系と、検査した失敗の範囲でだけ確かめている。
- （既知のリスク）実験loopの試行は、`--retry-failed`と`--release-stale-markers`付きでrunnerを起動する。再試行を決めるのはloopのcontroller（一時的な失敗だけ、回数の上限内）で、stage cacheの`owner_dead`の印は、そのcontrollerの再試行のときだけ監査付きで解除される。controllerの判定が誤ると、失敗したstageが再び動く。
