# ADR-0046: オンラインの説明（`POST /v1/explain`、上限、記録）

- 状態：採用（2026-11-16、E04。2026-11-16に主セッションがE04のverify（終了0）とdoneを行った。証拠は[tasks/evidence/E04.json](../../../tasks/evidence/E04.json)）
- 実装：
  - `src/mlops_factory/serving/explain.py`（新規）：`ExplainLimits`、`OnlineExplainer`、`UnavailableExplainer`、`explainer_for`、`ExplanationLog`、`OnlineExplanationRecord`・`ExplainedInput`、`read_explanation_records`
  - `src/mlops_factory/serving/app.py`（S01のコード）：`POST /v1/explain`、`ExplanationService`・`ExplanationTicket` protocol、`create_app(explainer=...)`、`/readyz`の`explain`欄
- 検査：`tests/integration/test_explain_online.py`（E04-S1〜S3の3件）
- 前提：[ADR-0042](0042-explainability.md)、[ADR-0043](0043-explanation-library.md)（E01）、[13-explainability](../../design/13-explainability.md)、[ADR-0023](0023-online-serving.md)（S01）、[ADR-0025](0025-prediction-records.md)（S02）、[ADR-0047](0047-keyed-record-digests.md)（S07）
- 変更していないもの：共有interface（`interfaces/**`）、契約（`contracts/**`）、`explain/**`（E01・E02）、`serving/{worker,records,loader}.py`、CLI。依存は追加していない。

## 背景

13-explainabilityは、オンラインの説明を次のように定めている。

- `POST /v1/explain`で、推論と同じ入力検査と上限の下に、同じ固定候補を説明する。
- 件数・時間の上限を持ち、超えたら明示的に拒否する（黙って省略しない）。
- 推論記録と同じ規則で、payloadを複製しない。記録には方法・digest・上限内の数値だけを残す。

E01は局所説明のlibrary（`explain_requests`・`explain_local`）を作った。しかし`explain_local`は、呼ぶたびに候補を読み込み直す。そのため、配信中のworkerがそのまま使うと、配信中とは別のPredictorのobjectで説明することになる。

説明は推論より重い。anomalyでは1件あたり64 evaluationで、単位の多いケースでは2,048程度になる。そのため、推論の同時実行枠やevent loopを奪わないことも条件になる。

## 決定

### endpointの契約

- request：`POST /v1/explain`。bodyは`/v1/predict`と同じ`{"records": [<object>, ...]}`である。
- 成功（200）：
  - bodyは`{"candidate", "model_version", ["explanation_id",] "explanations": [<LocalExplanation>...]}`。
  - `LocalExplanation`は`factory.explanation.local/v1`で、E01の契約そのままである。
  - `X-Request-ID`を返す。記録したときは`X-Explanation-ID`も返す。
- 検査の順序。最初に失敗した段階が答える。

| 段階 | 応答 |
|---|---|
| warm-upが終わっていない、または失敗した | 503 `not_ready`（`Retry-After: 1`） |
| 説明器がない、またはケースに説明単位がない | 501 `explanation_unavailable`（理由つき。空の結果は返さない） |
| Content-Type、body上限、厳格なJSON、形、`info.max_batch` | `/v1/predict`と同じ関数・同じ応答（415/413/400/422/413） |
| 件数が`max_records`を超える | 413 `too_many_records`（切り詰めない） |
| 説明の枠（`max_concurrency`）が埋まっている | 503 `overloaded`（`Retry-After: 1`）。待ち行列に入れない |
| 記録digestの鍵が使えない | 503 `record_unavailable`。何も計算しない |
| 候補の`validate`が拒否する（`/v1/predict`と同じ関門） | 422 `invalid_input`（Predictorのerrorsは`public_errors`で整える） |
| ケースの信頼側request builderが拒否する | 422 `invalid_input` |
| 1件の計画evaluation数が`max_evaluations`を超える | 413 `explanation_budget_exceeded`。Predictorは呼ばない |
| `timeout_s`以内に終わらない | 504 `timeout`。記録しない |
| Predictorまたは説明器の不正 | 500 `explanation_failed`（logにはclass名だけ） |
| 監査記録をdurableにできない | 503 `record_unavailable`。説明を返さない |

- `Idempotency-Key`は使わない。説明は推論記録（`prediction_requests`・`prediction_events`）に触れない。

### 配信中の候補だけを説明する

- appは、自分が配信しているPredictorのobjectを`OnlineExplainer.run`に渡す。要求ごとの読込みはしない。
  - したがって、別の候補や束が答えることはない。
  - テストでは、要求中の`load_predictor`を失敗させても説明が成功する。説明のevaluationはすべて、配信中のobjectを通る（数が一致する）。
- `create_app(explainer=...)`は、説明器の候補・ケース・model idが配信中のPredictorの`info`と違えば、`ValueError`で拒否する（`bind`）。`run`の冒頭でも同じことを確かめる。
- 説明は、E01の`explain_requests`に、配信中のPredictorと、ケースの`CaseSpec`が返すものを渡して計算する。
  - `CaseSpec`はケースの信頼側の定義で、単位、devの基準値、説明する出力、閾値、request builderを与える（`explain.registry.CASE_SPECS`）。
  - 引数は`explain_local`と同じ選び方にした。E02の`CaseContext.local_units`・`anchor`・`local_detail`は、あれば渡す。
  - `serving/explain.py`にはケース固有のコードがない。
  - anomalyでは、オンラインの文書がE01の`explain_local`の文書とdigestまで一致する（テスト）。
- 説明する値：`LocalExplanation.prediction`は、同じrecordに対する`/v1/predict`の`anomaly_score`と一致する（浮動小数まで同じ、テスト）。
- 候補の`validate`の出力は説明に使わない（E01のレビュー指摘）。
  - `validate`は受理・拒否の判定にだけ使う。
  - 説明するのは、ケースのbuilderが組んだrequestである。
  - 検査の順序は、鍵の検査 → 候補の`validate`（`/v1/predict`と同じ関門） → ケースのbuilder → Predictorの呼出しである。
  - builderは2回呼ばれる（受否の検査と、`explain_requests`の中）。builderは決定的なので、結果は同じである。
- workerの起動時（`explainer_for`）に、ケースのspecがない、またはdevの基準値を作れない場合は、`UnavailableExplainer`になる。
  - そのworkerでは、説明は501を返す。推論はそのまま配信する。
  - 理由はlogと`/readyz`の`explain.reason`に出す。理由は自分の文言で、request内容を含まない。

### 上限と、推論を妨げないこと

- `ExplainLimits`の既定値と天井：

| 上限 | 既定 | 天井 |
|---|---|---|
| `max_records`（1要求の件数） | 4 | 64（E01の`MAX_LOCAL_RECORDS`） |
| `max_evaluations`（1件あたり） | 2,048 | 16,384（E01の`MAX_LOCAL_EVALUATIONS`） |
| `timeout_s` | 10秒 | 120秒 |
| `max_concurrency`（同時に動く説明） | 1 | 2 |

  - 範囲外の値は`ValueError`で拒否する。workerでは起動の拒否になる。
- **専用の枠**：説明は、推論とは別の`_Slots`（`explain_slots`）で動く。
  - 説明は推論の枠を使わないので、説明が動いていても推論の`max_concurrency`は減らない。
  - 説明の枠が埋まっていれば、すぐに503で拒否する。待ち行列には入れない。
  - その代わり、Predictorを同時に呼ぶthreadの数は、`max_concurrency`ではなく`max_concurrency + 説明のmax_concurrency`（既定2+1）になる。これは意図した設計であり、運用者がworkerの起動引数で決める（下記）。
  - 説明の呼出しごとに推論の枠を借りる案は採らなかった（代替案）。
- 説明は、推論と同じく、要求ごとのdaemon threadで計算する。event loopは`/livez`・`/readyz`・`/v1/predict`に答え続ける。
- **期限**：appは`timeout_s`で504を返す。
  - 期限の時計は説明器の`now()`（既定は`time.monotonic`、`OnlineExplainer(clock=...)`で差し替えられる）である。
    - appの待ち（`await_explanation`）は、この時計で期限を見る。見る間隔は最大`EXPLAIN_POLL_S`（0.05秒）である。
    - threadの検査も同じ時計を使う。
    - 推論の待ち（`await_outcome`）はS01のままで、変えていない。
  - 説明のthreadは、Predictorを呼ぶ前に毎回、期限と要求の状態（504で答え済みでないか）を確かめる（`_Guarded`）。
  - 期限を過ぎた説明は、次の呼出しの手前で止まり、枠を返す。
  - 実行中の1回の`predict`は中断できない。そのため、枠が返るのはその呼出しが終わった後である。
  - 504で答えた後に計算が終わっても、推論と同じ`_Ticket`で記録しない。応答もしない。
  - **要求の取消し**（clientの切断、serverの停止）：待ちが終わらずに抜けるときは`ticket.time_out()`を呼ぶ（レビュー指摘2）。
    - 誰も受け取らない説明は、次の呼出しの手前で止まり、記録しない。
    - 最後の呼出しが終わって記録を始めていた場合は、ticketがそれを決める。その場合は記録が残り、応答は届かない（推論の切断と同じ）。
- 件数・evaluation数の超過は、Predictorを呼ぶ前に拒否する。黙って省略しない。
  - E02の単位集合のうち、定義上requestの一部だけを単位にするもの（例：nlpの先頭64語）がある。それらは`truncated`と`truncation_note`で明示される。これは上限による切詰めではなく、記録はそのflagを保つ。

### 記録（何を残し、何を残さないか）

- 応答に答えた説明1要求につき、JSONを1行記録する。
  - 場所：`.factory/events/explanations/<UTC日付>.jsonl`。書式は`OnlineExplanationRecord`（`factory.explanation.online/v1`）。
  - 権限（レビュー指摘5）：
    - 無い構成要素は、umaskによらず0700で作り、その親をfsyncする。
    - 既にある記録directoryと日のfileは、group/otherの権限を外す（0700・0600）。
    - symlink・directoryでないもの・他のuserのものは拒否する（503）。
    - 既にある親（共有の`.factory/events`）は変えない。
  - 書き方：projectの全workerが共有する排他`flock`の下で書く。
  - 応答と記録の一致（レビュー指摘6）：200は行がdurableであることと同値で、503は行が残らないことと同値である。
    - 行より先に、directoryと新しいfileのentryをfsyncする。
    - 行を書いた後に失敗し得るのは、行自身のfsyncだけである。それが失敗したら、行を切り詰めて戻し、503 `record_unavailable`として説明を返さない。
    - 推論記録と同じfail closedである。
    - 例外：書込み失敗の後の`ftruncate`も失敗した場合だけ、行が残り得る。
    - 当初は、行を書いた後にdirectoryをfsyncしていた。それが失敗すると、503なのに行が残った。
- 残すもの：
  - 識別子：候補digest、ケース、model id・版、説明器digest、単位集合の名前と単位定義のdigest、seed、記録id（サーバが生成）、時刻
  - 上限と数：`max_records`、`max_evaluations`、`timeout_s`、`predict`呼出し数、evaluation数、latency、打切りflag
  - recordごと：
    - 鍵付きの入力digest：`hmac-sha256:<鍵id>:<64 hex>`。値は、そのrecordの推論eventの`input_ref.digest`と同じHMACで、突合できる（ADR-0047の`DigestKey.record_digest`）。
    - 方法（名前・版・数値parameter）
    - 予測値・基準での予測値・閾値
    - 寄与とablationの数値（単位の順。名前は残さない）
    - 完全性の残差、evaluation数、打切りflag
- 残さないもの：
  - 生のrecord・値・SMS本文・語・画像・履歴、単位名（nlpの単位は語になり得る）
  - 基準値、header、`X-Request-ID`、`Idempotency-Key`
  - 素のdigest：応答の`LocalExplanation.input`は信頼側requestの素のSHA-256で、呼出し側にだけ返す
  - Predictorの誤り文
- 拒否・失敗・504の要求は何も書かない。推論記録の表も変えない（テストで、変わったfileが説明の記録1つだけであることを確かめる）。
- 鍵は作らない。`ExplanationLog`には、`PredictionStore`が固定（pin）した`RecordDigester`を渡す（`store.digester`）。
  - 鍵がない・権限が緩い・別の鍵に替わった場合は、計算する前に503とする。
  - 素のdigestへ戻ることはない。

### workerへの組込み

`serving/worker.py`はE04の書込み範囲外である。E04の依頼により、主セッションが統合時に次の変更を入れた（2026-11-16）。

- `main`で`explainer_for(paths, loaded, log=ExplanationLog.for_paths(paths, store.digester))`を作る。
- それを`serve(..., explainer=...)`経由で`create_app`へ渡す。
- access logの`ACCESS_ROUTES`に`/v1/explain`を加える。

レビュー指摘3と2により、次の追加を主セッションに依頼した（差分はE04の報告にある）。主セッションが2026-11-16にE04のverifyの前にすべて適用した（`serving/worker.py`の`build_config`・`_parser`・`main`）。

- 起動引数：
  - `--explain {on,off}`（既定`on`）。`off`は`explainer_for(..., enabled=False)`で、`UnavailableExplainer(EXPLAIN_OFF)`になる。説明器を作らず、devも読まない。`/v1/explain`は501と理由「--explain off」を返す。
  - `--explain-max-concurrency N`（既定1、1〜2）
  - `--explain-timeout-s S`（既定10、0より大きく120以下）
  - `--explain-max-records N`（既定4、1〜64）
  - 値は`ExplainLimits`で検査し、範囲外は起動の拒否（64）にする。
- **liteの推奨**：`--explain on --explain-max-concurrency 1`（既定のまま）。
  - 説明は読込み済みのPredictorを共有し、モデルをもう1つ読まない。
  - 追加の記憶域は、同時に1つ多い`predict`呼出しの作業領域だけである。1回は最大`max_batch`行（anomaly 256）のcoalition batchになる。
  - vision（MobileNet系のbackbone）とnlp（MiniLM系のencoder）では、この1呼出しの作業領域が推論の1 batchと同じ規模になる。worker 1つあたり、batchの作業領域が最大で`max_concurrency + 1`個、同時に存在する。
  - その大きさは測っていない。visionとnlpでは、学習工程の最大RSSが約0.8 GiBだった（ADR-0039・0040）。
  - liteのRSS目標（Factory合計2 GiB）に余裕がない構成では、`--explain off`にする。
- Uvicornの停止猶予（`build_config`の`timeout_graceful_shutdown`）は、推論の`timeout_s`だけで決まっている。説明の`timeout_s`の大きい方に合わせる。
  - 停止で取り消された説明は、上記のとおり止まり、記録されない。

routerの`/v1/{case}/explain`の転送は、S04・S05の範囲で未実装である。`release.testkit`の`create_app`は説明器を渡さないので、そこでは501になる。

## 代替案

- **`explain_local`を要求ごとに呼ぶ**：要求ごとに束の再hashと読込みが走る。配信中とは別のobjectで説明することにもなるので、採らない。
- **推論の枠を共有する**：説明1件が推論の`max_concurrency`を1つ占める。既定の2では、推論の容量が半分になる。別の枠にした。
- **説明のPredictor呼出しごとに推論の枠を1つ借りる（呼出しの間は返す）**（レビュー指摘3の案）：Predictorを同時に呼ぶ数は`max_concurrency`に収まる。しかし、次の理由で採らなかった。
  - 推論は待ち行列に入らない（S01）。説明の呼出しが枠を持つ間（anomalyで63行の1回）に来た推論は、503 `overloaded`になる。`max_concurrency=1`では、説明の間に推論が断続的に拒否される。
  - 推論を待たせる案は、S01の「並ばない」契約を変える。
  - 説明の側を枠が空くまで待たせても、説明の呼出しが始まった後に来た推論の拒否は避けられない。
  - 代わりに、Predictorの同時呼出し数を`max_concurrency + 説明の枠`として明示した。説明の枠と有無は運用者の起動引数で決める。
- **待ち行列に入れる**：時間の上限が見えなくなり、推論の待ちとも混ざる。推論と同じく、即時の503にした。
- **上限を超えた分を切り詰めて返す**：13-explainabilityが禁じている。拒否にした。
- **説明を記録しない**：設計は、推論記録と同じ規則での記録を求めている。また、監査で「誰に・どの候補で・どの方法の説明を返したか」が追えなくなる。数値とdigestだけを記録した。
- **推論記録のSQLite（`control.sqlite`）に表を足す**：migrationは共有fileで、S02の範囲である。そこで、`events/`の下の追記専用JSONLにした。表にする場合は、新しいmigrationと版が要る。
- **記録に単位名を入れる**：anomalyでは列名で無害だが、nlpでは語、recommendationではbasketになる。ケースによらない規則にするため、位置（単位の順）だけにした。
- **別processで説明する**：GILと記憶域を分けられる。しかし、Predictorをもう1つ読み込むことになり、Macの資源上限（起動モデル最大2）にも当たる。同じprocessの別threadにした。

## 限界

- 同じprocessの別threadで動くので、CPUとGILを推論と分け合う。
  - 検査した範囲：説明が1件動いている間も、同時に、推論が200で上限内のlatencyに答えることを確かめた。
    - 上限は配備契約の`slo.p95_latency_ms`（anomalyは300 ms）で、テストは`release.checks.deployment_contract`で読む（レビュー指摘4）。
      - 判定は推論のp95である。対象は、保持中の20件と、連続した説明の間の100件以上（説明5件以上）。
      - 当初の2.5秒は、自分で決めた値だった。
    - 予測の待ちは手元で約2〜10 msだった。レビューの測定では、連続した説明の間のp95は7.7 msだった。
    - 安全のための上限（保持120秒、HTTP 120秒、待ち240秒）は、これとは別に置く。
    - 推論が説明の後ろに並ぶ（枠・event loop・待ち行列の共有）かどうかは、時間ではなく構造で確かめた。説明をeventで止めたまま推論を送るので、並ぶ実装なら推論は説明が解放されるまで返らない。
    - 対象は2つ：Predictorの中で止まっている説明と、実際の説明を連続して流す負荷である。
  - CPUの重いケース（E02のvision・nlpなど）での遅延の上限は、まだ測っていない。
  - 説明の枠は既定1で、天井は2である。
- 期限は協調的である。実行中の1回の`predict`（1回は最大`max_batch`行）は止められず、枠はその後で返る。
- 停止猶予は、推論と説明の期限の大きい方に1秒を足した値である（上記の依頼を適用済み）。それを超えて動く説明（協調的な期限の後の1回の`predict`）は停止時に取り消され、記録されず、応答も届かない。
- 記録fileには保持期間とGCがない。`.factory`の保存上限の管理は、別taskの範囲である。
  - 1行の大きさは`max_records`×単位数で抑えられる。anomalyでは1件あたり約1 KBだった（2件で2,044 byte、手元）。既定の4件では約4 KBになる。
- 記録の書式`factory.explanation.online/v1`は、`serving/explain.py`のpydantic modelで、`contracts/registry.py`には登録していない（共有file）。JSON schemaの書出しが要るなら、主セッションの登録が要る。
- `X-Explanation-ID`と記録の`explanation_id`は対応する。しかし、記録は要求単位で、推論のような冪等な再送はない。説明を再送すると、新しい記録が増える。
- オンラインの経路は、E02の`CaseContext`の任意fieldを`getattr`で読んで、`explain_local`と同じ引数を組む。
  - E02が`explain_local`の組み方を変えたら、こちらも合わせる必要がある。
  - 一致の検査（オンラインと`explain_local`のdigestが同じ）は、anomalyでしか行っていない。
  - `explain/report.py`に「読込み済みのPredictorとspec・contextで説明する」関数があれば、二重の組み方をなくせる（E01・E02の範囲）。
- 説明は因果ではない。合否・配備許可・個人への処分の根拠にもならない（`LIMITATIONS`）。fixtureでの値は構造の検査にだけ使い、性能の証拠にしない。

## 検証

- `FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_explain_online.py`：6 passed（受入3件とレビュー対応3件。手元、約8〜9秒）。
- S01・S02・S05・S07の回帰：`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_explain_online.py tests/integration/test_serving.py tests/integration/test_serving_anomaly.py tests/integration/test_prediction_records.py tests/security/test_record_digests.py tests/integration/test_release.py tests/integration/test_runtime.py`の結果：
  - レビュー対応の後：65 passed、終了コード0（手元）。
  - その前（workerへの組込みの後）：62 passed。
- 不安定なテストの修正（統合時の指摘、2026-11-16）
  - 症状：当初のS2の期限の検査は、`timeout_s=0.3`の実時間と、説明が保持される呼出しに期限より前に届くことを前提にしていた。そのため、負荷の下（`-n 6`で他のserving testと同時）で`[1]`になって失敗した。
  - 修正（原因側）：
    - 期限を注入できる時計（上記）にした。
    - テストは、説明をPredictorの既知の呼出し（record 0の63行のcoalition batch）でeventにより止める。止まっている間に時計を進め、504を受けてから解放する。そのため、呼出しの列と応答の順序は時刻に依存しない。
    - 実時間の経路も検査する。説明のすべての呼出しをeventで止めるので、0.5秒の504はappの期限からしか来ない。
    - 残った実時間の値は、load average約50を想定した余裕にした。
      - 推論の上限は、レビュー対応で配備契約のp95（300 ms）に替えた。
      - 保持の安全上限・HTTP・待ちは120〜240秒で、上限に達すれば失敗にする。
  - 負荷の下での再実行：`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 6 tests/integration/test_explain_online.py tests/integration/test_serving.py tests/integration/test_runtime.py tests/integration/test_serving_anomaly.py`を5回実行し、5回とも29 passed、終了コード0だった。実行時のload averageは約8〜12で、50には達していない。
  - レビュー対応の後に、同じ5回を再実行した。5回とも32 passed、終了コード0だった。
    - 実行時のload averageは約6〜15で、所要は36〜135秒だった。
    - 遅い回では、上位はtest_runtime・test_servingだった。この fileのテストは、各8秒未満だった。
- 受入シナリオ：
  - **E04-S1**（`test_explain_uses_the_served_candidate_and_matches_predict`）：次のことを確かめる。
    - 配信中の候補で説明する。予測値・閾値は`/v1/predict`と一致する。文書はE01の`explain_local`とdigestまで一致する。
    - evaluationはすべて配信中のobjectを通る。要求中の候補の読込みは失敗させても成功する。
    - 不正な入力12種で、`/v1/predict`と同じstatusとbodyを返し、`predict`を呼ばない。
    - warm-up前の503。別の候補の説明器を両方向で拒否する。
    - 運用者の`--explain off`（`explainer_for(enabled=False)`）、説明器なし、説明単位のないケース（`CASE_SPECS`を空にする）は、どれも理由つきの501になる。Predictorは呼ばず、推論は200のままである。
  - **E04-S2**（`test_explain_limits_are_explicit_and_do_not_starve_predict`）：次のことを確かめる。
    - 推論の`max_concurrency=1`のappで、説明がPredictorの中（eventで保持）にある間も、推論20件が200で答える。p95は配備契約の`p95_latency_ms`以下である。
    - 2件目の説明は即時の503 `overloaded`になる。
    - 実際の説明を連続して流す間（5件以上）も、推論100件以上のp95が配備契約の値以下である。
    - 件数超過は413 `too_many_records`で、Predictorを使わない。evaluation超過は413 `explanation_budget_exceeded`で、`predict`を呼ばない。天井を超える上限は拒否する。
    - 説明の時計で期限を過ぎると、保持されたままの説明に504を返す。その間の推論は200である。解放後は次の呼出しの手前で止まる（`predict`の呼出し列が`[1, 63, 1]`）。
    - 実時間の0.5秒の期限でも、保持された呼出しを待たずに504を返す。
    - 504の後に計算が終わった説明は記録しない。以後の説明は成功する。
  - **E04-S3**（`test_explanation_records_hold_no_payload`）：次のことを確かめる。
    - 記録の行は宣言した欄だけを持つ。各欄は、決まった値・形・型である（schema、32 hexのid、UTC時刻、sha256、鍵付きdigest、ケース、期待したmodel idと単位集合名、方法名`exact_shapley`/`sampled_shapley`と版`shapley/1`、決まったparameter名、数値の型）。
    - 行の文字列は、すべてこの検査で確かめたものだけである（レビュー指摘1で、任意の小文字の語を通していた形を厳しくした）。
    - 入力digestは鍵付きで、推論eventの`input_ref.digest`と一致し、素のdigestと違う。
    - 生の値・列名・request id・冪等key・応答の素のdigestは、fileにない。
    - 説明の前後で変わったfileは記録の1つだけで、推論記録の表の行数は変わらない。
    - 拒否は何も書かない。鍵が使えない・記録を書けない場合は503で、説明を返さない。logにも値がない。
    - 合成のSMS風ケース（`CASE_SPECS`に一時登録した対照で、E02のnlpではない）では、語は応答にだけ現れ、記録には現れない。寄与の値も、既知の値（0.45・0.3・0）と一致する。
- レビュー対応の回帰テスト（2026-11-16、独立レビューの指摘1〜6）：
  - `test_explain_explains_the_builders_request_after_the_key_and_validate_checks`（指摘1）：次のことを確かめる。
    - 寛容な候補（`validate`が余分な`note`を受け入れる）と、整数の入力を使う。
    - 説明したrequestと最初の評価は、builderの出力（浮動小数）である。`input`はその素のdigestで、呼出し側のrecordのdigestと違う。
    - 評価したrequestは、どれもbuilderのrequestの単位を基準値に替えたものである。
    - 鍵 → `validate` → builder → `predict`の順に起きる（spyで記録する）。
    - builderだけが拒否するrecordは422で、`predict`を呼ばない。
    - 鍵が使えなければ、鍵の検査の後に何も起きない。
  - `test_cancelled_explanation_is_not_finished_or_recorded`（指摘2）：ASGIの要求taskを、保持中に取り消す。2件の説明は次の呼出しの手前で止まり（`[1, 63]`）、1件の説明は最後まで動いても記録しない。
  - S2のp95を配備契約で判定する（指摘4）。
  - `test_explanation_log_is_private_and_consistent_with_the_response`（指摘5・6）：次のことを確かめる。
    - umask 022の下で、無い親を含めて0700で作る。既存の0755のdirectoryと0644のfileを0700・0600にする。symlinkのdirectoryは503で、何も書かない。
    - directoryのfsyncが失敗すると、新しいdirectoryでも既存のdirectoryの新しいfileでも、503で行は0である。
    - 行のfsyncが失敗すると、503で、file sizeは元のままである。成功は200で、行は1つ増える。
  - S1に`--explain off`の501を加えた（指摘3）。
- レビューの変異plugin（`MUT=no_builder_check`・`raw_request`・`digest_after_validate`）：修正前は3件ともすべて通っていた。修正後は、3件とも`test_explain_explains_the_builders_request_after_the_key_and_validate_checks`を失敗させた（終了コード1）。
- 修正を元に戻す変異も、それぞれ該当テストを失敗させた。
  - 取消しでticketを閉じない
  - 普通の`mkdir`に戻す
  - directoryのfsyncを行の後に戻す
  - 最後のものは、最初は検出できなかった。そこで、テストに既存directoryの新しいfileの場合を加えた。
- 変異で確かめた（手元。変更は元に戻した）。次の8つの変更は、それぞれ該当テストを失敗させた。
  - 説明が推論の枠を使う
  - 呼出し前の期限検査をやめる
  - 素のdigestを記録する
  - 説明をevent loop上で計算する
  - `bind`の照合をやめる
  - builderの前の`validate`をやめる
  - 単位名を記録に入れる
  - 504の後でも記録する
  - 修正後のS2で再確認したもの：期限検査をやめる（呼出し列が`[1, 63, 1, 1, 63]`になる）、504の後でも記録する、推論の枠を使う。3つとも失敗させた。
- `uv run --frozen ruff check`・`ruff format`・`mypy`（`serving/app.py`・`serving/explain.py`・テストfile）：問題なし。
