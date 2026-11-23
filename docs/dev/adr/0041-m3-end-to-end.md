# ADR-0041: M3の縦断（5ケースの固定候補の受入評価、builderの相互照合、6ケースのsmoke）

- 状態：採用（2026-11-15、U07。2026-11-16に独立レビューの指摘1–7を反映。2026-11-16に主セッションがU07のverify（終了0）とdoneを行った。証拠は[tasks/evidence/U07.json](../../../tasks/evidence/U07.json)）
- 実装：
  - `tests/integration/test_m3_cases.py`（U07-S1・S2・S3。S4はオーケストレータが追加）
  - `src/mlops_factory/testing/m3.py`：
    - ケースごとの一時project・学習・凍結
    - 規則の境界を通すための追加の合成行
    - 両側のrequestの組立て
    - 凍結モデルの再推論
    - PNGの独立な読み取り
    - smokeのcommand
- 前提：[ADR-0034](0034-m3-case-interfaces.md)（入出力と履歴規則）、[ADR-0035](0035-acceptance-for-all-cases.md)（信頼側のbuilderとadapter）、[ADR-0024](0024-acceptance-evaluator.md)（受入評価器）、ケースのADR [0036](0036-fraud-adapter.md)・[0037](0037-forecast-adapter.md)・[0038](0038-recommendation-adapter.md)・[0039](0039-vision-adapter.md)・[0040](0040-nlp-adapter.md)
- U07は他taskのコード（`cases/**`、`evaluation/**`、`testing/<case>.py`、`interfaces/**`）を変更していない。R4・N1・空のholdoutの修正は、オーケストレータが統合した（末尾「不一致の解決」）。

## 背景

G04は信頼側のadapterを、test用のscorer（`_loader` hook）で検査した。U02–U06は各ケースのPredictorとエージェント側のbuilderを、それぞれのfixtureで検査した。次の三点は、まだどのtaskも確かめていなかった。

1. 実際のケースPredictor（既定のloader）で凍結した候補が、G02の受付（`submit`）とG04のadapterを通って評価され、報告が保存されること。
2. 二つの独立なbuilder（エージェント側と信頼側）が、同じデータに対して同一のrequestを作ること（ADR-0034）。
3. 6ケースすべての`factory smoke --case <case>`が通ること。

## 決定

### 一時projectと候補（`testing/m3.py`）

- ケースごとに、そのケースのtesting builder（`mlops_factory.testing.<case>.make_project`）で一時projectを作る。合成fixtureを実際のD02（`build_case`）で分割し、operatorの受入領域（`.factory/operator/acceptance/<case>/`）もD02が書く。
- validate・split・features・学習をprocess内で実行し、ケースの`freeze_candidate`で2モデルを凍結する。

| case | 基準（baseline） | 比較（comparison） |
|---|---|---|
| fraud | `baseline`（金額規則） | `hgb` |
| forecast | `baseline`（seasonal naive） | `hgb` |
| recommendation | `baseline`（人気順） | `item-cosine` |
| vision | `baseline`（線形） | `cnn`（MobileNet転移は学習しない。smokeが凍結と読込みを確かめる） |
| nlp | `tfidf` | `minilm`（stand-inのencoder） |

- 各ケースのprojectは、test sessionで1回だけ作る（file lockでpytest-xdistのworkerが共有）。S1は自分のcopyに書く。S2は読むだけである。
- 作る間は`tempfile.tempdir`をそのprojectの`tmp/`に向ける（`mock.patch.object`）。process内で作るnlpのstand-in encoderのtemplate（`testing.nlp._stand_in_template`）が、pytestの一時directoryの外に残らない（指摘7）。

#### fixtureの選択

ケースのbuilderの既定と違うもの：

- **forecast**：`testing.forecast.START`から、契約の`dev_end`の35日後までの時間を作る。受入期間の4時間を欠測にする（`FORECAST_ACCEPTANCE_GAPS`）。
  - `make_project`には`drop`引数がない。そこで、そのmoduleの`fixture_hours`に`drop`を渡して呼ぶ（`mock.patch.object`、test helperの中だけ）。
  - 既定のfixtureは受入行が0件になる（「不一致」の3）。
- **recommendation**：各invoiceのCountryを、そのinvoiceの最初の明細のCountryに揃える（`single_country_invoices`）。さらに`recommendation_crafted()`の明細を足す。

| 顧客 | 明細 | 通す規則 |
|---|---|---|
| 14990 | train期間に5,005明細＋devとacceptanceのbasket | R1：`RECO_MAX_HISTORY_LINES`（5,000）を超え、最新の5,000件を残す |
| 14991 | train期間の同じInvoiceDateに2つのinvoice（番号の大きい710002をfileで先に書く）＋dev・acceptanceのbasket（Countryが変わる） | R1の順序（`invoice_no`で、file順ではない）、R4 |
| 14992 | devとacceptanceで、最初のbasketと同時刻の別invoice（番号が大きい方をfileで先に書く） | 対象の選択（同時刻はinvoice番号の小さい方）、devの`invoice_date < as_of`（同時刻の別invoiceは履歴に入れない） |
| 14993 | acceptanceのbasketだけ | R3（履歴なし）、R4（countryはnull） |

- **fraud**：`with_fraud_boundaries`（`testing.fraud`の再生transform）で、新しい顧客c9001–c9004・端末t9001の18取引と12 label eventを足す。日付は既存の60日の中にあり、日単位のsplit（train 36日・dev 12日・acceptance 12日）は動かない。
  - H1：acceptanceの要求（`FRAUD_A1`）とdevの要求（`FRAUD_D1`）のそれぞれに、ちょうど30日前の取引（含む）と、30日＋1µs前の取引（含まない）を置く。
  - H2：`FRAUD_A1`の時点で次のlabelを置く。
    - 要求時刻ちょうどに観測されたlabel（使う）
    - 1µs後に観測されたlabel（null）
    - 1µs後に観測された訂正（前の版を使う）
    - 要求時刻ちょうどに観測された訂正（使う）
  - H3：同じ顧客の同時刻の2取引をacceptance（c9003）とdev（c9004）に置く。互いの履歴に入れず、後の要求ではtransaction id順に並ぶ。
  - 先行取引が5件未満の顧客にfraudを含め、`new_customers` sliceに両方のclassを入れる。
- **nlp**：`nlp_edge_texts()`の52通を足す。どの本文も次を含む。
  - 前後の空白
  - 連続した空白（no-break spaceを含む）
  - NFKCで変わる文字（全角英字、合字の「ﬁ」、丸数字、上付き数字）
  - tabと改行は含まない（生のformatが1行に`label<TAB>text`だからである）。
  - 本文ごとに別の単語を入れ、近重複の群を分ける。これにより各splitに散る。

### U07-S1 `test_each_case_is_evaluated_end_to_end`

- 受入fileとケースの履歴file（`history_files`）が、両候補のsplit manifestに同じdigestで載っていることを確かめる。
- 実際のG02の受付を使う。
  - 基準は`submit`（初回baseline）で受け付け、`run_acceptance`で評価する。
  - 比較は、基準を`baseline`にして`submit`し、評価する。
  - 同じrequest id、同じholdoutで、`holdout_seq`は1・2になる。
  - 基準の再送は`resent`で、同じ報告を返す（再queryしない）。
- loaderは既定（`_loader`なし）で、ケースのPredictorそのものが受入行を推論する。
- 評価器が報告することを、testが自分で導いた値と比べる：
  - **報告**：
    - 保存されて読み込める。
    - `evidence_problems`が空（既定loader・既定evaluator・現役の証拠）で、`test_hook:`の理由がない。
    - intakeは`completed`で、`loader_default`が真。
    - `holdout_reuse:`の理由（何回目、上限、holdout）は、intakeの記録（`holdout_seq`・`max_per_holdout`・`holdout`）と契約の`max_candidates_per_holdout`に等しい（指摘5）。
  - **母集団**：評価した行は、testが受入fileだけから数えた集合と一致する（指摘2）。
    - fraud・nlp：全受入行
    - forecast：目的値が観測された時間
    - vision：全画像
    - recommendation：顧客ごとの最初のbasket（最も早い明細の時刻、invoice番号の順）
  - **予測はそれぞれの凍結モデルのもの**（指摘1）：
    - 比較と基準の予測fileは、row idの並びが同じで、その並びは上の母集団である。
    - 2つの予測fileはdigestも値も違う。
    - 基準の予測fileのdigestは、基準の初回評価のものと同じである。
    - 受入requestの見本（`max_batch`に収まれば全行、収まらなければ等間隔の64行）を、`serving.loader.load_predictor`で比較モデルと基準モデルをそれぞれ読み直して推論する。その出力（`fraud_score`・`prediction`・`items`・`label`・`spam_score`）が、保存予測と完全に一致する。
  - **指標**：主・副指標、比較の`.baseline`・`.delta`をすべて、保存予測・受入label・各候補のmanifestの凍結値から、sklearn・numpy・素のPythonで再計算する。値は一致する（許容1e-9）（指摘3）。
    - 凍結値：`daily_review_cap`・`threshold`・`catalog_size`
    - `.delta`は、maximizeなら比較−基準、minimizeなら基準−比較である。
    - fraudの`recall_at_daily_review_cap`は、受入日ごとに上位`daily_review_cap`件をレビューし、同点はcutで按分する。manifestの上限で計算した値が報告の値に等しい。したがって、`frozen_proposal`のnoteが名指す上限が、指標に実際に使われた。
    - nlpの`ham_false_positive_rate`は、凍結した`threshold`で計算する。
  - **判定**：`inconclusive`である。`threshold_pending:`の項目は、契約で`unknown`の項目とちょうど一致する。初回は`absolute_floor`、更新は`min_improvement`・`non_inferiority_margin`・必須sliceのmarginである。判定の理由（improved・floor_met等）は出ない。
  - **slice**（両方の報告）（指摘4）：
    - sliceの所属は、testが定義から作る。
      - fraud：先行取引数<5、train金額の90%分位点以上
      - forecast：時間帯、`workingday == 0`
      - recommendation：train期間の履歴の有無
      - vision：label別
      - nlp：文字数
    - どのsliceも空ではない。
    - 件数は所属の数に等しい。
    - 値（visionはaccuracy、ほかは主指標）は、そのsliceの行で再計算した値に等しい。定義されない場合（片方のclassだけ等）はnullである。
    - 少なくとも1つのsliceの値は定義される。
  - **ケース固有のnote**：数はtestがfileから数え直す。
    - fraud：`requests`（受入取引数）、`frozen_proposal`（凍結した`daily_review_cap`、枠の総数＝上限×受入日数）
    - forecast：`coverage`（欠測4時間/全時間、評価時間数）、`requests`
    - recommendation：
      - `population`（対象数、train履歴あり・cold-start）
      - `requests`（履歴が上限に達した対象の数。ここでは14990の1件）
      - `catalog`（train期間の異なるitem数で割ること。凍結した`catalog_size`も同数）
      - `coverage`（train外の正解item数）
    - vision・nlp：adapterのnoteはない。sliceで確かめる。

### U07-S2 `test_agent_and_trusted_builders_agree`

各ケースで二つの比較の場面を作る。row id（recommendationは対象）をkeyにして、両側のrequestをcanonical JSONのbytesで比べる。母集団（keyの集合）も比べる。

- **acceptance**：
  - 信頼側は、ケースの受入adapterの`inputs`である。受入fileと`history_files`のbytesと契約から、`acceptance._run`と同じに組む。つまり、受入評価で候補に送るrequestそのものである。この集合が、testが受入fileから数えた母集団に等しいことも確かめる。
  - エージェント側は、ケースpackageのbuilderに同じfileを渡す。対象はエージェント側が自分で選ぶ。
    - fraud：`features.prepare`＋`requests.Builder`（train・dev・受入の取引、全label event。全受入取引について組む）
    - forecast：`builder.series`＋`build_requests`（train・dev・受入の行。対象は`features.origins`）
    - recommendation：対象は`data.dev_subjects`（受入明細でのエージェント側の選び方）。requestは`requests.RequestBuilder`（train・devの明細）
    - vision：`builder.request_records`
    - nlp：`builder.build_requests`
- **dev**：
  - エージェント側は、ケースのtesting helperの`dev_requests`である（smokeがdev予測fileと照合するrequest）。vision・nlpは、dev splitに対するbuilderである。
  - 信頼側は、`evaluation/builders.py`の関数にdev行を対象として渡し、見えるデータをtrain＋devにしたものである。
- 規則の枝を通ることを、fileと信頼側のrequestで数えて確かめる（どれかが0件なら失敗）（指摘6）。
  - fraud（fileから）：
    - ちょうど30日前の取引
    - 30日＋1µs前の取引
    - 要求時刻ちょうど、または1µs後に観測されたlabel
    - 同時刻の取引
  - fraud（requestから）：acceptance・devそれぞれで、観測済みと未観測（null）のentry、windowの下限ちょうどのentry。acceptanceでは、要求時刻ちょうどに観測されたlabel。
  - forecast：acceptance・devそれぞれのnullの履歴時間（F2）
  - recommendation：acceptance・devそれぞれで、次の4つ。devでは加えて、同時刻の別invoiceがある対象。
    - 履歴なし（R3）
    - 履歴あり（R1）
    - 上限で切った履歴
    - 同じ`invoice_date`の2 invoiceを含む履歴
  - nlp：acceptance・devそれぞれで、次の3つ。
    - 前後に空白がある本文
    - 連続した空白がある本文
    - NFKCで変わる本文
- visionは、両側のPNGのbytesが同一である。
  - どちらもIHDR（8bit・colour type 0）、filter 0の行、zlib level 9の1つのIDAT、IENDからなる。
  - test側の独立な最小PNG reader（CRC検査、filter 0のみ）で両側を復号し、IHDRが(28, 28, 8, 0)で、画素が受入file・dev fileの画像と一致することも確かめる。
- 不一致は`pytest.fail`で、場面・件数・field名・null件数を示す（値は出さない）。skip・xfailにはしない。

### U07-S3 `test_smoke_runs_for_all_six_cases`

6ケースそれぞれで、`python -m mlops_factory.cli.main smoke --case <case> --profile lite`を、subprocess（`TMPDIR`はtestの一時directory）で実行する。次を確かめる。

- 終了コード0
- 出力JSONの`case`と、`not performance evidence`の明記
- モデル集合がケースの`MODELS`に等しい
- 各モデルのcandidate digest・model version・予測件数（>0）
- 一時project（`mlops-factory-smoke-*`）が消えていること

### U07-S4 `test_an_empty_holdout_is_refused_before_a_slot_is_used`

オーケストレータが統合時に追加した。forecastの既定fixture（受入行0件）の候補は、受付で`acceptance_data`として拒否される。intakeの記録は作られず、holdoutの枠も使われない。

## 結果（合成fixture。構造の確認であり、性能の証拠ではない）

### ケース別の受入評価（S1、2026-11-16のfixture）

| case | 評価行 | 初回baselineの判定 | 更新（比較 vs 基準）の判定 | 未決として挙がる項目（更新） | ほかの理由（fixtureが小さいため） | ケース固有のnote |
|---|---|---|---|---|---|---|
| fraud | 1,356取引 | inconclusive（`absolute_floor`） | inconclusive | `min_improvement`・`non_inferiority_margin`・slice 2件のmargin | `slice_too_small`（`new_customers` 7行で陽性4・陰性3、`high_amount` 157行で陽性49<50） | requests・frozen_proposal |
| forecast | 840時間中836時間（欠測4） | inconclusive（`absolute_floor`） | inconclusive | 同上＋slice 6件のmargin | `slice_too_small`（weekendの日block 10<30） | coverage・requests |
| recommendation | 35対象 | inconclusive（`absolute_floor`） | inconclusive | 同上＋slice 2件のmargin | `min_samples`（35<100）、`slice_too_small`（known 30、cold-start 5） | population・requests・catalog・coverage |
| vision | 40画像 | inconclusive（`absolute_floor`） | inconclusive | 同上＋slice 10件のmargin | `min_samples`（class別4<50）、`metric_undefined`（macro-F1がresampleの一部で未定義）、`slice_too_small` | なし（label別sliceは10件） |
| nlp | 82通 | inconclusive（`absolute_floor`） | inconclusive | 同上＋slice 3件のmargin | `min_samples`（陽性21<50）、`slice_too_small`（short 39・medium 32・long 11） | なし（文字数sliceは3件） |

- 5ケースとも、報告は現役の証拠（`evidence_problems`が空）である。
- 判定がpass・failにならない理由は、未決の閾値と、小さいfixtureだけである。
- `slice_too_small`は更新の評価だけに出る。fraud・forecastの初回baselineでは、理由は未決の閾値（`absolute_floor`）だけである。

### builderの照合（S2、2026-11-16のfixture）

| case | acceptance（一致/件数） | dev（一致/件数） | 規則の枝（件数） |
|---|---|---|---|
| fraud | 1,356/1,356 | 1,272/1,272 | 30日ちょうど4（acceptance 4・dev 3のentry）、30日＋1µs 2、観測が要求時刻ちょうど4・1µs後2、同時刻8取引 |
| forecast | 836/836 | 2,944/2,944 | nullの履歴時間：acceptance 1,339、dev 3,473 |
| recommendation | 35/35 | 43/43 | 上限で切った履歴各1、同日2 invoice：acceptance 2・dev 1、履歴なし：acceptance 1・dev 10、devの同時刻の別invoice 1 |
| vision | 40/40 | 30/30 | PNGのbytesも同一、復号画素も一致 |
| nlp | 82/82 | 101/101 | 空白・連続空白・NFKCの本文が各場面13 |

recommendationの`country`の不一致（下の1）は、R4の統合で解消した。

## 不一致と提案（2026-11-15時点の記録。解決は末尾）

1. **recommendationの`country`（G04、interfaceはオーケストレータ）**
   - 事象：エージェント側（U04、ADR-0038）は、`as_of`より前の顧客の最新明細のCountryを使い、なければnullにする。信頼側（G04、`builders.recommendation_requests`）は、予測対象の最初の受入basket自身のCountryを使っていた。`interfaces/cases.py`は`country`の規則を定めていなかった（fieldの型だけ）。
   - 件数：acceptanceで31件中5件、devで40件中14件（うち10件はcold-start。エージェント側null、信頼側非null）が違った。
   - 影響：U04のモデルは`country`を使わない。予測と受入の指標には影響しない。
   - 提案：
     - (a) R4（`as_of`より前の最新明細のCountry、なければnull、予測basketは読まない）をinterfaceに定める。
     - (b) G04のbuilderを履歴の明細から取るように変える。
2. **recommendationのfixtureの複数Country invoice（U04、またはH03）**
   - 事象：`testing.fixtures.recommendation`（H03）は、明細ごとにCountryを引く。そのため、U04の既定fixtureでは受付で`acceptance_data`（「25 acceptance invoices name several countries」）になった。
   - 実データ（Online Retail）のinvoiceが1つのCountryであることは、このtaskでは確かめていない。
   - U07は`single_country_invoices`で揃えた。
3. **forecastの既定fixtureには受入期間がない（U03。小さな点はG04）**
   - 事象：`testing.forecast.make_project`の既定（2012-03-12から91日）は、受入fileが0行になる。
   - 空のholdoutが受け付けられて枠を1つ消費し（`holdout_seq` 1、`rows` 0）、評価で拒否された。
   - U07は`forecast_hours()`（`dev_end`＋35日）と受入の欠測4時間で作った。
4. **nlpの孤立surrogate（到達しない差。G04、interface）**
   - 事象：エージェント側の`text.text_error`は拒否し、信頼側の`builders.n1_problem`は受け付けていた。
   - 到達しない理由：受入fileはParquet（UTF-8）で、pyarrowは孤立surrogateを書けない（`UnicodeEncodeError`、確かめた）。
   - 空白だけの判定（`str.isspace()`と`not str.strip()`）は、全code pointで一致する（確かめた）。
5. **nlpの一時directory（U06、軽微）**
   - 事象：`testing.nlp._stand_in_template`の`tempfile.mkdtemp(prefix="nlp-stand-in-encoder-")`が、process内の構築でもsmokeでも`TMPDIR`に残った。
   - 2026-11-16の確認：現在の`testing/nlp.py`は`atexit`でこれを消す。processが`atexit`を通らずに終わる（SIGKILL等）と、まだ残る。
   - U07はprocess内の構築でも`tempfile.tempdir`をpytestの一時directoryに向ける（上記）。U06への残る提案は、templateをproject内（または呼出し側が渡すdirectory）に作ることである。
   - 実行前に残っていた`nlp-stand-in-encoder-*`（既定の`TMPDIR`に36件、以前の実行のもの）は消していない。

## レビュー指摘への対応（2026-11-16）

独立レビューは、植えた変異でtestが落ちるかを調べた。それに応じて次を直した。変異は`scratchpad/u07fix/`で行った。
- `src/`のcopyに変異を当てる。
- `tests/integration/test_m3_cases.py`のcopyのS1・S2を、変異なしで作ったproject（S1・S2とも変異なしで全ケース通過）に対して呼ぶ。
- repositoryのコードは変えていない。

| 指摘 | 変更 | 変異（評価器・builderのcopyに当てた）と結果 |
|---|---|---|
| 1（高）比較の予測が比較モデルのものか確かめていない | 2つの予測fileが違うこと、`load_predictor`での比較・基準の再推論が保存予測と完全一致すること | `_run`で候補の役を基準モデルで推論：5ケースとも失敗（予測fileが同じ）。比較の予測を行の逆順で保存：5ケースとも再推論の照合で失敗。全評価の予測を逆順：recommendation以外は初回の基準予測のdigestで、recommendationは再推論で失敗 |
| 2（中）fraudの母集団を自分自身としか比べていない | 母集団を受入fileから独立に数える（S1・S2）。S2のfraudのエージェント側は全受入取引について組む | `FraudAdapter.row_ids`・`inputs`・`labels`で1行おきに残す（レビューの変異そのまま）：S1・S2とも失敗 |
| 3（中）副指標・delta・凍結値を有限性しか見ていない | 全指標・`.baseline`・`.delta`を凍結値から再計算 | fraudの`review_cap`を1,000倍：失敗。nlpの`ham_false_positive_rate`の`threshold`を0.0に固定：失敗 |
| 4（中低）sliceの検査が空でも通る | 両報告の全sliceで件数と値を再計算し、空のsliceを許さない。fraudに`new_customers`の行を足す | slice値を常にnull：5ケースとも失敗。初回報告だけsliceの所属を反転：5ケースとも失敗。fraudの`new_customers`を`<=`に：失敗 |
| 5（低）報告のholdout利用を見ていない | `holdout_reuse:`の値をintakeの記録と契約に照合 | —（理由文の解析。値が違えば失敗する） |
| 6（低）S2のfixtureが規則の枝を通らない | 上記の追加行と、枝ごとの件数の検査 | エージェント側で次の変異を当てた。いずれもS2が失敗した。nlp：`strip`・NFKC・空白の圧縮。recommendation：最古の5,000件を残す・同時刻invoiceをfile順に・`<= as_of`。fraud：windowを±1µs・観測を`<`に・観測を+1µs・同時刻をid逆順に |
| 7（低）process内の構築がnlpの一時directoryを残す | 構築中の`tempfile.tempdir`をprojectの`tmp/`に | 空の`TMPDIR`で全件を実行し、終了後に`pytest-of-*`とuvのlock以外が残らないこと、`nlp-stand-in-encoder-*`が0件であることを確かめた |

- 変異の1件（nlpの空白の圧縮）は、初回の実行が原因不明のまま止まった（CPU 0.8秒で待機）ため中断した。単独で再実行すると失敗として検知された。
- 同じ回の他の変異は、それぞれ別processで最後まで動いた。

## 検討した代替

- **devだけで照合する**：受入評価で候補に送るrequestを直接比べないことになる。そこで、信頼側adapterの`inputs`（acceptance）を主にした。devは、testing builderの難しい行（fraudのlabel遅延、forecastの週境界と欠測、recommendationのcold-startとfuture-only item）を含むので加えた。
- **recommendationの照合から`country`を除く**：testを弱めることになる。差は、R4の統合で解消するまでS2の失敗として残した。
- **forecast・recommendationで各ケースの既定fixtureをそのまま使う**：受付・評価で`acceptance_data`になり、縦断の残り（推論・指標・報告）を確かめられない。既定fixtureでの拒否は事実として記録し、ownerへ返した。
- **visionで復号画素だけを比べる**：両側の符号化は同一で、bytesが一致する。そこでcanonical JSONの一致を要求し、画素の照合は補助にした。
- **R1の上限を下げて照合する**（両側のmodule定数を一時的に書き換える）：信頼側の定数は評価器のhash済みmoduleの状態で、実行時検査（`namespace_problems`）の対象である。そこで、上限を超える実際の明細（5,005件）を足した。
- **再推論を評価器の`_score`で行う**：評価器自身の経路をなぞるだけになる。serving loaderから独立に読み直し、保存予測と照合する。

## 限界

- fixtureは合成である。数値は構造の確認で、性能の証拠ではない。実データでの`factory acceptance`は実行していない（閾値が決まるまでinconclusive）。
- 照合は、このfixtureの行についての一致である。次の枝は通らないか、構造上届かない。
  - **R2（未清掃の明細）**：D02のsplit fileは、取消・数量/単価の異常・非商品code・顧客IDの欠けた明細をすでに除いている（2026-11-15の時点で、train 2,555行・dev 628行のどれも0件）。両側ともsplit fileを読むので、生の明細は比べていない（ADR-0035の限界と同じ）。
  - **acceptanceでの`invoice_date < as_of`**：acceptanceの履歴の元はtrain・devのsplit fileだけである。最初の受入basketの`as_of`は、それらのどの明細よりも後になる。したがって、`<`と`<=`の違いはacceptanceの場面では構造上現れない。devの場面では、対象のbasket自身の明細と同時刻の別invoiceが履歴の元に入るので現れる（変異`<= as_of`はdevの43件すべてで差になった）。
  - **forecast**：`with_fraud_boundaries`のような境界の追加はしていない。週境界・欠測・split境界の時間（U03のfixture）と受入の欠測4時間だけである。
- 再推論は、見本の行を`max_batch`ごとの呼出しで行う。評価器は、fraud・forecastでlabelやtargetを運ぶ行を同じ呼出しに入れないので、呼出しの切り方は評価器と違う。それでも出力は完全一致した。fraud・forecastのPredictorは行ごとに計算するためである。
- エージェント側のbuilderを受入行に適用するのはtestだけである。運用では、エージェントは受入行を読まない。
- test helperの中で、2つのものを一時的に置き換えている（`mock.patch.object`）。
  - forecastの受入の欠測を作るための`testing.forecast.fixture_hours`
  - 構築中の`tempfile.tempdir`
  - U03の`make_project`が`fixture_hours`を呼ばなくなると、欠測は入らない。その場合はS1の「欠測4時間」の検査が失敗して気づける。

## 検証

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 6 tests/integration/test_m3_cases.py
uv run --frozen ruff check tests/integration/test_m3_cases.py src/mlops_factory/testing/m3.py
uv run --frozen ruff format --check tests/integration/test_m3_cases.py src/mlops_factory/testing/m3.py
uv run --frozen mypy tests/integration/test_m3_cases.py src/mlops_factory/testing/m3.py
```

- 2026-11-15：15 passed、1 failed（recommendationの`country`）。
- 2026-11-16（R4などの統合とレビュー指摘の反映の後）：17 passed、0 failed。
  - 内訳：S1が5、S2が5、S3が6、S4が1。
  - 所要は`-n 6`で24–45秒（4回。ばらつきは同時に動いた他の処理による）。空の`TMPDIR`での実行は24.5秒だった。
- ruff・mypyは問題なし。
- 変異の結果は上の表のとおりである。

## 不一致の解決（2026-11-15、オーケストレータ）

- 1（recommendationの`country`）：R4を定め、信頼側（G04）をエージェント側の規則に合わせた（ADR-0035の追補）。`test_agent_and_trusted_builders_agree[recommendation]`は一致になった。
- 2（複数Countryのinvoice）：信頼側がbasketのCountryを読まなくなったため、拒否の理由がなくなった。fixtureの補正（`single_country_invoices`）は、実データの設計に合わせるために残した。
- 3（forecastの既定fixtureは受入行が0件）：空のholdoutを、枠を使う前に拒否するようにし、U07-S4で検査する。
- 4（孤立surrogate）：N1に明記し、信頼側も拒否する。
- 5（nlpのsmokeが一時directoryを残す）：未対応（U06の軽微な残課題、引継ぎに記録）。
