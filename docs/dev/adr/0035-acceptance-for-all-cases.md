# ADR-0035: 受入評価の5ケース対応（信頼側のrequest builderとadapter、評価器の新版）

- 状態：採用（2026-11-15、G04。2026-11-16に主セッションがG04のverify（終了0）とdoneを行った。証拠は[tasks/evidence/G04.json](../../../tasks/evidence/G04.json)）
- 実装：
  - `src/mlops_factory/evaluation/builders.py`（新規。信頼側のrequest builder）
  - `src/mlops_factory/evaluation/case_adapters.py`（新規。5ケースのadapterと登録表`ADAPTERS`・`adapter_for`）
  - `src/mlops_factory/evaluation/cases.py`（adapterのprotocolと`AcceptanceInputs`の拡張、`list[str]`・`list[float]`の型検査）
  - `src/mlops_factory/evaluation/acceptance.py`（履歴fileの検証、batchの分け方、gateへのcluster・block・day、label由来のslice）
  - `src/mlops_factory/evaluation/bundle.py`（`interfaces/cases.py`と新moduleを評価器の必須memberに追加）
- 前提：[ADR-0034](0034-m3-case-interfaces.md)（`interfaces/cases.py`の入出力と履歴規則H1–H3・F1–F3・R1–R3・V1・N1）、[ADR-0024](0024-acceptance-evaluator.md)（受入評価器）、[ADR-0022](0022-evaluation-gates.md)（ゲートと凍結値）、[06-evaluation](../../design/06-evaluation.md)、[design-decisions §2.3](../plan/design-decisions.md)

## 背景

G02の受入評価器はanomalyだけを扱い、1行を1つの独立なrecordとして候補へ渡していた。残る5ケースには次の違いがある。

- fraud・forecast・recommendationの推論には、予測時点までの履歴が要る。ADR-0034は、履歴をrequestに含めること、信頼側（評価器）とエージェント側（U02–U06）が同じ規則を独立に実装することを決めた。
- 評価契約のCIは、fraudが顧客cluster、forecastが日block、recommendationが顧客cluster、nlpが重複群clusterである。G01のgateはこれらを受け取れるが、G02はgateへ渡していなかった。
- recommendationの予測は一覧（`list[str]`）で、出力dtypeに`list[str]`・`list[float]`がある。visionは多クラスである。
- 一部のsliceの定義は散文である（「予測時点までの取引数が5未満の顧客」など）。visionのsliceはlabelで定義される。
- anomaly以外の評価閾値（`min_improvement`等）は未決（`unknown`）である。

## 決定

### 信頼側のrequest builder（`builders.py`）

- `interfaces/cases.py`の規則を評価器自身のコードで実装する。`mlops_factory.cases.*`（エージェント側）はimportせず、読まない。U07で両者の一致を照合する。
- 時刻はUTCのマイクロ秒整数で扱い、`canonical_time`と同じく切り捨てる。比較は`parse_time`の値どうしの比較と等しい。
- **fraud（H1–H3）**：
  - 履歴は、見えている全取引（train・dev・受入の行）のうち、その顧客（端末）の`tx_time - 30日 <= t < tx_time`のものである。順序は`(tx_time, transaction_id)`の昇順。
  - 各entryのlabelは、`observed_at <= tx_time`のlabel eventのうち最大のversionである。なければnull（未観測は陰性にしない）。後で観測された訂正は使わない。
  - windowが`FRAUD_MAX_HISTORY`を超えたら拒否する（切り詰めない）。
- **forecast（F1–F3）**：
  - 履歴は`origin - 336h`から`origin - 1h`までの毎時である。
  - 行のない時間や欠けた値はnullにし、補間しない。データの開始前の時間もnullのentryになり、常に336件である。
  - 暦は予測対象時間（受入行）のもので、`calendar.hr`が起点の時と違えば拒否する。
- **recommendation（R1–R3）**：
  - 対象（subject）は、顧客ごとの受入期間の最初のbasketである。順序は`(invoiceの時刻, invoice番号)`で、invoiceの時刻はその最も早い明細の時刻。row idはそのinvoice番号。
  - `as_of`はそのbasketの時刻、kは10（契約の指標が@10のため）。
  - 履歴は、その顧客自身のsplit fileの明細のうち`invoice_date < as_of`のものである。split fileにある明細をそのまま渡し、評価器はそれ以上清掃しない（R2）。
  - 順序は`(invoice_date, invoice_no, 行番号)`。長ければ最新の`RECO_MAX_HISTORY_LINES`件を残す。
- **vision（V1）**：28×28・uint8の画素を決定的なPNGにする。IHDR（bit depth 8、colour type 0）、filter 0の行をzlib level 9で圧縮した1つのIDAT、IENDからなる。標準base64で渡す。形や型の違う画像は拒否し、変換しない。
- **nlp（N1）**：本文をそのまま渡す。N1に反する本文（空、空白だけ、NUL、2,000文字超）があれば、評価を拒否する。修復も除外もしない。
- 履歴を持つrequestは`LazyRequests`で必要な時に組む。毎回新しいobjectを返すため、候補が入力を書き換えても別のモデルのrequestは変わらない。メモリも1 batch分に収まる。

### 予測時点の情報を同じ呼出しに混ぜない（`latest_revealed`、`acceptance._batches`）

- 1回の`predict`には最大`max_batch`件を渡す。そのため、あるrowのlabelやtargetを別のrequestが運ぶと、同じ呼出しの中で漏れる。
  - fraud：後の取引の履歴には、先の受入行の観測済みlabelが入る。
  - forecast：次の時間の履歴には、その時間の需要（target）が入る。
- builderは、各requestが運ぶ最も新しい受入行の位置（`latest_revealed`）を返す。評価器は、そのような組を同じ呼出しに入れない。受入行は予測時刻の順に並べて渡す。
  - これにより、候補はあるrowの出力を返した後で初めて、そのrowのlabelを含むrequestを受け取る。
  - forecastでは、毎時が1回の呼出しになる。leaseの更新はこのときだけ1秒ごとに間引く。
- anomaly・vision・nlp・recommendationはこの制約を持たない（`None`）。anomalyのbatchは従来どおりである。

### 履歴fileの検証（`acceptance.py`）

- adapterは`history_files`（`.factory`からの相対path）を宣言する。
  - fraud：`data/splits/fraud/{train,dev}.parquet`、`{train,dev}_label_events.parquet`、`operator/acceptance/fraud/acceptance_label_events.parquet`
  - forecast・recommendation：`data/splits/<case>/{train,dev}.parquet`
  - 上記はD02が書き、split manifestに載せるfileである。
- 各fileは候補のsplit manifestに載っていなければならない。baselineのsplit manifestも同じdigestを載せていなければならない。満たさなければ`holdout_mismatch`とする。
- 受付時に、disk上のdigestを確かめてから枠を消費する。
- 評価時は1回だけ読み、そのbytesのdigestを確かめる（違えば`holdout_changed`）。requestはそのbytesから組む。
- 全モデルの実行後にもう一度確かめる（`holdout_changed`）。`evidence_problems`も再検査する。

### adapter（`case_adapters.py`）

| case | truth・評価母集団 | CI | slice | 凍結値（`inference_config`） |
|---|---|---|---|---|
| fraud | 全受入行の合成truth `is_fraud`（labelが届かない行も含む） | `customer_id` cluster、dayはUTC日付 | 予測時点より前の取引数（全期間）< N、amount ≥ trainの(100−p)%分位点（線形補間） | `threshold`・`daily_review_cap`（1以上で、どの受入日の取引数よりも小さい整数。baselineと同じ値）・`score_direction` |
| forecast | 目的値が観測された時間の`cnt`。欠測は件数をcoverageのnoteに記録し、評価しない | `day` block（UTC日付） | `hr in a-b`、`<暦> == v` | なし（schemaだけ） |
| recommendation | 顧客ごとの最初のbasketの全item（train catalog外のitemも残す） | `CustomerID` cluster | train期間の履歴の有無 | `catalog_size`（評価器が数えたtrain期間の異なるitem数と等しいこと）・`catalog_digest`（存在だけ） |
| vision | 公式label、`n_classes`=10（interfaceから） | paired | `label == k`（予測の後にlabelから作る） | `n_classes`があれば10 |
| nlp | `label == spam` | `dup_group` cluster | 文字数（code point）の範囲 | `threshold`・`score_direction` |

- **sliceの定義**：明示したpatternにだけ一致させ、コードとして評価しない。未知の定義、CIの方法やkeyは推測せず、評価を拒否する（`acceptance_data`）。
- **候補のschema**：候補は`interfaces.cases.input_schema(case)`・`output_schema(case)`と同一のschemaで凍結されていなければならない。違えば`frozen_config`とする。
- **出力の検査**：宣言したfield・dtype・`values`・`min`/`max`に加え、caseの規則を検査する。
  - recommendation：itemはちょうど`min(k, catalog_size)`件で重複がなく、train期間のitemである。scoreは同じ件数で有限、非増加である。`catalog_size`は評価器が数えた値を使う。
  - vision：scoreの和が1（誤差1e-6）。
  - forecast：`target_time`がrequestの起点に等しい。
  - いずれも違反は`output_schema`とする。
- **自己申告の扱い**：候補が自分について申告する値（`threshold`、`review_recommended`、nlpの`label`、`fallback`）は型だけ検査し、指標には使わない。schemaの`rule`（`review_recommended = fraud_score >= threshold`等）との整合も検査しない。
- **labelの読み方**：labelは全モデルの予測を集め終えた後に、同じbytesから復号する。入力側の関数はlabel列を読まない。fraudの`is_fraud`、recommendationの`StockCode`、visionの`labels`、nlpの`label`を除いたfileでも入力は組める。forecastは後の起点の履歴として受入行の`cnt`を読むが、予測する行自身の需要はそのrequestに入らない。
- **報告**：母集団・coverage・履歴の件数は`note:`で始まる理由として報告に載せる。件数だけを載せ、行・本文・itemは載せない。recommendationでは、train期間外の正解itemの件数も載せる。

### ゲートへの受け渡しと未決の閾値

- `_run`は`GateInputs`にadapterのclusters・blocks・daysと、入力由来のsliceおよびlabel由来のslice（vision）を渡す。凍結値は`candidate_params`・`baseline_params`として渡す。
  - fraud：`recall_at_daily_review_cap.review_cap`
  - nlp：`ham_false_positive_rate.threshold`
  - recommendation：`catalog_coverage.catalog_size`
  - vision：`macro_f1`・`accuracy`の`n_classes`
- 一覧型の予測（object配列）は有限性の検査を飛ばす（adapterが検査済み）。`store_predictions`はParquetのlist列として保存する。
- 未決の閾値は、G01の`pending_thresholds`がそのまま`threshold_pending:`の理由にする。判定は`inconclusive`で、pass・failにしない。
  - 初回baseline：`absolute_floor`
  - 更新候補：`min_improvement`・`non_inferiority_margin`・必須sliceの`non_inferiority_margin`
  - 決定は人（evaluation_owner）が行う。

### 評価器の新版（`bundle.py`）

- 評価器の必須memberに`interfaces/cases.py`（`CASE_INTERFACE_MEMBER`）、`evaluation/builders.py`、`evaluation/case_adapters.py`を加えた。
- `candidate_code_problems`は、snapshotに載っていれば`interfaces/cases.py`の一致も要求する（候補のPredictorもこの入出力契約を使うため）。
- 実行時の検査は、登録表のadapterがhash済みmoduleのclassのinstanceで、instance属性を持たないことを確かめる。従来は`cases.py`のclassに限っていた。
- digestが変わるので、これは新しい版である。
  - 既存のholdoutのpinは旧版を指したままであり、新版での受付は`evaluator_changed`で拒否される。evaluation_ownerが`repin_evaluator`（方針の`change_evaluator`）で再pinする。
  - 新しいholdout（fraud等）は、最初の受付で新版にpinされる。
  - anomalyの既存の評価報告・証拠・旧bundleは書き換えない。旧pinの下の報告は、再pinの後は現役の証拠でなくなる（ADR-0024のとおり）。

## 検討した代替

- **エージェント側のbuilder（`cases/<case>`）を呼ぶ**：agentが編集できるコードが、受入の入力・履歴・母集団を決めてしまう。ADR-0034のとおり独立に実装し、U07で照合する。
- **requestを`max_batch`ごとにまとめて渡す（anomalyと同じ）**：forecastでは同じ呼出しの中で次の時間の需要が見え、fraudでは観測済みlabelが見える。予測時刻順に並べ、運ぶ情報で呼出しを分ける。
- **forecastの欠測targetを補間して評価に含める**：未来の値による補間になる。除外して件数をcoverageへ記録する（design-decisions §2.3）。
- **recommendationの正解からtrain catalog外のitemを除く**：future-only itemがmissに数えられず、Recall@10が過大になる。残してmissに数え、件数を報告する。
- **散文のslice定義を一般の式として解釈する**：契約の文面が変わると意味が黙って変わる。明示したpatternだけを受け付け、知らない定義は拒否する。
- **未決の閾値に仮の値を置いて判定する**：決定権は人にある。`inconclusive`とし、未決の項目を理由に挙げる。
- **adapterを`cases.py`に追加し続ける**：1 fileが大きくなり、protocol・汎用部とケース固有部の境界がわかりにくい。新moduleに分け、どちらも評価器digestに入れた。

## 限界・未決

- **R2の「未清掃の明細」**：D02のsplit fileは、取消・数量/単価の異常・非商品code・顧客IDの欠けた明細をすでに除いている。評価器はsplit fileの明細をそのまま渡すので、生の明細（xlsx）は渡らない。U04が生の明細を使う場合、U07の照合で差が出る。
- **同じinvoice内の明細の順序**：interfaceに定めがない。評価器は行番号（`row_id`）で並べる。
- **同時刻のbasket**：顧客の受入期間の最初のbasketが同時刻に複数あるとき、interfaceに定めがない。invoice番号の小さい方を対象にし、他は対象にも履歴にも入れない。
- **visionのPNG符号化**：PNGは同じ画素でもbytesが一意でない。U07がrequestのbytesを比べるなら、上記の符号化を両側で使うか、復号した画素で比べる必要がある。
- **fraudの散文sliceの解釈**：`new_customers`は全期間の先行取引数（30日windowではない）、`high_amount`は`>=`分位点（`np.quantile`の線形補間）とした。評価契約の版で明文化するのが望ましい。
- **`catalog_digest`の検証**：計算方法がinterfaceにないため、評価器は値の存在だけを確かめる。catalogの所属は、train期間のitemであること（必要条件）までしか確かめられない。
- **`catalog_size`の一致**：候補の`catalog_size`は、train期間の異なるitem数と等しくなければならない。U04がcatalogをさらに絞る（出現回数の少ないitemを除く等）と`frozen_config`で拒否される。この扱いはU07で照合する。
- **fraudの`threshold`**：凍結値として必須にした。ただし、契約の指標（AP・日次上限内recall）はこれを使わない。
- **forecastの呼出し回数**：forecastの受入は、毎時1回の`predict`になる（実データで約2,900回）。leaseは1秒ごとに更新する。
- **native_logical**：候補は同じプロセスで動くため、候補のコードが受入fileやsplit fileを自分で読むことは防げない（ADR-0024と同じ）。
- **hookを通した縦断の範囲**：G04の検査は`acceptance._run`をtest hook（`_loader`）で呼ぶ。受付（`submit`）のコード検査は実際のcase packageを要するため、5ケースの縦断はU07で行う。履歴fileの受付時検査は、`_run`と同じ関数（`_history_entries`・`_history_on_disk`）で行う。
- **再pinの入口**：`repin_evaluator`のCLIはない。実際の`.factory`でanomalyのholdoutが旧版にpinされていれば、anomalyの新しい受付は再pinまで拒否される。

## 検証

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_acceptance_cases.py \
  tests/integration/test_acceptance.py tests/integration/test_acceptance_cli.py \
  tests/integration/test_approval.py tests/scenarios/test_x19_evaluator_tamper.py
```

- `tests/integration/test_acceptance_cases.py`。各ケースの一時projectは、合成fixture表（fraudは本プロジェクトの生成器を小さなparameterで使う）を実際のD02（`build_case`）で分割する。構造の検査であり、性能の証拠にしない。候補はinterfaceのschemaでR02の`freeze`により凍結し、検査用のscorerを`_loader` hookで読み込む。
  - S1 `test_trusted_builders_follow_the_history_rules`：手で組んだ表に対し、requestが手書きの期待値と一致する。
    - fraud：30日windowの境界（含む・含まない）、同時刻の取引の除外、id順、観測時刻ちょうどのlabel、T後の訂正の不使用、T前の訂正の採用、`latest_revealed`。
    - forecast：336件の毎時、行のない時間と欠けた値のnull、暦の`hr`の不一致の拒否。
    - recommendation：最初のbasketの選択、`as_of`ちょうど・以後の明細の除外、取消・数量0の明細の保持、5,000件への切り詰め。
    - vision：PNGを独立に復号すると、元の画素とIHDRに一致する。
    - nlp：N1違反を拒否する。
    - すべてのrequestが、`interfaces.cases.input_schema`の独立な読み取りに従う。
  - S1 `test_injected_future_rows_never_reach_a_request`：次を1件ずつ注入しても、対象のrequestは変わらない。過去の明細を1件足すと履歴に入ることも確かめる。
    - fraud：T+1µsの取引、T+1µsに観測された訂正。
    - forecast：起点以後の需要・天気。
    - recommendation：`as_of`ちょうど・以後の明細。
    - 縦断の検査：scorerが受け取ったrequestに予測時刻以後のentryはない。同じ呼出しの中に、他のrequestがlabelを運ぶ行はない。forecastは毎時1回・時刻順である。
    - split manifestと違うtrain fileは、scorerが呼ばれる前に`holdout_changed`で拒否される。
  - S2 `test_truth_and_population_per_case`：
    - fraudは全行で、truthは`is_fraud`（labelが届かない行を含む）。
    - forecastは欠測3時間を除き、coverageのnoteに件数が載る。
    - recommendationは顧客ごとの最初のbasketで、train外のitemを残す。
    - visionは公式label、nlpはspam。
    - label列を除いたfileでも入力が組める。
    - `_run`は全モデルの予測の後にだけ`labels`を呼ぶ。
  - S3 `test_ci_keys_slices_and_frozen_parameters_reach_the_gate`：
    - 報告の値・CIが、testが独立に作ったkeyで呼んだgateの結果と一致する。keyは顧客cluster・UTC日付・日block・重複群cluster・顧客cluster。
    - AP・MAE・日次上限内recall（別の上限で凍結した候補でも）・ham FPR・catalog coverage・Recall@10・macro-F1（10 class）を、独立に計算した値と照合する。
    - slice件数・visionのclass別正解率を照合する。
    - 凍結値の欠落・型違い・向き違い・interface外のschemaは`frozen_config`で拒否する。
  - S4 `test_list_outputs_are_checked_strictly`：次はいずれも`output_schema`で拒否し、予測を保存しない。
    - `list[str]`・`list[float]`の要素の型違い・欠損・tuple・NaN・bool。
    - recommendationのitemの重複・1件の過不足・scoreの長さ違い・増加・train外のitem・未知のfallback。
    - visionのscoreの和、forecastの`target_time`、nlpのlabel、fraudのbool。
  - S5 `test_unknown_thresholds_make_the_verdict_inconclusive`：
    - 5ケースとも、初回baselineと更新候補の判定が`inconclusive`である。理由には未決の項目（`absolute_floor`、`min_improvement`、`non_inferiority_margin`、必須sliceのmargin）が挙がり、判定の理由（improved・floor_met等）は出ない。
    - 正解を知るscorerでも、その逆でも同じである。
    - 一時copyで閾値を決めた版（nlp・forecast）では、同じscorerが`pass`と`fail`に分かれる。
  - S6 `test_evaluator_digest_covers_the_case_interfaces`：
    - `interfaces/cases.py`と新moduleが必須memberであり、どれを変えてもdigestが変わる。`EvaluatorChanged.changed`はそのmemberだけを挙げる。
    - hash外のadapterは実行時に拒否される。
    - 旧版にpinしたholdoutは、agentの再pinを拒否し、evaluation_ownerの再pinで新版になる。旧bundleは検証可能なまま残る。
    - snapshotと違う`interfaces/cases.py`は`candidate_code_problems`に挙がる。
  - 変異の検査（一時的に評価器を変えて戻した）：次の11件はいずれも該当する検査が失敗した。
    - dayを渡さない。
    - fraudのwindowを「T以下」にする。
    - 未来のlabelを使う。
    - batchの制約を外す。
    - forecastの履歴に起点を含める。
    - train外itemの検査を外す。
    - visionのsliceを全行にする。
    - nlpのclusterを外す。
    - blockを渡さない。
    - 最初でなく最後のbasketを選ぶ。
    - `interfaces/cases.py`をmemberから外す。
- `tests/integration/test_acceptance.py`（G02、anomaly）は、下記のレビューでの修正の後も変更なしで通る。

## レビューでの修正（2026-11-15）

独立レビューが再現した欠陥の修正である。指摘ごとに回帰テストを`tests/integration/test_acceptance_cases.py`に足した。上記の決定のうち、以下と食い違う記述はこの節が優先する。

### 1. 返した後の出力を書き換えられた（重大）

- **事象**：評価器は候補が返したdictそのものを保持していた。値を読むのは、全batchの後の`adapter.predictions`だった。
  - 候補は、返したdictを覚えておける。そのrowのlabelやtargetを後のrequestが運んできた時点で、先の出力を書き換えられた。forecastのMAEは9.82から0.71に、fraudのAPは0.49から0.79に変わった。
  - 読むたびに値を計算するMappingでも同じことができた。
  - `latest_revealed`による呼出しの分割（上記）は、この欠陥があると保証にならなかった。
- **修正**：`predict`が返った直後に、batchを組込みの値だけのcopyにする（`cases.plain_outputs`）。評価器はこのcopyだけを検査し、使う。
  - recordは、ちょうど`dict`でなければならない。それ以外のMapping（dictの派生classを含む）は`output_schema`で拒否する。
  - 値は基底classのmethodで複製する（`float.__float__`・`int.__int__`・`str.__str__`・`list.copy`）。派生classの数値（numpyのfloat等）も、格納された値のplainなcopyになる。後から別の値を計算させることはできない。
  - 型の検査（`check_outputs`）はこのcopyに対して行う。
- **回帰テスト**：`test_outputs_are_frozen_when_predict_returns`
  - 返したdictを後で書き換えるscorerの結果は、書き換えないscorer（常に0、常に0.5）と同じ予測digest・同じ指標になる。
  - numpyのfloatは受け付け、結果は変わらない。
  - 読むたびに計算するMappingとdictの派生classは拒否する。

### 2. 実行時の完全性検査の穴（中）

- **事象**：
  - `loaded_code_problems`は、classの本体に書かれたmethodだけを照合していた。親classから継承したmethod（`label_slices`・`label_notes`・`history_files`・`read_rows`等）を派生classに上書きしても検知しなかった。
  - moduleやclassのデータも照合していなかった。例えば`FraudAdapter.score_field`・`SUM_TOLERANCE`・`RECO_SLICES`・`builders.US_PER_HOUR`である。
  - adapterについては、moduleとinstance属性しか見ていなかった。
  - `builders.US_PER_HOUR`の符号を反転すると、forecastのrequest 0が起点以後の336件を運び、検査は空を返した。
  - `LazyRequests`は候補のコードが動いている間にrequestを組むので、影響が大きい。
- **修正**：
  - **moduleの状態の再導出**（`bundle.namespace_problems`）：hash済みの各sourceを新しいmodule objectで再実行し、読み込み済みのnamespaceと構造的に比べる。評価器のsourceはimport時の副作用を持たない（import・定義・定数の代入だけ）。
    - 名前の集合が同じであること。余分なglobal（builtinの上書き等）も変更として扱う。
    - データが等しいこと（定数、表、compiled pattern、instance）。
    - module内の各classについて、class辞書が同じであること。派生classに足した継承methodや、変えたclass属性も検知する。
    - 関数はcode objectとdefault引数で比べる。
    - 評価器の実行時検査（受付時、評価開始時、全モデルの実行後）に加えた。所要は1回約70 msである。
  - **adapterの継承**：登録表の各adapterについて、MRO（`object`を除く）のすべてのclassが、hash済みmoduleの最上位classでなければならない。
  - **requestの照合**（`acceptance._request_digest`）：全requestを、候補のコード（loadを含む）が動く前に1回組み、digestを取る。候補に渡す各requestをこのdigestと照合する。
    - 候補の実行中に組み直したrequestが違えば、送る前に`evaluator_changed`で拒否する（要求をtaintする）。
    - 組み直しが例外になった場合も同じである。
    - 候補の実行中に評価器の状態を変えて元に戻しても、変わったrequestは候補に届かない。
- **回帰テスト**：`test_runtime_check_covers_inherited_methods_and_module_state`
  - 次の変更はいずれも検知し、元に戻すと検査は空になる。
    - 派生classへの継承methodの設定
    - class属性
    - module定数
    - 表の項目
    - builderの定数
    - builtinの上書き
    - gateの表
    - `interfaces/cases.py`の規則
  - 実行後まで残った変更は、指標の計算の前に`evaluator_changed`で拒否する。
  - 実行中に変えて次の呼出しで戻す候補は、変わったrequestを受け取らない。2回目の呼出しは来ず、`evaluator_changed`になる。
- **限界（native_logical）**：
  - 候補は評価器と同じprocess・同じOSユーザーで動く。hash対象外のmodule（標準libraryの`hashlib`・builtins、numpy・pandas、contracts・lineage等）、評価器が保持するobjectのgc経由の書換え、候補が起動したthreadによる並行の書換えは防げない。
  - `namespace_problems`は検査の時点で残っている変更を見る。requestの照合は、評価器がhash済みのコードで組むrequestについてだけ成り立つ。
  - これは封じ込めではなく検知である（ADR-0024と同じ）。

### 3. 拒否でなく異常終了になった（低〜中）

- **事象**：
  - `_value_ok(10**400, "float")`は`OverflowError`を投げた。例外が`_score`・`evaluate`の外へ出て、受付は`output_schema`で確定せず`running`のまま残った。anomalyを含む、すべてのfloat fieldに当てはまる。
  - `_score`は`check_predictor`の後で`predictor.info.max_batch`を読み直していた。2回目に0を返すpropertyで`ValueError`になった。
- **修正**：
  - float範囲を超える整数は、有限のfloatではない（無効な値）とする。
  - 出力の複製・検査で起きた`ArithmeticError`・`TypeError`・`ValueError`は、`output_schema`の拒否にする。
  - `max_batch`は`_score`で1回だけ読み、正の整数であることを確かめる。読めない、または不正なら`predictor_load`とする。
  - anomalyの判定は変わらない（G02の検査が変更なしで通る）。
- **回帰テスト**：`test_malformed_outputs_and_predictor_info_are_refusals`
  - 5ケースのfloat field・`list[float]`に`10**400`を入れると、`output_schema`になる。
  - `_score`にだけ`max_batch=0`を返す、または例外を投げる`info`は、`predictor_load`になる。

### 4. 候補が分母を選べた（低）

- **事象**：`daily_review_cap`（1以上の任意の整数）と`catalog_size`（train期間のitem数以下の任意の値）を候補の凍結値から取っていた。`daily_review_cap=10**6`で凍結した定数scorerは、`recall_at_daily_review_cap`が1.0になった。
- **修正**：
  - **`catalog_size`**：評価器が読むtrain fileから、train期間の異なるitem数を数えて使う。候補の凍結値がこれと違えば`frozen_config`で拒否する。報告には、評価器が数えた値で割ったことを`note: catalog:`として載せる。
  - **`daily_review_cap`**：契約にレビュー能力を定める項目がないため、候補の凍結値（提案）を使う。ただし次の制約を置く。
    - どの受入日の取引数よりも小さいこと。そうでなければ、その日の全行がレビュー済みに数えられる。違反は`frozen_config`とする。
    - 更新候補では、候補とbaselineが同じ値であること（`shared_params`）。違う上限どうしの対の比較は意味をなさない。違反は`frozen_config`とする。
    - 報告には、人が決めていない候補の提案値であることを、レビュー枠の総数とともに`note: frozen_proposal:`として載せる。
  - レビュー上限の値そのものは、business_ownerが契約の新しい版で決めるべきである（未決）。
- **回帰テスト**：`test_frozen_denominators_are_trusted_or_bounded`
  - train item数と違う`catalog_size`（10、item数+1、10,000）は拒否する。
  - `daily_review_cap`が`10**6`や最小の受入日の取引数に等しい場合は拒否する。最小の日の取引数−1なら受け付け、定数scorerのrecallは1未満で、noteが載る。
  - 上限の違うbaselineとの比較は拒否する。

### 5. 自己申告の`rule`（変更なし）

fraudの`threshold`・`review_recommended`とnlpの`label`は、schemaに`rule`が宣言されている。評価器はこれらを型だけ検査し、`rule`との整合は検査しない。指標にも使わない（上記「自己申告の扱い」）。anomalyと同じ扱いで、G02の検査（自己申告を無視して再計算する）と揃えた。

## U07の照合からの修正（2026-11-15、オーケストレータ、評価器の新版）

- **recommendationの`country`（規則R4を`interfaces/cases.py`に追加）**：
  - 信頼側のbuilderは、予測対象のbasketのCountryを使っていた。予測時点ではまだ知りえない値である。エージェント側（U04）は、as_of以前の最新の明細のCountryを使っていた。
  - R4を「as_ofより前の最新の明細（historyの最後）のCountry、なければnull」と定め、信頼側を合わせた。
  - basketの列（`BASKET_COLUMNS`）からCountryを外し、明細（`LINE_COLUMNS`）に加えた。同じinvoiceの複数Countryを理由とする拒否はなくなった。
  - 検査：`test_trusted_builders_follow_the_history_rules`。basketのCountryとas_of以後の明細のCountryを使わないこと、履歴がなければnullになることを確かめる。
- **N1の孤立surrogate**：N1に「孤立surrogateは`InvalidInput`」を加え、`n1_problem`が拒否するようにした（エージェント側U06と同じ）。
- **空のholdout**：受入行が0件の分割は、intakeの記録（holdoutの枠）を作る前に`acceptance_data`で拒否する（`test_an_empty_holdout_is_refused_before_a_slot_is_used`）。
- `interfaces/cases.py`と`evaluation/`の変更で評価器のdigestが変わるため、新しい版になる。既存の報告は書き換えない。

## G04-R1（2026-11-16、T03）

- 失敗：`test_list_outputs_are_checked_strictly`は、拒否した評価が何も保存しないことを、「予測のdirectoryがない」で確かめていた。T03（`-n 8`の全件）では、同じworkerの別testが先に、共有のworld projectへ予測を保存していた。
- 修正：拒否の前後で保存したfileの集合を比べる（test自身）。
