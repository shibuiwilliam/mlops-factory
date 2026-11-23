# ADR-0020: 6ケースのドリフトのユースケースと再生シナリオ（監視設定・合成変換・診断rule・期待表）

- 状態：採用（2026-11-16、O03。2026-11-16に主セッションがO03のverify（終了0）とdoneを行った。証拠は[tasks/evidence/O03.json](../../../tasks/evidence/O03.json)）
- 実装：`src/mlops_factory/monitoring/scenarios/`
  - `settings.py`：ケース別の監視設定（O02の設定の版v1→v2→v3。v4はO02の校正）
  - `summaries.py`：履歴・basket・画像・本文を数値と閉じたカテゴリへ要約する派生field
  - `transforms.py`・`fraud_gen.py`：注入する合成変換と、シナリオ用の生成器`fraud-gen/1.1.0`
  - `frames.py`・`replay.py`・`world.py`：窓、再生の作業領域、仮想時計の再生（DriftReport・抑止の判定・診断）、共通の組立て
  - `anomaly.py`・`fraud.py`・`forecast.py`・`recommendation.py`・`vision.py`・`nlp.py`：ケース別のシナリオ
  - `diagnosis.py`：決定的な診断rule（L02が使うinterface）
  - `catalog.py`：期待する診断の表
- 検査：`tests/scenarios/test_drift_usecases.py`（O03-S1〜S7の7件。レビュー指摘の回帰を各件に含む）
- 前提：[12-drift-detection](../../design/12-drift-detection.md)、[ADR-0018](0018-drift-detection-plan.md)、[ADR-0019](0019-drift-detection.md)（O02）、[ADR-0050](0050-delayed-labels-and-snapshots.md)（F01、2回目のレビュー後の版で再実行）、[ADR-0048](0048-m4-plan.md)
- 変更していないもの：O02のlibraryと既定設定（`monitoring/drift/**`）、F01（`feedback/**`）、`data/fraud_generator.py`（`fraud-gen/1.0.0`）とそのデータ・pin、共有の契約・interface・`cli/main.py`・`tests/scenarios/catalog.yaml`

## 背景

O02は6信号・校正・抑止・`DriftReport`のlibraryを用意したが、ケース別の数値（閾値・最小件数・季節列・出力名）と、テキスト・画像・推薦の要約は「O03」として`inconclusive`のまま残した。12-drift-detectionはケースごとに、自然に起こり得るドリフトの再生、注入する検証用ドリフト、期待する診断を求め、X21（季節変化を誤警報しない）・X22（ラベル遅延中に劣化を断定しない）・X13（品質障害はdriftでない）と「driftだけでは再学習・昇格しない」を受入の観点にしている。L02（運用loop）はこれらの信号と診断を使う。

## 決定

### 再生の作業領域（`replay.py`）

- 再生はliveの監視が読む場所へ書かない。`ReplayWorkspace`は`.factory/replays/drift/<replay id>/`で、O02の保存関数はこれを`FactoryPaths`の根として使う。設定の版・基準・報告・抑止台帳はこの中にだけ置き、`.factory/monitoring/drift/<case>/`と`.factory/reports/drift/`には何も書かない。
- `Monitor.prepare`は呼ぶたびに新しい作業領域を作る（`<case>-<設定のdigest>-rNNNN`、次の空き番号を排他的なmkdirで取る）。同じprojectでの再実行は、前の実行の報告・抑止台帳を共有しない（前の窓の重複として抑止されない）。
- 作業領域には概念の基準の出所を`concept_reference.json`に書き、再生の結果（`ScenarioRun.as_dict`の`concept_reference`）にも載せる。内容は、基準のdigest、profileのsplit（train）、概念の基準の行の出所・行数・digest、指標である。保存した`Baseline`の`split: train`はprofileのsplitで、概念の基準の行ではない（O02のmodelにfieldがないため、この記録で補う）。
- 作業領域には構造化した印`replay.json`を置く。内容は次のとおり。
  - `simulated: true`、case、candidate
  - 設定の版のdigest、基準のdigest
  - 合成した値の一覧（`synthetic_values`）
  - 概念の基準の出所（行数とdigest）
  - 校正の窓数とseed
- `Monitor`は、合成値の印（`SIMULATED_MARKER`）を持つ設定しか受け付けない（`ReplayRefused`）。
- projectの共有storeへ合成の推論とラベルを書く段（fraudのF01経路）は、projectが使い捨ての再生用の複製として印付けされていること（`mark_replay_project`、`.factory/replays/replay-project.json`）を要求する。印のないprojectは、何も書く前に`ReplayRefused`で拒否する。

### 監視設定（`settings.py`）

- ケースの設定はO02の`MonitoringConfig`の版の連鎖で、作業領域の中にだけ保存する。
  - v1：O02の既定（`defaults/<case>.yaml`）。変更しない。
  - v2：O03が決めるfield。出力名をpredictorの実際の名前（`fraud_score`・`spam_score`等）に直し、テキスト・画像・履歴・basketは派生fieldにし、単位誤りを捕まえる妥当範囲を置き、forecastの季節列を決める。閾値はunknownのまま。
  - v3：人が持つ値（品質の上限、rejected・運用の上限、最小成熟ラベル数、概念の許容劣化幅）を**再生用の合成値**で埋めた版。決定（`decide`）ではなく`next_version`で作るので、statusは`default`のまま、`Decision`も人のroleも記録しない。notesの先頭に`SIMULATED-REPLAY-VALUES(O03)`を置く。値は作業領域の`replay.json`にも構造化して記録する。
  - v4：O02の`calibrate`。ドリフトのないdev窓（devの行の部分標本、split assignmentで行を照合）で、誤警報の上限`CAP`=0.05として校正する。校正した閾値はそのまま使い、緩めない。
- O02の設定modelには「合成値」を表すfieldがない。第一級に扱うためのO02への変更案は「統合時に必要な変更」に書いた。monitoring/drift/は編集していない。
- **校正窓の数（経緯）**：
  - 最初は40＋40窓（O02の最小）で動かした。recommendationでO02が校正を拒否した（held-outのlabel_prior誤警報率0.075 > 0.05）。
  - その後、全ケースを100＋100窓にした。拒否の後に変えた値であり、シナリオの前に決めた値ではない。
  - 拒否はcap付近で部分標本のseedに依存する。レビューの再現では、recommendationで40＋40は10 seed中4、100＋100は10 seed中2で拒否された。シナリオは固定seed（20261116）を使う。
  - fit窓とheld-out窓は同じdevの行の部分標本で、窓は別でも行は重なる（行についてはout-of-sampleでない）。controlの窓も同じ行から取る。
- 基準の入力・出力・ラベルのprofileはtrainの行から作る（O02の規則）。fraudとrecommendationは計算量のためtrainの行の固定の部分標本、nlpはtrainの半分で語彙を作り残りの半分を基準にする（語彙を作った行で未知語率を測ると0になり、新しい文面の基準にならないため）。
- **概念の基準はout-of-sampleの行から作る**。trainの行で学習したmodelをtrainの行で採点した値は高すぎ、後の窓がすべて劣化に見えるためである。O02の`build_baseline`は概念の基準を入力と同じ行から作るので、概念なしでprofileを作り、O02の公開関数`concept_reference`で次の行から計算して、基準に入れる。

| case | 概念の基準の行 | 校正・シナリオの行と重なるか |
|---|---|---|
| anomaly | devの40%（固定の無作為部分集合） | 重ならない（ただし構成比のシナリオは全devから再標本） |
| fraud | devの時刻の早い40%（ラベルは取引から14日＋1時間後に観測された版） | 重ならない（校正とcontrolは後の60%） |
| forecast | dev（2012-06-01より前の時刻） | 重ならない（校正は6月以降の1000時刻） |
| recommendation | なし（順位の指標はO02未実装） | — |
| vision | devの30枚すべて | 重なる（30枚しかない。modelに対してだけout-of-sample） |
| nlp | devの40%（固定の無作為部分集合） | 重ならない |

- `on_drift`（診断の方針）：anomaly・recommendation・nlpは`review`、fraud・forecast・visionは`confirm_with_labels`（成熟ラベルか、visionではラベル付きの監査標本で確かめる）。

| case | 入力（派生を含む） | 出力 | ラベル | 季節列 | 窓 |
|---|---|---|---|---|---|
| anomaly | 契約の6列（数値に妥当範囲） | `anomaly_score`、`review_recommended` | `Machine failure` | なし | 60 |
| fraud | 金額、顧客7日・端末1日・端末7日の履歴件数 | `fraud_score`、`review_recommended` | `is_fraud` | なし | 60 |
| forecast | 対象時刻の曜日・平日、最新の天候、1時間前・24時間前の需要 | `prediction`、`fallback` | `cnt` | 週内の時刻（曜日×24＋時） | 48 |
| recommendation | 履歴行数、cold-start | `fallback`、推薦itemの人気percentile平均 | basketの人気percentile平均（catalog外は最下位） | なし | 40 |
| vision | 画素平均・標準偏差・行/列profile分散の対数比 | `label` | `label` | なし | 20 |
| nlp | 文字数・token数・train語彙外の比率・文字体系の範囲 | `spam_score`、`label` | `is_spam` | なし | 50 |

- forecastの`season`・`yr`・`mnth`・`holiday`は時刻の関数で、過去の基準とは必ず違うので分布としては監視しない（季節基準が時刻を扱う）。
- 派生fieldは数値か閉じたカテゴリだけで、本文・画像・item code・履歴の要素・識別子は窓・設定・報告に入らない。語彙と人気表はメモリ上だけに持つ。

### シナリオと仮想時計の再生

- シナリオは窓の列で、各窓`[start, end)`を`as_of`（F01の`VirtualClock`、前にしか進まない）で検査する。各段は次の順に進む。
  1. O02の`window_from_frame`（split `serving`、`simulated`）
  2. 成熟ラベルのcohort
  3. `check`と、作業領域への`store_report`
  4. シナリオごとの抑止台帳
  5. 診断
- **成熟と被覆**：概念の判定に渡すのは、成熟し、かつ窓（cohort）が十分に被覆されたラベルだけである。
  - F01の遅延規則によるlabel watermark（`as_of − 遅延`）で、期日の来た行を決める。
  - 期日の来た行のうち観測された割合が最小被覆未満なら`insufficient_coverage`とし、届いたラベルも1件も渡さない（件数として数えるだけ）。
  - 全行が期日で被覆されていれば`mature`、一部なら`partial`、期日がなければ`immature`。
  - fraudの新しい手口はF01の`cohorts`の状態を使い、成熟cohortのlabelled memberだけを渡す。
- **fraudのラベルの状態をそろえる**：fraud-genは取引の7日後にラベルを開示し、誤った初回のラベルを14日後に訂正する。
  - 概念の判定は、両側とも訂正の期日（14日）を過ぎたラベルで行う。
    - 基準の行のラベルは、各取引の14日＋1時間後に観測された版（`labels_at`）。
    - 判定する窓（成熟cohortの窓）は、窓の終わりから14日＋1時間後に検査する。
  - 初回の開示（7日）の窓のラベルを訂正後の基準と比べると、ラベルの誤りだけで劣化に見える。取引量の増加では、窓の596件のうち13件が誤りで、真のfraudは16件だった。
  - 14日はF01の成熟（7日）でも契約の値でもなく、生成器から取った再生上の仮定である。日ごとの検査（7日より前）は変えていない。
- fraudの新しい手口（X22の中心）：
  - 凍結したcandidateを実際のserving appで推論し（F01の`serve_candidate`、推論記録の時計は仮想時計）、生成したラベルをF01の`FeedbackLedger`（仮想時計で開く）へ開示時刻に追加する。成熟はF01の`cohorts`（coverage policyは再生用の合成値0.9・40件）で決める。
  - 冪等keyとfeedback idはcandidateごとに別にする。同じprojectで2つのmodelを再生しても、後のmodelが前のmodelの記録を再送として受け取らない。
  - 生成した行はtrain/devの行ではないので`bind_input`しない（F01のsnapshotで学習に入らない）。
- 2窓連続でflagが立って初めてincidentが`raise`する（O02の`confirm_windows`=2）。`raise`の次の手は`diagnose`だけ。
- forecastのX21の窓は、季節基準の検査（設定どおり、診断と抑止の対象）と季節基準なしの検査（記録だけ）の2つの報告を保存する。2つは同じ窓digestで、`baseline_mode`（`seasonal`・`global`）で区別する。
- 再生の結果（`ScenarioRun.as_dict`）は、判定・field key・件数・比率・digestと、作業領域のpath、生成器の版とsource digestだけを持つ。

### 注入する変換と合成した変化

- すべての結果は`simulated`で、実運用での頻度・効果を示さない。
- シナリオの種類は3つ。
  - `control`：devの行をそのまま再生する。
  - `synthesized`：放っておいても起こる種類の変化（季節、構成比、取引量、catalog）を、devの行か生成器から合成したもの。fixtureにある変化をそのまま再生したものではないので「自然」とは呼ばない。
  - `injected`：故意に注入した障害・変化。

| case | 合成した変化 | 注入 | 期待する診断（段ごと） |
|---|---|---|---|
| anomaly | 設備種別の構成比をHへ寄せる（全devから重み付き再標本） | 工程温度＋3 K、トルクをN·cm（×100） | 構成比：review×2。校正ずれ：review×2、成熟後の再検査もreview（concept inconclusive）。単位誤り：quarantine×2 |
| fraud | `fraud-gen/1.0.0`で顧客を3倍（端末は同じ）＝取引量の増加 | `fraud-gen/1.1.0`（端末侵害と少額skimming）＋7日のラベル遅延 | 取引量：wait, wait, review（両model）。新しい手口：金額ruleはwait, wait, improvement_case、学習したhgbはwait, wait, review |
| forecast | 昼間の時刻だけの窓（日内・週内の季節。devの実時刻の抽出） | 天候センサの停止（欠測）、需要の段差（×1.8） | 季節：keep_monitoring×2（季節基準なしではdrift）。欠測：quarantine×2。段差：improvement_case×2 |
| recommendation | 年末：basketの半分が新しい季節商品（devから合成） | 人気上位1/4の品切れ（代替の新商品を購入）、新規顧客の急増（60%） | 年末・品切れ：review×2（basketのdrift）。急増：review×2（cold-start、fallback） |
| vision | — | 明るさ＋80、コントラスト×0.3、90度回転、クラス0–2だけ | 検知：wait×2、監査標本：明るさ・コントラスト・事前分布はreview、回転はimprovement_case |
| nlp | —（fixtureに時期の語彙がない） | 同じ長さの造語での語彙置換（60%）、本文を3回繰り返す、半数を日本語 | 語彙：review×2、成熟後の再検査もreview（concept inconclusive）。文長：review×2（別のfield）。日本語：quarantine×2 |

- 各ケースに`control`（keep_monitoring）を置く。
- 期待表は`catalog.py`にあり、次を持つ。
  - シナリオと監視したmodel（fraudは`baseline`と`comparison`の2行）ごとの段ごとの診断
  - driftの帰属先（最初に検知した段で必ずdriftするfield）、どの段でもdriftしてはならないfield
  - 品質障害のfield、対応するX番号
  - `basis`（`design`：設計表が結果を定めるもの。`observed`：設計が開いたままの結果（監査標本で劣化が見えるか等）を探索の実行の後に記録したもので、独立の予測ではなく回帰の検査）
  - `observed`の行：vision 4行、anomalyの校正ずれ、nlpの語彙、fraudの取引量（2行）と新しい手口（2行）。fraudの金額ruleの新しい手口は設計の要求（手口の変化→成熟ラベルで劣化を確認→改善案件）だが、1.1.0の強さを探索で選んだので`observed`とした。
- 劣化の数値は1回の探索の実行で見た値で、検査は判定だけを確かめる。
  - fraudの取引量（ラベルの状態をそろえた後）：APの差の点推定は金額ruleで−0.01、hgbで+0.05。どちらもCIが広くmarginをまたぐので`inconclusive`で、劣化は見えない（診断はreview）。
    - そろえる前は−0.14・−0.15だった。この差は窓の初回開示のラベルと訂正後の基準のラベルの違いによるものだった。
  - 新しい手口：金額ruleで−0.30（CIもmarginより下：drift）。hgbは+0.24で劣化しない（学習時のcard testingの少額の型からskimmingを拾う）。X22の待機は両modelで成り立つが、改善案件は金額ruleでだけ出る。
  - anomaly・nlpの成熟後の再検査は概念の経路を通るが、どちらもinconclusive（anomalyの差−0.09、nlpは−0.15、CIがまたぐ）。
- `fraud-gen/1.1.0`（`fraud_gen.py`）：
  - 1.0.0の`generate`で世界（顧客・端末・正当な取引・1.0.0の手口）を作り、口座乗っ取りを止める（`takeover_factor`=0）。
  - `pattern_start_day`から毎日1端末を7日間侵害し、侵害された端末で以前の利用者のcardを使う少額のskimming（1端末1日4件、0.5–3）を加え、ラベル過程（7日後の開示、未到着、訂正）をかけ直す。
  - 侵害の予定は固定（Poissonにしない）。1.0.0のsource digest（`base_source_digest`）を再生の結果（`generator_source`）に記録する。
  - 1.0.0のcode・データ・pinは変えていない。
- 年末（recommendation）：実データの11–12月はacceptance holdoutにあり、O03は読まない。devのbasketから合成した。

### 診断rule（`diagnosis.py`、L02が使うinterface）

- 入力`Evidence`：DriftReportの6信号の判定、窓のラベル状態（`LabelState`：F01のlabel watermark・cohortから）、ケースの`on_drift`。
- 出力：閉じた集合`quarantine | wait | review | keep_monitoring | improvement_case`の1つと、発火したruleのid・理由。`effect`は常に`diagnostic_only`、`review`と`improvement_case`は`requires_human`。再学習・昇格・rollbackを起こす診断はない。
- rule（上から最初に一致したもの）は`Rule`のデータの列`RULES`で、L02は自分のruleを前に足した列を`diagnose(evidence, rules)`へ渡せる。flagの立った信号を「何もflagがない」と報告することはない。

| id | 条件 | 診断 |
|---|---|---|
| quality-failure | quality = failed | quarantine |
| degradation-on-mature-labels | concept = drift かつ ラベルがmatureかpartial | improvement_case |
| degradation-without-mature-labels | concept = drift（ラベルがそれ以外） | review（証拠の不整合） |
| operational-failure | operational = failed | review |
| drift-awaiting-labels | 入力・予測・事前分布のどれかがdrift、concept = inconclusive、ラベルがimmature・partial・insufficient_coverage、`on_drift` = confirm_with_labels | wait |
| drift-for-review | 入力・予測・事前分布のどれかがdrift | review |
| nothing-flagged | quality・operationalがfailedでなく、4つのdrift信号のどれもdriftでない | keep_monitoring |
| unclassified | （常に。既定のruleでは到達しない） | review |

## 代替案

- **O02の既定YAMLを直接書き換える**：O02の範囲で、校正前のv1を変えることになる。v1を残してv2以降を新しい版として足した。
- **合成値を`decide`で記録する**（最初の実装）：人のroleを持つ決定として記録され、O02の人のrole検査を通る。liveの場所に保存されると、`factory drift check`が合成値で監視し、人の本当のv2が版の衝突で拒否される。決定にせず、作業領域にだけ置いた。
- **人が持つ値をunknownのまま再生する**：O02の規則では品質の上限がunknownの間、入力・予測・ラベルの判定がすべて保留になり、どのシナリオも診断に届かない。
- **概念の基準をtrainの行から作る**（最初の実装）：学習したmodel（fraudのhgb）では基準が学習内の値になり、取引量の増加だけで改善案件になった（APの差−0.44）。out-of-sampleの行にした。
- **fraudの基準も初回開示（7日＋1時間）の版にそろえる**：試したが、基準のAPはほとんど変わらなかった（金額rule 0.40→0.39）。窓の取引量の増加の差は−0.13のままだった。fraudの有病率が窓（約2.7%）と基準で違い、同じ1%の誤りでも影響の大きさが違うためである。訂正の期日を過ぎたラベルで両側を判定することにした。
- **fraudの手口変化を既定のPoissonの強さのまま生成する**：乱数で侵害端末が数個しかない日があり、兆候が出たり出なかったりした。予定を固定した。
- **すべての再生をF01のledgerとserving app経由にする**：入力の派生field（本文・画像の要約）は推論記録に残らず、変換した入力は行の結び付けもできない。X22の中心であるfraudの新しい手口だけをF01の経路にし、他はF01の遅延規則で成熟を決めた。
- **成熟後の再検査を同じ窓で行う**：O02の抑止台帳は窓digestで重複を抑止するので、成熟後の概念のincidentが`suppressed_duplicate`になる。fraudは再生した日をまとめた新しい窓で検査した。visionの監査標本、anomaly・nlpの成熟後の再検査は同じ窓の再検査で、抑止は重複になる（限界）。

## 限界

- **合成データ**：すべてfixtureの合成データと合成変換での結果である。検出力・誤警報率・診断は実運用の頻度や効果を示さない。校正窓はdevの小さな集合（visionは30枚、nlpは61件）の重なる部分標本で、held-outの誤警報率は楽観的になり得る。校正の成否はseedに依存する（上記）。
- **再生用の合成値**：品質の上限、最小成熟ラベル数、概念の許容劣化幅（AP・macro F1は0.1、MAEは10）、coverage policy、監査標本の割合は利用者の決定ではない。実際の運用では人が決める。
- **学習したmodel**：fraudだけを、学習したcandidate（hgb）でも再生した。他のケースは各ケースのbaseline model（anomalyはapproval templateの1つ目のcandidate）で、学習したmodelでの期待は確かめていない。
- **季節**：fixtureの需要は時刻（日内）にしか依存しない。X21は週内の時刻の季節基準で確かめた。前年同期の基準（夏→秋冬）は1年分のtrainがないため検査していない。O02の概念の基準は季節別でないので、昼間だけの窓では性能を判定しない（ラベルを追わない）。
- **概念の基準の出所**：O02の`ConceptReference`は自分の行の出所（split・digest）を持たないので、作業領域の`replay.json`に記録した。visionは基準と監査標本が同じ30枚から出る。
- **ラベル遅延と抑止**：O02の抑止台帳は窓digestで重複を決める。同じ窓を成熟後に再検査すると、概念のincidentは重複として抑止される（visionの監査標本、anomaly・nlpの成熟後の再検査）。診断は報告から決めるので影響しないが、L02で成熟後の概念をincidentとして扱うには、ラベルcohortを含むincidentの区別が必要である。
- **品質と入力driftの同居**：品質障害の窓でも、壊れていないfieldの入力driftは報告され、抑止台帳では入力のincidentも立つ（O02の仕様）。診断はquarantineを優先し、報告の総合判定は`quality_failure`である。
- **推薦**：O02は順位の概念指標（recall@10）を実装していないので、推薦の性能劣化は判定しない。coverage・cold-start・fallback・catalog外の比率・品切れ推薦の比率は窓の集計として報告するだけで、閾値で判定しない。
- **画像**：凍結MobileNetの埋込みはオフラインのfixtureに重みがないため使わず、画素統計だけにした。
- **fraud**：概念は契約の主指標APで判定する。APは有病率に依存する。
- **再生用projectの印**：`mark_replay_project`は自己申告の印で、うっかりliveのprojectへ合成の記録を書くことを防ぐだけである。権限やセキュリティの境界ではなく、印を付ければどのprojectにも書ける。
- **fraudの訂正の期日**：14日は生成器（fraud-gen）の訂正の規則から取った値で、実データでの訂正の時期ではない。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/scenarios/test_drift_usecases.py`（7件）。

- 共通（各ケース）：
  - 使った設定がv4（`calibrated`）で、v1〜v4が親digestで連なって作業領域にだけ保存されている。v3には`Decision`がなく合成値の印がある。`replay.json`が`simulated`・合成値・概念の基準の出所を持つ。
  - `concept_reference.json`と再生の結果の`concept_reference`が同じ記録（基準のdigest、profileのsplit train、行の出所）である。
  - liveの`monitoring/drift`と`reports/drift`が再生の後も存在しない。その後に人の本当のv1と決定したv2をliveの場所へ保存でき、`load_config`がそれを返す。
  - held-outの誤警報率がすべてcap以下、基準のprofileがtrain、概念の基準の行数が記録と一致する。
  - 各シナリオの段ごとの診断が期待表（modelごと）と一致し、driftの帰属先・帰属してはならないfield・品質障害のfieldが表どおり。
  - improvement_caseはconceptがdriftで成熟ラベルが最小件数以上のときだけ。waitはconceptがinconclusiveでラベルが未成熟のときだけ。conceptの判定が出た段はラベルがmatureかpartial。keep_monitoringの段にはdriftもfailedもない。controlはdriftを出さない。
  - すべての報告が作業領域に保存され、`simulated`・`diagnostic_only`・ASCIIだけ。最初の窓では`raise`しない。`raise`はflagの立った信号だけ。
  - `.factory`の中で、再生の作業領域以外のfileと、学習・評価・release・route・snapshotの表の行数が変わらない。
- S1 anomaly：
  - 同じprojectで2回目の`prepare`をすると別の作業領域になる。同じシナリオの再実行は同じ診断・同じ抑止の判定（最初の窓は`pending_confirmation`）で、重複として抑止されない。
  - 単位誤りはquality failure（総合判定`quality_failure`）で予測は保留、品質のincidentは2窓目で`raise`。
  - 校正ずれは品質ok・入力driftで2窓目に`raise`。成熟後の再検査で概念の経路を通る（成熟ラベル60件）。
- S2 fraud：
  - 印のないprojectでは新しい手口の再生を拒否し、F01のledgerに何も書かない。
  - 判定する窓は前の段から14日以上後に検査する。基準の出所にラベルの状態が記録されている。取引量の増加はAPの差の点推定がmarginより小さい（劣化なし）。金額ruleの新しい手口はmarginを超える劣化を示す。
  - 金額ruleとhgbの両方で：新しい手口の遅延中の2日はinput drift・concept inconclusive・F01のcohortがimmatureでwait（rule `drift-awaiting-labels`）。成熟cohortで、金額ruleだけconcept drift（improvement_case）、hgbはreview。
  - 取引量の増加は成熟後もconceptがdriftでない。
  - 1.1.0にだけskimmingがあり、生成器の版とsource digestが記録される。F01のledgerにラベルの版があり、生成した行の結び付けはない。
- S3 forecast：
  - 昼間の窓は季節基準で入力・予測ともno_driftで、抑止はすべて`none`。季節基準なしでは予測がdrift。2つの報告は同じ窓digestで`baseline_mode`が違う。
  - 段差の窓はラベルがmature。
- S4 recommendation：
  - 年末・品切れはbasketのdrift、急増はcold-startとfallbackのdrift。
  - 窓の集計で、catalog外の比率・cold-start率・fallback率がcontrolより大きく、品切れ推薦の比率はcontrolで0、品切れで正。
  - 年末では入力がdriftしない。概念の基準はない。
- S5 vision：検知の2窓はラベルがimmatureでwait、監査標本の段はmatureで未ラベルの行が残る。回転はconcept drift、明るさはno_drift、事前分布はlabel_priorがdrift。
- S6 nlp：日本語はquality failure（`scope`）。語彙の成熟後の再検査で概念の経路を通る。合成した日本語文と造語が報告・再生記録・保存した報告に現れない。
- S7：
  - 信号の判定・ラベル状態・方針のすべての組（8748通り）で、診断が、`RULES`とは別に書いた期待関数（oracle）と一致する（両方向）。手書きの境界の行18件も一致する。
  - 手書きの行は、concept driftと各ラベル状態、partial・insufficient_coverageでのwait、1つの信号だけのdrift、運用障害と劣化の順序を含む。
  - `unclassified`には到達しない。keep_monitoringはdriftもfailedもない組だけ。
  - 被覆の不足した窓（期日の来た行の70%、最小90%）は概念にラベルを1件も渡さない。
  - 合成値の印のない設定では`Monitor`を作れない。anomalyの全シナリオの再生の前後で、作業領域以外のfile・表とMLflowのfileが変わらず、liveのdrift pathが存在しない。
- mutationの確認（一時的に実装を壊して戻した）：

| 壊した箇所 | 失敗した検査 |
|---|---|
| waitをimmatureだけに狭める | S7（152通り不一致） |
| waitに入力と予測の両方のdriftを要求する | S7 |
| 運用障害のruleを劣化のruleより前にする | S7（216通り不一致） |
| ラベルのないconcept driftをkeep_monitoringにする | S7 |
| （最初の版で）waitのruleを外す | S5、S7 |
| （最初の版で）季節基準を外す | S3 |
| （最初の版で）未成熟ラベルを成熟として数える | S2 |
| fraudの窓を初回開示のラベルで判定し、基準を最終のラベルにする | S2 |

## 統合時に必要な変更（主セッション）

1. `tests/scenarios/catalog.yaml`のX21・X22に検査を登録する（所有はO03のまま）。
   - X21：`tests/scenarios/test_drift_usecases.py::test_forecast_seasonality_is_not_drift`
   - X22：`tests/scenarios/test_drift_usecases.py::test_fraud_new_pattern_and_label_delay`
2. X13（所有L02）の部分検査に`tests/scenarios/test_drift_usecases.py::test_anomaly_calibration_shift_and_unit_error`を加えてもよい（診断のquarantineまで。L02の診断loopは残る）。
3. CLI・契約の登録は不要（新しい文書型を作っていない。報告はO02の`DriftReport`）。
4. O02への変更案（O02の範囲。O03では編集していない）：
   - `MonitoringConfig`に合成値を表す構造化fieldを足す。例：`provenance: Literal["live", "replay"]`と`simulated: bool`、または`status: "simulated"`。`store_config`・`load_config`・`check`・`factory drift check`は、liveの設定directoryでsimulatedの版を拒否する。
   - `ConceptReference`に行の出所（split、行digest）を足す。`build_baseline`が、入力のprofileと別のout-of-sampleの概念cohortを受け取れるようにする。
   - 抑止台帳で、label_prior・conceptのincidentを（窓、ラベルcohort）で区別する。成熟後の再検査が重複として抑止されないようにする。

## レビュー指摘の修正（2026-11-16、O03）

| # | 指摘 | 修正 | 回帰検査 |
|---|---|---|---|
| 1 | 合成値が人の決定としてliveの設定の場所に保存される。F01への合成記録が任意のprojectに書かれる | 作業領域`.factory/replays/drift/<id>/`と`replay.json`。v3は決定にせず合成値の印。`Monitor`は印のない設定を拒否。F01の再生は再生用projectの印を要求。未使用の引数を削除 | 各ケースの`check_setup`、S2の拒否、S7のlive path・`ReplayRefused` |
| 2 | 概念の基準がtrainの行で、学習したmodelでは劣化の誤判定。「劣化なし」の誇張。anomaly・nlpの概念の経路が未実行 | out-of-sampleの行の概念の基準。fraudを金額ruleとhgbの両方で再生し、modelごとの期待を記録（hgbの新しい手口はreview）。数値とinconclusiveの記述を訂正。anomaly・nlpに成熟後の再検査 | S2（両model）、S1・S6の成熟後の段、各ケースの概念の基準の出所 |
| 3 | 成熟ラベルのないconcept driftを「何もflagがない」と診断。被覆不足の窓のラベルが概念へ渡る | rule `degradation-without-mature-labels`（review）、条件付きの`nothing-flagged`と`unclassified`。被覆不足の窓はラベルを渡さない | S7のoracle・境界の行・`rule_maturity`の検査、各ケースの「概念の判定はmatureかpartialの段だけ」 |
| 4 | 校正窓の数の経緯の記録が誤り | 拒否と再試行、seed依存、行の重なりを記録（上記） | —（記録の修正） |
| 5 | S7が規則の言い直しで、mutationが生き残る | 独立のoracleとの両方向の一致と手書きの境界の行 | S7（mutation表） |
| 7/8 | 生成器のsource digestの未記録、「natural」の表示、X21の開示 | `generator_source`の記録、種類を`synthesized`に変更、X21は日内・週内の季節だと明記 | S2の`generator_source`、期待表の種類の検査 |

- 修正中に見つかった不具合：同じprojectで2つのmodelのfraudの再生を行うと、冪等keyが同じで、後のmodelが前のmodelの推論記録を再送として受け取っていた。keyとfeedback idをcandidateごとにした。S2の「concept driftは金額ruleだけ」が回帰検査になる。

## 再レビュー指摘の修正（2026-11-16、O03）

| # | 指摘 | 修正 | 回帰検査 |
|---|---|---|---|
| A | fraudの概念の判定が、窓の初回開示のラベルと基準の最終のラベルを比べている。取引量の増加の見かけの劣化（−0.14・−0.15）はこの違いによる | 両側とも訂正の期日（14日＋1時間）を過ぎたラベルで判定する。基準の行は各取引の14日＋1時間後の版、窓はその時点で検査する（F01の経路でも訂正の版2をledgerへ追加してから検査する） | S2：検査の間隔、基準の出所のラベル状態、取引量の点推定がmargin内、金額ruleの新しい手口がmargin超え |
| B | 再実行が作業領域と抑止台帳を共有し、すべて重複として抑止される | `prepare`ごとに新しい作業領域（次の空き番号） | S1：2回目の`prepare`は別の作業領域で、再実行の抑止の判定が1回目と同じ |
| C | 再生用projectの印が自己申告 | 誤用を防ぐ印で、セキュリティの境界ではないと明記 | —（記録） |
| D | 保存した基準は`split: train`だが、概念の基準はdevの行から（`replay.json`にしか記録がない） | `concept_reference.json`と再生の結果の`concept_reference`に出所を記録。visionの開示は維持 | 各ケースの`check_setup`・`check_reports` |

