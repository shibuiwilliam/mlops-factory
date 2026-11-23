# ADR-0044: 5ケース（fraud・forecast・recommendation・vision・nlp）の説明単位とプライバシーの規則

- 状態：採用（2026-11-16、E02。2026-11-16に主セッションがE02のverify（終了0）とdoneを行った。証拠は[tasks/evidence/E02.json](../../../tasks/evidence/E02.json)）
- 実装：
  - ケース：`src/mlops_factory/explain/cases/{__init__,common,fraud,forecast,recommendation,vision,nlp}.py`
  - プライバシー：`src/mlops_factory/explain/privacy.py`
  - 登録：`src/mlops_factory/explain/registry.py`（`CASE_SPECS`に5ケースを追加）
  - E01 libraryの拡張：`src/mlops_factory/explain/{specs,units,shapley,scoring,checks,contracts,report,store,__init__}.py`
- 前提：[ADR-0042](0042-explainability.md)、[ADR-0043](0043-explanation-library.md)、[13-explainability](../../design/13-explainability.md)、ADR-0034（requestの規則）、ADR-0035（信頼側のbuilder）
- 共有ファイル（`interfaces/**`・`contracts/**`・`tasks/**`・CLI・lock）は変更していない。依存は追加していない。

## 背景

E01は、説明の共通libraryとanomalyの説明単位を作った。E02は、残る5ケースの説明単位を、requestの上で定義する。満たすべき条件は次のとおり。

- 置換したrequestが、契約の入力規則（H1–H3・F1–F3・R1–R4・V1・N1）を破らない。破れば、候補のPredictorは`InvalidInput`で拒否する。
- devのrequestは、信頼側のbuilder（`evaluation.builders`、G04）で作る。エージェント側の`mlops_factory.cases.*`はimportしない。
- 生のSMS本文・語・画像・顧客履歴を、報告・lineage文書・エラー文・保存物に出さない。

E01のlibraryのままでは、次のことが表せなかった。

1. **大域説明には固定の単位が要る**。報告とpermutation importanceは、全requestで同じ単位の並びを求める（`same_units`）。しかし、nlpの「語」とrecommendationの「basket」は、requestごとに数が変わる。
2. **説明する値がscalarの出力fieldではない**。
   - visionは「requestに対して予測したclassの確率」を説明する。classはrequestごとに違う。
   - recommendationの出力は、itemの並びである。
3. **主指標が説明する値から計算できない**。vision（macro-F1）はlabel、recommendation（Recall@10）はitemの並びから計算する。
4. **健全性の対照が作れない**。対照Predictorは数値fieldを乱数に置き換える。itemの並びには使えない。
5. **標本の十分性**。評価契約の`min_samples.subjects`（recommendation）・`time_blocks`（forecast）を数えていなかった。
6. **空の単位**。requestに中身がない単位（空の履歴、語のないtoken class、背景のpatch）は、どのPredictorでも寄与が0になる。そのため、健全性検査の順位相関を高めていた。
   - nlpのTF-IDF候補で、相関が0.905（`fail`）になった。原因は、5 classのうち多くのclassが空だったことである。

## 決定

### ケース共通

- **devのrequest**：
  - 候補のsplit manifestのfileを、digestを照合して読む（`data.split_file`）。
  - `evaluation.builders`の`fraud_requests`・`forecast_requests`・`recommendation_requests`・`vision_request`・`nlp_request`で作る。
  - 作ったrequestは、U07の`testing.m3.VIEWS["dev"]`が信頼側で作るrequestと一致する（テスト）。
- **主指標**：評価契約の主指標を使う。G01のregistryとの向きの一致を確かめる。
- **CIの標本化器**：評価契約のCI法とkeyに従う。違う法・keyの契約は拒否する（新しい単位の版が要る）。
  - fraud：`customer_id`の群
  - forecast：日のblock
  - recommendation：`CustomerID`の群
  - vision：行単位
  - nlp：`dup_group`の群
  - 依頼文には「nlpは行bootstrap」とあった。評価契約が`cluster_bootstrap`（`dup_group`）なので、契約に従った。
- **固定の大域単位と、可変の局所単位**：
  - 報告（大域）は、ケースごとに固定の単位を使う（`CaseContext.units`）。
  - 局所説明は、requestごとの単位を使ってよい（`CaseContext.local_units`、`units.VariableUnits`）。
    - 単位名は位置で表す（`word_03`・`basket_2`）。語やbasketの中身は名前にしない。
    - 単位の一部しか説明しないとき（65語目以降、11番目以降のbasket）は、`truncated`と注記を付ける。黙って省かない。

### E01 libraryの拡張（新しい任意の引数とfieldだけ）

既存の呼び出しとanomalyの振る舞いは変わらない（E01のテスト13件は通る）。ただし、検査の版を上げたので、E01の再検証が要る。

- `specs.CaseContext`：次の任意fieldを加えた。`requests`は`Sequence`にした（builderの遅延列を受けるため）。
  - `local_units`：局所説明の単位
  - `anchor`：requestに固定した説明の値
  - `predictions`：permutation importanceで主指標を計算する元
  - `score_fields`・`scramble`：健全性の対照が置き換えるもの
  - `clusters`・`blocks`：標本の群・時間block
  - `local_detail`：局所説明に追加する項目
  - 標本の群とblockを数える`group_counts`も加えた。
- `units`：
  - `VariableUnits`（`references_for`・`truncation_note`）
  - `references_of`・`truncation_of`
  - `inert_units`：置き換えてもrequestのcanonical JSONが変わらない単位
- `shapley.Game`：
  - `anchor`：full coalitionの出力から説明の値を決める（`bind`）。`fill`は、決まっていないgameのfull coalitionを先に評価する。full coalitionはどの計画にも含まれるので、評価は増えない。
  - `keep_outputs`：評価した出力を保持する。recommendationのitemごとの順位に使う。
- `scoring`：
  - `Anchor`・`Scramble`の型と、`ScrambledPredictor(scramble=...)`を加えた。
  - `ScrambledPredictor`（E01のcode、レビュー対応）：候補の`predict`を呼ぶ前にrequestの写しを取り、hashと`scramble`はその写しから計算する。候補には別の写しを渡す。入力を書き換える候補が、対照の値を操れないようにするためである。
  - requestの複製を`copy.deepcopy`から`json_copy`に替えた。JSON値（dict・list・scalar）に対しては同じ結果になる。forecastの報告では、`deepcopy`が実行時間の約45%を占めていた。
- `checks`：
  - **`explanation-checks/3`**：健全性検査の順位相関を、行ごとに有効な（inertでない）単位だけで計算する。
    - inertな単位は、どのPredictorでも寄与が0なので、モデルについて何も語らない。
    - 有効な単位が2未満の行は、相関を定義しない。
  - `sample_check`：`min_samples.subjects`（異なるCI群の数）と`time_blocks`（異なるblockの数）を、ゲートと同じ数え方で確かめる。
  - **`explanation-checks/4`**（レビュー対応）：削除検査のCIが「差なし（0）」と「差あり」の両方を含むときは、証拠の不足であり`inconclusive`にする。
    - `pass`：CI下限 > 0（説明の順序が無作為な順序より出力を大きく変える）。
    - `fail`：CI上限 < `DELETION_NO_GAIN`（0.05、正規化した面積差）。説明の順序が無作為な順序より良くないことの証拠である。
    - それ以外：`inconclusive`。
    - `/3`までは「passでなければfail」だった。CLAUDE.mdの「証拠不足は`inconclusive`」に反していた。
    - 報告のvalidatorは、報告が記録する検査の版の規則を当てる。`/1`〜`/3`の報告は旧規則のまま有効である。
    - `threshold`は0.0のままにした（「CI下限 > 0でpass」の閾値）。0.05は固定の定数`DELETION_NO_GAIN`である。E03のテストが作る偽の報告（CI [−0.9, −0.1]で`fail`）も、新しい規則で`fail`になる。
  - 「対照が何も変えない」ことの判定：予測値だけでなく、基準での予測値と寄与も比べる。anchorした値は、full coalitionで常に同じになる（recommendationでは1.0）ためである。
  - `check_faithfulness(keep_outputs=...)`、`fallback_summary`・`fallback_detail`：候補が自分のfallback規則で答えた回数と単位を数える（下記）。
- `contracts`：任意fieldだけを加えた。
  - `ExplanationReport.fallback`（`FallbackSummary`・`UnitFallback`）：標本のうち、request自身・全単位を置き換えた基準・1単位だけを置き換えたときに、候補がfallbackで答えた行の数。
    - 報告の`warnings`の最後に、この数から導いたfallback・交互作用の注記（`fallback_note`）が入る。validatorは数から注記を導き直して照合する。
    - JSON schemaが変わるので、オーケストレータの再出力（`factory schema export`）が要る。
  - `LocalExplanation`：
    - `explained`：説明した出力（例：`score_3`）
    - `basis`（`model`／`popularity`／`fallback`）、`fallback`、`reference_fallback`、`fallback_units`：request自身と基準を候補がどう答えたか、1つだけ置き換えるとmodelとfallbackが切り替わる単位
    - `items`（`ItemEffect`・`RankChange`）：推薦itemごとの、単位を除いたときの順位とscore
    - `notes`：組み立ての事実（例：Countryを引けなかったbasketの数）
    - validatorは、itemの順位が1..n、単位の並びが寄与と同じ、`basis`と`fallback`の整合（`model`は`none`とだけ）、`fallback_units`が単位であることを確かめる。
- `specs.CaseContext.fallback_of`：出力からfallbackの値を返す（modelが答えたときは`none`）。forecastとrecommendationが持つ。
- `report`・`store`：
  - `build_report`・`explain_requests`・`explain_local`・`reference_problems`が、上の任意fieldを使う。
  - `explain_local`は`local_units`・`anchor`・`local_detail`を渡す。E04の`serving/explain.py`も同じ選び方をしている。

### ケースごとの単位と基準値

基準値は、fixtureのlite報告（seed 0）で測った値である。

| case | 単位（固定・大域） | 置換（基準） | 規則の保ち方 | 説明する値 |
|---|---|---|---|---|
| fraud（`fraud-request/1`、5単位、正確なShapley 32） | `amount`・`customer_history`・`terminal_history`・`history_labels`・`time_of_day` | 下記 | 下記 | `fraud_score`（閾値は出力の`threshold`） |
| forecast（`forecast-request/1`、5単位、32） | `demand_last_24h`・`demand_week_before`・`demand_other_hours`・`weather_history`・`calendar` | 下記 | 下記 | `prediction` |
| recommendation（大域`recommendation-recency/1`、4単位、16） | `latest_basket`・`baskets_2_3`・`baskets_4_10`・`older_baskets` | そのbasketを履歴から除く | 下記 | requestの推薦itemのうち、推薦され続ける割合（requestそのものは1.0） |
| vision（`vision-patches/1`、49単位、sampled Shapley） | `patch_r<R>_c<C>`（4×4画素、行優先） | 0（背景） | V1：信頼側builderと同じ符号化 | requestに対する予測class `c`の確率`score_c` |
| nlp（大域`nlp-token-classes/1`、6単位、64） | `url_like`・`currency`・`number_like`・`all_caps`・`short_words`・`other_words` | そのclassの語を除く | 下記 | `spam_score`（閾値は出力の`threshold`） |

**fraud**

- 基準値：
  - `amount`：devの中央値（fixture：48.55）
  - 履歴：空のlist
  - label：すべてnull（`label_observed_at`もnull）。未観測として扱い、陰性にはしない。
  - `time_of_day`：devの時刻の中央値（UTC、fixture：12:06:45）。日付はrequestのまま。
- 規則：
  - H1：時刻を置き換えるときは、requestの時刻と、すべての履歴の時刻・labelの観測時刻を、同じ量だけずらす。各entryとrequest時刻との距離は変わらない。
  - H2：labelは観測時刻とだけ組で置く。観測時刻がrequest時刻以前のときに限る。
  - H3：entryは昇順のままにする。
- permutation importanceの移植（`transplant`）：
  - 履歴：request時刻との距離を保って移す。
  - labelの状態：受け手のentryに新しい順で対応させる。観測がrequest時刻より後になる状態は捨てる。

**forecast**

- 基準値：
  - offsetは、originより何時間前かを表す。
  - `demand_last_24h`：offset 1..24の`cnt`をnullにする。
  - `demand_week_before`：offset 168の`cnt`をnullにする。
  - `demand_other_hours`：それ以外のoffset（25..336。168を除く）の`cnt`をnullにする。
  - `weather_history`：全entryの天気5項目をnullにする。
  - `calendar`：同じ曜日の「平日扱いの日」にする。
    - `holiday`は0にする。
    - `workingday`は、曜日が1..5のとき1にする。
    - `season`はdevの最頻値にする（fixture：3）。
    - `hr`・`mnth`・`weekday`・`yr`はoriginが決めるので変えない。
- 規則：
  - F1：entryの時刻は動かさず、増やさない。
  - F2：除いた観測はnullにする。補間しない。
  - F3：暦はoriginと、Predictorの規則（`workingday`）に矛盾しない。
- **fallback**：候補は、必要なlagが欠けるとseasonal-naiveの規則で答える（出力の`fallback: true`）。
  - `demand_last_24h`か`demand_week_before`を除くと、この規則に切り替わることがある。全単位を置き換えた基準は、常にこの規則で答えられる。
  - そのとき寄与には、modelと規則の切り替え（単位と規則の交互作用）が含まれ、単位そのものの効果だけではない。
  - 局所説明は`basis: fallback`・`reference_fallback`・`fallback_units`でこれを示し、報告は`fallback`で行数を数えて注記する。
- 設計の表は4単位だった。`demand_other_hours`を加えた理由は次のとおり。
  - lag 336、同時刻のlag、168時間の移動平均を、どの単位も覆わなくなるため。
  - seasonal-naiveのfallback（lag 336）も、この単位に入るため。

**recommendation**

- basket：履歴のinvoice。最後の行の位置で新しい順に並べる（最新が1）。
- 規則：
  - R1：残った行の順序を保ち、行はすべて`as_of`より前のままにする。
  - R2：行を清掃・変更しない。
  - R3：履歴が空になっても`customer_id`は変えない。候補はpopularity fallbackになる。
  - R4：`country`は、残った最新行のinvoiceのCountryにする。候補のsplitの表から引く。行がなければnullにする。
    - 残った最新行がrequest自身の最新行なら、requestの`country`がすでにR4の値である。
    - 残った最新行のinvoiceがsplitにない（呼出し側の独自record）ときは、Countryが分からない。`country`をnullにし、除いたbasketのCountryを黙って残さない（レビュー対応）。局所説明の`notes`に、その可能性があるbasketの数を書く。
    - permutation importanceの移植でそうなるときは拒否する（`UnitError`）。devのrequestのinvoiceは、すべてsplitにある。
- 局所（`recommendation-baskets/1`）：
  - 最新10件までのbasketを1つずつ単位にする（`basket_1`..）。
  - 各basketのleave-one-outと、Shapleyの両方を出す。
  - 11件目以降は全coalitionで残し、`truncated`と注記を付ける。
  - `items`には、推薦itemごとに、各basketを除いたときの順位とscoreを入れる。推薦から外れたら順位・scoreはnullにする。
  - 行のないrequestの単位は`history`だけで、寄与は0である。
  - 候補がfallback（`unknown_customer`・`no_usable_history`）を使ったときは、`basis: popularity`と表示する。基準と、1つ除くと切り替わるbasketも示す（`reference_fallback`・`fallback_units`）。報告もfallbackの行数を数える。
- 主指標：信頼側の評価器と同じ規則で、各顧客の最初のdev basketのitemに対するRecall@10。
- 健全性の対照：requestのhashで選ぶsentinel itemを返す。モデルとは無関係である。

**vision**

- 置き換えた画像は、`evaluation.builders.vision_request`で符号化する。IHDRは28×28・8bit・grayscale、IDATはzlib level 9で1つにする。
- 全patchがあるrequestは、そのまま渡す。
- 入力の復号は、explainer自身の厳格なPNG decoderで行う。
  - IHDR・IDAT・IENDだけを受け付け、CRCを照合する。
  - 伸長量には上限を置く。
  - 5種類のfilterを扱う。
- 主指標：macro-F1（`n_classes` = 10、評価器と同じ）。
- 標本：ゲートは各classに`min_samples.positives`行を求める。そこで、最小のclassの行数を「陽性」として数える。

**nlp**

- 語：空白で区切った非空白文字の連なり。
- 語の除き方：
  - 除く語は、その前の空白と一緒に除く。最初の語は空白を持たない。
  - 全語がそろっていれば、requestをそのまま再現する。
  - 語が1つも残らないときは、基準の文`"."`にする。N1は空文・空白だけの文を許さないためである。
- 大域のtoken class：最初に当てはまるclassに入れる。
  - `url_like`：`http://`、`https://`、`www.`、または`.com`などの接尾辞を含む
  - `currency`：通貨記号を含む、または数字の後に`p`が続く
  - `number_like`：数字を含む
  - `all_caps`：2文字以上の英字がすべて大文字
  - `short_words`：3文字以下
  - `other_words`：それ以外
  - 当初は5 classだった。各文で有効なclassが少なく、健全性検査の検出力が足りなかったので、`short_words`を加えた。
- 局所（`nlp-words/1`）：
  - 最初の64語を、位置の名前（`word_01`..`word_64`）で単位にする。
  - 65語目以降は残し、`truncated`と注記を付ける。
  - 64語の文は、2,082 evaluation（2,018 + 64）が要る。既定の上限2,048では明示的に拒否する（`BudgetExceeded`）。上限を上げれば（天井16,384以内）計算する。

### プライバシー（`privacy.py`と各単位）

- 報告とlineage文書に入るのは、次のものだけである。生のSMS本文・語・画素・PNG・履歴の行・id・item codeは入れない。
  - 単位名（位置とclass）
  - 規則の文と集計の基準値
  - 数値
  - digest
- 局所説明は呼出し側に返すだけで、保存しない。
  - 単位名は位置で表す。
  - 入力はrequestのdigestだけである。
  - recommendationの`items`は推薦の出力であり、呼出し側だけに返す。
- エラー文には、field名と件数だけを入れる。
- **大域の語のk-匿名**：
  - 大域出力に語を出せるのは、伏せた形（数字を`#`にし、大文字小文字を畳んだ`word_key`）で、その形が候補のtrain splitの異なる重複群20以上に現れる語だけである（`k_anonymous_words`）。
  - `require_k_anonymous`は、次の一覧を拒否する。拒否のエラー文には、語でなく件数だけを入れる。
    - 伏せていない語を含む一覧（レビュー対応）。例：伏せた形が20群に現れる電話番号でも、数字のまま示せば拒否する。
    - 20群未満の形を含む一覧。
  - `k`は20以上に固定した。呼出し側は上げられるが、下げられない（レビュー対応。当初は`k=1`も受け付けた）。
  - 現在の大域nlp単位はtoken classなので、報告に語は1つもない。
- **走査の規則（テスト、レビュー対応）**：保存したfileと局所説明の文字列を、fieldごとに構造で確かめる。
  - keyは文書のschemaのfieldである（`params`と基準値のkeyはexplainerのcodeの識別子）。
  - 文字列は次のどれかである。
    - digest
    - explainerのcode（docstringを除く文字列literal）、候補のmanifest・契約の識別子
    - 単位名、単位集合自身の規則の文
    - 固定の`LIMITATIONS`
    - 生成された文（検査の詳細・理由・警告・注記）。引用した単位名と数を除いた語が、すべてexplainerの文面のtemplate（`checks.py`・`contracts.py`・`evaluation/bootstrap.py`の文字列literal）の語である。
  - 当初の走査は、explainerのsourceのどこか（docstring・commentを含む）に現れるデータの語を見逃していた。fixtureの語のうち42/149で、"free"・"call"・"entry"などを含む。
  - 新しい規則では、fixtureのSMSの語204のうち166（templateにない語）は、どこに置かれても見つかる。陽性対照で166語すべてを植えて確かめた。
  - 残る38語（"the"・"of"など）は、templateも書く語なので、語だけでは区別できない。ただし、templateの文以外の場所（規則・単位名・新しいkey・基準値）に置けば見つかる。
  - pytestのassertの書き換えを、2つのtest fileで止めた（`PYTEST_DONT_REWRITE`）。失敗の表示が、比べた値（語・履歴）を出さないためである。

### 計算量（lite、seed 0、既定32順列、fixture）

報告1件のevaluation数と所要時間（手元、負荷が低いとき。負荷が高いときは数倍になる。レビューでは、4件を同時に作ったとき、forecastのhgb-lagが171.6秒、fraudのamount-ruleが53秒だった）：

| case | evaluation | 時間 |
|---|---|---|
| fraud | 11,969 | 約10秒 |
| forecast | 11,969 | 約26〜28秒。Predictorが336 entryを検査するため |
| recommendation | 2,320 | 約2秒 |
| vision | 147,117（linear）・147,104（CNN） | linearで約18秒、CNNで約29秒。計画値の148,817は上限で、sampled Shapleyの重複coalitionは評価しない |
| nlp | 13,120 | TF-IDFで約0.9秒、MiniLMの代替encoderで約5秒 |

すべて、E01の上限1,000,000と天井2,000,000の内側である。

## 代替案

- **語・basketを大域単位にする**：
  - requestごとに単位が変わるので、permutation importanceと要約が定義できない。
  - 語を出せば、k-匿名を満たさない語が出る。
  - 採らず、token classと新しさのbucketにした。
- **頻出語の大域一覧（k-匿名で絞る）**：
  - 規則（`require_k_anonymous`）は用意した。
  - 一覧自体は、説明の要件に要らないので作らない。
- **fraudの時刻帯で、request時刻だけを動かす**：
  - 前に動かすと、履歴の一部がrequest以後になる（H1違反）。
  - labelの観測がrequest後になる（H2違反）。
  - 剛体の移動にした。
- **forecastの暦で、平日/休日を反転する、または`hr`を変える**：Predictorが矛盾として拒否するので採らない。
- **recommendationのscalarに最上位itemのscoreを使う**：モデルごとに尺度が違い、意味が比べられない。推薦の保持割合にした。
- **visionのclassを、置換後の最大確率にする**：説明の途中でclassが入れ替わる。requestで予測したclassに固定した。評価器もlabelを使う。
- **visionで低い圧縮levelを使う（速い）**：信頼側builderと違うbytesになる。builderの符号化を使った。1回約0.02 msである。
- **健全性検査でinertな単位も含める**：
  - nlpのTF-IDF候補で、相関0.905の`fail`になった。モデルではなく、単位の空きを測っていた。
  - 除外し、検査の版を上げた。
- **visionとnlpの既定順列を増やす**：
  - visionを64順列にすると、局所説明1件で3,123 evaluationになる。既定の上限2,048を超え、オンラインの既定で拒否される。
  - 既定は32のままにした。報告・検査で必要なら順列数を指定する（報告は記録し、再現する）。

## 限界

- fixtureの説明の値は構造の検査であり、性能・因果・有効性の証拠ではない。
- **forecastの比較候補（hgb-lag）の削除検査は、説明の順序と無作為な順序を区別できない**（平均0.024、95% CI [−0.027, 0.069]）。
  - `explanation-checks/4`では`inconclusive`（証拠不足）になる。`/3`は同じ数を`fail`（`unfaithful`）と表示していた。これは誤りで、説明が誤っている証拠ではなかった。
  - 候補は、必要なlag（1・24・168時間）のどれかが欠けるとseasonal-naiveの規則で答える。
    - 基準（全単位を置換）は、200行すべてでこの規則で答えられる。
    - `demand_last_24h`・`demand_week_before`を1つ除くだけで切り替わる行がある（fixtureの200行では、どちらも199行）。
    - 標本の1行は、request自身がすでに規則で答えられている。
  - 寄与には、単位と規則の切り替えの交互作用が含まれる。そのため、削除曲線は最初の置換で飽和しやすい。
  - これは、この単位定義とこの候補の組合せで、削除検査が判別力を持たないという事実である。モデルの性質や、説明の誤りを示す事実ではない。報告の注記（`fallback`）と局所説明の`fallback_units`が、この切り替えを示す。
- **sampled Shapleyの安定性**：
  - visionの49 patchを32順列で計算すると、seedを変えた差は最大寄与の約0.30になる。上限0.25を超え、`inconclusive`になる。64順列では0.21である。
  - nlpの語（TF-IDFの正規化で語が相互作用する）は、32順列で0.46、128順列で0.20である。
  - テストは64順列と128順列で`faithful`を確かめる。既定の報告は、この理由で`inconclusive`になり得る。
- **標本の十分性**：fixtureで評価契約の`min_samples`を満たすのは、forecastだけである（200行、97日）。
  - fraud：11 positives < 50
  - recommendation：43 subjects < 100
  - vision：classあたり3 < 50
  - nlp：32 positives < 50
  - これらは`inconclusive`で、理由を表示する。
- **R4**：splitにないinvoice（呼出し側の独自record）では、残った履歴のCountryを引けない。その組合せでは`country`をnullにする。builderのR4（行があればCountry）とは異なるが、除いたbasketのCountryは使わない。`notes`に件数を書く。
- **fraudの時刻帯の置換**は剛体の移動である。builderがその時刻で作るrequest（H3で窓に入る取引）とは一致しない。反実仮想の入力であり、規則は満たす。
- **移植**（permutation importance）の対応付けはモデル化の選択である。
  - fraudのlabel：新しい順に対応させる。
  - recommendationのbasket：`as_of`の差だけずらす。
  - nlpの語：classの語を順に入れ替える。
  - 値は、この選択に依存する。
- **forecastの暦**で動かせるのは、`season`と`holiday`（と、それに従う`workingday`）だけである。時刻・曜日の依存は、この単位では測れない。
- **inertの判定**は、canonical JSONの一致で行う。visionで呼出し側のPNGが別の符号化だと、同じ画素でもinertと判定しない。ただし判定は報告（devのrequest）の健全性検査にだけ使う。
- **検査の版**：
  - `explanation-checks/3`で、anomalyの報告の健全性の値も変わり得る（`Type`が最頻値の行ではinert）。
  - `/4`で、削除検査の`fail`は「CI上限 < 0.05」に限る。0.05は設計値で、校正していない。
    - 小さい標本（30〜60行）では、無作為な寄与の対照の削除CIも0をまたぐ。そのため、5ケース中3ケースで`inconclusive`になる。
    - それでも、ダミー検査と健全性検査が`fail`なので、状態は`unfaithful`である（テスト）。
    - 一様に分けた寄与（完全性とダミーは満たす）は、小さい標本では`inconclusive`になり得る。forecast 40行とnlp 60行でそうなった。E01の200行の対照では`fail`である。
  - 既存の報告（テストの一時directoryにだけある）は書き換えない。E01の再検証が要る。ADR-0043への追記（E02による規則の変更）は、E02の書込み範囲の外なので、オーケストレータに文面を渡した。
- **新しいfield**：`ExplanationReport.fallback`でschemaが変わる。`LocalExplanation`のschemaを書き出しているなら、それも再出力が要る。
- `explain/`は、開発loopの保護pathではない。これは変わらない（ADR-0043）。

## 検証

- 実行（レビュー対応後）：`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 6 tests/integration/test_explain_cases.py tests/security/test_explain_privacy.py tests/integration/test_explain.py tests/property/test_explain_properties.py tests/integration/test_explain_display.py tests/integration/test_explain_online.py`
  - 結果：34 passed、終了コード0、76秒（2026-11-16、手元、load average 約4）。
  - 内訳：E02が10件（受入シナリオ6、追加1、回帰3）、E01が13件、E03が5件、E04が6件。E03・E04のテストも通る。
  - レビュー前の同じ4 file：20 passed、86〜96秒。
  - `ruff check`・`ruff format`・`mypy`（`src/mlops_factory/explain`はstrict、新しい2つのtest file）：問題なし。
- 受入シナリオ：
  - **E02-S1** `test_fraud_and_forecast_units_respect_the_request_rules`
    - fraudとforecastの選んだdevのrequest（labelのある履歴、30日窓の境界、欠測時間、祝日を含む）の全32 coalitionと、単位ごとの移植を確かめる。
      - 規則（H1–H3・F1–F3）を、テスト自身の実装で確かめる。
      - 置換の意味（基準値・距離の保存・null）を確かめる。
      - 候補自身の`validate`が受理することを確かめる。
    - 固定候補の報告を作り、添付する。
      - fraud：説明器の5検査はpass。標本は「11 positives < min_samples 50」で`inconclusive`。
      - forecast：`faithful`。「200 rows, 97 time blocks」。
    - 局所説明を確かめる。完全性、予測値・閾値が候補の出力と一致すること、ablationが独立に計算した差と一致すること。
  - **E02-S2** `test_recommendation_explains_items_by_history_baskets`
    - 大域bucketの置換が、テストで独立に作った「basketを除いたrequest（R1・R4）」と一致する。
    - 推薦itemごとの順位・scoreが、basketを1つずつ除いて候補に問い合わせた結果と一致する。
    - 未知顧客と、使える行のない顧客は`basis: popularity`になる。popularity基準モデルの寄与はすべて0である。
    - 報告の標本は「43 subjects < min_samples 100」である。
  - **E02-S3** `test_vision_patches_and_nlp_words_are_faithful`
    - vision（CNN）：局所説明が予測classの確率の変化を返す。patchのablationは、builderで符号化した画像での確率差と一致する。
    - vision（linear、30画像、64順列）：`faithful`。
    - nlp（MiniLM）：語の位置の単位、語の除去による`spam_score`の差を確かめる。64語を超える文は`truncated`になり、既定の上限では拒否する。
    - nlp（TF-IDF、30文、128順列）：`faithful`。
  - **E02-S4** `test_faithfulness_holds_for_every_case`
    - 5ケースの真の候補で、標本の条件を除いて6検査すべてpass（`faithful`）になる。
      - fraud hgb 60行、forecast seasonal-naive 40行、recommendation item-cosine 43行、vision linear 30行・64順列、nlp TF-IDF 60行
    - 同じ行に評価契約の`min_samples`を当てると、forecast以外は理由付きの`inconclusive`になる。理由の文言はテストが独立に組み立てて照合する。
    - 無作為な寄与の対照は、5ケースすべてで`unfaithful`になる。
      - ダミー検査と健全性検査が`fail`する。
      - 削除検査は、passにならない。CI上限が0.05未満なら`fail`、そうでなければ`inconclusive`である（fixtureではfraud・recommendationが`fail`、forecast・vision・nlpが`inconclusive`）。
      - 削除CIの下限は、すべて0未満である。
  - **E02-S5**
    - `test_reports_and_records_hold_no_raw_text_images_or_histories`：
      - nlp・vision・recommendation・fraudの報告を添付し、書かれた2つのfile（報告と、lineageの文書）を、上の構造の規則で走査する。違反は0である。
      - 陽性対照：本物の報告に、植えたデータを入れると見つかることを確かめる。
        - 検査の詳細に語を入れる（"free"・"Call"）
        - 理由にSMS本文を入れる
        - 規則に語を入れる
        - 単位名・keyに顧客idを入れる
        - 基準値にPNGと28個の数値を入れる
        - templateにないfixtureの語166個を、1つずつすべて入れる
      - 局所説明も同じ規則で確かめる。recommendationの`items`は、候補がそのrequestに返した推薦itemだけを許す。履歴のinvoice・顧客idは出ない。
      - 11種類の自前のエラー文は、explainerの文面の語だけからなり、植えた秘密の語を含まない。候補側の`InvalidInput`も秘密を含まない。
    - `test_global_words_are_k_anonymous`：
      - 報告の語は、explainerの文面のtemplateと、単位集合の規則の語だけである。
      - k-匿名の規則を、作った入力で確かめる。
        - 異なる群を数え、同じ群の重複は数えない。
        - 数字を伏せ、大文字小文字を畳む。
        - 伏せていない語（20群に現れる形の電話番号を含む）を拒否する。
        - 20群未満の形を拒否する。
        - k < 20を拒否し、k = 21は受け付ける。
        - 拒否の文に語を出さない。
  - 追加：`test_every_case_spec_builds_its_dev_requests_with_the_trusted_builders`：5ケースのdevのrequestが、`testing.m3`の信頼側dev viewと全件一致する。
  - レビュー対応の回帰テスト：
    - `test_deletion_without_evidence_is_inconclusive_and_forecast_fallback_is_explained`（指摘1）
      - 規則表（`deletion_status`）を確かめる。
      - validatorが、記録した版の規則を当てることを確かめる（`/4`で「0をまたぐCIのfail」を拒否、`/3`で受理）。
      - forecast hgb-lagの報告が、`inconclusive`（削除CIが0と0.05をまたぐ）になる。
      - `fallback`の数が、テストが候補に問い合わせて独立に数えた値と一致する。
      - 注記が`warnings`の最後にある。
      - 局所説明の`basis`・`fallback`・`reference_fallback`・`fallback_units`が、候補の出力と一致する。
    - `test_recommendation_country_is_never_taken_from_a_removed_basket`（指摘4）
      - splitにないinvoiceが残った最新行になる組合せで、`country`がnullになる。
      - 既知のinvoiceに戻ると、そのCountryになる。
      - 候補の`validate`が受理する。
      - `notes`に件数が出て、invoice番号は出ない。
      - 移植は拒否する。
    - `test_scrambled_control_is_not_steered_by_a_mutating_candidate`（指摘5）
      - 入力を書き換える候補でも、対照の出力が変わらない（既定のscrambleと、recommendationのhookの両方）。
      - 呼出し側のrecordも変わらず、候補には別のobjectが渡る。
  - 変異：次の4つの旧挙動を一時的に戻すと、対応する回帰テストがそれぞれ失敗した（元に戻し、bytesの一致を確かめた）。
    - `ScrambledPredictor`が同じobjectを渡す
    - 未知invoiceでrequestの`country`を残す
    - 伏せていない語を受け付ける
    - 削除の旧規則
- 意味の検査（fixtureの報告、lite、seed 0）：
  - fraudの`amount-rule`基準モデル（金額だけの規則）では、`amount`が平均絶対寄与の100%を占め、近道の警告が出る。
  - forecastのseasonal-naiveでは、`demand_week_before`が71%、`demand_other_hours`（fallbackのlag 336）が29%で、暦と天気は0である。
  - いずれもモデルの構造と一致する（因果ではなく、構造の確認である）。

## fixtureでの状態（lite報告、seed 0、既定32順列）

| case | 候補 | 状態 | 理由 |
|---|---|---|---|
| fraud | amount-rule | inconclusive | sample：11 positives < 50（他の5検査はpass、近道の警告：`amount` 100%） |
| fraud | hgb-weighted | inconclusive | sample：11 positives < 50（他の5検査はpass） |
| forecast | seasonal-naive | faithful | 6検査pass（200行、97日） |
| forecast | hgb-lag | inconclusive | deletion inconclusive：平均0.024、CI [−0.027, 0.069]（`/3`では`unfaithful`と誤って表示していた）。fallbackの注記：request自身がfallbackで答えられたのは200行中1行、基準は200行すべて。`demand_last_24h`・`demand_week_before`を1つ除くと、それぞれ199行で切り替わる。近道の警告：`demand_other_hours`がpermutation importanceの86% |
| recommendation | popularity | inconclusive | deletion：出力が変わらない。健全性：定義できる行が0。sample：43 subjects < 100。寄与はすべて0で、履歴を使わないモデルの構造と一致する |
| recommendation | item-cosine | inconclusive | sample：43 subjects < 100（他の5検査はpass） |
| vision | linear-pixels | inconclusive | stability：seed差0.295 > 0.25（32順列）。sample：classあたり3 < 50。permutation importanceは、macro-F1が345/1000の再標本で定義できず、区間なし |
| vision | small-cnn | inconclusive | stability：0.299 > 0.25。sample：3 < 50 |
| nlp | tfidf-logreg | inconclusive | sample：32 positives < 50（他の5検査はpass。健全性は平均0.217、CI [−0.079, 0.474]） |
| nlp | minilm-logreg | inconclusive | sample：32 positives < 50（他の5検査はpass） |

fallbackの注記（`fallback`、lite、seed 0）：
- forecast seasonal-naive：request自身は200行中1行、基準は200行すべて。`demand_week_before`を除くと199行で切り替わる。
- recommendation（popularity・item-cosine）：43人中10人のrequestが`no_usable_history`で答えられる。基準は43人すべて。`latest_basket`を除くと1人で切り替わる。

近道の警告は人への注意であり、状態を変えない。nlpでは`other_words`が平均絶対寄与の55〜61%を占めて警告が出る。classの粒度が粗いことによる。
