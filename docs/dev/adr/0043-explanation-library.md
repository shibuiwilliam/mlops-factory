# ADR-0043: 説明の契約と共通library（Shapley・ablation・permutation importance・忠実性検査）とanomaly

- 状態：採用（2026-11-15、E01。2026-11-16に主セッションがE01のverify（終了0）とdoneを行った。証拠は[tasks/evidence/E01.json](../../../tasks/evidence/E01.json)）
- 実装：`src/mlops_factory/explain/{__init__,contracts,units,scoring,shapley,importance,checks,data,specs,registry,anomaly,report,store,source}.py`
- 前提：[ADR-0042](0042-explainability.md)と[13-explainability](../../design/13-explainability.md)。共有interface（`interfaces/predictor.py`のPredictor、`serving/loader.py`の`load_predictor`、`evaluation/{metrics,bootstrap}.py`、`lineage/freeze.py`の`require_intact`・`attach_evidence`、`contracts/**`）は変更していない（ADR-0014）。依存は追加していない（numpy・scipy・pandasだけ。SHAP等は使わない）。

## 背景

ADR-0042は、説明を「固定候補のPredictor経由で計算する、検査付きの診断」と決めた。E01は、その共通libraryとanomalyの説明単位を作る。満たすべき条件は次のとおり。

- 説明単位はrequestの上で定義し、内部特徴名を使わない。
- 正確なShapley（単位6以下）、固定seedのpermutation sampling、ablation、permutation importance（主指標の低下とbootstrap CI）を持つ。
- 完全性・ダミー・削除検査・モデル無作為化・安定性・標本の検査で、`faithful` / `unfaithful` / `inconclusive`を決める。
- 呼出し数と件数に上限を置き、超えたら黙って省略せず拒否する。
- 報告をcontent-addressedに保存し、候補のdigestを変えずにlineageへ添付する。
- エージェント側のケースpackageを、Predictorの読込み以外でimportしない。

## 決定

### 説明単位（`units.py`）

- 単位の集合は`UnitSet` protocolで表す。E02の5ケースもこれを実装する。
  - `name`：版付きの識別子（`anomaly-inputs/1`）。定義を変えたら新しい版にする。
  - `units(request)`：そのrequestにある単位名。固定の集合はrequestによらない。nlpの語のようにrequestごとに変わる集合も表せる。
  - `compose(request, present)`：`present`に含まれない単位を基準へ置き換えた新しいrequest。
  - `references()`：単位ごとの基準（`UnitReference`：単位名・規則・値）。報告に載せるのは集計値か規則だけにする。
  - `definition()`：定義全体のcanonical JSON。そのdigestが報告の`units`になる。
- coalitionは整数で表す。bit `i`が立っていれば単位`i`はrequest自身の値、立っていなければ基準値。`2**k − 1`がrequestそのもの、`0`が全単位を置換したrequest。
- permutation importanceには`TransplantUnits.transplant(request, donor, unit)`（単位の部分を別のrequestから移す）が要る。
- `FieldUnits`は「requestのfieldの組を基準値で置き換える」単位の実装で、anomalyはこれを使う。fieldの重複・欠落は`UnitError`。

### 方法（`shapley.py`・`importance.py`）

- ゲームは`v(S) = score(compose(x, S))`。`Game`がcoalitionの値をrequestごとにcacheし、`fill`が複数requestの不足分を、`max_batch`以下の共有`predict`呼出しでまとめて評価する。
- **正確なShapley**：全`2**k`個のcoalitionから`φ_i = Σ_S |S|!(k−|S|−1)!/k! (v(S∪i) − v(S))`（`math.fsum`）。`ShapleyExplainer`は単位数6以下（64 coalition）でこれを使う。直接呼ぶ場合も16単位を超えると拒否する。
- **sampled Shapley**：単位数7以上で使う。固定seedの順列`permutations`個（既定32、順列とその逆順の対）で、限界寄与を平均する。
  - 乱数系列は`rng_for(seed, "sampled-shapley:" + request digest)`である。同じrequestは、一緒に説明する他のrequestによらず同じ説明になる。
  - 各順列は`v(0)`から`v(full)`まで望遠鏡和になるので、完全性はここでも厳密に成り立つ。
- **ablation**：`v(full) − v(full − i)`。局所説明の各単位に添え、Shapleyではないので完全性は問わない。
- **反実仮想の手がかり**：その単位だけを基準に置き換えたとき、出力の`threshold`（`score >= threshold`）を跨ぐか。
- **permutation importance**：単位`j`の部分を、標本内の別requestから移す（seed付きの順列を`repeats`回、既定3）。Predictorで採点し、評価契約の主指標をG01のregistry（`evaluation.metrics`）で再計算する。
  - 重要度は`sign × (metric(元) − metric(置換後))`の平均（正＝悪化。minimizeの指標は`sign = −1`）。
  - CIは`evaluation.bootstrap`の`replicate`・`summarize`による対のbootstrap（全単位と元の予測を同じ再標本で計算）。水準は評価契約の`ci.level`、再標本は既定1,000、標本化器はケースが返す（anomalyは`paired_bootstrap`の行単位）。
  - 定義できない指標は`None`のままにする（0にしない）。
- **局所寄与の要約**：単位ごとに、平均絶対寄与・平均寄与・正/負の行の割合・平均絶対寄与の総和に対する割合。

### 検査（`checks.py`）と状態

| 検査 | 内容 | 通らないとき |
|---|---|---|
| completeness | Shapleyの寄与の和が`v(full) − v(0)`に一致（相対1e-8） | `AxiomViolation`で停止（報告を作らない） |
| dummy | 全coalitionで効果のない単位（正確な表から検出）は0。出力一定の対照Predictor（基準requestの出力を常に返す）では全単位0 | Shapleyは`AxiomViolation`、他の説明器は`fail` |
| deletion | 寄与の絶対値の大きい順に置換したときの削除曲線と、無作為な順の曲線の面積差（行ごとに正規化）。行の平均のbootstrap CIの下限 > 0。絶対値が等しい単位（相対12桁で丸めて同じ）の順は、requestごとのseed付き乱数で決める（単位の番号順にしない） | `fail` |
| model_randomization | 出力をseed付きhash（requestのcanonical JSON）で無作為化した対照Predictorの寄与と、実際の寄与の**絶対値**の、行ごとのSpearman相関の平均。CI上限 < 0.5ならpass | CI下限 ≥ 0.5で`fail`、その間は`inconclusive` |
| stability | 同じrequestとseedで、cacheを捨てて再計算しても同じ寄与になる（相対1e-9）。sampled Shapleyでは別seedとの差が最大寄与の0.25以内 | `inconclusive` |
| sample | 30行以上、かつ評価契約の`min_samples`（陽性・陰性）以上 | `inconclusive` |

- 状態は検査から導く。1つでも`fail`なら`unfaithful`、それ以外で`inconclusive`があれば`inconclusive`、すべて`pass`なら`faithful`。
  - `not_applicable`は、Shapleyでない説明器（テストの対照）を`check_faithfulness`で調べたときの完全性にだけ現れる。
  - 報告の方法は常にShapleyなので、報告では6つの検査がすべて適用され、`not_applicable`の検査を持つ報告は作れない。
- bootstrapの標本化器は、ケースが評価契約のCI法に従って返す（`CaseSpec.sampler`。群・時間blockをE02が使う）。削除検査・健全性検査・permutation importanceのすべてで同じ標本化器を使う。anomalyは行単位である。
- 検査の版は`explanation-checks/2`である（レビュー対応で、同点の扱い・絶対値の相関・近道の規則を変えた）。
- 正確なShapleyの報告では、sampled Shapley（32順列）との差を安定性の詳細に情報として載せる。cache済みのcoalitionから計算するので、追加の呼出しはない。報告の値は正確なShapleyなので、この差は状態に使わない。
- 対照は、出力一定（dummy）16行、出力無作為化（健全性）50行、再計算（安定性）8行で行う。
- **近道の疑い**は人への警告だけにし、状態は変えない。次のどちらかで出す。
  - 1単位が平均絶対寄与の50%超を占める。
  - permutation importanceが最大の単位について、次の3つがすべて成り立つ。
    - CI下限 > 0
    - 値が0.01以上（指標の単位）
    - 全単位の重要度の**絶対値**の和の50%超を占める
  - 当初の規則（正の点推定の和に対する割合）は、雑音で警告を出していた。fixtureではTool wearが0.022で「100%」になった。labelが入力と独立でも、6 seed中5回で警告が出た。

### 上限（`scoring.py`）

- `Evaluator`は`Predictor.predict`を`info.max_batch`以下に分けて呼び、1 requestの採点を1 evaluationと数える。`CallBudget`は1つの説明（対照Predictorを含む）で共有する。
- 上限を超える呼出しは、**送る前に**`BudgetExceeded`で拒否する。部分的な呼出しはしない。
- 報告と局所説明では、呼出し数の計画（上限値）を先に計算し、上限を超えれば何も呼ばずに拒否する。anomalyのliteでは計画と実績が一致した（14,697）。
- 既定の上限：
  - 局所説明：1回の呼出しで16件まで、1件あたり2,048 evaluationまで。anomalyは1件64。
  - 報告：1,000,000 evaluationまで。extended（5,000行）の計画は約42万。
- **固定の天井**：上限そのものにも最大値がある。これを超える上限は、誰が求めても`BudgetExceeded`で拒否する。
  - 局所説明：64件、1件16,384 evaluation。
  - 報告と`CallBudget`：2,000,000 evaluation。
  - 報告の`resamples`は100〜10,000、`repeats`は1〜10とする。
- 局所説明の`truncated`は既定`False`である。打ち切るときは`truncation_note`を必須にする（validator）。E01の経路は打ち切らず、拒否する。

### 契約（`contracts.py`）

- **`ExplanationReport`**（`factory.explanation.report/v1`）の項目：
  - 対象：`candidate`・`case`・`model_id`
  - 説明器：`explainer`（説明器のsource digest）・`methods`（名前・版・parameter）
  - 単位：`unit_set`・`units`（単位定義のdigest）・`unit_references`
  - データ：`split_manifest`・`data_contract`・`evaluation_contract`・`sample`（devのfile digest・行数・陽性/陰性数・標本の行idのdigest）・`seed`・`profile`
  - 結果：`metric`（主指標と元の値）・`prediction_mean`・`reference_prediction`・`importance`（単位ごとの区間と要約）・`checks`・`status`・`reasons`・`warnings`
  - その他：`limitations`・`calls`（evaluation数・batch数・計画・上限・`max_batch`）
- **時刻を持たない**。同じ候補・分割・契約・説明器・profile・seedからは、同じdigestになる。
- 集計値だけを持つ。devの行の値・label・行idは入れず、行idは整列した集合のdigestだけにする。
- **`LocalExplanation`**（`factory.explanation.local/v1`）の項目：
  - 対象：候補・ケース・model id
  - 説明器・方法：説明器digest・方法・単位のdigest
  - 入力：`input`（検証済みrequestのdigest。payloadは複製しない）・基準
  - 結果：単位ごとの寄与・ablation・閾値を跨ぐか、予測値・基準での予測値・閾値・完全性の残差
  - 上限：evaluation数と上限・seed・打切り
  - validatorが「寄与の和と残差の一致」と、Shapleyなら残差≈0を確かめる。
- **事実であって主張ではない**。`ExplanationReport`のvalidatorは、報告の数値から導けるものをすべて再計算する。一致しない文書は作れない（レビュー対応）。
  - 6つの検査（`CHECK_NAMES`）が、この順にすべてある。
  - 各検査の状態が、その検査自身の値・CI・固定の閾値から導かれる。閾値は`contracts.py`の定数で、`checks.py`も同じ値を使う。
    - completeness・dummyは`pass`で、値が1e-8以下（それ以外では報告を作らない）。
    - deletionは、CIがあれば「下限 > 0ならpass、そうでなければfail」、CIがなければ`inconclusive`。
    - model_randomizationは、閾値0.5に対して「上限 < 0.5ならpass、下限 ≥ 0.5ならfail」、その間とCIなしは`inconclusive`。
    - stabilityは、値 ≤ 閾値ならpass、それ以外は`inconclusive`。閾値は決定性の1e-9で、sampled Shapleyで決定的なときだけseed差の0.25。
    - sampleは、標本の行数と最小30行を数える。
  - `status`・`reasons`は検査から、`warnings`はimportanceの行から導く。`limitations`は固定文言そのものである。
  - 方法は、Shapley 1つ・permutation importance・忠実性検査の組である。区間は理由がなければ上下限を持ち、下限 ≤ 上限である。寄与の割合の和は1である。
  - 報告の数値が、digestの指すデータから計算されたことまでは、validatorには見えない。それは添付時に確かめる（下記）。
  - この厳格化の前に作った報告は、もう有効なv1文書ではない。テストの一時directory以外には存在しない。
- `LIMITATIONS`（固定文言）を全報告に入れる。内容は次のとおり。
  - 因果ではない。
  - 受入・gate・配備許可の基準ではない。
  - 個人（人・顧客・取引・設備）への判断・処分の根拠ではない。ケースの`prohibited_uses`は変わらない。
  - dev標本と基準値・単位定義に依存し、入力を独立に置き換える。
  - ローカル再生は実業務での有効性の証拠ではない。
  - `explain/`は開発loopの保護pathではない。

### 保存と添付（`store.py`）

- 報告は`.factory/reports/explanations/<case>/<hex>.json`に置く。中身は報告のcanonical JSONで、sha256が`<hex>`に等しい。
  - `lineage.docs.write_once`で1回だけ作り、読取り専用にする。同じ内容の再保存は何もしない（`created=False`）。違う内容は拒否する。
  - 読込みでは再hashする。
- `attach_report`の手順（`verify_references`）：
  1. 候補が無傷であることを確かめる（R02の`require_intact`）。
  2. 報告のcase・model idが候補と一致することを確かめる。
  3. 報告が参照するものを、信頼側で今計算したものと照合する。
     - 候補のsplit manifest・データ契約、ケースの評価契約、現在の説明器digest
     - devのfile digest（bytesを再hash）
     - 単位集合の名前・digest・基準値、標本（行数・行idのdigest・陽性/陰性）、指標
     - 標本数と評価契約の`min_samples`から導ける標本検査
     - 1つでも違えば`ReportStoreError`で拒否し、保存しない。
  4. 報告を保存し、lineageの文書storeにも入れる（`attach_evidence`）。
  - 他の検査（削除・健全性など）の数値を確かめるには、説明の再計算が要る。
    - `explain.report.reproduces(paths, report)`は、報告が記録するparameterから報告を作り直し、digestを比べる。報告は入力の純関数なので、正直な報告は同じdigestで再現する。
    - 自己矛盾のない偽造（標本検査を`pass`に書き換え、状態と理由も導き直したもの）は、文書としては作れる。しかし添付で拒否され、再現もしない（テスト）。
  - 候補文書と束には触れないので、候補digestは変わらない。参照の向きは「報告 → 候補」だけである。
  - `reports_for(paths, candidate)`で候補から報告を探せる。
- **lineageの文書store（`.factory/lineage/docs/`）**：
  - 当初の課題：未登録のschema_versionの文書を1つでも置くと、以後の`DocStore.iter()`がすべて失敗する。`DocStore._load`が`parse_document`で読み戻すためである。
  - 統合（下記）で`registry.model_for`が報告のschemaを遅延で解決するようになったので、`attach_report`は`attach_evidence`も呼ぶ（`Attachment.lineage_doc=True`）。

### anomalyの説明単位（`anomaly.py`）

- 単位：データ契約の`role: feature`の6入力（`Type`と数値5列）。category 1列と数値5列でなければ、単位定義が合わないので拒否する（新しい版が要る）。
- 基準：数値はdevの中央値、`Type`はdevの最頻値（同数なら辞書順で最小）。説明する出力は`anomaly_score`、反実仮想の閾値は出力の`threshold`である。
- 指標は評価契約の主指標（`average_precision`）で、labelは`Machine failure == 1`。CI法が`paired_bootstrap`でなければ拒否する。
- devの行の読み方：
  - 候補の`split_manifest`をlineageの文書storeから取り、その`data/splits/anomaly/dev.parquet`のbytesを1回読む。
  - manifestのdigestと照合し、違えば拒否する。
  - requestはデータ契約のfeature列から自前で組む。評価器（G04）と同じ規則で、エージェント側の`cases.anomaly`は使わない。
- データ契約のdigestが候補の`contracts["data"]`と違えば拒否する。評価契約は現行版を読み、そのdigestを記録する。
- 標本数はprofileごとに、lite 200・standard 1,000・extended 5,000行である。devがそれより少なければ全行を使う。多ければ`rng_for(seed, "explain-sample")`で非復元抽出し、昇順に並べる。

### 信頼の境界（`source.py`ほか）

- `explain/`は`mlops_factory.cases`をimportしない。候補には`serving.loader.load_predictor`（R02の再hash、`LOADERS`、signature照合）だけで触れる。
- テストで2つを確かめる。
  - ASTの静的検査：`cases`のimport、`importlib`・`__import__`の動的importがない。
  - 別processで`explain`をimportしても、`mlops_factory.cases.*`が読み込まれない。
- **候補の`validate`の出力を説明に使わない**（レビュー対応）。
  - 説明するのは信頼側が作ったrequestである。報告ではdevの行、局所説明では`CaseSpec.request`が組み型を確かめた呼出し側のrecordである。
  - `check_inputs`は候補の`validate`を、受理か拒否かの判定のためだけに呼ぶ。`InvalidInput`は全体の位置で伝える。返す件数が入力と違えば拒否する。
  - `predict`には信頼側のrequestの深いcopyを渡し、requestごとにちょうど1つのobjectを返すことを求める。違えば拒否し、黙って省略しない。
  - 当初の実装は`validate`の返り値を説明していた。その結果、次の問題が起きていた。
    - 行を逆順にする`validate`で、labelがずれた（APが0.144から0.199になり、行idのdigestは同じ）。
    - 局所説明が別のrecordのものになった。
    - 最後の行を落とす`validate`で、3件が黙って2件の説明になった。
- **説明器のdigestは、説明の値に影響するcodeをすべて覆う**（レビュー対応）。
  - `explainer_files()`は`mlops_factory.explain`の全moduleから始め、`import`・`from ... import`（関数内も含む）を`mlops_factory`の中で推移的にたどる。親packageの`__init__.py`も含める。
  - 現在は40 fileである。`evaluation/bootstrap.py`・`evaluation/metrics.py`・`canonical.py`・`interfaces/predictor.py`・`serving/loader.py`・`lineage/*`・`contracts/*`などを含む。
  - 除外は`mlops_factory.cases.*`と外部packageである。
    - `cases.*`は候補digestで同定されるエージェント側のcodeで、Predictor経由でだけ触れる。
    - 外部packageは`uv.lock`で固定され、候補がそのdigestを記録する。
  - importされた`mlops_factory`のmoduleのfileがなければ、黙って飛ばさず`ExplainerSourceError`にする。
  - digestは`{"layout": "factory.explainer-source/v2", "files": {path: file digest}}`のcanonical JSONのsha256である。報告と局所説明に記録する。説明器を変えれば新しい版になり、既存の報告は書き換えない。
  - 当初は`explain/*.py`だけを覆っていた。そのため、`rng_for`を変えると報告とCIが変わるのに、説明器digestは同じだった。

## 代替案

- **SHAP等の外部library**：ADR-0042のとおり採らない。単位が6以下のanomalyでは、正確なShapleyが64回の評価で済む。
- **KernelSHAP（重み付き回帰による近似）**：近似誤差があり、完全性も保証されない。正確な計算が安価な範囲では必要がない。7単位以上は、完全性が厳密に成り立つpermutation samplingにした。
- **評価器の信頼側builder（`evaluation/cases.py`）を使う**：受入用のbytes読込みと結び付いている。E01の時点では別のtaskが並行して編集している。そこで、データ契約から自前で組む小さなbuilderにした。両者の一致はG04と同じ規則で確かめられる（照合はE02/U07の範囲）。
- **報告を今すぐlineageの文書storeへ入れる**：未登録のschemaでstore全体が読めなくなるので採らない（上記）。
- **報告に`created_at`を持たせる**：同じ入力で同じdigestにならない。作成時刻はfileのmtimeと、E03で添付を記録する側に任せる。
- **削除検査の代わりに挿入検査**：同じ曲線を逆から見るだけなので、削除だけにした。どちらも基準値への置換に依存する。

## 限界

- 単位を独立に置き換えるため、相関する入力（例：気温とプロセス温度）では、データにない組合せでモデルを評価する。値は基準（中央値・最頻値）の選び方にも依存する。説明はこの条件の下でのモデルの振る舞いの記述であり、因果ではない。
- モデル無作為化は、Adebayoらの「parameterを無作為化する」検査のモデル非依存版である。出力をrequestのhashで無作為化し、「説明器がモデルの出力に反応するか」を確かめる。モデル内部の無作為化ではない。
- 閾値はE01の設計値である。evaluation_ownerの決定ではなく、校正もしていない。
  - 相関の上限0.5、seedの差の上限0.25、最小30行、削除検査10行、相関5行、近道50%と0.01。
  - 変えるときは検査の版（現在`explanation-checks/2`）を上げる。
- 標本の十分性には、評価契約の受入向けの`min_samples`を流用した。そのためfixture（dev 120行・陽性11）の報告は常に`inconclusive`になる。これは正しい表示であり、fixtureの数値は構造の検査にしか使えない。
- 読み込んだ候補のコードは同じprocessで動く。説明器の関数を実行時に置き換えることは検出しない。評価器の`loaded_code_problems`に当たる検査はない。`native`では同じOS userがfileを置き換えられる（10-security）。
- `explain/`は、開発loopの保護pathにもhookの検査対象にも入っていない（autonomy契約の新しい版が要る。factory_adminの決定、未決）。報告の限界の文言に明記した。
- 評価契約は候補に固定されていないので、現行版を読んでdigestを記録する。版が変われば報告のdigestも変わる。
- `predict`の出力の数は確かめるが、出力の**順序**は確かめられない。出力にrequestの識別子がないためである。
  - 出力を並べ替える`predict`は、安定性の再計算（別のbatch構成）で非決定として現れ得る。それでも、検出は保証しない。
- 説明器digestは、文字列からの動的import（`importlib`）を追わない。説明器にはそれがない（テストで確認）。
  - `interfaces.predictor.resolve_loader`が候補のloaderを読み込むのは、候補digestで同定される側である。
- 共有module（`lineage/*`・`contracts/*`・`evaluation/*`など）を誰かが変えると、説明器digestも変わる。報告は新しい版になる。これは意図した動作である。
- `lineage/freeze.py`の`attach_evidence`の枝は、候補の無傷だけを確かめる。参照の照合（`verify_references`）を通るのは、`attach_report`経由の添付だけである。
- 実データ・fixtureでの説明の値は、性能・因果・有効性の証拠にしない。

## 検証

- レビュー対応後：`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_explain.py tests/property/test_explain_properties.py tests/integration/test_lineage.py`の結果は、主セッションへの報告に記す。受入シナリオのnode idは変えていない。追加したテストは次のとおり。
  - `test_candidate_validate_output_is_never_explained`
    - 逆順にする`validate`でも、報告は正直なものと同じdigestで、局所説明はrecordごとに正しい。
    - 入力を書き換える`predict`は、説明に影響しない。
    - 行を落とす`validate`・出力を落とす`predict`は拒否する。
    - 局所説明のrequestは信頼側で組む（整数を浮動小数にする）。
  - `test_report_contract_refuses_missing_or_contradicting_checks`：validatorが次の文書を拒否する。
    - 検査の欠落・順序違い、全`not_applicable`の`faithful`
    - CI [−0.9, −0.1]の削除`pass`、数値と矛盾する健全性・安定性・完全性・標本
    - 理由・警告・限界の書換え、方法の欠落、逆転した区間
    - 自己矛盾のない偽造は、添付で拒否され、再現しない。
  - `test_shortcut_warning_needs_a_clear_dominant_importance`：独立なlabelでは6 seedとも警告が出ない。規則の境界も確かめる。
  - `test_faithfulness_intervals_use_the_case_sampler`：削除検査・健全性検査のCIが、ケースの標本化器（群）を使う。
  - 既存テストの強化：
    - S3：重みの順を単位の番号順と違えた。交互作用モデルを加えた。固定順位×符号の対照と、一様分割の対照が`unfaithful`になる。
    - S5：偽の参照を7種類拒否する。正直な報告が再現する。
    - S6：天井を確かめる。
    - S7：説明器digestがimport先のmoduleを覆い、新しいimportも覆い、fileのないimportを拒否する。
    - 性質テスト：antithetic sampledはペア交互作用まで厳密で、逆順なしではそうならない（順列の作りを判別できる）。
  - 変異：次の2つの変更は、どちらも該当テストを失敗させた（元に戻した）。
    - 逆順の順列を独立な順列に替える。
    - 符号付き相関と番号順の同点処理に戻す。
- レビュー前：同じ2 fileで9 passed（2026-11-15、手元）。
  - 所要時間は、負荷の低いときにintegrationの7件で約18秒だった。並行作業でload averageが約51のときは、2 fileで177秒かかった。
  - anomalyのfixture projectは、xdistのworkerごとに1回作る（約4秒）。
  - 正しさは、既知の寄与を持つ合成の対照Predictorで確かめた。
    - 公理：完全性・ダミー・対称性、ペア交互作用の閉形式の値。
    - sampled Shapley：決定性と、順列数に対する誤差の減少。
    - permutation importance：使う単位だけが重要で、使わない単位は厳密に0。
    - 忠実性：真のShapleyは`faithful`。無作為な寄与は削除検査で`unfaithful`。モデルに反応しない説明は健全性検査で`unfaithful`。標本不足は`inconclusive`。
  - anomalyのfixture候補でも確かめた：報告の決定性、局所説明の完全性、添付してもdigestと束が不変、上限での拒否、集計値だけの報告、信頼の境界。
- 変異で確かめた。次の3つの変更は、それぞれ該当テストを失敗させた（手元、変更は元に戻した）。
  - Shapleyの重みを一様（Banzhaf型）にする。
  - 削除順を昇順にする。
  - 呼出しの分割をやめる。
- `uv run --frozen ruff check`・`ruff format`・`mypy`（`src/mlops_factory/explain`、strict）：問題なし。

## 統合時の追加（2026-11-15、オーケストレータ）

- **C01-R1**：最初は`contracts/registry.py`が説明報告のmodelを即時にimportした。そのため、全DVC工程のimport集合が変わり、fraudのdeps照合が失敗した（U02のverify）。`registry.LAZY_MODELS`と`model_for`で、その版の文書を読む時だけimportする形に直した。回帰：`test_stage_deps_cover_every_imported_module_that_changes_values`（test_fraud.py）、`test_report_is_attached_without_changing_the_candidate`（test_explain.py）。

- `contracts/registry.py`に`explanation_report`（`ExplanationReport`）を登録し、JSON schemaを`contracts/schemas/v1/`へ書き出した（`factory schema export`）。これにより、`DocStore`が説明報告を読み戻せるようになった。
- `lineage/freeze.py`の`attach_evidence`に`ExplanationReport`の枝を加えた。添付の前に、候補が無傷であることを確かめる。
- 結果として、`attach_report`は報告をlineageの文書としても保存する（`lineage_doc=True`）。`test_report_is_attached_without_changing_the_candidate`を、文書が1件だけ増え、以後のすべての読込みで読み戻せることを確かめる形に変えた。
- 変更したcodeはC01（`contracts/registry.py`）とR02（`lineage/freeze.py`）のものである。両taskを再検証する。

## E02による変更（2026-11-16、[ADR-0044](0044-explanation-units-for-all-cases.md)）

E02（5ケースの説明単位）とそのレビュー対応で、E01のlibraryの規則を次のように変えた。詳細と検証はADR-0044にある。E01を再検証する。

- **検査の版`explanation-checks/3`**：健全性検査（model_randomization）の順位相関を、行ごとに有効な単位だけで計算する。
  - 置き換えてもrequestが変わらない単位（`units.inert_units`）は、どのPredictorでも寄与が0なので除く。
  - 有効な単位が2未満の行は、相関を定義しない。
- **検査の版`explanation-checks/4`（レビュー対応）**：削除検査を3値にした。上の表の「通らないとき：`fail`」を置き換える。
  - CI下限 > 0なら`pass`。
  - CI上限 < `DELETION_NO_GAIN`（0.05）なら`fail`。
  - それ以外（CIが0と0.05をまたぐ）は`inconclusive`。証拠不足を`unfaithful`と表示していたためである。
  - `threshold`は0.0のままである。報告のvalidatorは、報告が記録する検査の版の規則を当てる（`/1`〜`/3`は旧規則）。
  - E01の対照（200行の無作為・一様な寄与）は、引き続き`fail`・`unfaithful`になる（E01のテスト13件が通る）。
- `sample_check`：評価契約の`min_samples.subjects`・`time_blocks`も数える。
- `ScrambledPredictor`：候補の`predict`の前にrequestの写しを取り、hashはその写しから計算する。候補には別の写しを渡す。入力を書き換える候補が対照を操れないようにした。
- requestの複製：`copy.deepcopy`を`json_copy`に替えた。JSON値に対しては同じ結果になる。
- 任意の拡張：
  - `CaseContext`の任意field
  - `Game`の`anchor`・`keep_outputs`
  - `ExplanationReport.fallback`（fallbackの行数と、`warnings`の注記）
  - `LocalExplanation`の任意field
  - これらがない呼出しでは、E01の振る舞いは変わらない。ただし`fallback`が加わったので、報告のJSON schemaの再出力が要る。
