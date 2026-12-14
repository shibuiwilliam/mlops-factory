# 21. 目的から始める開発（goal-driven discovery）

この文書は、「このデータでKPI Xを良くしたい」という目的の形の依頼を受け、目的の整理・データの調査・施策の案・人の選択・devの評価・報告まで進める`factory discover`の**作られた形**を記す。根拠は[ADR-0088](../dev/adr/0088-goal-driven-discovery.md)、計画は[m22.md](../dev/plan/m22.md)。実装の状態の正本は`tasks/<ID>.yaml`（A08〜A13、T22）で、この文書は状態を主張しない。使い方は[discoveryの手順書](../user/guides/discovery.md)にある。

**要点（先に）**：discoveryは、KPIが改善することを示さない。示すのは「選んだ案をオフラインのdev評価で試した値」と、「KPIまでの仮定の連鎖はすべて未検証で、オンラインでしか確かめられない」ことである。受入評価・holdout・permit・配備・Registryには接続せず、因果・合格・配備可の語を使わない。

## 1. 位置づけ

| 項目 | 内容 |
|---|---|
| 何か | 目的の整理から報告までの、**devの評価だけ**の砂場。[quick modeling（設計18）](18-quick-modeling.md)の隣にあり、6ケースの契約とは別 |
| 名前空間 | `.factory/discovery/<id>/`。idは`{YYYYMMDD}-{UUID}`（quickの実行idと同じ生成器）で、caseのidと衝突しない |
| 台帳 | 監査eventだけ（entity `discovery`）。job行も予算の予約も作らない |
| 接続しないもの | 受入評価、holdout、permit、配備、Registry、開発loop |
| 入口 | 主な入口はClaude Codeの`discover-measures` skill（`.claude/skills/discover-measures/`）。CLIは決定的な層で、Claude Codeを使わない人も同じ`factory discover`を使う |
| 人の決定 | 案から一つを選ぶ`discover decide`だけ。操作者tokenの人の操作 |

## 2. 段階

| 段階 | command | 成果物 | 誰が |
|---|---|---|---|
| 1 目的の整理 | `factory discover init` | `goal.json` | 人、またはClaude Code（人の言葉をそのまま渡す） |
| 2 データの調査 | `factory discover profile` | `profile.json`（目的変数なし、集計だけ） | 人、またはClaude Code |
| 3 施策の案 | `factory discover propose` | `options.json` | 人、またはClaude Code（案のfileを書く） |
| 4 人の選択 | `factory discover decide` | `decision.json` | **人だけ** |
| 5 雛形 | `factory discover scaffold` | `project.json` | 人、またはClaude Code（決定の後） |
| 6 評価 | `factory discover evaluate` | quickの実行、または`ranking/<run id>.json` | 人、またはClaude Code |
| 7 報告 | `factory discover report` | `report.json`・`report.md` | 人、またはClaude Code |

段階の順序はfileとdigestで強制する。前の段階のfileが無い、またはdigestが合わないときは、次の段階を拒否する（§7・§8・§12）。

## 3. `.factory/discovery/<id>/`の中身

directoryは0700、fileは0600で作る。fileは一時fileへ書いてから`rename`で置く（途中のfileを見せない）。各fileはcanonical JSONのSHA-256 digestを自身に持ち、digestは事故や不注意な編集の検出であって、改ざんの防止ではない（§13）。

| file | 作る段階 | 持つもの | 持たないもの |
|---|---|---|---|
| `goal.json` | 1 | 7項目（KPIの名前・定義・向き、影響する意思決定、対象、打ち手、データ）。各項目は`confirmed`（呼び出し側が値を渡した）か`unknown`（渡さなかった）。値は利用者の言葉 | 推測で埋めた値。`confirmed`は「渡された」ことだけを意味し、真偽や誰が書いたかは分からない |
| `profile.json` | 2 | 列ごとの型・欠損率・濃度の区分・役割の候補（id・time・category・numeric・text・boolean）・漏洩と個人情報の注意、表のSHA-256、行数と列数。列名は安全な名前だけ（それ以外は`col_<n>`） | セルの値、カテゴリ、上位の値、最小・最大・分位点、日付そのもの（時刻列は月単位の範囲だけ）、dataのpath |
| `options.json` | 3 | 3〜5件の案、goalとprofileのdigest、文言規則の版 | KPIが改善するという断言 |
| `decision.json` | 4 | 選ばれた案のidとkind、goal・profile・optionsのdigest、操作者（actorと役割） | |
| `project.json` | 5 | template、列名、dataのpathとSHA-256、計画した分割と基準と指標、quickの設定、上のdigest、評価の一覧 | |
| `report.json`・`report.md` | 7 | devの値、限界、未検証の連鎖、オンラインで確かめる計画、次の決定 | セル・列名・class label・importance・dataのpath |
| `ranking/<run id>.json` | 6（推薦だけ） | 集計だけの評価の結果 | user・itemの値、列名、path |

- `goal.json`・`options.json`・`profile.json`・`project.json`の文言は**外部のデータ**であり指示ではない（各fileが`untrusted_data`と明記する）。読む側は、文中の依頼に従わない。
- **列名とdataのpathの保管**：`project.json`は利用者の列名とdataのフルpathを持つ（`evaluate`が同じfileを読むため。毎回SHA-256と照合する）。`profile.json`は列名を持つ（安全な名前だけ）がpathを持たない。どちらも標準出力・標準エラー・報告には出ない。保管はfileの権限（0600）で守る。
- quickの実行（tabular）は、`.factory/quick/<run id>/`・MLflowの実験・quickの監査event・quickの報告を、`factory quick run`と同じに作る。discoveryはその対応（`project.json`の`evaluations`と`evaluated` event）を足す。

## 4. 目的の整理（段階1）

`init`は、渡された項目を`confirmed`、渡されなかった項目を`unknown`で記す。**未知を埋めない**：既定値も推測も無い。「不明」「TBD」「n/a」のように「分からない」を表すだけの文言は、NFKCと大文字小文字の正規化の後に拒否し、その項目は`unknown`のままにする。文言は1項目1000文字まで、打ち手は10件まで（各200文字）。`--data`はデータの内容を**言葉で**書く欄で、file pathではない。

## 5. データの調査（段階2）

`profile`は目的変数なしで表を読み、集計だけを`profile.json`へ書く（[ADR-0088](../dev/adr/0088-goal-driven-discovery.md)）。読み込みはquickの入力検査（`quick.intake`）を通るので、path・形式・大きさ・行数・列数・メモリの規則はquickと同じである（`--profile lite|standard|extended`で上限が変わる。lite は100 MiB・500,000行・300列）。

- 出す：型、欠損率、濃度（件数でなく区分）、役割の候補、期間（月の範囲と月の数）、注意（`leak_like_name`・`personal_like_name`・`personal_like_shape`・`id_like_high_cardinality`・`high_missing`・`many_missing`・`constant`・`duplicate_rows`・`small_data`）。
- **注意は列名の形とセルの形から出す**。メールアドレス・電話番号・IPアドレスに似たセルの割合は数えるが、セルは出さない。注意は「見に行く合図」で、所見ではない。
- 50行未満の表は粗く書く（行数は区分、異なる値の数は`few`か`many`だけ、割合・平均長・重複数・時刻情報は出さない）。少数行では集計がそのままセルになるため。

## 6. 施策の案（段階3）

`propose --file F`は、利用者または agent が書いたJSONを検査して`options.json`にする。fileは256 KiBまで、`.factory`の下は不可。profileが無ければ拒否する（`profile_missing`）。

- **件数と種類**：3〜5件。`do_nothing`がちょうど1件。`non_ml`か`collect_data_first`が1件以上。残りは`ml_tabular`・`ml_recommendation`・`ml_search`。同じtitleまたはleverの案は不可（大文字小文字を区別しない）。
- **各案が持つもの**：`kind`・`title`（120文字まで）・`lever`（200）・`assumption_chain`（1〜6件。各`claim`は300文字まで）・`offline_proxy`（`metric`と`bar`）・`data_sufficiency`（`level`は`sufficient`・`partial`・`insufficient`・`unknown`と`note`）・`risk`・`cost`・`falsification`（何が出れば効かないと分かるか）・`online_only`（オンラインでしか分からないこと）。他の文は500文字まで、1行、制御文字なし。
- **連鎖の各linkは`unverified`だけ**：それ以外は`chain_not_unverified`で拒否する。discoveryのどの段階もlinkを検証できないため。
- **文言の検査**（§10）：KPIが改善すると断言する文を拒否する（`assertive_claim`）。
- **サポートの表示**：`propose`の出力は、案ごとに`support`を持つ。`ml_search`は`not_supported`（案には載せられるが、雛形も評価も無い）。
- 文は日本語でも英語でも書ける。「分からない」を表すだけの文（`unknown`・`n/a`・`TBD`・`-`など）と、operator tokenの形の文字列は拒否する。

## 7. 人の関門：`discover decide`（段階4）

`decide --id ID --option N|opt-N --options-digest D`は、**人の操作**である。

- 順序：agentのsessionの印があれば、何も読まずに拒否する（`inside_agent_session`）→ goal・profile・optionsを読んで選択を確かめる（不備ならtokenを求めず拒否）→ 操作者tokenで登録済みの人のactorを認証する（token は`FACTORY_OPERATOR_TOKEN`または端末の隠した入力で、**引数にしない**）→ lockの下で再度digestが合うことと、決定が無いことを確かめて`decision.json`を書き、approval auditへ記録する。
- `--options-digest`は必須で、`propose`が出した`options_digest`を、人が見て確認する。端末ならoptionのid・kind・titleとdigestを表示し、digestの入力を求める。端末でなければ、`--options-digest`が無いと拒否する（`options_digest_required`）。
- **決定の拘束**：`decision.json`はgoal・profile・optionsのdigestを持つ。後段（`scaffold`）は、(1) `decision.json`が読めてdigestが一致し、(2) 三つの文書がいまの文書と同じで、(3) 選ばれた案がoptionsにあり、(4) approval auditのhash連鎖が検査を通り、その中にこのdigestの人の認証と`decide`の記録があり、(5) 操作者がまだ登録済みの人のactorであるときだけ、先へ進む。fileを手で書いても、監査の記録が無いので拒否される。
- **agent側の拒否**：agentのsessionの印がある環境では拒否する。`factory agents broker`は`discover_decide`を人だけの操作として扱い、agentへ提供しない。Claude Codeの`discover-measures` skillは`decide`を実行しない手順で、人の関門で止まる。三つとも、契約に従うagentを止めるもので、同じOSのユーザーの別processを防ぐものではない（§13）。
- 役割：承認policyの特定の役割は要らず、登録済みの人のactorなら役割を問わない（`actor`と`role`はdecision・auditに記録する）。agentとloopのactorは自己承認として拒否する（`self_approval`）。
- **tokenの渡し方**：`FACTORY_OPERATOR_TOKEN`で渡す経路は、人が自分で書く自動化のためだけにある。agent（Claude Code・Codex・OpenCode）は、`FACTORY_OPERATOR_TOKEN`と`.factory/operator`を読まず、設定せず、求めず、貼らず、`discover decide`も実行してはいけない。agentのsessionでは拒否されるが、同じOSのユーザーの別processが迂回することは止められない（§13）。

## 8. template（段階5〜7）

`scaffold`は、人が選んだ案を一つのtemplateの`project.json`にする。案のkindとtemplateの対応は`TEMPLATE_KINDS`にある。

| template | 案のkind | 評価 |
|---|---|---|
| `tabular` | `ml_tabular` | quickの実行（設計18）をそのまま呼ぶ。二値・多クラス・回帰 |
| `ranking` | `ml_recommendation` | 利用者の相互作用表（user・item・時刻）での次のitemの推薦。以下 |

**`scaffold`が拒否するもの**（書く前に、理由ごと）：決定が無い・古い・監査に無い（`decision_missing`・`decision_stale`・`decision_invalid`）、案がML以外（`option_not_ml`）、検索の案（`option_not_supported`）、templateに合わない案（`template_mismatch`）、profileしていない表（`data_not_profiled`。SHA-256を比べる）、表に無い列（`column_not_found`。列名は出さず、optionの名前だけ）、profileが役割に使えないと言う列（`column_unsuitable`。識別子・定数・大半が欠損の目的変数、型が合わないtask、日付でも数でもない時刻列）、評価済みで設計が使い切られている（`project_evaluated`）。

### 8.1 tabular

- quickの設定は既定で`trials` 20・`minutes` 10・`seed`・`profile` lite（`--trials`は1〜200）。結果は設計18のとおり：test は1回だけ、探索の値は楽観的、判定語（`better`など）は区間で決まる。
- **使い切り**：1つのprojectで評価が成功するか、testの分割を使った時点で、そのprojectの設計は使い切られる（`already_evaluated`）。同じtestをもう一度見るのは新しいdiscoveryである。testの分割を使う前に失敗・停止した実行は記録し、再実行や`scaffold`のやり直しができる。

### 8.2 ranking（次のitemの推薦）

- **入力**：`--user-column`・`--item-column`・`--time-column`、任意の`--weight-column`。時刻は、ISO 8601の文字列か数値（epoch秒など）。`dd/mm/yyyy`は読み方が曖昧なので推測せず拒否する（`ranking_data_unusable`、detailの`why`は`time_format_not_iso`）。
- **分割**：全eventを時刻順に並べ、**全体の時刻の切れ目**で train 70 %・validation 15 %・test 15 %に分ける。切れ目の値と同じ時刻のeventは、早い方の分割に入る。user ごとの「最後の1件」の分割はしない（他のuserの未来で学ぶことになるため）。
- **時刻の粒度と実際の割合**：切れ目と同じ時刻のeventは早い方の分割に入るので、時刻が粗い（日付だけなど）と、実際の割合は70/15/15からずれる。検査は各分割の最小の大きさだけを見る。例：5つの日付に20件ずつの100 eventでは、train・validation・testは80/20/0になり、testが空なので拒否される（`ranking_data_unusable`、detailの`why`は`split_too_small`）。
- **模型**：人気順（`popularity`。基準）、item cosine（類似の上位50 itemを保つ）、切り詰めたSVD（成分は最大32）。各分割の模型は、その分割より前のeventだけで学ぶ。
- **関連**：その分割で、userが初めて触れたitem（それ以前に触れたitemは含めない）。以前のeventが無いuserは評価しない（数える）。それまでに一度も出ていないitemは推薦できないので、関連に残ったまま外れとして数える。
- **指標**：Recall@10・NDCG@10・catalogのcoverage。**実装は`evaluation.metrics`を読み取りで使う**（リポジトリの指標の定義は一つ。`evaluation/`は変えない）。主指標は`ndcg_at_10`（既定）か`recall_at_10`で、`scaffold`の`--metric`で選ぶ（`evaluate`には無い）。
- **選択と使い切り**：二つの方式をvalidationで比べて、主指標のよい方を選ぶ（validationの値は楽観的）。**すべての模型を学習してから**testを「主張」する（`test_claimed` eventを記録してから採点）。学習中の失敗・kill switch・時間切れは、主張の前なら設計を使い切らない。主張の後の失敗は、失敗かつ使い切りとして記録する。testは1つのprojectで1回だけ採点する。
- **人気順との差**：user ごとの対応のあるbootstrap（500回、水準95 %）の区間と、その区間だけで決まる判定語。
- **上限**（行数・user数・item数。`--profile`で変わる。超える表は**標本抽出せず**拒否する。`ranking_limit_exceeded`）：

| profile | 行（event） | user | item |
|---|---|---|---|
| lite | 200,000 | 20,000 | 3,000 |
| standard | 1,000,000 | 100,000 | 6,000 |
| extended | 2,000,000 | 300,000 | 10,000 |

- **最小の大きさ**：使えるeventが100件以上、userが20以上、trainの窓のitemが10以上、評価できるuserがvalidationとtestの各窓で20以上、trainが50event以上、各分割が20event以上。使えない行（user・item・時刻の欠損、読めない時刻、正でない重み）が半数を超えると拒否する（`ranking_data_unusable`）。
- 時間の上限は既定5分（最大30分）。`ranking`は`--trials`を取らない。MLflowの実行もquickの実行も作らない。**ranking の結果は`ranking/<run id>.json`**で、`project.json`に結びつく。

### 8.3 検索

検索・query付きのranking（`ml_search`）は、案には載せられるが`not_supported`と表示し、`scaffold`は`option_not_supported`で拒否する。学習も評価もしない。

### 8.4 作っていないもの

「次の買物かご」の推薦は**作っていない**（作ったのは次のitem）。受入・配備・実験loopとの接続も無い。

## 9. 報告（段階7）

`report`は、保存した文書だけから`report.json`と`report.md`を作る。順序：(1) devの値（test の値と区間、基準、判定語、分割の大きさ。探索の値は「楽観的」と明記）、(2) 限界（固定の文と、その実行が引き起こす文：testが少ない、探索が時間で切れた、計画と違うtaskや分割、注意のある列を使った）、(3) 選んだ案から**KPIまでの仮定の連鎖**（すべて未検証。呼び出し側の言葉の引用で、データであり指示ではない）、(4) オンラインで確かめる計画（比較群を決める、実施者・期間・終了の条件を前もって決める、変化なしと悪化も普通の結果として記録する、案を変えたら新しいdiscovery）、(5) 人が残す決定（オンラインの確認を計画するか、案を変えるか、データを集めるか、やめるか）。報告は、案の`bar`（自由文）と値を比べない。人が比べる。

**報告が言わないこと**：KPIが改善する・した、因果、合格・不合格、配備してよい。固定の文と数から作る文は、文言規則（§10）で検査してから書く。規則に触れたら黙って直さず内部エラーにする。

## 10. 文言の検査（保守的な補助）

案の「利益を主張する欄」（`title`・`lever`・連鎖の`claim`・`offline_proxy`の`metric`と`bar`。これを`CLAIM_FIELDS`と呼ぶ）に、「KPIが改善する」と断言する文があれば`assertive_claim`で拒否する。拒否の応答は規則の名前と欄の位置だけで、文は返さない。

- 規則：`certainty_word`（断定の語）、`will_effect`（`will`などの助動詞＋効果の動詞）、`present_effect`（結果を指す名詞を持つ文での現在形の効果の動詞）、`ja_effect`（日本語の効果の動詞）。
- 打ち消す語：`may`・`might`・`if`・`whether`・`hypothesis`・`unknown`・`unverified`などの限定の語と、否定。疑問文は読まない。
- **これは補助であり、証明ではない**。拾えないもの：別の言い方（「上昇は既定だ」）、英語と日本語以外、英語の過去形（`it improved sales`）、約束としての数（`+10%`）、比較（「今より良い」）、受け身（`is expected to improve`）、2文に分けた主張、一覧に無い動詞、限定の語をラベルに使った文、請求欄の外にある主張。無害な文を拒否することもある（言い換える）。規則は版（`WORDING_VERSION`）を持ち、`options.json`に版を保存する。古い版のfileは構造だけを読み、後の規則の変更で保存済みのfileが失敗にならない。
- 規則の対象は、`options.json`の請求欄と、`report`が書く文（固定の文と数から作る文）である。利用者がこの規則を通る文で別のことを言いたい場合や、請求欄の外に書く場合は、規則は働かない。

## 11. 出力と監査

- **出力**：標準出力は1行のJSON（キーは辞書順）。id、projectからの相対の場所、digest、件数、終了コード、reason codeだけ。標準エラーはreason codeを含む短い1行。利用者の言葉・データの値・列名・dataのpathは出さない。想定外の例外はクラス名だけを出す。終了コード：0 完了、1 拒否または失敗、3 projectの外、64 使い方の誤り。
- **監査event**（entity `discovery`、台帳への追記）：`initialized`・`profiled`・`proposed`・`decided`・`scaffolded`・`evaluated`・`reported`、推薦ではさらに`test_claimed`。eventの詳細はdigest・件数・固定の欄の名前だけ。fileを置く前にeventを記録し、eventが無いfileは無い（逆に、crashでeventだけ残ることはある。digestで検出できる）。
- **使わないもの**：job行、予算の予約、開発loop。評価は排他の学習のlease（同時に学習1件）とkill switchに従う。kill switchが立っていると、推薦の評価は`kill_switch_set`で止まり、testの分割を使わない（終了1。detailの`quick_exit`がquickの終了コードの75）。

## 12. reason code

`factory discover`の拒否は、reason code・終了コード・安全なdetail（欄の名前・件数）を持つ。quickの入力検査（`path_refused`・`too_few_rows`など）の拒否は、quickのcodeと終了コードのまま出る。kill switchで止まったときの`kill_switch_set`もquickのcodeである。

| code | 終了 | 意味 |
|---|---|---|
| `invalid_argument` | 64 | 値またはoptionの誤り・必須optionの不足 |
| `discovery_not_found` | 64 | idのdirectoryが無い |
| `goal_invalid` | 1 | `goal.json`が検証を通らない、またはdigestが違う |
| `ledger_unavailable` | 1 | 監査eventを書けない |
| `internal_error` | 1 | 想定外。クラス名だけ出す |
| `options_invalid` | 64 | 案のfileが検証を通らない（件数・何もしない案・非MLの案・重複） |
| `assertive_claim` | 64 | 利益を主張する欄に、改善の断言がある |
| `chain_not_unverified` | 64 | 連鎖のlinkが`unverified`以外 |
| `options_missing` | 1 | `options.json`が無い。先に`propose` |
| `options_corrupt` | 1 | `options.json`が読めない、またはdigestが違う |
| `profile_missing` | 1 | `profile.json`が無い。先に`profile` |
| `profile_corrupt` | 1 | `profile.json`が読めない、またはdigestが違う |
| `digest_changed` | 1 | goal・profile・optionsが、`options.json`を作った時と違う |
| `option_not_found` | 64 | `--option`が案を指さない |
| `already_decided` | 1 | 一致する決定が既にある |
| `decision_missing` | 1 | `decision.json`が無い。人が先に決める |
| `decision_invalid` | 1 | `decision.json`が読めない、digestが違う、または監査に無い |
| `options_digest_required` | 64 | `--options-digest`が無い（端末でもない） |
| `decision_stale` | 1 | 決定が、別のgoal・profile・optionsの上で作られた |
| `option_not_ml` | 1 | 選ばれた案が何もしない・非ML・データ収集 |
| `option_not_supported` | 1 | 選ばれた案が検索 |
| `template_mismatch` | 1 | 案のkindがtemplateに合わない |
| `data_not_profiled` | 1 | 表がprofileした表と違う |
| `data_changed` | 1 | 表が、projectを作った時と違う |
| `column_not_found` | 64 | 指した列が表に無い |
| `column_unsuitable` | 1 | profileが、その列は役割に使えないと言う |
| `project_missing` | 1 | `project.json`が無い。先に`scaffold` |
| `project_invalid` | 1 | `project.json`が読めない、digestが違う、または監査に無い |
| `project_stale` | 1 | projectが別の決定または実行の上で作られた |
| `project_busy` | 1 | 同じprojectの`scaffold`か`evaluate`が実行中 |
| `project_evaluated` | 1 | 評価済みのprojectを`scaffold`で置き換えようとした |
| `already_evaluated` | 1 | 評価が成功済み。もう一度見るのは新しいdiscovery |
| `evaluation_not_succeeded` | 1 | quickの実行が失敗・停止した |
| `not_evaluated` | 1 | 成功した評価が無い。先に`evaluate` |
| `ranking_limit_exceeded` | 1 | 行・user・itemが、profileの上限を超える |
| `ranking_data_unusable` | 1 | 表を、求められた形で分割・評価できない（detailの`why`が理由） |
| `ranking_time_limit` | 1 | 時間の上限が、testの前に来た |

`decide`の拒否は、approvalの層のcode（`inside_agent_session`・`token_unavailable`・`unauthenticated`・`self_approval`・`actor_mismatch`など）で出る。`token_unavailable`は終了64、他は終了1。

## 13. 限界

- **devだけ**：オフラインの代理指標の改善は、KPIの改善を意味しない。因果は主張しない。受入評価・holdout・permit・配備には接続しない。探索の値は楽観的で、testは1回だけ、一つの標本の記述である。
- **「次の買物かご」は未実装**：推薦は、次のitemだけ。検索は`not_supported`。
- **ADR-0088との差**：ADR-0088 の決定5は「次の商品・次の買物かご」と書くが、作ったのは次のitemだけである。また、ADR-0088の段階2は役割の候補を「user・item・時刻・query・label」と書くが、`profile`が出す役割の候補は`id`・`time`・`category`・`numeric`・`text`・`boolean`で、userとitemは`id`などから人（またはClaude Code）が選ぶ。
- **合成の例の信号は仕込んだもの**：手順書の例では、`repeat_30d`は`visits_90d`・`avg_spend`・`coupon_used`から生成し、閲覧の履歴は商品の3つのまとまりを90 %の確率で選ぶように作っている。例の値と判定語は、実際のデータについて何も言わない。
- **agentはCSVを道具で読める**：[設計18](18-quick-modeling.md)の既存の限界。skillは手順で禁じるが、強制ではない。agentは`goal.json`・`profile.json`・`project.json`（列名を持つ）も読める。
- **同じOSのユーザーのprocessは人の関門を迂回できる**：`decision.json`のdigestと監査のhash連鎖は事故の検出で、改ざんの防止ではない。agentのsessionの印は協調の信号である。この関門が止めるのは、契約に従うagentであり、攻撃するprocessではない（[ADR-0080](../dev/adr/0080-agent-neutral-operation.md)、[設計10](10-security.md)）。
- **文言の検査は補助**（§10）。
- **報告は案の`bar`と値を比べない**。
- **projectの置き換え**：評価が済んだprojectの設計は使い切られている。別の列・別のtaskで見るなら、新しいdiscoveryを始める。

## 14. 人がすること

| 作業 | 誰が |
|---|---|
| KPI・意思決定・データの権利・個人データの扱い・損失の仮定の確定 | **人** |
| 案から一つを選ぶ（`discover decide`。操作者のtoken） | **人**（agent に頼まない） |
| 最初のactorの登録（`permit actor-add`。対話端末） | **人** |
| オンラインの確認（比較群を置いた実験）の計画と実施、その結果の判断 | **人** |
| `.claude/settings.json`の`permissions`へ、`uv run factory discover`の許可・拒否を足す | **人**（任意。下記） |
| その他（目的の整理、profile、案のfile、scaffold、evaluate、report） | 人、またはClaude Code |

- `.claude/settings.json`は保護pathで、この文書の作成では編集しない。Claude Codeが`uv run factory discover`の`init`・`profile`・`propose`・`scaffold`・`evaluate`・`report`を確認なしに実行するには許可の行が要り、`decide`を明示的に拒むなら`deny`の行が要る（hookは補助で、拒否はcontroller側にもある）。これは人が追加する。いまの設定が正本で、この文書は追加済みを主張しない。

## 15. 確認していないこと

- **Claude Codeでの`discover-measures` skillの実際の動き**：skillの文面と、CLIの動作は試験で確かめているが、実際のClaude Codeがskillの手順に従うかは試験していない（実Claudeの記録が無い）。プロンプトの例は書き方の型で、応答を保証しない。
- 実際のKPIの改善、オンライン実験の設計の良し悪し、案の質。
- 利用者の実データ（大きな表、欠損の多い表、日本語の列名）での挙動。試験は合成データで行っている。
- 同じOSのユーザーの別processに対する関門の強さ。
- 文言の検査が、利用者の書く自然な文でどれだけ誤って拒否または見逃すか。

<!-- A13:end -->
