# ADR-0054: 人手レビューのqueue（不確実・高リスク・無作為監査）、レビュー画面、監査、label dataset

- 状態：採用（2026-11-16、F02。2026-11-17に主セッションがF02のverify（終了0）とdoneを行った。証拠は[tasks/evidence/F02.json](../../../tasks/evidence/F02.json)）
- 実装：`src/mlops_factory/labeling/`
  - `store.py`：queue（依頼、frame、item、種別ごとの選択、判断の版）と`interfaces.labeling.ReviewQueue`の実装（`open_queue`）
  - `inputs.py`：レビュー担当者に見せてよい入力（結び付けた行の再構築と鍵付きdigestの照合、保持期間）
  - `signals.py`：ケースごとの不確実性・リスクの規則、モデル自身のラベル、itemの指標、formのラベルの解釈
  - `desk.py`：認証したレビュー担当者の操作（表示、判断、export）。F01への書込みは公開の受付だけ
  - `estimates.py`：無作為監査の標本だけからの母集団の推定（逆確率重み）
  - `export.py`：content-addressedなlabel dataset
  - `audit.py`：ハッシュ連鎖の監査。`pages.py`：画面のHTML。`cli.py`：`factory review ...`（`review_app`）
  - `testkit.py`：検査用のworld、行を結び付けた推論、模擬の操作者（HTMLのformを解析して送るtest client）
  - `src/mlops_factory/control/migrations/0012_review_queue.sql`
  - `src/mlops_factory/approval/app.py`：レビュー画面のroute（既存のrouteは変えていない）
- 検査：`tests/integration/test_labeling.py`（F02-S1・S2（6ケース）・S3・S6）、`tests/security/test_labeling_access.py`（F02-S4）、`tests/scenarios/test_x14_review_bias.py`（F02-S5、X14のF02部分）
- 手順書：[docs/user/runbooks/human-review.md](../../user/runbooks/human-review.md)
- 前提：ADR-0050（F01：feedback ledger、推論ID、入力行の結び付け、訂正は新しい版）、ADR-0027（G03：token、role、Host・Origin・CSRF、監査の連鎖）、ADR-0048（M4の規則、L02とF02の境界、人の操作の代替）、ADR-0047（鍵付きdigest）、docs/design/09-feedback-human.md、docs/design/10-security.md
- 変更していないもの：F01の`feedback/`、`interfaces/**`（主セッションが2026-11-17に`open_review_queue(paths, *, clock=None)`を追加した）、`contracts/**`、`cli/main.py`、`tests/scenarios/catalog.yaml`。新しい文書型はlineage storeに置かない（`LAZY_MODELS`の登録は不要）
- **人による実際の画面操作は行っていない。** 自動検査の操作者は、実際のformとtokenでHTTPのappを操作する模擬の操作者（test client）である。人が6ケースを処理する手順はrunbookにあり、その実施は人の判断として残っている。

## 背景

09-feedback-humanは、人手レビューで不確実な標本と母集団を代表する無作為監査標本を分け、抽出確率・判断理由・保留・訂正履歴を残すこと、モデルの予測をそのまま正解にしないことを求める。10-securityは、生のSMS・画像・顧客履歴をプロンプト・ツール出力・記録へ出さないこと、管理APIに認証・Origin検査・CSRF対策を置くことを求める。

F01は、推論ごとのラベルの版（訂正は新しい版、1推論1本の鎖）と、再生のtrain・devの行への入力の結び付け（鍵付きdigestで照合）を持つ。オンライン推論の入力は鍵付きdigestだけで、本文を保存しない。L02はレビューを`ReviewQueue.request`で依頼し、件数と理由だけを受け取る（ADR-0048）。

## 決定

### queueの種別と抽出（`store.py`、`models.QueueDesign`、`signals.py`）

- 1つの推論に1つのitemを置く。itemは種別ごとの選択（`review_selections`）を持つ。選択は、種別、依頼、抽出確率、設計（`poisson`・`deterministic`）、理由、drawからなる。
  - 同じ推論が不確実と監査の両方に入っても、ラベルは1回で済み、監査の選択は確率標本のまま残る。
- 依頼の候補はすべて`review_frame`に残す。各候補には、結果（`enqueued`または除外理由）、詳細、包含確率、draw、順位の値を記録する。除外理由は次のとおり。
  - `unknown_prediction`・`other_case`・`prediction_not_ok`：推論がない、別のケース、`ok`でない
  - `already_labelled`・`already_rejected`（選択種別だけ）：F01の鎖が完結している、itemがラベル済み、またはitemが棄却済み
  - `already_queued`：同じ種別で登録済み
  - `already_sampled`：別の監査frameに入ったことがある
  - `input_not_referenceable`：入力を参照できない（詳細の例：`not_bound`・`retention_expired`・`split_changed`・`digest_mismatch`）
  - `no_signal`・`not_selected`
- `random_audit`はPoisson抽出である。
  - 依頼の適格な候補（frame、N件）の各件を、確率`min(1, audit_target/N)`で独立に含める。
  - drawは、SHA-256(nonce, 依頼ID, 推論ID)の先頭8 byteから作る一様値である。nonceは依頼を最初に記録するときにserverが引く秘密の乱数（`secrets.token_hex(16)`）で、依頼の行と監査entryに残す。
    - そのため、drawは記録から再現できるが、依頼の前には分からない。依頼のkeyを選び直して標本を操ることはできない。
    - 同じ依頼の再送は、保存した標本を返す。検査は、nonceを固定する`nonce_source`を渡して再現できる。
  - 1つの推論は高々1つの監査frameに属する（`already_sampled`）。そのため包含確率が1つに決まる。
  - 監査のframeは、ラベルにもレビューの結果にもよらない。除くのは同じ種別の重複と、別の監査frameに入った推論だけである。
    - 不確実・高リスクのitemの推論も、既にレビューでラベルが付いた・棄却された推論も、frameに入る。除くと、最も難しい推論が母集団から抜け、精度を高く見積もる（X14の罠）。
    - 抽出された推論が既にレビューで解決済みなら、そのラベルを使う（itemに監査の選択を足す）。棄却済みなら無応答になる。
- `uncertainty`：frameのうち、ケースのmarginが小さいものから`uncertainty_fraction`（最低1件）を選ぶ。抽出確率は1で、選択標本である。
  - margin：anomaly・fraud・nlpは`|score − threshold|`、visionは上位2クラスの確率差、forecastはfallbackのとき0、recommendationはfallbackのとき0（それ以外はscoreの相対幅）。
- `high_risk`：ケースのリスク規則で選ぶ。確率は1である。
  - anomaly・fraudは`review_recommended`、nlpはspam（本文が振り分けられる）、visionはtop-1確率がしきい値未満、recommendationはfallbackの一般的な一覧。
  - forecastは、依頼の中で予測需要が上位`high_risk_fraction`のもの。
- 設計の既定値（`review-design/1`：audit_target 20、uncertainty_fraction 0.2、high_risk_fraction 0.1、vision_confidence 0.5、推定の最小件数10・最小応答率0.8）は本実装の固定値で、利用者の決定ではない。依頼ごとに設計とそのdigestを記録する。
- 設計の既定値には、推定で除外できるframeの割合の上限`max_excluded_share` 0.1も含む。
- 依頼の冪等：同じkey・同じ内容（keyがなければ同じ内容）なら、保存した結果を`replayed=True`で返す。同じkeyで内容が違えば`ReviewRequestRefused`になる。不正な依頼は何も記録しない（監査の拒否entryだけ）。
  - 不正な依頼：未知のケース・種別、空の集合、正準形でない推論ID、自由文の理由、上限超。
- `open_queue(paths, *, clock=None, design=None)`が`ReviewQueue`を実装する。入力の保持期間と依頼の時刻は、この時計で判定する。仮想時計の再生では、L02が`open_review_queue(paths, clock=...)`で時計を渡す。

### 参照可能な入力（`inputs.py`）

- 次の5条件をすべて満たす入力だけを表示する。
  1. F01の結び付けがある（train・devの行）。
  2. そのsplit manifestが現行と同じ。
  3. 行を分割fileから読み直せる。再生（`feedback.sources`）と同じ要求を、1行ずつ組み立てられる。
  4. その要求の鍵付きdigestが、推論の入力digestと一致する。見せるものはモデルが受けた入力そのものである。
  5. 推論が入力の保持期間（データ契約の`retention_days`、F01の規則）内にある。
- 依頼の時点（frameに入れる前）と、表示・判断の時点の両方で、この条件を確かめる。
- 組み立てた表のcacheは、元のfileの同一性（path・inode・大きさ・更新時刻）とsplit manifestのfileで検証する。長く動く画面のdeskでも、消えたfile・置き換わったfileから入力を出さない（`source_missing`・`digest_mismatch`）。
- 条件を満たさない入力は「保持されていない／検証できない／保持期間を過ぎた、この入力からはラベルを付けられない」と表示し、再構成しない。
  - オンライン推論の入力は鍵付きdigestだけである。batchは入力fileを保持しない。行が変わった場合も欠けた場合も同じ扱いになる。
- 受入holdout（`.factory/operator/`の受入）は読まない。読むのは分割fileと、鍵（operatorの鍵の持ち手、F01と同じ）だけである。

### レビュー担当者の操作（`desk.py`、`pages.py`、`approval/app.py`）

- route：
  - `GET /labeling`：件数と待ちのitemのIDだけ。tokenは不要。
  - `POST /labeling/next`・`POST /labeling/item`：formの`token`欄、またはBearer。
  - `GET /labeling/items/{id}`：Bearer。
  - `POST /labeling/items/{id}/decision`：formまたはJSON。
  - `GET /labeling/estimates/{case}`：集計値だけ。品質を読む人のrole（reviewer・各owner・model_operator）のBearer tokenが要る（agent・serviceは403）。
- 認証と認可は次の順で行う。
  1. tokenで1人のactorを特定する。いなければ401で、client側の識別子は残さない。
  2. policyの`review`のroleを確かめる。reviewerだけで、agent・service・他のroleは403になる。itemを照会する前に拒否する。
  3. `policy.decide(review)`で、ケースの契約とkill switchを再検査する。
- Host・Origin・`Sec-Fetch-Site`・body上限・`no-store`などは、G03のmiddlewareをそのまま使う。
  - `/labeling`配下のCSPは`default-src 'none'; img-src data:; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'`である。scriptと外部資源はない。
  - formの未知のfieldは数だけを示して422にし、名前と値は返さない。
- itemの表示は`item_presented`として監査に残す。残すのは位置・入力digest・入力の状態・revisionで、入力そのものは残さない。
- 画面の構成：
  - 「Why this item」に種別・抽出確率・理由を出す。
  - 「AI prediction（the model output, not a label）」にモデルの出力を出す。
  - その下の「Human judgement」に判断のformを置く。formは予測値で埋めない。
  - 既存のラベルの値は表示しない（二重レビューはblind）。
- 判断の種類：
  - `label`：open・heldのitemで、推論にどの出典のラベルの版もないときだけ。既に版があれば409 `already_labelled`で、blindなラベルが他の出典（`original`など）や以前のレビューのラベルを黙って訂正することはない。
  - `hold`：閉じた理由で。itemは待ちのまま残る。
  - `reject`：閉じた理由で。ラベルは書かない。
  - `second_review`：現在のラベルを書いていない人が行う（ラベル済みのitem、または他の出典のラベルを持つopen・heldのitem）。一致で`confirmed`、不一致で`disputed`（待ち）。
  - `correct`：理由が要る。
    - `mislabel`：新しい版を作る。
    - `adjudication`：`disputed`のitemだけ。ラベルの著者と、異を唱えた二人目のどちらでもないreviewerだけが行える（409 `party_to_dispute`）。同じ値なら`confirmed`、違う値なら新しい版。記録（監査entry）に裁定者と当事者（`parties`）を残し、label datasetに`adjudicated_by`を出す。
- 「next」（`POST /labeling/next`）は、openとdisputedのitemを古い順に開き、heldは飛ばす（一覧から開く）。
- 判断の安全性：
  - revisionのcompare-and-setで、遅れた判断は409 `stale_revision`になる。
  - `decision_key`で冪等にする。同じ内容なら保存した結果、違う内容なら409。
  - itemごとのfile lockで、プロセスをまたいだ同時の判断を直列化する。
  - ラベルは、そのitemの入力を表示されたreviewerからだけ受ける（`not_presented`・`input_not_shown`）。
- ラベルはF01の公開の受付`FeedbackIntake.submit`へ出す。
  - source `review`、reviewerとrole、`rv-<item>-r<revision>-<decision_keyのSHA-256の先頭10桁>`を付け、推論のラベル列の次の版にする。
  - F01の拒否はそのまま409などとして返す。
- 判断は再開できる（`review_intents`）。
  1. itemのlockの下で、判断の意図を先に記録する。意図には、状態、ラベル、F01へ送る内容そのもの（feedback id、固定した観測時刻、版、`corrects`）を入れる。
  2. 次に、その内容をF01へ送る。
  3. 最後に、判断と監査entryを1つのtransactionで記録する。
  - 同じ`decision_key`の再送は、記録した内容をそのまま再送する。F01は書込み済みなら同じ版を返す。そのうえで判断を記録する。
  - itemへのどの判断も、まずそのitemの未完了の意図を照合する。F01に版がある意図は、判断として完成させる（監査に`recovered: true`）。版のない意図は放棄されたものとして扱う。そのため、F01の書込みと判断の記録の間で落ちても、F01の版だけが残ることはない。
  - 別のitemで使った`decision_key`は、何かを書く前に409 `decision_key_reused`になる。
- 判断の記録（`review_decisions`）は、AIの予測（出力digest、`ai_agrees`）と人の判断（ラベル、そのdigest、F01の版とevent digest）を別の列に持つ。

### 推定（`estimates.py`）

- 母集団は、ケースの`random_audit`の依頼のframeの和である。
  - つまり、依頼の時点で入力を参照でき、ラベルがなかった`ok`な推論。
- 解決済み（`labelled`・`confirmed`）の監査itemから、itemの指標を計算する。
  - 指標：anomaly・fraud・nlpは判断の一致、visionは正解、forecastは絶対誤差、recommendationはbasketのrecall。
  - ラベルは、推論の現在の版（F01）である。
- 推定量：
  - 点推定はHajek推定量`Σwy/Σw`。重みは`w = 1/π`に、frame（監査の依頼）ごとの無応答の補正を掛けたもの：`(frameの抽出分のΣ1/π)/(frameの解決分のΣ1/π)`。frameの中で解決済みの項目が、同じframeの未解決の項目を代表する。
  - 解決済みの項目が1件もないframe（抽出なし、または抽出がすべて未解決）は、代表するものがないので除外する。
    - 推定は、残りのframeだけを対象にする。対象（`coverage.covered`：frame数・推論数）と除外（`coverage.excluded`：frame数・推論数・割合・依頼ID）を出し、`covers`に「除外したframeは対象外」と明記する。
    - 除外の割合が`max_excluded_share`（既定0.1）を超えたときだけ`inconclusive`にする。
    - そのため、終わった（棄却された）小さな依頼1つで、推定が恒久に止まることはない。
  - 線形化分散`Σ(w²−w)(y−est)²/(Σw)²`を報告する。
  - 割合の95%区間は、Kishの有効標本数`(Σw)²/Σw²`でのWilson区間である。Wald区間は、標本が全件一致すると幅0に潰れるからである。絶対誤差の区間は、線形化分散の正規区間である。
- 解決済みが10件未満、または応答率が0.8未満なら`inconclusive`で、値を出さない。未解決（open・held・disputed・rejected）は無応答であり、frameの中でランダムに欠けたと仮定する（上の補正は、この仮定どおりに計算する）。
- `uncertainty`・`high_risk`のitemが母集団の推定に入るのは、自分の監査の選択を通してだけである。種別ごとの単純平均は、`representative: false`の記述として別に出す。解決済みが10件未満なら平均を出さない（`withheld`）。少数の項目の平均は個々の判断を明かすからである。
- ケースのラベル規則がなければ409 `rule_unavailable`（以前は500）。

### 監査とexport（`audit.py`、`export.py`）

- 監査（`review_audit`）はハッシュ連鎖である。
  - entryの種類：`request_received`・`request_replayed`・`request_refused`・`item_presented`・`decision`・`decision_replayed`・`decision_refused`・`access_refused`・`export`。
  - 依頼・判断・exportの行は、同じtransactionで書いたentryのhashを持つ。
  - `verify()`は、連鎖の切断・内容の不一致・行のentryの欠落を見つける。
  - entryに入力・ラベルの値・tokenは書かない。
- label dataset：`.factory/data/review/<case>/<sha256>.parquet`（zstd、一度だけ書き、読取り専用、item ID順）。
  - 列：入力の位置（split・row id・split manifest）と鍵付きdigest、種別と監査の包含確率、AIの出力digestとモデル自身のラベル、人のラベル（F01の現在の版）と出典・feedback id・版・event digest、担当者、二重レビュー、状態。
  - 入力は書かない。
  - exportできるのはreviewerかdata_ownerで、kill switchが有効な間はできない。行（digestごとに1回）と監査entry（同じbytesの再exportを含め毎回）には、digest・path・件数だけを残す。

### migration 0012

`review_audit`・`review_requests`（`nonce`を含む）・`review_frame`・`review_items`・`review_selections`・`review_intents`・`review_decisions`・`review_exports`。どの表もUPDATE・DELETEと、既存のkeyに当たるINSERT（`INSERT OR REPLACE`を含む）をtriggerで拒否する（F01のレビューの教訓）。0012はまだ一時的な検査DBにしか適用されていない（projectの台帳は0006）。

### CLI（`cli.py`、`cli/main.py`への統合は主セッション）

`factory review request|status|estimate|export|verify`（`estimate`と`export`はtokenが要る）。itemの表示と判断は画面だけで行う。CLIは入力もラベルも出さない。export・判断のtokenは`FACTORY_OPERATOR_TOKEN`か伏せた入力から読み、argvからは読まない。終了コード：0、1（拒否、監査の破損）、3（project境界）、64（使い方）。

## 代替案

- **種別ごとに別のitem**：同じ推論に2回ラベルを付けることになり、F01の1推論1本の鎖と衝突する。1 item・複数の選択にした。
- **監査frameから他の種別のitemを除く**：不確実な推論が監査から抜け、推定が偏る（X14の罠）。同じ種別だけを除いた。
- **選択標本の精度をそのまま報告する、または選択標本も重み付けに使う**：不確実・高リスクの選択はπ=0の推論を持ち、母集団へ一般化できない。監査標本だけを重み付けした。
- **Wald区間**：小さな標本が全件一致すると区間が幅0になる。開発中に、真値がWald区間の外になる例が実際に出た（下の「検証」）。Wilson区間を有効標本数で使った。
- **cookieのsessionで画面を開く**：CSRFの対象が増える。G03と同じく、操作ごとにtokenをformへ入れる。
- **既存のラベルを画面に出す**：二重レビューが独立でなくなる（anchoring）。値は出さず、版の数と出典だけを示す。
- **予測値をラベルの欄の初期値にする**：AIの予測と人の判断が混ざる。初期値は入れない。

## 限界

- **人の操作**：自動検査は模擬の操作者（test client）である。人が画面で処理したことは確かめていない。runbookの「実施の記録」は空である。
- **参照可能な入力**：参照できるのは再生の行（F01の結び付け）だけである。
  - オンライン推論の入力payloadの保存（7日）は未実装で、その推論はレビューに入らない。
  - fraud・forecast・recommendationの要求は、devの期間の行だけを組み立てられる（F01の再生と同じ）。
- **時計**：保持期間は、queueの時計（既定は実時計）で判定する。仮想時計の古い推論を実時計で開くと`input_not_referenceable`（`retention_expired`）になる。
- **F01とF02の書込み**：F01への書込みとF02の判断の記録は別のtransactionである。意図の記録と照合で再開・完成できる（上記）。
  - 意図を記録した後、F01へ書く前に落ちた判断は、放棄されたものとして残る（何も書かれていない）。同じ`decision_key`で再送すれば完了し、別の判断が先に進めば`stale_revision`で終わる。
  - 照合は、そのitemへの次の判断のときに行う。誰も触らないitemの未完了の意図は、画面の状態（open）とF01の版がずれたまま残る。itemの表示では照合しない。
- **推定**：無応答をランダムな欠落と仮定する。応答率の下限（0.8）は、その偏りを抑えるだけである。
  - 母集団は、依頼が名指した推論のうち入力を参照できたものの和である。
    - どの推論をframeに入れるかは依頼者が決める。1件だけの依頼はπ=1になり、その推論は必ず抽出される。
    - drawは予測できないが、frameは依頼者が決める。frameの構成の偏りは推定に残るので、frameの大きさ・依頼の数・除外したframeを推定に出す。
  - 除外したframeの推論は推定の対象外である。上限（0.1）以下でも、その分の偏りはあり得る。
  - 規則と既定値は固定値で、利用者の決定ではない。検査のデータは合成のfixtureで、性能の証拠ではない。
- **選択の規則**：不確実性・リスクの規則は出力だけによる経験則である（forecastは出力に不確実性がなく、fallbackのときだけ不確実とする）。
- **`native` profile**：同じUIDの主体（agentを含む）は、DBやtoken表を直接書ける（10-security）。監査はWORMではなく、表示の監査は人が読んだことの証明ではない。
- **GET `/labeling`**：tokenなしで件数とitem IDを返す。入力とラベルは出さないが、loopbackに届く同じユーザーのプロセスは読める。推定はtokenが要る。
- **認証のない拒否の監査**：tokenのない（未知の）要求は数を数え、`access_refused`を1分に高々1件（件数つき）と、deskを閉じるときに1件だけ書く。
  - 監査の連鎖は要求ごとには増えない。
  - その代わり、拒否の正確な時刻は窓の単位でしか残らない。
  - 閉じる前にプロセスが落ちれば、最後の窓の件数は失われる。
  - roleで拒否した要求（token持ち）は、これまでどおり1件ずつ記録する。
- **nonce**：nonceは依頼の行に残る。依頼の後なら、同じUIDの主体は読める（再現のため）。依頼の前に予測できないことだけを保証する。

## 検証

`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_labeling.py tests/security/test_labeling_access.py tests/scenarios/test_x14_review_bias.py`（22件：受入シナリオ12件とレビュー修正の回帰10件）。結果は末尾の「検証の記録」。

- **F02-S1** `test_queues_are_separate_and_items_carry_their_selection`（anomaly、40件）
  - 同じ候補への3種別の依頼が、それぞれの件数と除外理由を返す。除外理由は、結び付けのない2件が`input_not_referenceable`、未知の1件が`unknown_prediction`。
  - 不確実は、検査側で出力から計算したmarginの小さい8件と一致する。高リスクは`review_recommended`の推論と一致する。監査は、π=min(1, 20/40)で、記録したnonceから検査側で計算したSHA-256のdrawと一致し、draw<πのものだけが入る。
  - 2種別に入る推論は、1 item・2選択になる。
  - 2回目の不確実の依頼は、残りから選ぶ。2回目の監査は`already_queued`・`already_sampled`だけになる。
  - 画面の件数が種別ごとに分かれる。
- **F02-S2** `test_operator_processes_one_item_per_case_through_the_page[<case>]`（6ケース）
  - 模擬の操作者が、`/labeling`のformで次のitemを開き、入力（escapeされた本文、`data:`の画像、読み値・履歴）を確かめ、ラベルのformに入力して送る（201）。
  - 時間軸のないケースはtrainの行も依頼に入る。そのため、行の再構築と鍵付きdigestの一致は、6ケースのdevと、anomaly・vision・nlpのtrainで確かめた。
  - F01の版：source `review`、reviewer `rev1`・role reviewer、経路`api`、ラベルは操作者の判断と一致する。判断の記録は、AIの出力digestと人のラベルdigestを別に持ち、`ai_agrees`はモデル自身のラベルと一致する。
- **F02-S3** `test_double_review_conflicts_holds_and_corrections`
  - 同じrevisionを見た2人の後の方は`stale_revision`で、F01の版は1つ。同じ`decision_key`の再送は同じ結果、内容違いは409。
  - 保留は待ちに数えられ、そこからラベルを付けられる。自由文の理由は422。
  - 二重レビュー：本人は`same_reviewer`、一致は`confirmed`（版は増えない）。不一致は`disputed`で、第三者の裁定が版2になる。
  - 誤ラベルの訂正は版2で、版1を名指し、版1のevent digestは変わらない。同じ値の訂正は`no_change`。
  - 棄却はラベルを書かず、以後の判断は`action_not_allowed`。開いていないitemは`not_presented`。
  - export：解決済み4件の行。ラベルはF01の現在の版とdigestで一致し、入力の列はなく、読取り専用。agentは403、同じ状態の再exportは同じdigest。監査の連鎖は無傷で、判断の表はUPDATE・DELETEを拒否する。
- **F02-S4** `tests/security/test_labeling_access.py`（nlp、vision）
  - 次の要求は拒否され、入力を含まず、表示の監査も増えない：token無し・未知・Basicは401（`WWW-Authenticate: Bearer`）、agent・service・model_operator・data_ownerは403、cross-originとcross-siteは403、偽のHostは400。
  - reviewerの応答は200で、入力を含み、`no-store`、レビューのCSP、`DENY`、`nosniff`。scriptもhttp(s)のURLも含まない。
  - 判断：別サイトからの送信は403。SMS風のmarkerを値・field名・理由・JSONのラベルに入れると422で、応答にmarkerは出ない。64 KiB超は413、重複fieldは400で、何も記録しない。
  - kill switchで403。
  - 全応答・全表・log・exportに本文もtokenもなく、exportの列は位置とdigestだけ。画像はreviewerにだけ`data:`で出て、台帳には残らない。
- **F02-S5（X14）** `test_audit_sample_alone_estimates_population_quality`（anomalyのtrain＋dev 480件）
  - 先に選択標本（高リスク・不確実）にラベルを付ける。この間、推定は`inconclusive`で値なし。高リスクの単純平均は検査側の値と一致し、`representative: false`。
  - その後で、監査をflaggedの小さなframe（π=0.8）と残りの大きなframe（π≈0.088）に分けて依頼する。
    - frameは、レビュー済みの推論も含めて全件（除外は`not_selected`だけ）。抽出されたレビュー済みの推論は、そのラベルを再利用する。
    - 大きなframeの抽出件数は二項分布の4σ以内。同じ依頼の再送は`replayed`。
    - nonceは検査で固定する（再現のため）。
  - 監査にもラベルを付けた後：
    - 推定は検査側で計算したHajek推定と一致し、母集団（480件、frameの大きさとも一致）の真の一致率が95%区間に入る。
    - 推定は、監査の単純平均より真値に近い。
    - 高リスクの単純平均は、区間の半幅より真値から離れている。
- **F02-S6** `test_review_requests_from_the_operations_loop`
  - `open_review_queue(paths, clock=...)`の依頼は、参照できる6件だけを指定の種別に入れる。結び付けなし2件・保持期間超え2件が`input_not_referenceable`、未知1件が`unknown_prediction`。結果は依頼ID・件数・replayedだけで、入力もラベルも含まない。
  - 再送は同じ結果。同じkeyで内容が違う依頼と、不正な依頼5種は拒否され、依頼の表は増えない。
  - frameの詳細は`not_bound`・`retention_expired`。仮想時計で開くと、保持期間内として入る。ラベル済みの推論は`already_labelled`。
  - CLI（`request`・`status`・`estimate`・`verify`・`export`）が動く。tokenのない`estimate`とagentの`export`は終了コード0以外になり、出力にtokenはない。
- **レビュー修正の回帰**（`tests/integration/test_labeling.py`。下の「レビュー修正」の表）
- **既存の動作**：`tests/integration/test_approval.py`、`tests/integration/test_explain_display.py`、`tests/integration/test_feedback.py`が通る（末尾の記録）。

### 検証の記録（2026-11-17、実装者の実行。`verify`ではない）

- F02の3 file：`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_labeling.py tests/security/test_labeling_access.py tests/scenarios/test_x14_review_bias.py` → 22 passed、終了0、18.5秒（学習済みfixtureのsession内の作成を含む。再レビュー修正の後の実行）。
- 既存の3 file（approval/app.pyを変えたため）：`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_approval.py tests/integration/test_explain_display.py tests/integration/test_feedback.py` → 34 passed、終了0、72.2秒。
  - 直前の1回は33 passed・1 failedだった。失敗は`test_explain_display.py`の1件で、原因は`MigrationError: migration 0013_ab_online.sql changed after it was applied`。
  - 並行して作業中のS09が自分のmigration 0013を変えた時刻と重なった。F02のcodeによる失敗ではない。
- `uv run --frozen ruff check`・`ruff format --check`（自分のfile）、`uv run --frozen mypy src/mlops_factory/labeling src/mlops_factory/approval`（20 file、問題なし）。
- レビュー担当のprobe（`scratchpad/f02probe/test_probe.py`）を修正後のcodeで実行し、次を確かめた。
  - 監査frameは40件（`already_labelled`なし）。
  - 自己裁定は`party_to_dispute`。
  - 判断の記録を壊した後の再送は版1で完了する。
  - 他の出典のラベルの上のblindな`label`は`already_labelled`。
  - 分割fileを消した後の同じdeskの表示は`not_retained`。
  - tokenのない推定は401。
- 開発中に見つかり直したもの：
  - 鎖のない推論を`incomplete`として扱い、最初のラベルを409にしていた（S2で発見）。
  - formの未知のfieldを黙って捨て、判断を記録していた（S4で発見。422に変更）。
  - Wald区間が、全件一致した小さな監査層で幅0に潰れ、真値（0.869）が区間の外になった（X14で発見。Wilson区間に変更し、X14の設計は`audit_target=40`）。
- mutation確認（一時的に実装を壊して戻した）。どれも対応する検査が失敗した。

| 壊した箇所 | 失敗した検査 |
|---|---|
| 推定の重みを1にする（単純平均） | X14 |
| revisionのcompare-and-setを外す | S3 |
| 判断の前の表示の確認を外す | S3 |

## レビュー修正（2026-11-17）

独立reviewの再現（`scratchpad/f02probe/test_probe.py`）で見つかった指摘を直した。それまでの検査は、選択・判断を正常な順序でしか行っていなかったので、1・2・3・5を見逃していた。

各件に回帰検査（`tests/integration/test_labeling.py`）を加えた。各件の修正だけを戻すと（下の「戻した箇所」）、その検査が失敗することを確かめた（`scratchpad/f02-impl/revert_check.py`。戻したfileは毎回元のbytesに復元した）。

| # | 指摘 | 修正 | 回帰検査 | 戻した箇所 |
|---|---|---|---|---|
| 1 | HIGH：監査frameが、レビューでラベル済みの推論を`already_labelled`で除いた（不確実8件をレビューした後、40件の監査frameが32件）。最も難しい推論が母集団から抜け、精度を高く見積もる | 監査のframeはラベルとレビューの結果によらない。抽出されたレビュー済みの推論はラベルを再利用し、棄却済みは無応答。X14も、選択標本をレビューしてから監査を依頼する順にした | `test_review_audit_frame_ignores_review_outcomes`、X14 | 監査でもラベル・棄却で除く |
| 2 | HIGH：争いの当事者が単独で裁定できた（rev1のラベルにrev2が異を唱えた後、rev1の`adjudication`で`confirmed`） | `disputed`の訂正は`adjudication`だけで、ラベルの著者と異を唱えた二人目以外が行う（409 `party_to_dispute`）。監査に`parties`、exportに`adjudicated_by` | `test_review_only_a_third_reviewer_adjudicates` | 当事者の検査を外す |
| 3 | HIGH：F01の書込みと判断の記録の間で落ちると、版・訂正先・観測時刻を作り直すのでitemが進まなかった（422）。棄却がレビューのラベルを孤立させた。DBのbusyや、別のitemで使った`decision_key`（F01の書込み後のIntegrityError）でも起きた。ADRの再開の記述は誤りだった | 判断の意図（F01へ送る内容そのもの、feedback idは`decision_key`から）を先に記録し、再送はその内容をそのまま送る。itemへのどの判断も、まずF01に版がある未完了の意図を完成させる。別itemの`decision_key`は書く前に409 | `test_review_decisions_resume_after_a_crash`（F01の前・後の停止、判断の記録の失敗、別の担当者の後続、keyの再利用） | 照合（`_reconcile`）を外す |
| 4 | HIGH：監査のdrawがSHA-256(依頼ID, 推論ID)で、依頼IDはkeyか内容から決まるので、keyを選び直して標本を操れた（key `ops-395`で、選んだ6件を避けて40件中15件を抽出） | 依頼を記録するときにserverが引く秘密のnonceをdrawに含め、依頼の行と監査に残す。記録から再現でき、事前には予測できない。再送は保存した標本 | `test_review_audit_draws_take_a_secret_nonce` | nonceを含めない |
| 5 | HIGH：blindな`label`が、他の出典（`original`）のラベルを理由なしに訂正した | 推論に版があれば`label`は409 `already_labelled`。確かめるのは`second_review`、変えるのは理由つきの`correct` | `test_review_label_never_overrides_another_source` | 版の有無の検査を外す |
| 6 | MEDIUM：無応答の扱いが文書と違った（frameをまたいで1/πを足すだけ。例：π=0.2の2 frameで0.725が0.78） | frameごとの無応答の補正（重み付けclass）。解決済みのないframeがあれば`inconclusive` | `test_review_nonresponse_is_adjusted_per_frame` | 補正の係数を1にする |
| 7 | MEDIUM：長く動くdeskが、元のfileを消した後も入力を表示した | 表のcacheを元のfileの同一性（path・inode・大きさ・更新時刻）とsplit manifestで検証する。消えたfileは`source_missing`、置き換わったfileは読み直してdigestを照合する | `test_review_inputs_are_revalidated_on_every_view` | 同一性の検査を外す（存在の検査・読み直しの2通り） |
| 8 | LOW：推定がtokenなしで、1件の人と予測の一致を明かした。「next」がheldで詰まった。exportがkill switchを無視し、別の担当者の再exportが監査に残らなかった。ラベル規則のないケースの推定が500 | 推定は人のroleのtoken（agent・service 403）と、10件未満の選択標本の平均の非表示。「next」はheldを飛ばす。exportはkill switchで403、毎回監査。規則がなければ409 | `test_review_small_surfaces` | 「next」がheldを開く |

公開関数の変更：
- `ReviewDesk.estimate(token, case)`：tokenを取る。
- `open_queue(paths, *, clock=None, design=None, nonce_source=None)`。
- `estimates.Unit`・`estimates.hajek`を新設。
- migration 0012：`review_requests.nonce`と`review_intents`を追加。0012は一時DBにしか適用されていない。

## 再レビュー修正（2026-11-17）

再レビュー（`scratchpad/f02probe/test_probe2.py`）では、上の8件がすべて直っていることが確かめられた。新しい指摘は2件と、文書化の1件である。修正だけを戻すと、各回帰検査が失敗することを確かめた。

| # | 指摘 | 修正 | 回帰検査 | 戻した箇所 |
|---|---|---|---|---|
| 1 | MEDIUM：解決済みのない監査frameが1つでもあると、推定が恒久に`inconclusive`になった。例：1件の監査依頼の唯一のitemを重複として棄却すると、40件の監査（25件抽出・24件解決・応答率0.96）の後も推定が出ない。棄却は終状態で、表は追記専用なので戻らない | 解決済みのないframeを除外し、frame数・推論数・割合を明示する。推定は残りのframeだけを対象とし、そう述べる。除外の割合が上限（`max_excluded_share` 0.1）を超えたときだけ`inconclusive`にする | `test_review_an_unresolved_frame_never_blocks_the_estimate`、`test_review_nonresponse_is_adjusted_per_frame`（上限の内外） | 除外が1件でもあれば止める |
| 3 | LOW：tokenのない`GET /labeling/estimates/{case}`が要求ごとに`access_refused`を追記し、どの局所プロセスも監査の連鎖を際限なく伸ばせた | 認証のない拒否は数を数え、1分に高々1件（件数つき）と、閉じるときに1件だけ記録する | `test_review_unauthenticated_requests_do_not_grow_the_audit`（60回の拒否で記録は2件以下、件数の和は60） | 拒否ごとに書く |
| 2 | 設計（文書のみ）：frameは依頼者が決める。1件の依頼はπ=1になる | 限界に明記した（drawは予測できないが、frameは依頼者が決める） | - | - |

- 公開関数の変更：
  - `estimates.hajek(units, *, share, frame_sizes=None, max_excluded_share=1.0)`：結果に`coverage`を含む。
  - `QueueDesign.max_excluded_share`を追加。
  - 推定の結果に`coverage`と`covers`を追加。
- 再レビュー修正の後、既存の3 file（`test_approval.py`・`test_explain_display.py`・`test_feedback.py`、`-n 4`）は34 passed、終了0、64.9秒。
- 修正後のcodeでprobe2を実行した結果：
  - 1件の依頼のitemを棄却した後の推定は`estimated`（抽出23件・解決22件、問題なし）。
  - 他の項目（nonce、自己裁定の拒否、crash後の再開、blindなラベルの拒否、fileの消失、推定のtoken）も、前回の修正どおりだった。
