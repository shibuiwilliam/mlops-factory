# ADR-0045: 説明の証拠化と表示（model cardの節・配備許可画面・`factory explain`）

- 状態：採用（2026-11-16、E03。2026-11-16に主セッションがE03のverify（終了0）とdoneを行った。証拠は[tasks/evidence/E03.json](../../../tasks/evidence/E03.json)。独立レビューの指摘1〜9に対応済み）
- 実装：`src/mlops_factory/lineage/model_card.py`（説明の節、`ExplanationVerifier`・`ExplanationSet`）、`src/mlops_factory/approval/review.py`（review packetの説明、`TrackedModelCards`、`warm_explanations`、`factory explain`の関数）、`src/mlops_factory/approval/app.py`（review画面の説明の欄、lockの外での事前検査）
- 検査：`tests/integration/test_explain_display.py`（E03-S1〜S3と回帰テスト2件）
- 前提：[ADR-0042](0042-explainability.md)、[ADR-0043](0043-explanation-library.md)（E01の説明報告・`attach_report`・`verify_references`・`reproduces`）、[ADR-0016](0016-candidates-lineage-model-cards.md)（R02のModel Card）、[ADR-0027](0027-release-permits.md)（G03の配備許可）
- 共有file：`explain/**`・`contracts/**`・`interfaces/**`は変更していない。`cli/main.py`への統合は、E03が示したコードで主セッションが行った。`cli/main.py`（`--input`の扱い）と`runtime/review.py`（`lazy_model_cards`）への変更を主セッションに依頼している（下記）。

## 背景

E01で、固定候補の説明報告（`ExplanationReport`）をcontent-addressedに保存し、候補へ添付できるようになった。しかし、それを人が読む場所がまだなかった。設計（[13-explainability](../../design/13-explainability.md)「表示と利用」）が求めるのは次の3つである。

- model card（R02）に説明の節を設ける。数値はすべて説明報告から出し、報告がなければ「未計算」と書いて埋めない。
- 配備許可の画面（G03）に、大域説明の要約・状態・近道の疑いを表示する。
- CLIの`factory explain report --candidate`と`factory explain local`。

守るべき制約は次のとおり。

- 説明は診断である。因果ではなく、受入の基準でも、許可の条件でも、個人への処分の根拠でもない。
- 報告が今も正しいとは限らない。説明器・データ・契約が変わったり、fileが壊れたり、自己矛盾のない偽造が置かれたりし得る（ADR-0043）。
- R02の規則：数値は証拠から写し、手で打たない。未決・未取得はそう書く。cardは証拠だけに依存する。
- G03の規則：許可の判定はpermits.pyの条件だけで決める。reviewのdigestは、人に見せた証拠を拘束する。desk（`PermitDesk`）の操作は1つのlockで直列になる。

## 決定

### 1. 使う説明報告：lineageに添付された報告（`ExplanationVerifier`）

- **正本はlineageの文書**である。`attach_report`はlineageの文書store（`.factory/lineage/docs/explanation.report-v1/`）に`ExplanationReport`を記録する。その中で候補を名指すものだけを、その候補の報告とする。説明報告store（`.factory/reports/explanations/<case>/<hex>.json`）のfileは写しである。
  - lineageの文書自体はR02の`DocStore`が読込みのたびに再hashする。壊れていれば、R02の既存の動作どおりcardを作らない。
  - 写しがない、写しがlineageの文書とbyte単位で違う（候補欄の書換えを含む）、写しがsymlinkである。この3つはいずれも、その報告を**無効**としてdigestとともに並べる。「pending」とは書かない。
  - lineageに記録のない写し（`save_report`だけで置かれたfile）・他のcaseのdirectoryのfile・file時刻は、cardにもreviewにも影響しない。
- 並べ順は、添付された文書のprofile（lite・standard・extended）、seed、digestの順で決まる。file時刻は使わない。
- **上限**：1枚のcard・1回のreviewで検査するのは先頭の`MAX_CHECKED_REPORTS`（8）件までである。それを超える報告は「not checked（over the bound）」としてdigestを並べ（表示は20件まで）、件数を表に書く。使わない。並べ順は報告の作り手が選べる（seedの選び方）。ただし、検査しなかった報告は件数とdigestが必ず表示されるので、黙って隠すことはできない。
- 検査（報告ごと、毎回）：
  1. 写しが添付された文書と同じbytesである。
  2. `explain.store.verify_references`が通る（候補が無傷、split manifest・データ契約・評価契約・dev file・単位・基準値・標本・指標・説明器digestが、信頼側で今計算したものと一致する）。
  3. 再現する（`explain.report.reproduces`）。
- **再現の結果を覚える**：再現は高価なので、(project root、報告digest、候補digest、今の説明器digest)の組ごとに一度だけ行い、process内の記憶に残す（上限4096件）。
  - 報告は、digestが名指すものと説明器digestの純関数である。変わり得る参照（契約・dev file・束）は2で毎回確かめる。そのため、覚えた結果は説明器digestが変わるまで正しい。
  - 同じ組を2つのreviewが同時に求めたときも、再現は1回だけ行う（組ごとのlock）。
  - 例外で再現できなかった場合は覚えない（一時的な失敗かもしれないため）。
  - **永続化しない**。fileに残した「再現した」はclaimであり、projectに書ける誰でも偽造できる。
  - `factory explain report`は、作ったばかりの報告を、そのprocessの記憶に「再現する」として登録する。
- 例外を外へ出さない。読めない・検査できない場合は無効の項目、または「unknown」の問題になる。これにより、説明の問題でModel Cardが作れなくなることはない。Model Cardが作れないとG03の許可が止まるため、説明が許可を左右しないことをここで保証する。

### 2. model cardの節（E03-S1）

- 「## Explanations」の節を「Acceptance evaluation」の直後に置く。冒頭で固定の注意を述べる。
  - dev標本での説明である。
  - **not causal**、**not an acceptance criterion**（上の判定は保存予測だけから決まり、説明はそれ・gate・許可を変えない）、**not a basis for decisions or actions about individuals**。
  - 添付された報告だけを、上の順と上限で検査して使う。
- 要約の表：添付の件数、上限、検査した件数、有効な件数、検査しなかった件数、有効な報告の**最も重い状態**（`unfaithful` > `inconclusive` > `faithful`）。
- 有効な報告の**すべての警告**を、報告digestとともに先に並べる。報告を足して、良く見える報告で悪い報告を隠すことはできない。
- 有効な報告ごとに表と一覧を出す。
  - 表：状態、説明器digest、単位集合と定義digest、標本（split・file・行idのdigest、行数、陽性/陰性数）、seed・profile、split manifest・データ契約・評価契約、主指標と元の値、予測の平均、呼出し数と上限、方法とparameter、検査（状態・値・閾値・CI・n）、単位と基準値、単位ごとの重要度（permutation importanceとCI・水準・再標本数、局所寄与の要約）。
  - 一覧：状態の理由・各検査の詳細・警告は、報告の文面をそのままcode spanに写す（言い換えない。中の数値は報告の数値である）。限界の文言（`LIMITATIONS`）は報告の固定文言をそのまま並べる。
  - 数値は表にだけ置く。表の数値は、報告の値の`repr`か、要約の表の件数である（テストで確かめる）。
- 無効な報告と、検査しなかった報告は、digestと理由だけを並べる。
- 何も添付されていなければ「**pending (未計算)**」と書き、計算の方法（`factory explain report --candidate <digest>`）を示す。表は出さず、何も埋めない。Evidenceの一覧も`explanation report: **pending**`になる。添付があっても有効な報告がなければ「**No valid explanation report**」と書き、Evidenceは`**none valid**`になる。
- 説明の節とEvidenceの行以外のcardの本文は、報告の有無で変わらない（テストで確かめる）。

### 3. 配備許可画面（E03-S2）

- `build_review`が候補の説明を**1回だけ**集めて検査し、`ReviewPacket.explanations`に入れる。検査にはcard sourceの`ExplanationVerifier`を使う（`TrackedModelCards.verifier`。素の関数ならprocess共有の`SHARED_VERIFIER`）。
  - R02のModel Card（`TrackedModelCards`）には同じ集合を渡す。画面の欄と、digestで拘束されるcardは、同じ検査結果から作られる。
- 画面（`/review`）は、deskのlockを取る前に`warm_explanations`で同じverifierに検査させる（`POST /permits`も同様）。lockの中のreviewは覚えた再現を使う。高価な再現はlockの外で行われ、その間もrevokeなどの操作は待たない（テストで確かめる）。lockの中では、上限件数までの写しの照合と`verify_references`が毎回走る。
- 画面の「Explanations」の欄は評価の直後に置き、次を出す。
  - 添付・検査・有効の件数と、最も重い状態。
  - 有効な報告すべての警告（報告digestつき）。
  - 有効な報告ごとの状態・理由・検査の表・単位ごとの重要度と、限界の文言。
  - 無効な報告と、検査しなかった報告のdigest。
  - すべての文字列をHTML escapeする。生のrow・label・payloadは読まない（集計値と報告の文面だけ）。
- JSONの`/api/review`と`factory permit show`の`summary()`の`explanations`：`pending`・`attached`・`bound`・`worst_status`・`warnings`・`valid`（有効な報告ごとの要約）・`reports`（検査した報告の有効性）・`unchecked`・`problem`。
- **許可の判定条件は変えない**。
  - `permits.py`は変更していない。説明の有無・状態・警告は`problems`にも`decide`の証拠にも入らない。
  - `binding()`（review digestの中身）も変えていない。人に見せた説明は、digestで拘束されるR02のModel Cardの節として拘束される。
  - テストでは、同じ7つの試行（agentの自己承認、期限超過、現行releaseの不一致、古いreview digest、別候補の評価報告、正常な発行、unknownで止まる候補）を、3つの世界で行う：報告なし、誠実な報告、誠実な報告と`unfaithful`で近道の警告付きの報告の2件。結果と理由がすべて一致すること、packetの`problems`と、Model Card以外のbindingが一致することを確かめる。
- 帰結：reviewの後に新しい報告を添付すると、Model Cardが変わる。そのため、G03の既存の規則（「見せた後に証拠が変わったら再review」）で発行を拒否する。再reviewすれば発行される（テスト）。判定に使うのは説明の中身ではなく、「見せたものと同じか」だけである。file時刻の変更や他のcaseのfileは、review digestを変えない（テスト）。

### 4. `factory explain`（E03-S3）

- CLIが呼ぶ関数は`approval/review.py`に置いた（E03の書込み範囲で、reviewが使う証拠の入口であるため）。
  - `explain_report_command(paths, candidate, *, profile, seed)`：E01の`explain_candidate`で報告を作って添付し、要約を返す。同じ入力の再実行は`created=false`になる。
  - `explain_local_command(paths, candidate, input_file, *, seed)`：`.json`（objectかobjectの配列、strict JSON）または平らな`.parquet`のrecordを、E01の`explain_local`で説明する。保存しない。出力はrequestのdigest・単位・基準・寄与・予測値で、payloadは複製しない。
- 入力の上限と拒否（`read_explain_input`。predictorを読む前に拒否する）。
  - fileは4 MiBまで。symlinkは拒否する（最後の要素は`O_NOFOLLOW`で開き、通常fileであることを`fstat`で確かめる）。
  - projectの`.factory/operator/`の下にあるfileは拒否する。そのまま・symlinkを解決した後のどちらでも、大文字小文字を区別せずに調べる。hard linkも拒否する（同じinode）。これは`evaluation/thresholds.check_dev_source`と同じ考え方である。
  - JSON：入れ子が深すぎる入力（`RecursionError`）や、strict JSONでない入力は`invalid_input`にする。値の総数は100万まで、1つの文字列は1 MiBまで、文字列の合計は8 MiBまで、1 objectのkeyは256までとする。
  - parquet：metadataだけで先に調べる。行数（16件まで）、列数（256まで）、列の型（bool・整数・浮動小数・文字列・null。入れ子とbinaryはJSONを使う）、宣言された非圧縮size（dictionary pageを含めて8 MiBまで）。文字列列はdictionaryのまま読み、重複した値を複製する前に長さを測る（1値1 MiB、合計8 MiBまで）。
  - 拒否の文面には、入力のkey・値を一切含めない（位置・件数・codeだけ）。
  - 候補の`InvalidInput`の文面（候補が書いたもので、入力のkeyや値を含み得る）は繰り返さない。batchと同じ対応表でcode（`unexpected_field`・`missing_field`・`unknown_category`・`wrong_type`など、該当がなければ`rejected`）に変え、record位置とcodeだけを返す。
- 拒否はすべて`ExplainCommandError(code, message)`で、何も保存しない。
  - `usage`：digestでない、未知のprofile、負のseed
  - `candidate_refused`：未知のdigest、候補でない文書のdigest（例：評価報告）、束が壊れた候補
  - `budget_exceeded`：recordが上限（16件）を超える。parquetはmetadataの行数で判定する
  - `invalid_input`：上の入力の拒否、候補の入力検査が拒否したrecord
  - `explanation_refused`：説明単位のないケースなど
- `cli/main.py`への統合は主セッションが行った。拒否はstderrのJSON（`refused`・`detail`）で、usageは終了コード64、それ以外は1である。

### 5. 主セッションに依頼した共有fileの変更（2026-11-16に2件とも適用済み）

- `cli/main.py`の`explain local`：`source = input_file.resolve()`を`source = Path(os.path.abspath(input_file))`に変える。`resolve()`はsymlinkを解決してから渡すため、symlinkの拒否が効かない（operator areaの拒否は解決後のpathでも効く）。
- `runtime/review.py`の`lazy_model_cards`：`TrackedModelCards(paths, opener=lambda: _tracking(paths, tracking_uri))`を返す。これにより、runtimeでも画面の欄とcardが同じ集合から作られる。
  - 変更前でも、両方が`SHARED_VERIFIER`を使うので、再現は1回である。ただし、写しの照合と`verify_references`は2回走る。

## 代替案

- **説明をreview digestの`binding()`に直接加える**：packetの版（`factory.approval.review/v1`）が変わり、報告がなくても全packetのdigestが変わる。Model Cardを通じて既に拘束されるので採らない。
- **説明をModel Cardに入れず、画面だけに出す**：許可の流れが説明を一切読まないことは示しやすい。しかし、人が見た説明がどこにも拘束されない。また、card（R02）に説明の節を設ける要求と食い違う。採らない。
- **表示のたびに再現しない（`verify_references`だけにする）**：自己矛盾のない偽造（削除検査を`fail`に書き換えたもの）は参照の検査を通る。これを「有効な`unfaithful`」として表示してしまう（テストで確かめた）。採らない。
- **再現の結果をfileに残す**：processをまたいで速い。しかし、残した結果はclaimで、同じUIDなら偽造できる。採らない（記憶はprocess内だけ）。
- **説明報告storeのfileを正本にする（当初の実装）**：file時刻で順が変わる。他のcaseのdirectoryの壊れたfileが全cardに載る。候補欄を書き換えたfileや消したfileで、添付した報告が「pending」に見える。採らない（独立レビューの指摘2・4）。
- **最新の1件だけを画面に出す（当初の実装）**：報告を足すと、悪い報告が見えなくなる。採らない（指摘3）。
- **deskのlockの外でreviewを作る**：`permits.py`（G03）の変更が要る。lockの外で事前に検査して覚える方法にした。
- **CLIの関数を専用module（例：`explain/cli.py`）に置く**：`explain/**`はE02の範囲で、新しいmoduleはE03の書込み範囲外である。`approval/review.py`に置き、移すかどうかは主セッションの判断に任せる。

## 限界

- lockの中では、上限件数までの報告について、写しの照合と`verify_references`（devのsplitを読み直し、説明器digestを計算し直す）が毎回走る。fixtureでは1件あたり約0.1〜0.2秒である。説明器digestの計算は1回約60 msである。
- 事前検査（`warm_explanations`）は認証の前に走る。`GET /review`はもともと認証が要らないので、誰でも上限件数分の再現を起こせる。再現は組ごとに1回で、lockの外で行う。
- 覚えた再現は、process内で説明器のcodeを置き換えても（テストのmonkeypatchなど）古いままである。これはADR-0043の限界と同じである。テストでは、故障注入の前後でverifierを分けている。
- 上限を超えた報告は検査しない（digestと件数だけを表示する）。どの報告が上限の内側に入るかは、seedの選び方で作り手が動かせる。
- parquetの拒否はmetadataが正直であることに依存する。page headerだけを偽って大きく展開させるfileは、読込みの後の検査（`nbytes`と文字列の長さ）まで分からない。展開そのものはpyarrowが行う。
- `cli/main.py`は、2026-11-16に上の変更依頼を適用し、`os.path.abspath`のpathを渡す（symlinkを解決しない）。symlinkの拒否は関数（`explain_local_command`）のテストで確かめた。CLI経由でsymlinkを渡すテストはない。
- 説明器のdigestは、`explain/**`と、それがimportするfactory moduleのfileを、呼ぶたびにhashし直す。並行開発でそれらのfileが保存されると、それ以前の報告は無効になる。これは意図した動作である（説明器が変われば新しい版）。ただし、編集中にテストを実行すると失敗することがある。検証は編集が止まった状態で行う。
- fixtureの説明の値は構造の検査にだけ使える。性能・因果・有効性の証拠にしない。
- `explain local`の出力には、単位名と基準値が入る。anomalyでは列名とdevの集計値である。nlp・visionの単位名と出力のプライバシー規則はE02の範囲である。
- `explain local`の出力は呼出し側（端末）に返すだけで、保存しない。Claude Codeが実行すると、その出力はtool出力になる。

## 検証

- 実行したcommandと件数は、主セッションへの報告に記す：`FACTORY_NO_NETWORK=1 uv run --frozen pytest -q -n 4 tests/integration/test_explain_display.py tests/unit/test_model_card.py tests/integration/test_approval.py tests/integration/test_lineage.py tests/integration/test_runtime.py`。
- E03-S1 `test_model_card_explanation_section_comes_from_the_report`
  - 添付なしのとき：「pending (未計算)」と計算のcommandがあり、表・状態の語がない。
  - 添付後：検査・重要度・基準値の行が、報告の値の`repr`で並ぶ。節の表の数値は、報告の数値と要約の件数の部分集合である。理由・詳細・警告は逐語で、限界は`LIMITATIONS`そのものである。節とEvidenceの行以外のcardは変わらない。
  - file時刻の変更、他のcaseのdirectoryの壊れたfile、lineageに記録のない写しは、cardを変えない（指摘4）。
  - 別候補の報告（近道の注入）は、その候補のcardにだけ警告付きで出る。注入を外す（新しいverifier）と「再現しない」で無効になり、「pending」ではなく「No valid explanation report」になる。
  - 添付した自己矛盾のない偽造は、参照の検査を通るが再現しないので無効になる。評価契約の新しい版では、参照の不一致で無効になる。
  - 写しを書き換えた場合（候補欄の書換えを含む）・消した場合：lineageの文書が残っているので、digestつきで無効と並ぶ（指摘2）。pendingにはならず、別候補のcardにも出ない。
- E03-S2 `test_permit_desk_shows_explanations_without_changing_the_decision`
  - 3つの世界で、7つの試行の結果と理由が一致する。
  - 2件の有効な報告（faithfulと`unfaithful`）がある世界では、次を確かめる（指摘3）。
    - 画面とJSONに両方の報告が出る。最も重い状態が`unfaithful`で、警告が報告digestつきで出る。
    - 失敗した検査、escapeされた警告と理由、限界の文言が出る。
    - cardの節が、packetの集合から作った節と一致する。
  - dev・受入のProduct IDは出ない。新しいverifierでは、`unfaithful`の報告が「再現しない」で無効になる。
  - reviewの後の添付は再reviewを求め、再review後は発行される。file時刻や他のcaseのfileは、review digestを変えない。
- 回帰 `test_explanation_checks_are_remembered_bounded_and_outside_the_desk_lock`（指摘1・8）
  - 2件の報告で、最初のreviewが各1回だけ再現する。次のreviewとissueは再現しない。
  - runtimeの`lazy_model_cards`経由でも再現は各1回で、cardは`TrackedModelCards`と同じになる。
  - 上限1のverifierでは、1件だけを検査し、残りを「not checked」と並べる。
  - 再現を止めた状態で`GET /review`を走らせても、revokeは完了する（再現がlockの外にあることの証明）。
- 回帰 `test_explain_local_input_is_bounded_and_never_echoed`（指摘5・6・7・9）
  - parquet：dictionaryで144 MiBに展開するfile（数十KB）を、metadataの宣言で拒否する。1値1 MiBを超える重複値を拒否する。入れ子の列を拒否する。17行を拒否する。
  - JSON：20万個の`[`と、2 MiBの文字列を拒否する。
  - symlink、operator areaの受入parquet（直接・symlink・hard link・大文字小文字違い）、operator areaのJSON fileをすべて拒否する。
  - 候補の`InvalidInput`の文面（入力の値・key）が拒否の文面に出ない。
- E03-S3 `test_explain_cli_reports_and_refuses_bad_candidates`
  - 関数の経路：作成・添付・冪等、候補digestと束が変わらないこと、各拒否と、拒否のときに何も保存しないこと。局所説明がE01の`explain_local`と一致し、json・parquetで同じになり、保存されないこと。
  - CLIの経路：`factory explain report`・`local`を実行し、終了コードとJSONを確かめる。`factory explain`がなければテストは失敗する。
- R02（`tests/unit/test_model_card.py`）とG03（`tests/integration/test_approval.py`）のテストは変更していない。
