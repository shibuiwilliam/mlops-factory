# M10の結果：Claude Codeを主な入口にする・コンソールの英日切替・全体像の2文書

> **M10の全task（K11・K12を含む）はdoneで、全件回帰T10も合格した（2026-11-28、K11・K12の後の最終）。** 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`。この記録の日付は2026-11-28。状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`、一覧は[status.md](../plan/status.md)。この文書は状態を断定せず、実装した範囲・まだの範囲・限界を述べる。計画は[m10.md](../plan/m10.md)、決定は[ADR-0074](../adr/0074-claude-code-first-and-console-i18n.md)。

## 1 依頼

1. MLOps Factoryは、ソフトウェアファクトリの考え方に基づく。機械学習モデルとMLOpsの開発の**主な入口はClaude Code**とし、コマンド操作は補助にする。利用者向けの`getting-started.md`・`README.md`などをその方針に直す。
2. 管理コンソールの英語と日本語の混在をなくす。英語・日本語それぞれの文言を用意し、プルダウンで選べるようにする。
3. 開発者向けに`ARCHITECTURE.md`（ソフトウェアアーキテクチャの全体像）を書く。
4. 利用者向けに`MLOPS_FACTORY.md`（機械学習・MLOps開発の全体像）を書く。

評価基準・承認policy・予算上限・契約v1・M5の証拠・CLIの契約（コマンド名・終了コード）・permitの境界には触れない。M10でも受入評価は実行しない。

## 2 状態（2026-11-28の記録）

| task | 内容 | 状態 |
|---|---|---|
| H12 | M10の土台（milestoneの列挙・planの検査・v1ガード） | done |
| Y24 | i18nの基盤と言語のプルダウン | done |
| Y25 | 部品（components・links・scope・format・api）の文言 | done |
| Y26 | 画面の文言（前半の14画面） | done |
| Y27 | Getting Startedと説明チップ・英語の用語集 | done |
| Y29 | 画面の文言（後半の6画面） | done |
| Y30 | 図（charts）の文言 | done |
| Y28 | 実ブラウザ検査・security検査（M10） | done |
| K08 | 利用者向けの文書をClaude Code中心に改める | done |
| K09 | `ARCHITECTURE.md`と`MLOPS_FACTORY.md` | done |
| H13 | 回帰taskのverify共通期限を3600秒にする（ADR-0075） | done |
| K10 | 文書の不整合の修正 | done |
| K11 | 6文書の図解（Mermaid）と読みやすさの改善。READMEの現状の節を削除 | done |
| K12 | コンソールのスクリーンショット（15枚）と操作の解説 | done |
| T10 | M10の全件回帰 | done（合格。証拠`tasks/evidence/T10.json`） |

「done」は、`make verify TASK=<ID>`が通り、`factory task done`が`tasks/<ID>.yaml`に記録したものだけを指す。証拠は`tasks/evidence/<ID>.json`。H13・K10は、T10の最初の実行で見つかったことと依頼者の指示（2026-11-28）で足したtaskである。

Y26とY29、Y25とY30は、計画の後に実装の都合で分けた（画面を前半・後半に、部品と図を別taskに）。計画（m10.md）と`tasks/`を合わせて更新した。

## 3 実装した範囲（コンソールの英日切替）

- **選択**：ヘッダに言語のプルダウン（`Language / 言語`、English／日本語）。選択はURLの`lang`（`en`｜`ja`）だけに持ち、サーバにもブラウザの保存領域にも書かない。`lang`が無いときは`navigator.language`が`ja`で始まれば`ja`、それ以外は`en`。未知・重複・空の値は無視する。内部リンクは`lang`を引き継ぎ、backendへは送らない。`<html lang>`と`document.title`も切り替わる。ブラウザ保存の例外はGetting Startedの帯の1つだけ（ADR-0073 決定8）のまま。
- **文言**：`console/src/i18n/messages/{en,ja}/`に領域ごとのカタログ（shell・components・charts・links・scope・format・chip・gettingStarted・views/<画面>）。`en`が型で、`ja`は同じキーを必須とする（食い違いはコンパイルエラー）。未知のキー、補間の過不足は例外（英語へ黙って落とさない）。外部のi18nライブラリは足していない。
- **訳さないもの**：台帳・APIの値と識別子（状態名、リソース名、digest、`reason`・`code`、コマンド、パス）。backendのエラーの`message`はbackendの文言のまま。
- **説明チップ・用語集**：英語の用語集（`glossary/entries/en/*.json`）を足し、ロケールで選ぶ。日本語は既存のまま。英語の用語集は日本語とキーが一致し、出典は日本語の項目と共有する。
- **検査の道具**：書き込まれた英語・日本語の文言を探す走査（`i18n/scan.ts`、`i18n-allow`の例外は理由つき・全体で上限あり）、描画された画面で「ASCIIの語が3つ以上続く英語の文」が識別子の外に出ないことの検査（`i18n/mixed.ts`）。Pythonの試験からvitestを呼び、壊した入力で検査が失敗することも確かめる。

## 4 実行した検査

| 検査 | 結果 | 備考 |
|---|---|---|
| `uv run --frozen factory console-check`（typecheck・lint・test・build・check:api・dist） | 終了コード0（PASS） | Y25〜Y30の実装の後 |
| `uv run --frozen factory console-e2e`（chromium、実ブラウザ） | 終了コード0（PASS） | 1回目は`/inference`の図の説明に英語の文が出て失敗（§5）。直して2回目に通った |
| `make verify TASK=Y25,Y26,Y27,Y29,Y30,Y28,K08,K09` | 各々終了コード0（PASS） | 1つずつ`verify`→`done`（`done`が`tasks/`を変えるため、先にまとめて`verify`すると「検証後にsourceが変わった」で拒否される） |
| **`make verify TASK=T10`（全件回帰）1回目** | **失敗（fail）**：pytestが1800秒の期限で打ち切り（終了コード124） | 他案件の負荷（load average 31〜36）。試験の失敗ではない。証拠`.factory/evidence/T10/verify-20261127T160309561841Z-417541f4.json` |
| **`make verify TASK=T10` 2回目** | **失敗（fail）**：pytestが4058件中1件失敗（終了コード1、1794.8秒）。続く`factory check`が共通期限の残り約5秒で終了コード124。シナリオT10-S1は4057/4058、S2〜S4は全件通過 | 失敗した1件は`tests/unit/test_y04_views.py::test_measure_value_is_the_only_place_that_spells_the_states`。原因はi18nの移行（Y25）で`components/measure.ts`から状態の語が消えた（`STATE_KEYS`がカタログのキーを指し、語はカタログにある）のに、古い期待が残っていたこと。**本物の不具合**（M10の変更が古い試験を壊した）。証拠`.factory/evidence/T10/verify-20261127T165758714727Z-67b97411.json` |
| 失敗した1件の修正 | 修正後に単体で通過（5件） | 試験を「表は`measure.ts`の`STATE_KEYS`、語は`en`・`ja`のカタログ、他のファイルは綴らない」に直した。この編集で、2回目のT10の証拠は古くなった |
| `make verify TASK=T10` 3回目 | **実行していない**。負荷（1分平均）が8を下回るまで最大60分待ったが、一度も下回らなかった（最後は80〜100。原因は他のprocessの空回りの`while :; do :; done`で、このプロジェクトのものではない） | |
| `make verify TASK=T10` 4回目（失敗） | pytestが4058件中1件失敗（`tests/unit/test_y03_web_scaffold.py::test_vitest_does_not_pick_up_playwright_specs`、1341秒）。`factory check`は`ruff-format`7ファイル・`ruff-lint`14件が不合格で、期限にも達した（終了コード124） | 原因は2つ。(a) M10で足した`console/src/i18n/scan.test.ts`の全ソース走査の試験が、並列のvitest負荷でvitestの既定5秒を超えた。(b) 各taskの`verify`は`factory check`を走らせないので、M10の試験ファイルの整形・行長の不備が全件回帰まで残った。修正：`console/vite.config.ts`に`testTimeout: 60_000`（ハングの上限であり、検査は緩めていない）、7ファイルを`ruff format`、行長を手で修正。証拠`.factory/evidence/T10/verify-20261127T205944249171Z-17f35278.json` |
| `make verify TASK=T10` 5回目（失敗） | pytestが4058件中1件失敗（`tests/unit/test_y14_project_scope.py::test_s3_all_response_models_still_pass_the_guard_and_none_gained_a_raw_field`、1359.6秒）。`factory check`は期限切れ（440秒、終了コード124） | 原因は**M10と無関係の、以前からの試験の汚染**。`tests/integration/test_y01_console_app.py`が試験用の`Probe`（`ConsoleResponse`の子）を登録し、同じworkerがY01の後にY14を走らせると、Y14が列挙するモデルに`Probe`が混ざる（並列の割り当て次第。T09では偶然出なかった）。修正：Y14の試験が製品のモジュール（`mlops_factory.`）のモデルだけを見る。Y01→Y14を同じprocessで走らせて通る。証拠`.factory/evidence/T10/verify-20261127T215000577773Z-ede6d5bf.json` |
| `factory check`の単独実行 | 終了コード0（445秒）。ruff-format・ruff-lint・mypy・schema-drift・pytest-fast（443秒）が通る | |
| **`make verify TASK=T10` 6回目（失敗）** | **試験は全て通った**：pytest 6541件、終了コード0（1355.6秒）。T10-S1 4058/4058、S2 2228/2228、S3 87/87、S4 168/168。**`factory check`が共通期限の残り444.4秒で終了コード124（期限切れ）**。`factory check`は単独では通る（445秒） | 失敗の理由は**期限だけ**：pytest 1355.6秒＋`factory check`約445秒＝約1800秒で、共通期限1800秒に収まらない。期限は保護pathで、延長は人の決定。証拠`.factory/evidence/T10/verify-20261127T223244053078Z-eca9d32a.json`（`status=fail`）。**T10は合格していないので、doneにしていない** |
| **`make verify TASK=T10` 7回目（合格）** | **pass**：pytest全件・終了コード0（1492.2秒）、`factory check`終了コード0（540.6秒）、T10-S1 4183/4183・S2 2228/2228・S3 87/87・S4 168/168。実行は2026-11-27T23:38〜2026-11-28T00:12Z（wall 2034秒）。回帰taskの共通期限3600秒（H13・ADR-0075）の下で行った | 合計約2033秒は旧い共通期限1800秒に収まらない。したがって期限の延長が必要だった。証拠`.factory/evidence/T10/verify-20261128T001218506170Z-fd32572d.json`、`tasks/evidence/T10.json` |
| **`make verify TASK=T10` 8回目（合格。K11・K12の後の最終）** | **pass**：pytest全件・終了コード0（1927.8秒）、`factory check`終了コード0（698.4秒）、T10-S1 4242/4242・S2 2228/2228・S3 87/87・S4 168/168。実行は2026-11-28、回帰taskの共通期限3600秒の下（合計約2626秒） | K11・K12の文書・画像・試験の追加の後なので、7回目の証拠は古くなった（ADR-0064）。証拠`tasks/evidence/T10.json` |


## 5 この過程で見つけた不具合と修正

| 見つけたもの | 原因 | 修正 |
|---|---|---|
| `/inference`の図の説明（`ja`）に英語の文 | 日本語の項目名`release ID`が、続く識別子（`rel-…`）と合わせて英語の語の連続になった | 日本語の項目名を`release の ID`に（`の`で連続が切れる）。カタログと試験3か所を合わせた |
| `api/errors.ts`が「生のSMSの語」の検査に当たった | 関数名`isMsg`の`sMs`が、大文字小文字を区別しない正規表現`sms`に一致した | 関数名を`isMessageValue`に変えた |
| e2eの記述がlintに通らなかった（15件） | 実装役が書いた`m10*.ts`の型・非同期の作法 | 修正。`console-check`のlintが通る |
| `status.md`にM10のtaskが載らなかった | 生成器（`harness/tasks.py`の`planned_tasks`）が`m[0-9].md`だけを読み、`m10.md`を飛ばした | 数字の並び（`m[0-9]+.md`）を数値順で読む。生成物にM10の11件が載った |
| `ja/views/index.ts`の一時的なlint無効化 | 画面ごとのカタログが埋まるまでの暫定 | 削除した |
| `measure.ts`の状態の語（i18n移行の取りこぼし） | Y25で語がカタログへ移り、`test_y04_views.py`が古い期待のまま | 試験を移行後の意図に直した（T10の2回目で発見） |

そのほか、独立レビューの指摘（状態語の不統一、`formatDateTime`の英語の漏れ、英語固定の理由語、弱い検査、用語の不統一、チップの読上げの英語など）は、各実装役が修正した。

## 6 限界・人の確認が要るもの

- **未確認**：Firefox・WebKit（chromiumだけ確認）。backendの応答・台帳の値の中の文は言語を替えても変わらない（範囲外）。Y26・Y29の全画面の`ja`試験はfixtureで、実backendではない。
- **日本語の訳の自然さは人が確認する**（機械検査はキーの一致と英語の文の混入だけを見る）。確認してほしい語：ルート、試行（attemptは「試み」）、仮説、整合性、設定日時、配備、`kill switch`の現在値の言い回し、`digest`値、改善要求、基準時点・生成・取得・未取得、確認へ進む、HTTPステータス、完全性、菱形・網掛け、キャッシュヒット、記録なし。日本語の用語集`concept.chart_budget_meter`の注意書き（原文の「枠が使い切られていても…」）に誤記らしき箇所があり、原文どおりに訳した。**英語のGetting Startedの画面は新しい文章である。**
- **表示の変更**：`scope.global`・`scope.global_period`の英語は、従来の英日併記の文字列から英語だけに変わった。
- **走査の限界**：`scan.ts`の`FACTORY_VERBS`は手で写した一覧。
- **プロンプトの例**（K08で文書に入れる予定）は書き方の型で、Claude Codeの応答は確認していない（ADR-0074の限界）。
- **T10の期限**：全件回帰の1800秒の期限に対し、M9のT09は約1490秒だった。M10は検査が増えたので余裕が小さいおそれがある。期限は保護pathで、延長は人の決定。
- **未コミット**：M9の変更は`94db067`でコミット・pushした。M10の変更は未コミット。
- **T10の経過**：試みは7回（期限切れ、試験1件失敗、未実行（負荷）、試験1件失敗＋ruff、試験1件失敗、期限切れのみ、合格）。見つかった不具合はすべて直した（§5）。**pytest約1492秒＋`factory check`約541秒＝約2033秒（K11・K12の後の最終は約2626秒）で、旧い共通期限1800秒には収まらなかった。** 依頼者の決定で、回帰taskの共通期限を3600秒にした（H13、[ADR-0075](../adr/0075-regression-verify-deadline.md)。featureは1800秒のまま）。負荷の高い機械では3600秒でも足りない可能性があり、静かな機械で単独で実行する。`factory check`の`pytest-fast`（約443秒）が全件のpytestと重複しているかは、見直していない。
- **失敗した1件の見逃し**：Y25〜Y30の各`verify`は各taskのtest fileだけを実行するため、他のtest file（Y04）に残った古い期待は、全件回帰（T10）まで見つからなかった。回帰taskを分ける設計（ADR-0033）が、期待どおりに働いた例。
- **K08・K09の限界**：プロンプトの例は書き方の型で、Claude Codeの実際の応答は確認していない。文書の記述は、実コード（`policy`・`acceptance`・booster候補・再試行）と照合した。`acceptance-walkthrough.md`の§3.1の○と`getting-started.md:192`の記述の食い違い、`README.md`の印の定義の2行の例外、根拠の無い`開発者向け`タグの行、`orchestration`・`console`・`backends`・`pipelines`の`__init__.py`に残る「Skeleton only」「DVC pipelines」のdocstring、再試行の既定（非同期推論は4回、state-machinesは「最大2」）の不整合は、人の判断に残した。

## 7 次の操作

1. M10のcommitとpush（依頼者の指示。下の§8に結果を記す）。
2. 日本語の訳の確認（人）。語の一覧は§6。用語集`concept.chart_budget_meter`の直した文（「確定が枠に収まっていても、保留が多ければ「枠内」とは読まない。」）は、画面のラベル「上限内」と語が異なる。
3. 残した文書の項目（§9）。

## 8 commit・push

M10の変更は、ブランチ`implementation/m0-m8`にcommit `6ebed10`として記録し、`origin`へpushした（依頼者の指示、2026-11-28。M9は`94db067`）。結果の正本はgit。この記録を足す編集は、bookkeepingだけなので、T10の証拠（code digest）は変わらない。

## 9 H13・K10の後に残したもの

- **直していない**：K08のラベル（型の注意書き）の反復（試験が1節に1つを要求し、すでに最小）。`src/mlops_factory/pipelines/stage.py`・`pipelines/repro_job.py`の確認・`cases/*`の古いDVCの説明（stage cacheのキー`CODE_DEPS`に入るので編集しない。ARCHITECTURE.mdに限界として残した）。利用者向け文書の、開発者向けタグのないtask IDと試験名（`docs/user/runbooks/temporal.md`の168〜177行、`docs/user/guides/console.md`の9章、`docs/user/guides/cases/*.md`のT05）。
- **人の確認**：日本語の訳の自然さ。用語集の直した文の「枠内」と画面の「上限内」。`state-machines.md`の再試行のうち、非同期推論の既定4試行（既定値は人の判断待ちのまま）。
- **未確認**：Claude Codeの実際の応答（文書のプロンプトの例は型）。Firefox・WebKit。
