# M8の結果（2026-11-23）

M8（[m8.md](../plan/m8.md)、[ADR-0072](../adr/0072-console-open-read.md)）の結果の記録。**測ったものだけを測定値と書く。** 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`で、この文書はそれを写す。作業木の変更は未コミット（evidenceの`git_dirty`は`true`）。

> **2026-11-26の注記（M9）：** この表のコンソール系task（Y01〜Y11など）の検査数と所要秒は、M9のログイン廃止に伴う試験の書き直しの後、`factory task sweep`で再検証した**後の値**である（`tasks/evidence/<ID>.json`が正本）。Y08〜Y11の検査数と所要秒は完了時（2026-11-23）の値と異なる。完了時の値は残していない（evidenceは再検証のたびに上書きされる）。

## 結論

| 問い | 結果 |
|---|---|
| M8のtaskは完了したか | **7件すべてdone（証拠あり）。** H10・Y08・Y09・Y10・Y11・K06・T08。K06は`make verify TASK=K06` 終了コード0（K06-S1 97/97）。T08（M8の全件回帰）は2026-11-23の2回目の`make verify TASK=T08`が終了コード0（pytest 1035.1秒、`factory check` 143.2秒、合計1178.7秒。S1 2568/2568、S2 1542/1542、S3 87/87、S4 66/66）で通過し、`factory task done T08`で記録した（`tasks/evidence/T08.json`：pass、`git_dirty`はtrue）。1回目は終了コード2（約1086秒、pytest 4260 passed・3 failed）で、原因は文書の整合性の3件（K06のdone化に追随していない結果・引継ぎの記述が2件、設計14の新しい表が§2の列数の規則に合わない1件）だった。直して再実行した。状態の正本は`tasks/<ID>.yaml`、結果は`tasks/evidence/<ID>.json` |
| 管理コンソールは、トークンなしで開けるか | はい。`factory console serve`を起動してブラウザで`http://127.0.0.1:8300/`を開くと、ログインなしで全画面が読取り専用で見える（画面の実装はY09、実ブラウザでの確認はY10。headless chromium r1254で確認） |
| 書込みは認証なしになったか | いいえ。停止・解除・取消・permit・reviewは従来どおり、actor tokenでのログイン・CSRF・Origin・人の役割を要する。匿名の書込みは401、agentは403（Y08・Y10） |
| 従来の動きに戻せるか | はい。`factory console serve --require-login`で、閲覧にもログインを要する従来のdefault denyに戻る（Y08・Y10） |
| 受入評価を実行したか | いいえ。M8は受入評価を実行しない。評価基準・承認policy・予算上限・契約v1・M5の証拠は変えていない |

## 1. task ごとの状態

| task | 内容 | 状態 | 証拠（`tasks/evidence/<ID>.json`） | 主な実行 |
|---|---|---|---|---|
| H10 | M8の土台（milestone M8・planの検査・v1ガードの更新） | done | pass、H10-S1 4/4、H10-S2 182/182 | pytest（`tests/unit/test_h10_m8_foundation.py` ほか） |
| Y08 | backend：読取りをセッションなしで許す（書込みは従来どおり） | done | pass、S1 13/13、S2 34/34、S3 47/47。`make verify TASK=Y08` 終了コード0 | pytest |
| Y09 | frontend：ログインなしで開いて全画面が見える（操作の時だけログイン） | done | pass、S1 11/11、S2 19/19、S3 8/8。`make verify TASK=Y09` 終了コード0（`factory console-check` ok） | pytest、`factory console-check` |
| Y10 | 実ブラウザ検査・security検査（認証なし閲覧） | done | pass、S1 9/9、S2 18/18。`make verify TASK=Y10` 終了コード0（`factory console-check` ok、`factory console-e2e` ok） | pytest、`factory console-check`、`factory console-e2e` |
| Y11 | actor未登録でも閲覧の起動ができる（K06で見つかった漏れ） | done | pass、S1 14/14、S2 48/48。`make verify TASK=Y11` 終了コード0。独立レビュー（Sonnet・敵対的）で重大・中の指摘なし | pytest（`tests/integration/test_y11_open_start.py`、`tests/unit/test_y11_open_start.py` ほか） |
| K06 | 文書の整備（ADR・設計・利用者向け手順・README・結果の記録） | done | pass、K06-S1 97/97。`make verify TASK=K06` 終了コード0。`tests/unit/test_k06_m8_docs.py`（文書と実装・証拠の一致を検査。状態を断定しない書き方を要求） | この文書、ADR、設計、利用者向け手順、引継ぎ |
| T08 | M8の全件回帰 | done | pass。2回目：終了コード0、pytest 1035.1秒、`factory check` 143.2秒。S1 2568/2568、S2 1542/1542、S3 87/87、S4 66/66。1回目は終了コード2（文書の整合性の3件。直して再実行） | `tasks/evidence/T08.json`、`make verify TASK=T08` |

## 2. 測定した値（出所つき）

| 項目 | 値 | 出所 |
|---|---|---|
| H10-S2の検査数 | 182/182 | `tasks/evidence/H10.json` |
| Y08の検査数 | S1 13/13、S2 34/34、S3 47/47 | `tasks/evidence/Y08.json`、`make verify TASK=Y08` の終了コード0 |
| Y09の検査数 | S1 11/11、S2 19/19、S3 8/8。vitest 497 passed・37 skipped（2026-11-23に手元で再実行。evidenceにはvitestの件数がない） | `tasks/evidence/Y09.json`、`make verify TASK=Y09` の終了コード0 |
| Y10の検査数 | S1 9/9、S2 18/18 | `tasks/evidence/Y10.json` |
| Y11の検査数 | S1 14/14、S2 48/48 | `tasks/evidence/Y11.json`、`make verify TASK=Y11` の終了コード0 |
| Y10の`console-e2e` | PASS。14 spec（agent 2、attack 3、flow 2、open 3、require-login 1、scan 3）がすべて ok。chromium r1254、Playwright 1.65.0、Node 22.14.0、macOS arm64、headless | `tasks/evidence/Y10.json` の `factory console-e2e`（log `.factory/evidence/Y10/logs/` の2番目のlog） |
| Y10の`console-check` | exit 0（build・check:api・dist ほか） | `tasks/evidence/Y10.json` の `factory console-check`（log の `console-check: PASS`） |
| 読取りの許可リスト | GET routeは24本。許可リストの試験で固定 | `tests/integration/test_y08_console_open_read.py::test_the_get_routes_are_the_reviewed_allowlist` |
| verifyの実時間（evidenceの`wall_seconds`） | H10 5.7 s、Y08 19.3 s、Y09 354.0 s、Y10 174.4 s、Y11 36.4 s。機械の負荷によって変わる目安 | 各 `tasks/evidence/<ID>.json` の `resources` |
| 匿名の応答（K06の確認） | `GET /api/me` 200（`authenticated: false`、`read_only: true`、`actor_id: "(anonymous)"`）。`GET /api/health` 200。`GET /api/csrf` 401。匿名の書込み 401 | K06の作業中に、fixtureのprojectで`create_app`を直接呼んで確かめた（repoの記録・テストには入っていない） |
| `console/dist`が無いときの`/`（K06の確認） | 404（`not_found`）。`--require-login`では401（`not_authenticated`） | 同上。M7の記録（401）は閲覧に認証が要った時点のもの |

## 3. 実装した範囲

- **閲覧は認証なし（既定）。** `GET`・`HEAD`の`/api/*`（OpenAPI文書を含む）とUIは、セッションなしで応答する。匿名の閲覧者は読取り専用で、台帳・監査のactorとして記録されない。HEADに応答するのは`/api/health`だけ。
- **見える内容は増やさない。** ログイン後と同じ内容。生のSMS・画像・顧客履歴・評価ラベル・秘密・tokenは、匿名でも応答と画面に出ない（Y08-S1、Y10）。
- **書込みは従来どおり。** セッション・CSRF・Origin・人の役割を要する。匿名の書込みは401（書込みの処理に届かない）、agentとserviceは403（`read_only_role`）。
- **`--require-login`。** 読取りにもセッションを要する従来のdefault denyに戻す。起動時の表示が切り替わる。
- **残した防御。** Host検査（DNS rebinding。読取りも403 `bad_host`）、CORSなし、CSP（`default-src 'self'`）、response model（未知の項目を拒否）、本体サイズの上限、loopbackだけにbind。
- **画面。** 未ログインでも全画面を読取り専用で表示する。Sign in は操作のためのログインを開くパネルで、tokenは一度だけ送り、ブラウザに保存しない。操作の部品は未ログインでは無効で、理由を示す。Sign outで匿名の閲覧に戻る。

## 4. 実装しなかった範囲・計画との違い

- **T08（全件回帰）は通過した（2026-11-23の2回目）。** T07の後に変えたコード（M7のT07の後の`canonical`・M8のコンソール）を含む、今のツリーの全件の回帰である。実ブラウザ検査の範囲はY10のとおり（chromium r1254・macOS arm64だけ）。
- **Firefox・WebKit、Intel Mac・他のOSは未確認。** 実ブラウザの確認はheadless chromium r1254（macOS arm64）だけ。
- **loopback以外からの接続、リモート接続、複数利用者は範囲外。**
- **日本語化は未実施。** UIの文言は英語のまま。
- **actor idの検証規則は未実施。** `approval/tokens.py`の`register_actor`は任意の文字列を受ける。匿名の閲覧者の`(anonymous)`は、そのactorのログインを拒否する形で扱う。本来の解決は`register_actor`に検証規則を足すことで、保護pathの外の別の変更として提案する（K06では実施しない）。
- **計画との違い（決めたこと）。** `--require-login`は計画どおり。計画に無かったのは、匿名の閲覧者の応答の`actor_id`の値（`(anonymous)`）と、その扱い（台帳のactorとして登録できない形）。
- **起動の前提（Y11で変えた）。** 既定の閲覧モードでは、actorの登録ファイルが無い・空でも起動し、全画面を読取り専用で見せる。ログインと書込みは401。起動時に登録の案内を出す。後から`factory permit actor-add`で登録すると、再起動なしでログインできる（実サーバで確認）。`no_actors`（終了4）は`--require-login`のときだけ。K06で文書化の途中に見つかった漏れで、Y11として直した。
- **登録ファイルの検査（Y11）。** あるのに壊れている・権限が0600でない登録ファイルは、従来どおり起動を拒否する（改ざんや誤設定の兆候を黙って通さない）。運用中は、ログインと書込みのたびに登録ファイルを検査し、壊れた・緩くなった場合はログインと書込みを503 `registry_unavailable`で閉じる。読取りは匿名として200のまま。
- **dist無しのときの応答が変わった。** M7の利用者向け文書は401（`not_authenticated`）と書いていたが、閲覧が認証なしになった後は404（`not_found`）になる。利用者向けの手順は直した（K06の確認）。

## 5. 限界

- **閲覧の範囲が広がる。** `127.0.0.1:8300`に接続できる、同じMacのどのprocess・どのOSユーザーも、コンソールが出す内容（集計・状態・digest。生データは含まない）を読める。`native`では同一UIDのprocessがtokenのファイルも読めたので、同一UIDの範囲では差は小さい。別のOSユーザーがいるMac、またはportをloopbackの外へ転送する構成では、`--require-login`を使う（ADR-0072の限界1）。
- **閲覧は監査に残らない。** 監査は書込みと拒否だけを記録する。匿名の読取りに速度制限はない。
- **絶対URI形式のリクエスト**は、authorityが別名でもHostが正しければ、匿名の読取りとして200になる（ブラウザは送らない形。通常の読取り以上のものは出ない）。
- **静的ファイル**：`/api/%2e%2e/...`のような経路で`console/dist`の中のファイルが開くことがある。`dist`の外へは出られない。`dist`は元から配信される公開物で、無害。
- **単一利用者・loopbackのみ。**
- **監査は外部のWORMではない。** application上のappend-onlyの記録（従来どおり）。

## 6. 未解決の所見

| ID | 所見 | 扱い |
|---|---|---|
| M8-1 | （解決済み）T07の後にコードを変えたので、T07の結果は現在のコードの回帰としては使えなかった | T08の全件で再確認した（2026-11-23の2回目、終了コード0） |
| M8-2 | `no_actors`：閲覧だけでも、actorが1件無いと`console serve`が起動しなかった | Y11で解決（既定の閲覧では起動する。`no_actors`は`--require-login`のときだけ） |
| M8-6 | 登録ファイルの検査の限界：`stat`の後に別に読む作りで、所有者（uid）と親ディレクトリの権限は見ない。`tokens/`が0777なら、別のユーザーがrenameで差し込める窓がマイクロ秒の間だけある。正しい0600の実体へのsymlinkは通る | 変更前から同じ。同一UIDの攻撃者は`native`の範囲外（CLAUDE.md §3）。ADR-0072の限界10 |
| M8-3 | actor idの検証規則が無い（`register_actor`）。`actor-add`は任意の文字列を受ける | 別の変更として提案（保護path外） |
| M8-4 | 静的ファイルの経路（`/api/%2e%2e/...`）と、絶対URI形式の扱い | 限界として記録（dist は公開物、通常の読取り以上は出ない） |
| M8-5 | UIの文言は英語。日本語化は未実施 | 人が決める（時期） |

## 7. 人の決定が未了の事項

| 事項 | 現状 | 決定の入口 |
|---|---|---|
| 閲覧のためのactor登録（`no_actors`） | Y11で解決。既定の閲覧は登録なしで起動する。操作には登録とログインが要る | 決定済み（Y11） |
| `--require-login`を既定にするか | 既定は認証なしの閲覧（ADR-0072の決定） | 共有のMacや、外への転送を行うときは`--require-login`で起動する（運用の決定） |
| actor idの検証規則 | `actor-add`は任意の文字列を受ける | `register_actor`に検証規則を足す（保護path外の変更） |
| Firefox・WebKit・Intel Mac・他のOSの確認 | 未確認 | 確認するかどうか |
| T08の期限と負荷 | T08は`make verify`の共通期限（1800秒）の中で動く。T07は負荷の低いときに約1030〜1040秒だった（`tasks/evidence/T07.json`は1029.6秒、M7の記録[m7-results](m7-results.md)は1036秒）。負荷が高いと期限を超えることがある | 回帰taskの期限を延ばすか（保護path。人の決定） |
| M5の候補のcode固定（M7からの継続） | M7・M8のコード変更で、M5の候補は受入の再実行に再固定か復元が要る | 再固定（新候補）か、codeの復元か |

## 8. 次の操作

1. K06の検証：`make verify TASK=K06`（K06-S1の検査、`tests/unit/test_k06_m8_docs.py`）→ `factory task done K06`。
2. （完了）T08（M8の全件回帰）。2026-11-23の2回目で通過した（上の結果）。
3. （完了）T08の結果は`tasks/evidence/T08.json`に残り、この文書と引継ぎに記録した。T08の後に`tasks/**`・`status.md`・`handoff/`・`report/`以外を編集したら、T08を再実行する（ADR-0064）。
4. Gitへのcommitとpushは、人の依頼があってから行う（作業木の変更のまま）。
