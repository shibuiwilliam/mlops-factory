# M9の結果（管理コンソールの使いやすさ、2026-11-27時点）

M9（[m9.md](../plan/m9.md)、[ADR-0073](../adr/0073-console-usability.md)）の結果の記録。**測ったものだけを測定値と書く。** 状態の正本は`tasks/<ID>.yaml`（status）と`tasks/evidence/<ID>.json`で、この文書はそれを写す。作業木の変更は未コミット（evidenceの`git_dirty`は`true`）。日付は、evidenceの`ended_at`をJST（UTC+9）にしたもの。

この文書は、T09（M9の全件回帰）の前に作られ、T09の後に§9へ結果を書き足した。T09は4回実行し、1回目と3回目は失敗した（どちらも1件のテスト。1回目はREADME.mdの1行の印の欠落、3回目はこの文書のK07の件数が証拠と合わなかった）。直して再実行し、4回目で通った。経緯は§9にそのまま残す。

## 結論

| 問い | 結果 |
|---|---|
| M9のtaskは完了したか | H11・Y12〜Y20・Y22・Y23・K07・T09の**14件がdone（証拠あり）**。Y21は依頼者の決定で取り下げ（欠番）。M9のtodoは0件（`docs/dev/plan/status.md`の集計：全体done 116、todo 0） |
| 全件回帰（T09）は通ったか | はい。offlineのpytest（`-n 8 tests`）と`factory check`が終了コード0で、T09-S1〜S4がすべて通った（`tasks/evidence/T09.json`：pass、2026-11-27 03:59 JST）。試行は4回で、1回目と3回目は失敗し、直して再実行した（§9）。範囲はoffline（実ブラウザの検査は含まない。それはY23の範囲） |
| 管理コンソールはログインを要するか | いいえ。ログインは廃止した（`POST`・`DELETE /api/session`、session cookie、`--require-login`、フロントのSign in・token欄は無い）。閲覧も操作も認証なし（Y20・Y22。ADR-0073 決定1・2） |
| 操作は誰として行われるか | 起動時に1つ解決した主体（`--as <actor-id>`、または登録済みの人のactorが1件だけならそれ）。解決できなければ閲覧のみで起動する（Y20・Y22） |
| このMacの任意のプロセスが操作できるか | **はい。** `127.0.0.1:8300`に届く任意のプロセス（agentの`curl`を含む）が、解決された主体として操作できる。受け入れた限界（ADR-0073 決定の記録 D-3）。防げないもの（人かagentかの区別、agentの自己承認）は、hookの補助を除き、技術的には防げない |
| permitはコンソールから操作できるか | いいえ。閲覧のみ。発行・失効は`factory permit issue`・`factory permit revoke`（CLI）と、`factory permit serve`の審査画面（:8200）（Y20・Y22・Y19） |
| 実ブラウザで確かめたか | はい。Y23のchromium r1254（headless）で`factory console-e2e`が26検査すべて通った（Y23、`tasks/evidence/Y23.json`）。Firefox・WebKit・macOS以外は未確認 |
| 受入評価を実行したか | いいえ。M9は受入評価を実行しない。評価基準・承認policy・予算上限・契約v1・M5の証拠は変えていない |

## 1. task ごとの状態

| task | 内容 | 状態 | 証拠（`tasks/evidence/<ID>.json`） | 完了日（JST） |
|---|---|---|---|---|
| H11 | M9の土台（milestone M9、planの検査、v1ガード、カバレッジ） | done | pass。S1 4/4、S2 191/191 | 2026-11-23 |
| Y12 | 数値・日時の整形、ライトのテーマ | done | pass。S1 27/27、S2 27/27、S3 39/39。`console-check` exit 0 | 2026-11-24 |
| Y13 | 説明チップと用語集 | done | pass。S1 40/40、S2 49/49、S3 51/51。`console-check` exit 0 | 2026-11-24 |
| Y14 | Projectの絞り込み（backend） | done | pass。S1 405/405、S2 445/445、S3 40/40 | 2026-11-24 |
| Y15 | Project・Modelの選択（frontend） | done | pass。S1 46/46、S2 37/37、S3 37/37。`console-check` exit 0 | 2026-11-24 |
| Y16 | 図の部品（手書きSVG） | done | pass。S1 69/69、S2 69/69、S3 48/48。`console-check` exit 0 | 2026-11-24 |
| Y17 | 図を各画面へ適用 | done | pass。S1 59/59、S2 12/12、S3 47/47。`console-check` exit 0 | 2026-11-26 |
| Y18 | 詳細画面と相互リンク | done | pass。S1 25/25、S2 26/26、S3 26/26。`console-check` exit 0 | 2026-11-24 |
| Y19 | Getting Started | done | pass。S1 43/43、S2 61/61、S3 43/43。`console-check` exit 0 | 2026-11-26 |
| Y20 | ログインの廃止と認証なしの操作（backend） | done | pass。S1 17/17、S2 46/46、S3 73/73 | 2026-11-24 |
| Y22 | 同（frontend） | done | pass。S1 22/22、S2 26/26、S3 22/22。`console-check` exit 0 | 2026-11-24 |
| Y23 | 実ブラウザ検査・security検査 | done | pass。S1 10/10、S2 21/21。`console-check` exit 0、`console-e2e` exit 0（26検査） | 2026-11-26 |
| Y21 | 認証なしのpermit操作 | 取り下げ | 依頼者の決定。taskファイルは削除（欠番）。permitはコンソールから外した | — |
| K07 | 文書の整備（ADR・設計・利用者向け手順・README・結果の記録） | done | `make verify TASK=K07` 終了コード0（K07-S1 243/243。`tasks/evidence/K07.json`：pass） | 2026-11-26 |
| T09 | M9の全件回帰 | done | pass。pytest（offline）exit 0、`factory check` exit 0。S1 3265/3265、S2 2058/2058、S3 87/87、S4 157/157。試行は4回（1回目・3回目は失敗。§9） | 2026-11-27 |

`tasks/evidence/*.json`の`git_dirty`は、すべて`true`（作業木は未コミット）。H11・Y01〜Y20・Y22・Y23・K07の証拠は、2026-11-26・27に`factory task sweep`で再検証した後のものである（完了日の列は、最初に完了した日）。

## 2. 測定した値（出所つき）

| 項目 | 値 | 出所 |
|---|---|---|
| H11-S2の検査数 | 191/191 | `tasks/evidence/H11.json`（2026-11-27のsweepによる再検証後の値。完了時は188/188で、引継ぎの「189/189」は誤りだった。証拠を採った） |
| Y23の検査数 | S1 10/10、S2 21/21 | `tasks/evidence/Y23.json` |
| Y23の`console-e2e` | 26検査が通った。7 つの spec ファイル（`m9.spec.ts` 8、`m9-self.spec.ts` 5、`open.spec.ts` 4、`attack.spec.ts` 3、`agent.spec.ts` 2、`flow.spec.ts` 2、`scan.spec.ts` 2）。chromium r1254（Playwright 1.65.0、Node 22.14.0） | `tasks/evidence/Y23.json` の `factory console-e2e` の log（`.factory/evidence/Y23/logs/`） |
| Y23の`console-check` | exit 0 | `tasks/evidence/Y23.json` |
| T09の全件回帰（4回目、最終。通った） | pytest 5567件が通った（1155.0秒、終了コード0）、`factory check` 終了コード0（333.4秒）、証拠全体のwall 1489.7秒（共通期限1800秒の内）。T09-S1 3265/3265、S2 2058/2058、S3 87/87、S4 157/157 | `tasks/evidence/T09.json`、ローカルの`.factory/evidence/T09/logs/` |
| T09の1回目（失敗） | pytest 5562件のうち1件が失敗（5561件が通った）、`factory check`も終了コード1（同じ1件）。wall 1480.2秒 | `.factory/evidence/T09/verify-20261126T163156456264Z-13332e69.json`（ローカルの証拠。`tasks/evidence/`には残らない） |
| T09の2回目（通ったが無効） | pytest 5562件が通った、`factory check` 終了コード0。wall 1473.2秒。**CLAUDE.mdの編集で証拠が古くなった**（ADR-0064。CLAUDE.mdは、証拠の対象のコード） | `.factory/evidence/T09/verify-20261126T165720150531Z-9f277f89.json`（ローカル） |
| T09の3回目（失敗） | pytest 5567件のうち1件が失敗、`factory check`も終了コード1（同じ1件）。wall 1469.2秒 | `.factory/evidence/T09/verify-20261126T183347857353Z-e0b89796.json`（ローカル） |
| 各taskの検査の件数 | 1の表を参照 | 各 `tasks/evidence/<ID>.json` |
| 実ブラウザの確かめの範囲 | Project選択、説明チップ、数値と日時、ライトの配色、リンクの遷移、Getting Started、認証なしの操作（確認の段） | Y23の`m9.spec.ts`（1）〜（9）、`open.spec.ts` |
| 確認の段の待ち時間 | ページの時計で500 ms以上（Y23の計測。`CONFIRM_DELAY_MS`は600 ms） | Y23の検査（`m9.spec.ts` (9)） |
| 候補の探索の値の丸め | fixtureの探索の値を0.61から0.6123456に変えた（実画面で丸めを確かめるため） | オーケストレータの記録（Y23の作業。evidenceには記録されていない） |
| 用語集の項目数 | Y13時点で476、2026-11-26時点で538（`console/src/glossary/entries/*.json`の総数） | 作業木の集計 |

## 3. 実装した範囲

- **表示（Y12）**：小数部が4桁以上の数は、小数第3位で四捨五入する（10進の文字列で丸め、末尾の0は削る）。丸めると0になる0でない値は`<0.001`と示す。正確な値は表示のtitleとdata属性に残す。日時は`yyyy-mm-dd hh:mm:ss (timezone)`。配色はライトのみ。
- **説明（Y13）**：用語集（`console/src/glossary/entries/*.json`。意味・見方・注意・出典）と説明チップ。全画面の見出し・項目名・状態・指標・操作に、チップか表の凡例を付けた。網羅の検査がある。
- **絞り込み（Y14・Y15）**：読取りAPIに任意の`project`（6ケース）と`model`（そのケースのモデル）。閉じた語彙で、不正な値は422。応答の`scope`が、絞れた範囲か全体かを示す。選択はURLの問い合わせだけに持つ（サーバーには保存しない）。ケースに属さない情報（kill switch、全体の予算）は絞らず、「全体の情報（Projectで絞られません）」と示す。Projectは台帳の新しい実体ではない。
- **図（Y16・Y17）**：`console/src/charts/`の手書きSVG部品（棒の比較と信頼区間、試行の推移、メーター、段階の流れ、系統図、Blue/Greenの図、状態の時系列）。外部ライブラリは足していない。各画面にAPIが持つ値だけを使って適用した。すべての図に、同じ値の表への切替えがある。測っていない値は0として描かない。
- **詳細とリンク（Y18）**：`ResourceLink`と詳細画面（`/cases/:case`、`/models/:digest`、`/releases/:release`、`/permits/:permit`、`/pipelines/:workflow`、`/experiments/:request`、`/jobs/:job`）、パンくず。リンクは`?project=`を保つ。by-idの読取り経路を6本足した（`tasks/Y18.yaml`の注記）。
- **Getting Started（Y19）**：`/getting-started`をナビの先頭に置いた（ナビは13項目）。できること・できないこと、案内、画面の地図、読み方、操作のしかた。操作の役割は`contracts/policy/operations.yaml`と照合する試験がある。
- **操作（Y20・Y22）**：ログインを廃止した。`POST`・`DELETE /api/session`、session cookie、`--require-login`、操作ごとのtoken再認証、フロントのSign in・token欄を削除。`stop`・`resume`・`cancel_job`・`cancel_workflow`・`review_decide`を、認証なしで、起動時に解決した主体として`policy.decide`に通す。監査は`via=console_open`。permitの`preview`・`issue`・`revoke`の操作は削除した（閲覧は残す）。Host・Origin・CSRF（二重送信）・CSP・loopbackのbind・冪等性・監査のfail closed（`stop`を除く）は維持した。画面は、主体が解決できていれば常時の警告帯（「Operations are open」）と確認の段を出し、解決できていなければ「Operations are not available on this console: it has no operating actor, so every control is disabled.」と出す。
- **実ブラウザ・security検査（Y23）**：chromium r1254のe2eで26検査（上の表）。security検査は、攻撃（不正Host・cross-origin・CSRFなし）の拒否、通った書込みの監査（`via=console_open`。cancel_job・cancel_workflow・review_decideの意図と結果の行を含む）、生データ・秘密・tokenの走査、ADR-0073の限界の明示を確かめる。
- **Y23の審査で見つかった欠陥**：読取り専用で起動したコンソールの操作の画面が「Operations are open」と出していた。オーケストレータが修正した（`console/src/views/Operations.tsx`。出所はオーケストレータの記録で、evidenceには無い）。Y22の検証（S1 22/22、S2 26/26、S3 22/22。`console-check` exit 0）は、`factory task sweep`の中で行われた（2026-11-26T15:07〜15:11Z。Y20と同じcode digest）。Y23の証拠は別のcode digestで、Y22の後にコードが変わっている。この修正の**後に**Y22を再検証したことは、証拠からは確認できず、この文書は主張しない。その後の全件回帰T09は通った（§9）。

## 4. 実装しなかった範囲・確かめていない範囲

- **候補の詳細のdev指標の棒は描いていない。** 候補の記録に、dev指標も信頼区間も実験のidも無い。描くと推定になるので、「描いていない」と画面に書き、探索の画面へ案内する（Y17）。
- **fixtureに系列が無い図は、描画を確かめていない。** Release（Blue/Green）、監視・人、非同期job（Inference jobs）、releaseの詳細の図は、fixtureに系列が無いので、「データが無い」の表示だけを確かめた（Y23の記録）。
- **ホバーで開くチップ：** 2フレームより遅れて開く場合は検出できない（Y23の記録）。
- **Firefox・WebKit・macOS以外。** 確かめていない。実ブラウザはheadless chromium r1254（macOS arm64）だけ。
- **Y17の「保持された（retained）」状態。** 実バックエンドで出るかは、確かめていない（fixtureでは確かめきれていない可能性がある）。
- **permitのコンソールからの操作。** 作っていない（Y20・Y22。ADR-0073 決定4）。
- **画面の言語切替。** 無い。画面の名前は英語、説明（ⓘ）は日本語。
- **Project。** ケースの絞り込みだけ。複数のケースをまとめる単位は無い。
- **Y14の既知の限界。** `/api/cases`・`/api/overview`・`/api/ledger/budget`・`/api/kill-switch`は`limit`・`offset`を受け付けるが無視する（no-op。引継ぎ 2026-11-24 の記録）。解決は、その試験を直して、no-opを削除すること。

## 5. 限界

- **D-3（受容した限界）。** 同じMac上の任意のプロセスが、解決された主体として操作できる。HTTPだけでは、人とagentの`curl`を区別できない。agentによる自己承認は、技術的には防げない（ADR-0073 決定の記録 D-3。人が受け入れた）。
- **hookは補助。** Claude Codeのhook（`harness/hooks.py`の`console_write_attempt`）は、agentの直接のPOSTを補助的に拒むだけで、`bash -c`などで迂回でき、誤検知もある。保証ではない。
- **主体は登録ファイルから決まる。** 登録ファイル（`.factory/operator/tokens/actors.json`、0600）は、同じユーザーのプロセスが編集できる。自動で選ばれた主体は、起動時に表示する（`auto_selected`）。
- **`--require-login`は無い。** ログインへ戻す手段は無い。ポートの転送は禁止（コンソールはloopbackだけに束縛する。転送の検査は、利用者の責任）。
- **`business_owner`の主体。** 一人だけ登録すると、主体として解決され、画面は「Operations are open」と出る。しかし、5つの操作は役割の表で403になる（`business_owner`は permit の審査の役割）。`contracts/policy/operations.yaml`で、停止・解除・取消は`model_operator`・`factory_admin`、reviewは`reviewer`。
- **用語集の日本語。** 設計文書との照合は行ったが、人の確認が要る（Y13の結果）。出典のうち設計05〜11は見出し（H1）止まり（Y13の結果）。
- **旧い契約を固定していた試験。** ログイン・`--require-login`・permitの操作を固定していた試験（Y01・Y06〜Y11、e2e、scenarios）の書換えは、Y23・K07・sweepの過程で済ませた（Y07・Y10のブラウザ検査、Y04のby-id経路など）。`factory task sweep`でY01〜Y20・Y22を、編集の止まった状態で再検証し、全件doneになった（2026-11-27。スリープ中に時計が飛んだ1回の失敗は`caffeinate`で再実行して解消）。その後のT09で、全件を確かめた（§9）。
- **Y22の再検証。** Y22の検証（S1 22/22、S2 26/26、S3 22/22。`console-check` exit 0）は、sweepの中で行われた（2026-11-26T15:07〜15:11Z）。Y23の証拠とはcode digestが異なり、Y23の審査で見つかったOperations.tsxの修正の**後に**Y22を再検証したことは、証拠からは確認できない。その後の全件回帰T09は通った（§9）。
- **試験の安定性。** 時間に依存する一部のfrontend試験（`console/src/api/polling.test.tsx`、TrendLineの試験）は、並列の負荷が高いと失敗しうる（引継ぎと Y23 の記録）。T09の1回の実行（§9）では失敗しなかったが、再発しないとは言えない。この過程で、pollingの試験は再試行（2回まで）と頻度の相対比較に、TrendLineの試験は上限15秒に直した。MacBookのスリープは壁時計の試験を壊すので、長い検査は`caffeinate`の下で行う。
- **監査は外部のWORMではない。** application上の追記専用の記録。

## 6. 未解決の所見

| ID | 所見 | 扱い |
|---|---|---|
| M9-1 | 旧い契約を固定していた試験の書換えと、done taskの`factory task sweep`による再検証は済んだ（Y01〜Y20・Y22）。全件回帰T09も通った（2026-11-27 03:59 JST） | 解決（§9） |
| M9-2 | Y14の`limit`・`offset`の無視（4本のAPI） | 既知の限界。解決はtests/integration/test_y08の修正とno-opの削除 |
| M9-3 | Y17の「保持された（retained）」状態が実バックエンドで出るか | 未確認。Y23の範囲外 |
| M9-4 | 用語集の日本語の確認、設計05〜11の出典（H1止まり） | 人の確認が要る（下の7） |
| M9-5 | fixtureに系列が無い図（Release Blue/Green、監視・人、非同期job、releaseの詳細）の描画 | 未確認。「データが無い」の表示だけを確かめた |
| M9-6 | 負荷時の試験の揺れ（TrendLine・polling の時間の試験） | T09の1回では失敗しなかった（§9）。再発の可能性は残る。負荷の低いときに、`caffeinate`の下で単独で実行するのが望ましい |

## 7. 人の決定が未了の事項

| 事項 | 現状 | 決定の入口 |
|---|---|---|
| 用語集の日本語 | 設計文書と照合済み。人の確認が要る | 人が読む（Y13の結果） |
| 設計05〜11への出典 | H1止まり。節への付け替えは未実施 | 人が決める（節への付け替えを行うか） |
| T09の期限 | `make verify`の共通期限は1800秒。T07は負荷時に足りないおそれがあった（T07で確認。引継ぎ 2026-11-24）。T09は最終の実行がwall 1489.7秒で通った（期限内。ただし余裕は約310秒） | 回帰taskの期限を延ばすか（保護path。人の決定） |
| commit | 作業木は未コミット（`git_dirty`は`true`。T09の後も未コミット） | 依頼者が決める |
| M5の候補のcode固定 | M7・M8・M9のコード変更で、M5の候補は受入の再実行に再固定か復元が要る（DEVELOPMENT.md） | 再固定（新候補）か、codeの復元か（人の決定） |
| permitのコンソールからの操作 | 作っていない。再び求めるときは新しいADRと新しいtask id | 依頼者の決定 |

## 8. 次の操作

1. M9のtaskは、すべてdoneである（todoは0件）。残りは、依頼者の決定だけ（上の7）。
2. 回帰の後に`tasks/**`・`status.md`・`handoff/`・`report/`以外を編集したら、T09を再実行する（ADR-0064）。この文書と[引継ぎ](../handoff/2026-11-27-m9.md)は`report/`・`handoff/`なので、編集してもT09の再実行は要らない。
3. 人の決定（上の7）：用語集の日本語、設計05〜11への出典、T09の期限、M5の候補のcode固定、permitのコンソールからの操作。
4. Gitへのcommitは、依頼者の依頼があってから行う。

## 9. T09の結果

**合格（pass）。** T09（M9の全件回帰）は、2026-11-27 03:59 JST（`ended_at`）の4回目の試行で通った。正本は`tasks/evidence/T09.json`（status: pass、reasons: 空）と`tasks/T09.yaml`（status: done）。

| 検査 | 終了コード | 件数 | 実時間 |
|---|---|---|---|
| pytest（offline、全tier。`-n 8 tests`） | 0 | 5567件が通った。T09-S1 3265/3265、S2 2058/2058、S3 87/87、S4 157/157 | 1155.0秒 |
| `factory check`（format・lint・types・schema drift） | 0 | — | 333.4秒 |
| 証拠全体（wall） | — | — | 1489.7秒（共通期限1800秒の内。余裕は約310秒） |

**試行は4回だった。**

| 回 | 時刻（JST、`ended_at`） | 結果 | 原因と対応 |
|---|---|---|---|
| 1 | 2026-11-27 01:31 | 失敗（1件） | `tests/unit/test_materials.py::test_user_docs_do_not_depend_on_dev_docs`。README.md:41が、開発者向けの`docs/dev/plan/m9.md`を「（開発者向け）」の印なしで指していた（利用者向けの文書から開発者向けの文書への参照）。pytestと`factory check`が同じ検査で終了コード1。K07の検査は文書の一部しか見ず、この規則は全件回帰で初めて捉えた。印を付け、K07を再検証し、再実行した |
| 2 | 2026-11-27 01:57 | 通った（のちに無効） | 通ったので`factory task done T09`を記録した。その後、CLAUDE.mdの§8の見出しの「進行中」を直したため、証拠が古くなった（ADR-0064。CLAUDE.mdは、証拠の対象のコード）。T09を再実行することにした |
| 3 | 2026-11-27 03:33 | 失敗（1件） | `tests/unit/test_k07_m9_docs.py::test_the_numbers_in_the_documents_equal_the_evidence`。この文書が、K07のS1を239/239と書いていたが、引継ぎを加えた後のK07の証拠は243/243だった。件数を直した（引継ぎ・この文書だけが引用していた） |
| 4 | 2026-11-27 03:59 | **通った（最終）** | `factory task done T09`を記録し、`tasks/evidence/T09.json`が、この回の証拠 |

3回の失敗と無効は、いずれも製品のコードの不具合ではなく、文書・記述の食い違いだった。2回目・3回目の原因は、「回帰の後に、コードの扱いのファイルを編集した」ことと、「文書が引用する件数が、証拠の最新値に追従していなかった」ことである。

- **機械の状態（オーケストレータの記録。evidenceには無い）：** 再実行は`caffeinate`の下で行い、他のプロセスによる機械の負荷は約5だった。

**範囲（正直な限界）。**

- offlineの検査だけ。実ブラウザの検査（`factory console-e2e`）はT09の範囲外で、Y23（chromium r1254、headless、macOS arm64、26検査）の記録による。
- Firefox・WebKit・macOS以外は確かめていない。
- 受入評価は実行していない（M9の範囲外）。
- 4回目の1回の実行の結果。通ったことは、この1回の実行について言う。
