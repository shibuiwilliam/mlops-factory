# ADR-0072: 管理コンソールの閲覧を認証なしにする

- 状態：実装済み（2026-11-23）。H10・Y08・Y09・Y10・Y11はdone（Y11はactor未登録でも閲覧の起動ができる。下の「影響」と「結果」）。K06（この文書の整備）とT08（M8の全件回帰）の状態の正本は`tasks/K06.yaml`・`tasks/T08.yaml`、結果は`tasks/evidence/<ID>.json`（この文書は断定しない）。実装の状況の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`。計画は[m8.md](../plan/m8.md)
- 関連：[ADR-0071](0071-management-console.md)（決定3を改める）、[10-security](../../design/10-security.md)、[14-threat-model](../../design/14-threat-model.md)、[17-management-console](../../design/17-management-console.md)
- 仕様：[17-management-console](../../design/17-management-console.md)

> **注記（2026-11-23、[ADR-0073](0073-console-usability.md)で改めた）：** この文書の決定2（書込みはログインを要する）・決定3（匿名の閲覧者とセッション）・決定6（`--require-login`）と、影響・結果の中のログインに関する記述は、ADR-0073 決定1・2・9で**廃止された**。ログイン（`POST`・`DELETE /api/session`、session cookie、`--require-login`）は無く、書込み（停止・解除・取消・review）は認証なしで、起動時に解決した主体の役割で行う。permitの発行・失効はコンソールから外した（ADR-0073 決定4）。実装は2026-11-24に完了した（Y20・Y22）。閲覧の決定1・4・5は変わらない。以下の本文は2026-11-23時点の決定の記録として、そのまま残す。

## 背景

ADR-0071の管理コンソールは、既存のactor token（役割つき）でログインし、HttpOnlyのsession cookieに替えて使う。依頼は「いまは認証認可は不要。コンソールを起動してブラウザで開けば、MLOps Factory全般が見える」ことである。対象は単一利用者のローカルMacで、コンソールは`127.0.0.1`だけにbindする。

一方で、コンソールには書込み（kill switchの停止・解除、workflowの取消、permitの発行・失効、reviewの保留・却下）がある。CLAUDE.md §3は「人が目的・損失仮定・データ権利・基準変更・配備許可を確定する。エージェントの自己承認は拒否する」と定める。書込みまで認証なしにすると、同じMac上のagentが`curl`だけで配備許可を出せる。

## 決定

1. **閲覧は認証なし。** `GET`・`HEAD`の`/api/*`（OpenAPI文書を含む）と静的なUIは、セッションなしで応答する。トークンの入力もログイン画面も要らない。`factory console serve`を起動してブラウザで開けば、全画面（モデル・release・推論・監視・台帳・pipeline・探索・非同期job）が見える。
2. **書込みは従来どおり。** `POST`・`PUT`・`PATCH`・`DELETE`は、有効なセッション（actor tokenでのログイン）、CSRF token、Originの検査、人の役割（agent・serviceは読取り専用）を要する。判定は`policy.decide`が再認証する。ログインは「操作する時だけ」のものになり、画面にはその旨を示す。
   > **注記（ADR-0073）：** この決定2の「有効なセッション（actor tokenでのログイン）」は改められた。ログインは廃止され、書込みは認証なしで、起動時に解決した主体（`--as`、または登録済みの人のactorが1件だけならそれ）の役割で行う。CSRF・Origin・Host・人の役割の検査と`policy.decide`による判定は残る（ADR-0073 決定2・3・5）。
3. **匿名の閲覧者。** セッションなしの読取りは、匿名の読取り専用の閲覧者として扱う。`GET /api/me`は`authenticated: false`と読取り専用を返す。`GET /api/csrf`と`DELETE /api/session`は実のセッションだけ。匿名の閲覧者は、台帳・監査のactorとして記録しない。
   > **注記（ADR-0073）：** セッション（`DELETE /api/session`を含む）と`authenticated`の項目は廃止された（ADR-0073 決定1）。`GET /api/me`は、操作の可否（`can_operate`）と、操作の主体の役割、できない理由を返す。閲覧が匿名の読取りであること、匿名の閲覧者が台帳・監査のactorにならないことは変わらない（監査の行は、操作した主体の`actor=<id>`と`via=console_open`で残る）。
4. **残す防御（変えない）。** Hostがloopback（`127.0.0.1`・`localhost`・`[::1]`と束縛したport）でなければ読取りも403（DNS rebinding対策）。CORSを許可しない。CSP（`default-src 'self'`）。全応答がPydanticのresponse model（未知の項目を拒否）で、生のSMS・画像・顧客履歴・評価ラベル・秘密・tokenを型として持てない。本体サイズの上限。loopback以外にはbindしない。
5. **見える範囲は増やさない。** 認証なしで見える内容は、これまでログイン後に見えていた内容と同じである。agentのtokenでも見えていた範囲を超えない。生データを表示しない原則（ADR-0071 決定6）は、匿名でも同じ。
6. **従来の動作に戻せる。** `factory console serve --require-login`で、読取りにもセッションを要する従来のdefault denyに戻す（共有のMacや、loopbackの外へ公開する前の備え）。既定は認証なしの閲覧。
   > **注記（ADR-0073 決定1）：** `--require-login`は廃止された（フラグは削除。ログインへ戻す手段は無い）。既定は認証なしの閲覧である。共有のMacや転送の構成は、ADR-0073の限界として扱う。

## 却下した案

| 案 | 却下の理由 |
|---|---|
| 書込みも認証なしにする | 同じMac上のagentが自己承認で配備許可・kill switch・workflowの取消を実行できる。CLAUDE.md §3の「エージェントの自己承認は拒否」に反する。依頼の「見える」は、閲覧の開放で満たせる |
| 全体にtokenを要し、起動時にURLへ埋め込んで開く | 依頼は「トークン不要」。URLのtokenは履歴・logに残る |
| 読取り専用の別port・別process | 二重の実装になる（二重の集計を作らない原則）。同じ元データ・同じmoduleを使う入口を1つに保つ |
| 認証の仕組みの削除 | 書込みの検査（役割・CSRF・Origin・監査）はそのまま使う。削除は範囲を広げるだけ |

## 影響

- **backend（Y08）：** `security.ConsoleGuard`のdefault denyを、`GET`・`HEAD`の`/api/*`について外す（`--require-login`では維持）。`routes/read.py`の`Auth`依存と`/api/me`は、匿名の閲覧者を受ける。書込みの検査は変えない。
- **frontend（Y09）：** ログイン画面の全面の壁をなくし、操作の部品（ActionPanel）は未ログインなら無効で理由を示す。OpenAPIから生成したclientを更新する。
  > **注記（ADR-0073 決定1・6）：** 上の「未ログインなら無効」は改められた。Sign in・token欄・ログイン画面・session状態は削除され、操作の部品は、主体が解決できていれば有効である（`GET /api/me`の`can_operate`で決まる）。
- **検査（Y10）：** 実ブラウザでtokenなしに開く検査、匿名の書込み・DNS rebinding・cross-origin・生データの走査。
- **文書（K06）：** ADR-0071の決定3に「ADR-0072で改めた」と注記し、設計17・10・14、利用者向けの手順、README、DEVELOPMENTを更新する。
- **backend（Y11）：** 既定の閲覧モードでは、actor登録ファイル（`.factory/operator/tokens/actors.json`）が無い・空（`{"actors": {}}`）でも起動する。ログインは401 `invalid_credentials`（actorがいないので通らない）、書込みは401（匿名）。起動時に「no actor is registered: viewing only; register one with `factory permit actor-add` to sign in and operate」と表示する。`--require-login`では`no_actors`（終了4）のまま。登録ファイルが**あるのに**壊れている・権限が0600でない・読めない場合は、従来どおり起動を拒否する。運用中は、登録ファイルをログイン・書込みのたびに読んで検査し、壊れた・緩くなった場合はログインと書込みを503 `registry_unavailable`で閉じる（読取りは匿名として200のまま）。
  > **注記（ADR-0073 決定1・3）：** 上のY11の記述のうち、ログイン（`invalid_credentials`）と書込みの401に関する部分は廃止された。書込みは、起動時に主体が解決できなければ403 `no_operating_subject`（理由と対処つき）で拒否される。起動時の案内と、閲覧モードでの起動は残る。
- **契約：** 評価基準・承認policy・予算上限・M5の証拠と契約v1は変えない。変えるのはtaskのmilestone列挙へのM8の追加だけ（H10。M6・M7と同じ前例）。

## 限界

1. **閲覧の範囲が広がる。** これまでは、トークン（`.factory/operator/`の0600のファイル）を持つ同一UIDのprocessだけが読めた。認証なしでは、`127.0.0.1:8300`に接続できるlocalのどのprocess・どのユーザーも、コンソールが出す内容（集計・状態・digest。生データは含まない）を読める。`native`では同一UIDのprocessがtokenのファイルも読めたので、同一UIDの範囲では差は小さい。別のOSユーザーがいるMacや、portをloopbackの外へ転送する構成では差が大きい。その場合は`--require-login`を使う。
   > **注記（ADR-0073）：** `--require-login`は廃止された。閲覧と操作の両方が認証なしになったので、この限界は、ADR-0073の限界（同じMacの任意のプロセスが操作もできる。決定の記録D-3を参照）として読む。
2. ブラウザの別のタブ・別のサイトは、CORSがなくHostが検査されるので、読めない（DNS rebindingを含む）。実ブラウザ（headless chromium）で、別originのページが読めないこと（CORSヘッダなし）と、実のDNS rebindingが`403 bad_host`になることを確認した（Y10）。
3. 監査は、書込みと拒否だけを記録する。閲覧は記録しない。匿名の閲覧者は、台帳・監査のactorとして記録されない。
4. 匿名の読取りに速度制限はない。
5. 静的ファイル：`/api/%2e%2e/...`のような経路で、`console/dist`の中のファイルが開くことがある。`dist`の外へは出られない。`dist`は元から配信される公開物で、無害。
6. 絶対URI形式のリクエストは、authorityが別の名前でもHostが正しければ、通常の匿名の読取りとして200になる。ブラウザはこの形を送らない。通常の読取り以上のものは出ない。
7. actor idの検証規則は`approval/tokens.py`に無い（`actor-add`は任意の文字列を受ける）。匿名の閲覧者のidは`(anonymous)`とし、そのactorのログインを拒否する形にした。本来の解決は`register_actor`に検証規則を足すことで、これは保護pathの外の別の変更として提案する（K06では実施しない）。
8. 単一利用者・loopbackのみ。リモート接続・複数利用者は範囲外。
9. UIの文言は英語（既存どおり）。日本語化は未実施。
10. **actor登録ファイルの検査（Y11）。** 次の性質は、変更前から同じで、Y11で新たに閉じていない。
    - (a) 登録ファイルの検査は`stat`の後に別に読む作りで、検査したファイルと読むファイルが同一とは限らない。所有者（uid）と親ディレクトリの権限は見ない。`.factory/operator/tokens/`が0777なら、別のユーザーがrenameで差し込める窓がある（マイクロ秒）。親ディレクトリの緩い権限は`register_actor`が0700に直す。同一UIDの攻撃者は`native`では範囲外（CLAUDE.md §3）。
    - (b) 登録ファイルや`tokens/`が、正しい0600の実体へのsymlinkなら通る（danglingは拒否）。
    - (c) 画面は「actor未登録」の旨を示さない。ログインは固定の失敗になるだけで、起動時の表示と利用者向けの手順で案内する。

## 結果（2026-11-23）

> **注記（ADR-0073、2026-11-24）：** この節のうち、ログイン（Sign in、session、token）・`--require-login`・操作ごとのtoken再入力に関する記述は、ADR-0073で廃止された。下の記録は、2026-11-23時点の結果としてそのまま残す。現在の状態は[ADR-0073の結果](0073-console-usability.md)にある。

### taskの状態

| task | 状態 | 確認 |
|---|---|---|
| H10（M8の土台） | done | `tasks/evidence/H10.json`：pass（H10-S1 4/4、H10-S2 182/182） |
| Y11（actor未登録でも閲覧の起動） | done | ◎ `make verify TASK=Y11` 終了コード0（S1 12/12、S2 62/62）。`tasks/evidence/Y11.json`：pass。独立レビュー（Sonnet・敵対的）で重大・中の指摘なし。実サーバで、起動後に`factory permit actor-add`で登録すると、再起動なしでそのtokenのログインが通ることを確認（○） |
| Y08（backend：読取りをセッションなしで許す） | done | ◎ `make verify TASK=Y08` 終了コード0（S1 13/13、S2 55/55、S3 68/68）。`tasks/evidence/Y08.json`：pass |
| Y09（frontend：ログインなしで全画面が見える） | done | ◎ `make verify TASK=Y09` 終了コード0（`factory console-check` ok。S1 12/12、S2 20/20、S3 8/8）。`tasks/evidence/Y09.json`：pass |
| Y10（実ブラウザ検査・security検査） | done | ◎ `make verify TASK=Y10` 終了コード0（`factory console-check` ok、`factory console-e2e` ok（14 spec）、S1 10/10、S2 20/20）。`tasks/evidence/Y10.json`：pass |
| K06（この文書の整備） | 状態は`tasks/K06.yaml`が正本 | K06-S1の検査は`tests/unit/test_k06_m8_docs.py`。結果は`tasks/evidence/K06.json`（この文書は断定しない） |
| T08（M8の全件回帰） | 状態は`tasks/T08.yaml`が正本 | 結果は`tasks/evidence/T08.json`。この文書は結果を主張しない |

### 実装した範囲

- `GET`・`HEAD`の`/api/*`（OpenAPI文書を含む）とUIを、セッションなしで応答する。匿名の閲覧者の`GET /api/me`は`authenticated: false`・`read_only: true`を返す。
- 閲覧で見える内容は、ログイン後と同じ（増えない）。生のSMS・画像・顧客履歴・評価ラベル・秘密・tokenは、匿名でも応答・画面に出ない（Y08-S1、Y10）。
- 書込みは従来どおり（セッション・CSRF・Origin・人の役割。匿名の書込みは401、agentは403）。
- `--require-login`で、読取りにもセッションを要する従来のdefault denyに戻せる。
- 画面：未ログインでも全画面を読取り専用で表示する。操作の部品は未ログインでは無効で、理由を示す。「Sign in」で操作のためのログインを開く。tokenはブラウザに保存しない（Y09）。
  > **注記（ADR-0073）：** 「Sign in」は廃止された。
- actor未登録での起動（Y11）：登録ファイルが無い・空でも既定の閲覧モードで起動し、全画面を読取り専用で見せる。起動時に登録の案内を出す。登録すれば再起動なしでログインできる。壊れた・権限が緩い登録ファイルは起動を拒否し、運用中はログインと書込みを503で閉じる。
- 残した防御：Host検査（DNS rebinding）・CORSなし・CSP（`default-src 'self'`）・response model・本体サイズの上限・loopbackだけにbindする。

### レビューで見つかり直した点

- Y08：独立レビュー（Sonnet・敵対的）で重大・中の指摘なし。低の4件（匿名のactor id、`role`のnull、GETの許可リスト、HEADの記述）を直し、verifyを再実行して通した。
- Y09：独立レビューで中1件（ログインのtokenがquery cacheのmutationに残る）と低の指摘を直した。
- GETの許可リスト（24本）は`tests/integration/test_y08_console_open_read.py::test_the_get_routes_are_the_reviewed_allowlist`で固定した。新しいGETを足すときは、副作用が無いことを確かめてから許可リストに足す。

### 計画との違い

- `--require-login`は、Y08の成果物として計画どおり実装した。
- 計画に無く、この実装で決めたもの：匿名の閲覧者の応答の`actor_id`の値`(anonymous)`。台帳のactorとして登録できない形にした（限界7）。
- 起動の前提は、Y11で変えた。既定の閲覧モードでは、actor登録ファイルが無い・空でも起動する。`no_actors`（終了4）は`--require-login`のときだけ。K06で文書化の途中にこの漏れが見つかり、「起動してブラウザで開けば見える」に反するためY08の追加taskとして直した（Y11）。直す前の2026-11-23の記録では、actorが1件も無いと閲覧だけでも終了4で起動しなかった。
- 登録ファイルの検査は、Y11で、既定の閲覧モードでも「無い・空」だけを許し、「あるのに壊れている」は起動を拒否する（改ざんや誤設定の兆候を黙って通さないため）。ログインと書込みは、運用中の検査（503）に従う。

### 未実施

- T08（M8の全件回帰）：状態の正本は`tasks/T08.yaml`（この文書は断定しない）。
- Firefox・WebKit（確認したのはheadless chromium r1254だけ）。Intel Mac・他のOS。loopback以外からの接続。
- 日本語化（UIは英語のまま）。
- `register_actor`の検証規則（限界7）。保護path外の別の変更として提案する。
