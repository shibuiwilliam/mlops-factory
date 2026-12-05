# ADR-0084: M17の版を上げる変更（candidate v3・Linuxのlockとcontainer・caseの記述子・評価器の新しい版・remoteの実行）

- 関連：[ADR-0079](0079-ports-adapters-plugins.md)（ports・adapters・plugins）、[ADR-0083](0083-plugin-project-environment.md)
- 仕様：[設計19](../../design/19-ports-and-plugins.md) §3・§7。計画：[m17.md](../plan/m17.md)。結果：[m17-results.md](../report/m17-results.md)

## 状態

採用（2026-12-05）。実装の状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`で、この文書は結果を主張しない。

## 背景

設計19 §7は、固定したdigestと証拠を無効にする変更（契約のschema、stage cacheの鍵、評価器の構成file、caseのpackage）を、無効化が1回で済むようにM17にまとめるとした。全taskが人の決定を前提とする。

## 依頼者の決定（2026-12-05）

1. 保護pathの変更（V08・V10・V11）は**新しい版として承認**。v1のfileと検査、評価基準、承認policy、予算上限の値、M5の証拠は変えない。全てのstage cacheと、holdoutに固定した評価器のdigestの無効化を受け入れる。holdoutの再固定・受入評価・M5の候補の扱いは行わない（新しい評価器は「再固定が要る」と明示して拒む）。
2. V09：`uv.lock`にLinux arm64を足す（版は変えない）。このMacのDocker（linux/arm64）で実行し、base imageは版とdigestで固定する。networkはimageの取得とlockの解決にだけ使う。
3. V12：SDKを足さず、偽の転送だけで試験する。実cloudは未確認のまま、資格情報と費用は使わない。
4. push：T17の通過の後に`origin/implementation/m0-m8`へ（mainは触らない）。

## 決定

1. **candidate.v3**（V08）：caseの開いたID（形と予約語）、device、実行先（local・container・remote。container は image の digest、remote は名前の形の endpoint id）、pluginの参照（id・種類・配布物のdigest）。v1・v2はそのまま読み、v3は受入・固定・配備の読み手がまだ読まない（明示して拒む）。
2. **固定のfileの変更の記録**：byteの固定の検査（I10・I11・P05・P07・P08）は、保護path`contracts/pins/accepted-changes.yaml`にtaskと決定とともに記録した正確なdigestと一致する変更だけを受け入れる。表は`tests/unit/test_accepted_pins.py`が検査する（古くなった項目は失敗）。
3. **Linuxのlockとstage cache**（V09）：lockはmacOSで入るものを変えない（Mac 2種で印を評価して確かめる）。stage cacheの鍵は版3で、OS・arch・containerのimageのdigestを含む。
4. **containerのComputeRunner**（V09）：jobごとに手元の監督processを台帳に記録し、`factory stop`・kill switch・`factory reconcile`がlocalのjobと同じく効く。jobはuid 65534で能力なし、出力は手元でlinkを辿らずに調べてから移す。containerで実行してよい操作は空で、宣言は人の決定。
5. **caseの記述子**（V10）：組み込みの6caseは1つの表（`contracts/case_descriptors.py`）。本体の外のcaseは、manifestの種類が`case`のpluginで、許可一覧にあるものだけ、そのprocessの間だけ登録できる。v1の一覧は残し、記述子と一致することを試験で縛る。
6. **評価器の新しい版**（V11）：servingと固定の表から分け、保存した予測から同じ指標を再計算する。古い版の証拠は書き換えない。古い固定には「再固定が要る」と明示して拒む。
7. **remoteのComputeRunner**（V12）：汎用のHTTPのJSONのservice。台帳・予算・permitは手元。結果は手元でdigestを再検証する。

## 結果と限界

- 全てのstage cacheの記録が外れる。固定した候補のprovenanceの照合（`uv.lock`のdigest）は以後一致しない。
- containerで実行してよい操作も、本体の外のcaseを登録する製品の呼び出し元も、まだ無い（どちらも人の決定）。
- 実cloudとHTTPSでのremoteの実行は未確認。
- packageの単位のimportの循環の上限は、M15で上げた186 edgeのまま（`contracts.registry`の遅延importを本体から外すまで下がらない）。

## 検証

各taskの受入の試験（`tasks/V08.yaml`〜`tasks/V12.yaml`）と、全件回帰T17。
