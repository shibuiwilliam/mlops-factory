# ADR-0086: 組み込みの6ケースを内部まで`<case>_demo`に改名する（M20）

- 関連：[ADR-0024](0024-acceptance-evaluator.md)、[ADR-0066](0066-separate-dev-and-user-materials.md)、[ADR-0084](0084-m17-versioned-changes.md)
- 仕様：[設計04](../../design/04-cases-data.md)・[設計06](../../design/06-evaluation.md)（M20のV18で追記する）。計画：[m20.md](../plan/m20.md)

## 状態

採用・実装済み（V13〜V17。V18で文書を改めた。状態の正本は`tasks/<ID>.yaml`で、全件回帰T20は未実施）。依頼（2026-12-11）と、同日の依頼者の決定に基づく。

- V16：`caseids.ACTIVE_NAMING`を`demo`にし、`cases/<c>`・`pipelines/<c>`を`<c>_demo`へ移した。V17：CLI・Makefile・コンソールが新しいidだけを受け、旧名は新しいidを示して拒否する（`--case`・`scripts/user/case_sample_request.py`）。旧名の記録は読み、新しいcaseの下にまとめて示す。V18：利用者・開発者の文書、設計04・06、`contract.md`と生成物、英語版。
- 既知の限界：旧名（M5と2026-12-11のrecommendationを含む）で固定した候補・holdoutは使えず、新しいidで固定し直す（`factory evaluation refreeze`は人の操作）。手順書の確認状況の印は改名の前の実行の記録を含み、新しいidでの再実行ではない。v1のJSON schemaは旧6件のまま。`_demo`のautonomy契約は旧の判断の写しで、人の確認が残る。

## 背景（現状の調査）

- case idは230の追跡fileに現れる。型の列挙、`contracts/cases/<id>/`、`pipelines/<id>/`、`src/mlops_factory/cases/<id>/`、評価器、コンソール、台帳、MLflowの実験とモデル名、文書。
- idは`[a-z0-9_]`だけを許し、Pythonのpackage名にも`-`を使えない。
- **holdoutの識別はcase名を含む**（`evaluation/intake.py`の`holdout_identity`）。単純に改名すると、同一holdoutの累計10候補の数え直しになり、評価基準の変更になる。
- 受入が比べるcodeには`cases/<case>/*.py`などが含まれる。評価器のfileを変えると、固定したholdoutは人の再固定が要る。
- ユーザー独自のcaseは今は作れない。

## 決定

依頼者は、表示だけの別名ではなく、内部までの改名を選んだ（2026-12-11）。

1. 新しいidは`anomaly_demo`・`fraud_demo`・`forecast_demo`・`recommendation_demo`・`vision_demo`・`nlp_demo`（依頼の`-demo`は、idの規則により`_demo`とする）。
2. **holdoutの数は引き継ぐ**。`holdout_identity`は、demoのcaseでは旧名を使って計算する。row idの集合も改名の前後で同一であることを検査する。累計の上限（10）と1要求2候補は変えない。
3. 旧名は、**過去の記録を読むため**の名前として予約する。台帳・lineage・manifest・MLflowの旧記録は書き換えず、読むときに新しいcaseに対応付ける。新しい入力として旧名を渡すと、新しい名前を示して拒否する。
4. 契約は`contracts/cases/<id>_demo/`に**新しいfileとして追加**する。値（指標・閾値・予算・禁止特徴・分割）は変えない。旧`contracts/cases/<id>/`と v1 の固定fileは残す。
5. 順序は、(a) 名前の対応の一本化（挙動は変えない）→ (b) 評価器：holdoutの識別と人の再固定のcommand → (c) 新しい契約 → (d) 切替（package・pipeline・登録）→ (e) 利用者の面 → (f) 文書。**(b)より前に切り替えない**。
6. 受入評価・permit・配備は実行しない。M5の証拠は書き換えない。

## 影響（人が知っておくこと）

- 固定済みの候補（M5と、2026-12-11に固定したrecommendationの2件を含む）とstage cacheは使えなくなる。新しいidで固定し直す。旧idの候補で受入を行うなら、V16の前に行う。
- 全holdoutで人の再固定が要る（次に受入をするとき）。
- 保護path（`contracts/`、`evaluation/`、場合により`control/`）を変える。開始の前に人の承認が要る。
- MLflowの実験とRegistryは新しい名前になる。旧名の記録は残る。

## 未決

- 手順書のfile名（`cases/anomaly.md`など）も変えるか。既定は変えない（リンクを保つ）。
- ユーザー独自の正式なcaseを後で作れるようにするとき、旧名を解放するか。

## 検証

[m20.md](../plan/m20.md)の各taskの受入シナリオと、回帰T20（holdoutの累計、v1の固定、6ケースのsmokeを含む）。

## 追記（V15、2026-12-12）：契約の版の分け方

保護path（`contracts/`）の変更は、依頼者が2026-12-12にV15について承認した。v1のfile・評価基準の値・上限・閾値・予算・M5の証拠は変えない。先例はADR-0084（candidate.v3）とC03（experiment.v2）。

### 決定

1. **新しいidは新しい版が受ける**。v1とその仲間（M7のexperiment.v2を含む）は閉じた列挙`CaseId`のまま、`contracts.base`の`CaseId`・`CASES`・各modelは書き換えない。新しい版は`<case>_demo`の6つだけを受ける閉じた列挙`DemoCaseId`を使う（`candidate.v3`は開いたidなので、そのまま`<case>_demo`を受ける。変えない）。
2. **版の割り当て**。business・data・evaluation・deployment・autonomyはそれぞれ`v2`。experimentは`v2`が既にM7のtuning版なので、v1の形（tuningなし）を`v3`、v2の形（tuningあり）を`v4`とする。file名は旧と同じ（`experiment.yaml`が`v3`、`experiment.v2.yaml`が`v4`、`history/evaluation.v1.yaml`は`evaluation/v2`）。evaluation契約の`version`（中身の改訂番号）はschemaの版とは別で、値は旧と同じ。
3. **値は継承で同一にする**。新しいmodelは旧modelのsubclassで、`schema_version`とcase欄（autonomyはgrantのscopeの`cases`も）だけを上書きする。規則・上限・既定値は継承するので、新しい契約が旧から離れることはない（field型の上書きは意図的で、`ty`の`incompatible-attribute-override`は各行で抑える）。旧modelのreaderは`type(doc) in models`と`expect`の同一性で版を分けるので、新しい版を読まない（`registry._parse_versions`が「このreaderの版ではない」と拒む）。`isinstance(x, 旧model)`で新しい文書が通る点は、V16で両方を読むreaderを明示して作るときの前提とする。
4. **旧idを新しい版に渡すと、新しいidを示して拒む**（`DemoCaseId`の前処理）。新しいidをv1に渡すと、v1の列挙が拒む。`anomaly_demo_demo`・大文字小文字違い・path区切り・未知のidは、どの版も拒む（trimやcase foldingはしない）。
5. **登録は遅延**。新しいmodelは`contracts/demo_contracts.py`に置き、`registry.LAZY_MODELS`に7つの版を名前で書く。registryのimportはこのmoduleを読み込まない（stageのprocessが読むcodeを増やさず、読込検査を変えないため。ただし`contracts/registry.py`自体はforecastとnlpの値のcode（`_SHARED_SCORING`など）とanomalyの受入のsandboxの`CODE_FILES`に入っているので、その中身を変えるとforecastとnlpのstage cacheの鍵・`pipeline_code_digest`とsandboxのcode snapshotは変わる。M17（`m17`）が受け入れたのと同じ種類の無効化で、固定済みの候補はADR-0086の「影響」のとおり使えなくなる）。layer検査（`test_p02_layer_boundaries.py`）の宣言に`mlops_factory.contracts.demo_contracts`を足す。
6. **契約fileは新しい場所に足す**。`contracts/cases/<case>_demo/`（6つ、各7file、anomalyだけ`history/`の1file）とschema 7file（`contracts/schemas/v1/contract.<kind>.v<N>.schema.json`）。生成は旧fileの文面から`schema_version`・`case`・autonomyのscopeの`cases`だけを置き換え、comment・値は変えない。**autonomyの`value_ref`は書き換えない**：それは人が決めた時点の旧file・旧digestを指す記録であり、新しいfileを人が決めたと主張しないため。grantの`id`も変えない（case idではない）。**注意：新しいautonomyのfileは、旧fileの`status`・`decided_by`・agentのgrant（`edit_source`・`egress`など）を値として写している**。今は`expect=AutonomyContract`のreaderが新しい版を拒むので、どこも読まない（guardは閉じる側に倒れる）。V16の切替で読むようになると、`<case>_demo`でも同じ権限と決定が有効になるため、**人が`<case>_demo`のautonomyを確かめ直す**（人の決定で、切替の後も残る未了の項目。写しの値を人が決めたとは主張しない。権限は旧idのときと同じ範囲で、広げていない）。
7. **固定の記録**。byte固定のfileで変えたのは`contracts/registry.py`だけで、`contracts/pins/accepted-changes.yaml`の既存の項目の`sha256`・`task`・`what`を更新する（表はpathで一意）。ほかの項目は変えない。`base.py`・`contracts.py`・`manifests.py`は変えない。`experiment_diff.py`（固定ではない）は、`<case>_demo`を旧名の規則で判定するよう、読み取りだけの対応づけを足した（旧idの結果は変えない）。
8. **旧い記録**。候補・台帳・lineageの旧idの記録は書き換えず、`caseids`の表で読むときに新しいcaseへ対応づける（`contracts.demo_contracts.record_case`）。台帳のcase欄は文字列で、旧id・新idのどちらも入る。

### V16が切り替えるもの

`caseids.ACTIVE_NAMING`を`demo`にすると同時に、(a) `contracts.base.CASES`・`CaseId`を検査（`test_v13_case_ids.py`）の対象としてどうするか（v1の`CaseId`は旧idのまま残し、有効なidの一覧は`demo_contracts.DEMO_CASES`を読む）、(b) 新規のcontract読込を`contracts/cases/<id>_demo`と新しい版のreaderにする、(c) experiment_diffの許可表（`ALLOWED_ADDED_CHANGES`など）の鍵を旧名のままにしているので、そのreaderが新旧どちらの名でも同じ規則を使うことを確かめる、(d) autonomyの`value_ref`（`pipelines/nlp/params.yaml`のregexなど旧pathを読むcode）の扱い、(e) 旧idの記録を読む箇所は`record_case`を通す。

### 限界

- `candidate.v3`は開いたidなので、`fraud_demo_demo`のような形の名前も形としては受ける（予約語と形だけが制限）。契約の版は6つの閉じた列挙。
- 新しい契約のdigestは旧と異なる（版とidが中身に入る）。旧digestを引用している記録（候補の`contracts`欄、評価報告の`evaluation_contract`）は旧fileを指し続ける。
- `isinstance`による版の区別は使えない（subclassのため）。
