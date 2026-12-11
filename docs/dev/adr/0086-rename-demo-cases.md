# ADR-0086: 組み込みの6ケースを内部まで`<case>_demo`に改名する（M20）

- 関連：[ADR-0024](0024-acceptance-evaluator.md)、[ADR-0066](0066-separate-dev-and-user-materials.md)、[ADR-0084](0084-m17-versioned-changes.md)
- 仕様：[設計04](../../design/04-cases-data.md)・[設計06](../../design/06-evaluation.md)（M20のV18で追記する）。計画：[m20.md](../plan/m20.md)

## 状態

提案（実装前）。依頼（2026-12-11）と、同日の依頼者の決定に基づく。実装の状態の正本は`tasks/<ID>.yaml`で、この文書は結果を主張しない。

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
