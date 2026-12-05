# M16の結果（quickのモデル族の記述子、torchのplugin、S3互換のObjectStore）

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`、一覧は[status.md](../plan/status.md)。この文書は状態を主張しない。計画は[m16.md](../plan/m16.md)、決定は[ADR-0083](../adr/0083-plugin-project-environment.md)、仕様は[設計18](../../design/18-quick-modeling.md)と[設計19](../../design/19-ports-and-plugins.md)。2026-12-05に記録した。全件回帰（T16）の結果は`tasks/T16.yaml`が正本。

## 依頼者の決定（2026-12-05、着手の前の質問への回答）

- V07：**SDKを足さない**。署名（SigV4）とHTTPを標準libraryで書く。依存と`uv.lock`は変えない。試験は偽の転送で、実接続と資格情報は使わない（実接続の試験は`network`のmarkerで人が行う）。
- V06：plugin host（保護path）の変更を承認。manifestで`environment = "project"`を宣言したpluginだけが、本体の固定済みの依存を読める。本当の許可一覧は人が持つ。
- push：T15とT16が通った後に、M15とM16のcommitを`origin/implementation/m0-m8`へpushする（mainは触らない）。

## 実装したもの（taskごと）

| task | 内容 |
|---|---|
| V05 | quickのモデル族を記述子（`src/mlops_factory/quick/families.py`の`FamilyDescriptor`）にした。課題・特徴量の形・探索の範囲・実行の形（同じprocess／子process／plugin）・保存の形・順序・availabilityの門を宣言する。backendの呼び出しにはrunの文脈（`FamilyContext`：seed・段dev・作業dir・期限）を渡す。使えない族は`family_unavailable`（閉じた理由の集合）として記録する。コンソール（quick・Tracking）は族の名前を一つの形の定義で受け入れる |
| V06 | torchの小さな表形式モデル（MLP）のplugin（`plugins/torch_tabular/`）と族`torch_mlp`。plugin hostは`python -I -S -B`のまま、`environment = "project"`のpluginにだけ本体のvenvのsite-packagesをpathに足す。modelは`.npz`の数値の配列（pickleなし）で、digestを確かめてから読む。projectの許可一覧に`torch-tabular`があるrunだけで族に加わる |
| V07 | S3互換のObjectStore（`src/mlops_factory/adapters/s3/`）。内容addressで不変、manifestを最後に置く、取得したbyteを手元でdigestで再検証する。composition rootの設定（`.factory/operator/object_store.yaml`）で選び、既定はlocalのまま。資格情報はSecretProviderの名前で受け取り、記録・log・例外・子processに出ない |

## 実際に確かめたこと

- V05：今の族の結果と記録が変わらないことを、元のcommit（e0f1be7）のsourceを試験の時に取り出し、同じ文書を作って比べて確かめる（boosterあり・なしの両方）。架空の族`toy_mean`を記述子だけで足し、探索・選択・再学習・保存・MLflow・summary・コンソール（quick・Tracking・画面）まで通ることを確かめた。
- V06：合成のdataで`torch_mlp`が学習・評価・記録され、boosterと同じrunで動く。torchはquickのprocessに一度もimportされない（pluginの子processだけ）。finalのpluginのprocessの起動は、列の数によらず4回（独立レビューの前は12列で64回・162秒）。
- V07：口の適合試験（時間切れ・重複・応答の喪失・壊れたbyte）を偽の転送で、本物のHTTPの転送をloopbackのserverで確かめた。AWSが公開している署名の例を再現する。

## 独立レビュー

V05〜V07のすべてを、実装と別のsubagentが敵対的にレビューし、見つかった問題を直してから検証した。重大なもの：

- V07：macOSのfile systemは大文字小文字とUnicodeの正規化を区別しないので、`Model.bin`と`model.bin`のobjectを書き出すと1つのfileになり、違うbyteが残った（名前の衝突を拒み、書き出しの後に全体を再検証する）。遅いserverが1秒の期限を10秒に延ばせた（呼び出しごとの一つの期限と監視）。
- V05：Trackingの画面が決まった族の一覧で新しい族を隠した。使えない族が記録なしに消えた。pluginの族が`boosters`の門を名乗って許可一覧の確認を迂回できた。
- V06：finalの並べ替えの重要度でpluginのprocessを列の数だけ起動し、期限も停止も効かなかった（まとめて1回、期限と停止を確かめる）。「pluginは工場のpackageをimportできない」は既定のpathの話で、強制ではない（文書を直した。制御は人の許可一覧の承認）。

## 全件回帰（T16）

1回目は1件（V05の新しい画面の試験が、skipしてよい一覧に無かった）、2回目は1件（M16で触っていないコンソールの試験が、負荷のもとで別のdashboardのbuildの読み取りを比べた）。どちらも試験の側を直し、`tasks/T16.yaml`の注に記録した。

## 限界と、決めていないこと

- S3の実接続（HTTPS、本物のS3・MinIO）は未確認。DNSの名前解決は期限の外。`exists`・`verify`には一覧の権限が要る。memberはmemoryに載せ、5 GiBを超えるものは拒む。削除は無い。ObjectStoreの口を使う製品のコードはまだ無い（候補の固定などは`objects.py`を使う）ので、「端から端まで」はcomposition rootを通る範囲。
- torchのplugin（`torch-tabular`）は、依頼者の承認（2026-12-05、M16の完了の後）で本当の許可一覧（`contracts/plugins/allow-list.yaml`）に載せた。このprojectのquickのrunでは`torch_mlp`が候補になる。pluginを変えるとdigestが変わり、承認をやり直すまで使われない。呼び出しごとにtorchをimportするprocessを起動する（約2〜4秒）。入力はhostの256 MiBの上限に縛られる。
- pluginが`site`を自分で呼べば工場のpackageもimportできる（同じuserのprocessで、sandboxではない）。
- quickは今もdevの評価だけで、受入・permit・配備・Registryに接続しない。

## 人の決定（2026-12-05、M16の完了の後）

- torchのpluginの許可一覧への登録：**承認**（登録した）。
- S3の実接続の試験（`network`のmarker）：**不要**。実接続は未確認のままで、試験はoffの`network`のmarkerに残す。
- 日本語の文書：**確認済み（OK）**。
