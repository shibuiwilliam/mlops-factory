# S3 互換の ObjectStore（未確認の部分を含む）

> この手順書は、工場の object（内容で address した、変更しないファイルの束）の写しを、S3 互換の bucket（AWS S3・MinIO など）に置く adapter の設定と限界をまとめます。仕様は[設計 19](../../../design/19-ports-and-plugins.md)の §3（ObjectStore の口）・§5（手元に残すもの）・§6（検査）です。**実際の S3 と MinIO では動作を確かめていません**（[8 章](#8-確認状況)）。

## 1. 位置づけ

- `.factory/objects/sha256`（手元の ObjectStore）と同じ口（`put`・`exists`・`verify`・`materialize`）を、S3 互換の bucket の上で提供します。digest の方式は手元と同じで、同じ内容は同じ digest になります。
- SDK は使いません。Python の標準ライブラリだけで、AWS Signature Version 4 の署名と HTTPS の要求を行います。依存は増えません。
- この手順書は `plugins` の下にありますが、この adapter は別の process で動く plugin ではありません。工場の process の中で動く adapter で、工場の composition root（`mlops_factory.composition`）だけがそれを読み込みます。資格情報を子 process へ渡さないためです。
- 既定は今までどおり手元の ObjectStore です。設定ファイルが無ければ、何も変わりません。
- **今の工場の処理は、ObjectStore の口をまだ使っていません。** 候補の固定、評価器の束、推論の読込みは、これまでどおり手元の object の処理（`.factory/objects`）を直接読み書きします。S3 を選んでも、これらの処理の保存先は変わりません。この adapter を使うのは、composition root（`mlops_factory.composition.object_store`）に ObjectStore の口を求めるコードだけです。手元の object を bucket へ写すコマンドもまだありません。この手順書でいう「端から端まで」は、composition root の設定で S3 を選び、その口で `put`→`exists`→`verify`→`materialize` を行うところまでです。
- 受入評価、holdout、台帳、予算、permit、Registry には接続しません（[7 章](#7-接続しないもの)）。

## 2. 選び方（人が行う）

bucket に object を写すことは、工場のファイル（モデルやデータを含みうる）を Mac の外へ送ることです。**S3 を選ぶかどうかは人の決定です。** Claude Code などの agent に選ばせないでください。人が、操作者の領域に設定ファイルを書きます。

```text
.factory/operator/object_store.yaml
```

```yaml
schema_version: factory.object-store/v1
kind: s3
bucket: my-factory-objects        # 小文字・数字・'.'・'-'（3〜63 文字）
prefix: factory/objects           # 省略可（bucket の直下）。小文字の英数字・'.'・'_'・'-' を '/' でつなぐ
region: ap-northeast-1
endpoint: null                    # 省略時は https://s3.<region>.amazonaws.com
addressing: virtual               # virtual（<bucket>.<host>）か path（<host>/<bucket>）
credentials:                      # secret の「名前」だけ。値は書かない
  access_key_id: s3.access-key-id
  secret_access_key: s3.secret-access-key
  session_token: null             # 一時的な資格情報を使うときだけ名前を書く
```

| 項目 | 内容 |
|---|---|
| `kind` | `s3` で S3 互換の bucket、`local` で手元の ObjectStore（ほかの項目は書けません）。ファイルが無いときも手元です |
| `endpoint` | MinIO などでは `https://minio.example.internal:9000` のように書きます。`http` は loopback（`127.0.0.1`・`::1`・`localhost`）にだけ使えます。利用者情報・path・query は書けません |
| `prefix` | 小文字の英数字・`.`・`_`・`-` の区切りを `/` でつないだもの（先頭と末尾に `/` を付けない、256 byte まで）。大文字を拒否するのは、誤って貼り付けた secret access key（大文字を含む）を受け付けないためです |
| `addressing` | MinIO では多くの場合 `path` です。名前に `.` を含む bucket を `https` で使うときは `path` が必要です（TLS の証明書の名前が合わないため）。endpoint が IP アドレスか `localhost` のときは `virtual` を使えません（`<bucket>.<IP>` という名前は引けないため）。`path` にします |
| `credentials` | SecretProvider の名前です（[3 章](#3-資格情報人が置く)）。値を書くと設定の検査で拒否されます。拒否のメッセージは書かれた値を引用しません |

- 設定ファイルは、利用者自身が所有する通常のファイルで、group と others が書き込めない mode（例：`0600`）にします。そうでなければ拒否します。symlink も拒否します。
- 未知の項目、未知の `kind`、違う `schema_version` は拒否します（手元に戻すことはしません）。
- 設定の誤りのメッセージは、どの項目がどの規則に反したかだけを示し、書かれた値を引用しません（誤った項目に貼り付けた secret を表示しないため）。
- Claude Code などの agent のファイル操作は `.factory/` の下への書込みを拒否されます。ただし、これは同じ macOS のユーザーの中の論理的な分離で、強制ではありません。
- コードからは、`composition.object_store(paths, settings)` で、設定の文書を直接渡すこともできます（ファイルより優先します）。

## 3. 資格情報（人が置く）

資格情報は、設定にも環境変数にも置きません。工場の SecretProvider（`.factory/operator/secrets/`）から、操作のたびに名前で読みます。用途（purpose）は `object_store` です。

```text
.factory/operator/secrets/            # mode 0700、利用者自身の所有
  s3.access-key-id.json               # mode 0600
  s3.secret-access-key.json           # mode 0600
```

各ファイルの形は次のとおりです（値は例ではなく、実際の値に置き換えます）。

```json
{"schema_version": "factory.operator-secret/v1", "purposes": ["object_store"], "value": "<値>"}
```

- `purposes` に `object_store` が無い secret は使えません（拒否し、要求は送りません）。
- 値は adapter の中で署名に使うだけです。表示（repr）、例外のメッセージ、log、環境変数、子 process には出しません。adapter は process を起動しません。実際の通信では、要求ごとに時間切れを見張る thread を 1 つ使い、その要求が戻る前に止めます。S3 の誤りの応答は access key id や署名する文字列を含むことがあるので、応答の本文は表示せず、HTTP の status と S3 の誤りの `Code` だけを表示します。
- 権限は最小にします。必要なのは対象の prefix に対する `s3:PutObject`・`s3:GetObject`・`s3:ListBucket` だけです。`s3:DeleteObject` は与えないことを勧めます（adapter は削除をしません）。
- 鍵の発行・更新・失効は人が行います。ファイルを置き換えれば、次の操作から新しい値を使います。

## 4. bucket の中の置き方

```text
<prefix>/sha256/<hex>/files/<member>    member ごとに 1 つの S3 object（中身の byte）
<prefix>/sha256/<hex>/manifest.json     {"files": {member: "sha256:<hex>"}, "meta": {...}} の canonical JSON
```

- `<hex>` は object の digest です。manifest の byte の SHA-256 は digest と一致します。
- manifest は**最後に**書きます。manifest があることが公開の印です。manifest の無い member（中断した `put` の残り）は object ではありません（`exists` は偽、`verify` は `NotFound`）。
- member の名前は、手元の ObjectStore の規則に加えて、Unicode の NFC 正規化と大文字・小文字の区別をなくすと同じになる組（`Model.bin` と `model.bin`、合成済みと分解済みの `café`、directory の名前も含む）を拒否します。macOS（APFS）ではそれらが 1 つのファイルになり、一方が他方を上書きするためです。`put` では拒否（`Refused`）、保存済みの manifest にあれば `CorruptData` です。

## 5. 確かめること

| 操作 | 確かめること |
|---|---|
| `put` | 送る前に手元で各 member の digest を計算し、送る直前にもう一度読んで一致を確かめます（途中で変わったら拒否し、何も公開しません）。すべての書込みに `If-None-Match: *` を付け、既存の key を上書きしません。同じ内容の object が公開済みなら、全体を検証して同じ digest を返し、何も書きません。公開済みの object が壊れていれば `CorruptData` で、直しません（直すのは運用者です）。既にある member は取得して検証し、違う byte なら `CorruptData` で、そのまま残します |
| `exists` | manifest があるかだけを見ます（byte は確かめません） |
| `verify` | manifest を取得し、digest と一致すること、member の名前が正しい形であることを確かめます。member の key を一覧し、足りない member と余分な key を `CorruptData` にします。すべての member を取得して、手元で SHA-256 を計算し直します |
| `materialize` | manifest と一覧を確かめるまで、手元には何も作りません。そのあと `verify` と同じ検査をしながら `dest` の隣の一時 directory に書き、書くたびにそのファイルを hash し直します。全部を書いたあと、一時 directory 全体を見て、member だけがそれぞれの digest どおりにあることをもう一度確かめてから、`dest` へ rename します。どこかで失敗すれば、`dest` を作らず、一時 directory と、この操作で作った親 directory を消します。`dest` が既にあれば拒否します |

誤りの対応は次のとおりです。

| 状況 | 口の例外 | 意味 |
|---|---|---|
| 時間切れ（`timeout_s`） | `PortTimeout` | 結果は不明。同じ `put` を送り直すか、`exists` で確かめます |
| 通信の失敗、5xx、429（throttling） | `PortUnavailable` | 結果は不明。同上 |
| 3xx（region や endpoint の誤り）、400、401、403、405、411、413 | `Refused` | 何も適用されていません |
| 書込みへの 404、または誤りの `Code` が `NoSuchBucket` | `Refused` | bucket がありません（設定の誤り）。object が無いこととは区別します |
| 501 | `Unsupported` | その store が条件付きの書込みなどを提供していません |
| 公開済みの object の byte・manifest・member の数の不一致 | `CorruptData` | 何も返さず、何も書きません |
| manifest が無い | `NotFound` | |
| 資格情報が読めない | `Refused`（読み取りの時間切れは `PortTimeout`） | 要求は送りません |

## 6. 限界と前提

- **実際の S3・MinIO では未確認です。** 試験は、メモリの中の偽の S3（署名の形と `If-None-Match: *` を確かめるもの）で行いました。実際に通信する部分（`HttpTransport`：`http.client` による要求）は、この Mac の中だけの loopback（`127.0.0.1`）の HTTP server を偽の S3 の前に置いて、平文の `http` でだけ動かしました。HTTPS（TLS）と実物の S3 の応答では動かしていません。人が実接続の試験を実行して記録するまで、cloud への対応は「未確認」です。
- 署名の実装は、AWS が公開している Signature Version 4 の例（IAM の `ListUsers`）を再現することで確かめています。S3 固有の点（path の encode を 1 回だけにする、`x-amz-content-sha256` を付ける）は、実物では確かめていません。
- **`exists` と `verify` には `s3:ListBucket` が要ります。** これが無いと、S3 は存在しない key に 404 ではなく 403 を返すので、object が無いだけの場合も `NotFound`・偽ではなく拒否（`Refused`）になります。`verify` と `materialize` は member の key の一覧（ListObjectsV2）も使います。
- **member はメモリに置きます。** 送るときと検証するときに、member を 1 つずつ丸ごとメモリに読みます。大きなモデルではその分のメモリを使います。5 GiB を超える member は拒否します（multipart upload はありません）。
- **削除の操作はありません。** 不要な object の削除や保存期間は、人が bucket の機能（lifecycle など）で管理します。
- **時間の上限は要求ごとに 1 つです。** 各要求には操作の残り時間を渡し、上限を過ぎたら次の要求を送りません。実際の通信では、接続・送信・応答の先頭・本文の塊の前ごとに、socket の上限を残り時間に設定し直し、さらに上限の時刻に socket を閉じる見張りがあるので、1 byte ずつ遅れて送ってくる相手でも上限を延ばせません。ただし、接続の前の DNS の名前解決には上限が効かないので、操作が上限より長くかかることはありえます。
- 一貫性の前提：書いた直後の読み取りと一覧が最新であること（AWS S3 は 2020 年 12 月から強い一貫性）。`If-None-Match: *` による条件付きの書込みを store が守ること（AWS S3 は 2024 年 8 月から対応）。この header を無視する S3 互換の store では、同時に書く別の writer が key を上書きできます。key は内容で決まるので通常は同じ byte ですが、壊れた残りの member が上書きで「直る」ことはありえます。
- HTTP の proxy の環境変数は使いません。redirect には従いません（region の誤りは `Refused`）。Mac の時計が大きくずれていると、S3 は署名を拒否します（`RequestTimeTooSkewed`、`Refused`）。
- 資格情報の保護は、同じ macOS のユーザーの中の論理的な分離です。同じユーザーで動く process（agent を含む）は、secret のファイルを読めます。
- bucket への要求と転送には、提供者の料金がかかります。工場の予算はこの費用を数えません。

### 実接続の試験（人が行う）

実際の bucket での確認は、Mac の外へ object を送ることを人が決めたうえで、人が実行します。試験は既定では選ばれず、`network` を明示し、次の環境変数をすべて設定したときだけ動きます。環境変数には endpoint・bucket・region と、secret の**名前**だけを書きます（資格情報の値は書きません。値は[3 章](#3-資格情報人が置く)の SecretProvider から読みます）。

| 環境変数 | 内容 |
|---|---|
| `FACTORY_S3_TEST_ENDPOINT` | endpoint の URL（`https`、または loopback への `http`） |
| `FACTORY_S3_TEST_BUCKET` | bucket の名前 |
| `FACTORY_S3_TEST_REGION` | region |
| `FACTORY_S3_TEST_ACCESS_KEY_ID_SECRET` | access key id の secret の名前 |
| `FACTORY_S3_TEST_SECRET_ACCESS_KEY_SECRET` | secret access key の secret の名前 |
| `FACTORY_S3_TEST_ADDRESSING`（任意） | `path`（既定）か `virtual` |
| `FACTORY_S3_TEST_PROJECT`（任意） | secret を置いた project の root（既定はこの checkout） |

開発者向け：試験は `tests/unit/test_v07_s3_objectstore.py` の `test_v07_network_round_trip_on_a_real_store` で、`uv run pytest -m network tests/unit/test_v07_s3_objectstore.py` で実行します。

- 試験は `factory-v07-network-test/<乱数>/` の下に小さな object を 1 つ書き、`put`→`exists`→`verify`→`materialize` を確かめます。削除はしないので、書いた object は人が bucket から消します。
- `FACTORY_NO_NETWORK` が設定されていれば動きません。通常の検査（`network` を除く選択）では選ばれません。

## 7. 接続しないもの

- 受入評価、holdout の label、評価器の固定、候補の固定と digest の検証は手元に残ります（[設計 19](../../../design/19-ports-and-plugins.md) §5）。bucket から取り出した byte は、必ず手元で digest を計算し直します。
- 台帳（job・予算・監査）と permit の発行・失効には接続しません。adapter のモジュールは、台帳・予算・permit・受入評価のコードを import しません（試験で確かめています）。
- MLflow の Registry と管理コンソールにも接続しません。

## 8. 確認状況

| 項目 | 状況 |
|---|---|
| ObjectStore の口の適合試験（timeout・重複・応答の喪失・壊れた byte・基本） | 偽の S3 で確認（path 形式と virtual-host 形式） |
| 転送中に壊れた byte、余分な key、足りない member、偽の manifest の拒否 | 偽の S3 で確認 |
| 資格情報が表示・例外・log・環境変数に出ないこと、子 process を起動しないこと | 偽の S3 で確認 |
| composition root の設定による選択と、`put`→`exists`→`verify`→`materialize` | 偽の S3 で確認 |
| AWS の SigV4 の公開例の再現 | 確認 |
| 実際に通信する部分（`HttpTransport`） | loopback の `http` で確認（往復と、遅れて送る相手への時間切れ）。HTTPS は**未確認** |
| 実際の AWS S3・MinIO での動作 | **未確認**（実接続の試験は書いたが、実行していない） |
| 工場の既存の処理（候補の固定など）からの利用 | **無い**（[1 章](#1-位置づけ)） |
