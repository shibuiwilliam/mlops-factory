# Hugging Faceのdatasetとmodelを取り込んで quick で使う手順書

Hugging Face（以下hub）にある公開のdatasetとmodelを、**人が許可一覧に登録したものだけ**取り込み、手元の表形式データの素早い検証（[quick modeling](quick-modeling.md)）で使います。表形式のdatasetをそのまま入力にする使い方と、dataset の文章の列を固定したencoderで埋め込んで特徴量にする使い方があります。結果は**devの評価**で、受入評価・holdout・permit・配備・Registryには接続しません。

**hubへの実接続は、まだ確認していません。** 許可一覧は空で始まり、この手順書の通信の部分（`inspect`と`fetch`）は、偽の転送を使う試験でだけ確かめています。実接続の確認は人が行います（[8章](#8-実接続の確認人が行う未確認)）。通信先のhostの一覧とmetadata APIの応答の形は、実測していない仮定です。

## 1. 何ができて、何ができないか

| 項目 | 内容 |
|---|---|
| 取り込めるもの | 許可一覧にあるrepoの、一覧にあるcommit SHAの、一覧にあるfileだけ。branchとtagは使えません |
| datasetの形式 | Parquet（`.parquet`）とCSV（`.csv`）だけ。quickの入力にできるのは、data fileがちょうど1つの項目です |
| modelの形式 | `.safetensors`、設定とtokenizerのjson（`config.json`・`tokenizer.json`など）、`vocab.txt`などだけ。pickle・`*.py`・`.bin`・`.pt`・`.joblib`・圧縮の形式は拒否します |
| 実行codeの扱い | `auto_map`・`trust_remote_code`・`custom_pipelines`を含む設定は拒否します。loading scriptは実行しません |
| 認証 | tokenは送りません。private・gatedのrepoは扱いません |
| 使い道 | quickのdev評価だけ（`--asset`、`--text-column`、`--encoder`） |

扱わないもの：fine-tuning、画像・音声、入れ子の列、private・gatedのrepo、6ケースの契約・受入評価・配備への接続。

## 2. 誰が何をするか

| 作業 | 誰が |
|---|---|
| repoの選定、ライセンスの確認、データの権利と個人データの確認 | **人** |
| 許可一覧（`contracts/hf/allow-list.yaml`）への登録と、許可するライセンスの集合の決定 | **人**（保護pathです。agentは編集しません） |
| 埋め込みのplugin（`text-embed`）のcodeの確認と、digestの承認（`contracts/plugins/allow-list.yaml`への追加） | **人** |
| hubへの実接続の確認 | **人** |
| `inspect`で登録の案を出す、`fetch`で取得する、`quick run`を実行する、結果を読んで報告する | 人、または Claude Code |

- Claude Code が実行するには、許可が要ります。いま設定にあるのは、`uv run factory quick run`・`list`・`show`・`report`だけです。`uv run factory hf inspect`と`uv run factory fetch`は、実行のたびに権限を確認されます（設定が正本です）。
- 許可一覧への登録、ライセンスの集合の決定、pluginの承認は、人の決定です。Claude Code は代行しない契約です（エージェントの自己承認は拒否します。ただし、同じMacで同じユーザーのprocessが許可一覧のfileを書き換えることを、技術的に完全には止められません）。

## 3. 手順（合成の例）

以下の識別子（`example-org/example-data`など）と`<...>`の部分は**例であり、実在するrepoではありません**。自分で選んだrepoとcommit SHAに置き換えます。

### 3.1 登録の案を出す

```bash
uv run factory hf inspect <owner/name> --revision <commit-sha> --kind dataset
```

- hubのmetadataだけを読みます。行とcardの本文は出ません。**何も登録しません。**
- `--revision`は完全なcommit SHAだけです。branchとtagは拒否します（終了64）。
- 出力は、`note`・`entry`・`verdicts`・`refused_files`を持つYAMLです。使うのは`entry`（項目の案）です。`id`・`purpose`・`approver`・`date`は空、`personal_data`は`unknown`、hubがSHA-256を返さないfile（LFSでない小さなfileなど）は`sha256`が`null`です。人が埋めるまで、有効な項目ではありません。`personal_data`を`unknown`のままにすると、取得の関門が`personal_data`で拒否します（`no`以外は`personal_data_accepted_by`が要ります）。
- 終了コード：0 成功、1 拒否・失敗（拒否は標準エラーに`refused (<code>): ...`、通信の失敗などは`FAILED: ...`）、3 projectの外、64 使い方の誤り（`usage`・`revision`）。

### 3.2 人が許可一覧へ書く

人が、ライセンスとデータの権利を確認し、`contracts/hf/allow-list.yaml`へ書きます（項目の形は、そのfileの先頭の説明にあります）。次は、形を示すための合成の例です（repo・commit・digestは実在しません）。

```yaml
schema_version: factory.hf-allow-list/v1
allowed_licenses: ["apache-2.0"]
entries:
  - id: example-table
    kind: dataset
    repo: example-org/example-data
    commit: "0123456789abcdef0123456789abcdef01234567"
    files:
      - name: data/train.parquet
        size: 12345
        sha256: "sha256:0000000000000000000000000000000000000000000000000000000000000000"
    license: apache-2.0
    purpose: "dev evaluation by quick"
    personal_data: "no"
    personal_data_accepted_by: null
    gated: false
    approver: "a person"
    date: "2026-12-14"
  - id: example-encoder
    kind: model
    repo: example-org/example-encoder
    commit: "0123456789abcdef0123456789abcdef01234567"
    files:
      - name: model.safetensors
        size: 20000000
        sha256: "sha256:1111111111111111111111111111111111111111111111111111111111111111"
      - name: config.json
        size: 600
        sha256: "sha256:2222222222222222222222222222222222222222222222222222222222222222"
      - name: tokenizer.json
        size: 700000
        sha256: "sha256:3333333333333333333333333333333333333333333333333333333333333333"
    license: apache-2.0
    purpose: "text embedding for quick (dev evaluation)"
    personal_data: "no"
    personal_data_accepted_by: null
    gated: false
    approver: "a person"
    date: "2026-12-14"
```

- `size`は、そのfileのdownloadの上限でもあります。`sha256`は、fileを取得した後に照合します。
- `commit`は40桁の小文字16進です。dateは引用符で囲みます（引用符が無いYAMLの日付は拒否します）。
- 一覧が読めない・検証に通らないときは、空の一覧として扱わず、エラーにします（編集の誤りに気づくため）。YAMLのanchorとaliasは使えません。

### 3.3 取得する

```bash
uv run factory fetch --asset hf:example-table
uv run factory fetch --asset hf:example-table --offline
```

- 一覧にある項目だけを取得します。一覧に無い名前は`unlisted`で拒否します。
- 取得は、ライセンス・gated・個人データ・file名と種類・大きさの関門を、通信の前に検査します。通ったときだけ、一覧にあるfileを、許可したhostからHTTPSで取ります。
- 公開先は`.factory/data/raw/hf-example-table/`で、取得したfileと、出所を記録した`provenance.json`と`manifest.json`が入ります。途中で失敗したら何も残りません。`provenance.json`と`manifest.json`には、`purpose`・承認者・`personal_data_accepted_by`・`personal_data`を、人が許可一覧に書いたとおりに保存します（データの値ではありませんが、個人名を書けば、そのまま残ります）。
- 同じ項目の複製が、大きさ・digest・木の中身まで一致していれば`cached`と表示し、再取得しません。`--offline`は、この検証だけを行い、複製が無ければ`offline`で拒否します。
- 終了コード：0 成功（`downloaded`または`cached`）、1 拒否・失敗（`REFUSED (<code>)`または`FAILED`）、3 projectの外、64 `--asset`と`--case`の併用。

### 3.4 表形式のdatasetを quick の入力にする

```bash
uv run factory quick run --asset hf:example-table --target <target-column>
```

- `--asset`は、`--data`の代わりです。どちらか一方だけを指定します。取得はしません。取得済みで、一覧の項目と一致している木だけを読みます。
- 実行の記録（run manifest・開始の監査イベント・レポート・要約）に、出所（repo・commit・fileのdigest・ライセンス・承認者・日付・項目のdigest）が残ります。データの値は出力に出ません。
- 一覧にある項目が複数のdata fileを持つ場合は、連結せず拒否します（`asset_file_count`）。

### 3.5 文章の列を埋め込んで使う

```bash
uv run factory fetch --asset hf:example-encoder
uv run factory quick run --asset hf:example-table --target <target-column> --text-column <text-column> --encoder hf:example-encoder
```

- `--text-column`と`--encoder`は、一緒に指定します。encoderの項目は、`model.safetensors`・`config.json`・`tokenizer.json`を全て持つ`model`です。
- 文章の列は、固定したencoder（BERT系。`model_type`が`bert`）の埋め込み（`text_emb_0000`から始まる数値の列）に置き換わります。encoderは学習しません。元の文章は、このrunのどこにも保存せず、出力しません。
- 埋め込みは、別processのplugin `text-embed`が計算します。**このpluginは、network無しと宣言され、codeをレビューしたものです。ただし、pluginを動かすhostは通信を塞ぎません（強制されていません）。本当の管理は、人がcodeを読んで、そのdigestを承認することです。** 拒否の順は、入力、encoder（`encoder_*`）、plugin（`plugin_*`）です。この手順書を書いた時点（2026-12-14）では、encoderの許可一覧も、`contracts/plugins/allow-list.yaml`の`text-embed`の項目も無いので、最初の拒否は`encoder_not_listed`です。`plugin_not_allowed`や`plugin_digest_mismatch`は、encoderを登録して取得した後に、pluginの承認が無い、またはdigestが違うときに初めて出ます。
- 人がpluginを承認するときは、codeを読んだ後に、digestを次で計算して、許可一覧へ項目を足します（項目の形は、そのfileの先頭の説明にあります）。

```bash
uv run python -c "from pathlib import Path; from mlops_factory.plugins import digest_plugin_root; print(digest_plugin_root(Path('plugins/text_embed')))"
```

## 4. Claude Code に依頼する

**型（書き方の例）— Claude Codeの応答を保証しない（実Claudeの記録が無い限り未確認）**

> 型：「許可一覧にあるデータセット（名前は私が伝える）を取得して、（予測したい列）を目的変数にして、表形式データの素早い検証（クイックモデリング）をして。実行が最後まで成功したか、ベースラインとの判定、最後に 1 回だけ使う test の値を報告して。データの行の値は会話に出さないこと。」
> 型：「許可一覧にあるエンコーダ（名前は私が伝える）で、（文章の列）を埋め込んで、同じ検証をして。拒否されたら、その理由コードを報告して。許可一覧は編集しないこと。」

- 結果は、dev の標本内の記述です。受入評価や配備の判断には使いません。

## 5. ライセンス・個人データ・権利

- **ライセンスの表示は、学習データの権利の確認ではありません。** 許可一覧の`license`は、人が読んだ表示です。工場は、許可の集合に入っているかだけを検査します。データの権利、利用目的に合うか、再配布の条件は、人が確認します。
- 許可の集合（`allowed_licenses`）に入れても、ライセンス無し・`other`・不明・非商用・gatedや独自条件の語を含むものは拒否します。集合は空が既定で、空なら何も通りません。
- `personal_data`が`no`でない項目は、人が`personal_data_accepted_by`に名前を書かなければ拒否します。`unknown`のまま使うかどうかは、人の決定です。
- 出所の記録は、承認した人が記録した内容です。事実の保証ではありません。

## 6. 上限

| 項目 | 上限 |
|---|---|
| datasetの1file | 512 MiB |
| modelの1file | 2 GiB |
| 1項目の合計 | 4 GiB |
| 1項目のfile数 | 64 |
| 中身を検査するjson | 8 MiB（これを超えるjsonは拒否） |
| 文章の行数 | 50,000 |
| 1文の文字数 | 4,000 |
| 1文のtoken数 | 512（encoderの上限が小さければそれ） |
| 埋め込みの幅 | 1,024 |
| `model.safetensors` | 192 MiB |

- 上限を超えたものは、切り捨てもskipもせず、拒否します。
- 文章は、plugin hostの入力上限に収まるよう、bytesで区切って複数回に分けて渡します。呼び出しは、少なくとも`ceil(rows / 2000)`回です。
- token数は、文章を含む呼び出しで数えます。超える文章があると、それより前の呼び出しは実行済みのうえで、`text_too_many_tokens`で拒否されます（早くは検査しません）。
- 文章のcopyは`<run>/work/text_embed/`に置かれます。killなどで残った分は、quickの開始と再開のたびに消します。消せなければ`text_work_not_removed`で、runは始まりません。
- **quickのprofileの上限は別に掛かります。** 取得の上限（datasetの1fileは512 MiB）とは別に、`quick run`のprofileごとの上限があります。

| profile | ファイル | 行 | 列 |
|---|---|---|---|
| `lite` | 100 MiB | 500,000 | 300 |
| `standard` | 500 MiB | 2,000,000 | 500 |
| `extended` | 1,024 MiB | 5,000,000 | 1,000 |

- `lite`（既定）では、取得できたdatasetでも、100 MiBを超えれば`quick run --asset`が`too_large_for_profile`（終了1）で拒否します。行×使う列×8 bytes×4が`rss_target_gib`の半分（`lite`は2.0 GiBの半分）を超える場合も同じです。埋め込みで列が`dim`列（最大1,024）になることも数えます。
- 埋め込みの1回の呼び出しの時間は、900秒と、`--minutes`の残り（既定10分、最低10秒）の短いほうです。超えるとpluginが止められ、`internal_error`（`plugin_failed_timeout`）になります。50,000行の埋め込みが`--minutes`に収まるかは、測っていません（未確認）。

## 7. 拒否されたとき

`asset_`・`encoder_`・`plugin_`・`text_`で始まる理由コード（`why`）は、`quick run`の標準エラーの1行（`quick: <reason> <why>`）に出ます。`factory fetch`と`factory hf inspect`のコード（`unlisted`・`license`など）は、`REFUSED (<code>)`・`refused (<code>)`に出ます。`quick run`の使い方の誤り（終了64）は、`reason`だけが出て、`why`は出ません。主なものを示します。全体は[設計18](../../design/18-quick-modeling.md)の12A.5にあります。

| `why`など | 意味と対処 |
|---|---|
| `unlisted`・`asset_not_listed`・`encoder_not_listed` | 一覧にありません。人が登録します |
| `license`・`asset_license`・`encoder_license` | ライセンスが許可の集合に無い、または拒否の種類です。人が判断します |
| `personal_data`・`asset_personal_data` | 個人データの扱いを人が記録していません |
| `gated` | private・gatedのrepoは扱いません |
| `file_kind`・`remote_code`・`content` | 許さない形式、実行codeを呼ぶ設定、中身の枠が違うfileです |
| `host_refused` | hostが匿名の要求を401・403で拒否しました（gatedと決めつけません） |
| `asset_not_fetched`・`encoder_not_fetched` | 先に`factory fetch --asset`で取得します |
| `asset_changed`・`encoder_changed` | 取得後に木が変わりました。取得し直します |
| `plugin_not_allowed`・`plugin_digest_mismatch` | pluginの承認がありません、またはdigestが違います。人が承認します |
| `text_too_many_rows`・`text_too_long`・`text_too_many_tokens` | 文章の上限を超えました |
| `text_input_too_large`・`plugin_input_refused` | 1回の呼び出しの入力が上限を超えた、またはhostの入力の規則に当たりました |
| `encoder_too_large` | `model.safetensors`が192 MiBを超える、または文章の置き場が残りません |
| `text_work_not_removed` | 文章の作業copyを消せませんでした。runは始まりません。手で確認します |

## 8. 実接続の確認（人が行う・未確認）

**この確認は、まだ誰も行っていません。** 次を、人が、1つの公開repoで行います。通常の検査（pytest）は通信を塞ぐので、確認はCLIで行います。

準備（人）：

1. 小さい公開のdatasetを1つ選びます。ライセンスが許可できるもので、gatedでなく、個人データを含まないと判断できるものにします。hubのページで、完全な40桁のcommit SHAを控えます。tokenは使いません（`HF_TOKEN`などが環境にあっても読まれません）。
2. 次を実行します。

```bash
uv run factory hf inspect <owner/name> --revision <commit-sha> --kind dataset
```

3. 出力の`entry`を`contracts/hf/allow-list.yaml`の`entries`へ写し、`id`・`purpose`・`approver`・`date`を埋め、`personal_data`を決め、`allowed_licenses`にそのライセンスを足します。`sha256`か`size`が`null`のfile（LFSでない小さなfileでは、hubのmetadataがSHA-256を返さないことが多いです）は、次の手順で固定してから書きます。

`null`のfileの固定は、**人が工場の外で行う手順**です。工場はSHA-256を求めて書き込みません。取ったfileは信頼できないデータです。開かず、実行せず、projectの外の、空の新しいdirectoryに置きます。

```bash
curl -L -o <new-empty-dir>/pin-check "https://huggingface.co/datasets/<owner/name>/resolve/<commit-sha>/<path-in-repo>"
shasum -a 256 <new-empty-dir>/pin-check
wc -c < <new-empty-dir>/pin-check
```

- modelのrepoでは、URLの`datasets/`を除きます。2回取って、同じSHA-256と同じbytesになることを確かめます。hubの画面にfileの大きさがあれば、一致を確かめます。
- `sha256`には`sha256:`の後ろに64桁の小文字の16進、`size`にはbytesの数を書きます。`size`はdownloadの上限にもなるので、正確に書きます。
- この値は、あなたがそのとき取ったbytesを固定するだけです。作者やfileの中身が正しいことを示しません。
4. 次を実行します。

```bash
uv run factory fetch --asset hf:<id>
uv run factory fetch --asset hf:<id>
uv run factory fetch --asset hf:<id> --offline
```

記録すること（確認した日・commit SHA・実行した人とともに）：

- `inspect`の終了コードと、応答の形が想定どおりだったか。想定は、metadataにfileの一覧（名前・大きさ・LFSのSHA-256）、commit SHA、gatedとprivateの印、ライセンスがあることです。足りなかった項目の名前を書きます（行とcardの本文は書きません）。
- 1回目の`fetch`の終了コードと表示（`downloaded`のはず）。2回目は`cached`のはずで、`--offline`も同じです。
- **redirect先のhost**：取得に成功したら、`.factory/data/raw/hf-<id>/provenance.json`の`download_hosts`を書きます。`FAILED: host not in allowlist: <host>`で止まったら、そのhost名を書きます。これが、実測していないhostの一覧（`data/hf.py`の`HF_DOWNLOAD_HOSTS`）と合うかを示す事実です。hostの一覧を変えるかは、人が決めます（codeの変更です）。
- 失敗したときの理由コードと、標準エラーの1行。tokenとURLのqueryは、記録しません。

結果の読み方：

- 上の項目が記録されるまで、**実接続は未確認**と書き続けます。1つのrepoでの成功は、ほかのrepoや、hubの将来の変更での成功を示しません。
- 想定と違った場合（応答の形、host）は、事実を記録して、修正の依頼にします。想定に合わせて記録を書き換えません。

## 9. 確認状況

- 許可一覧・関門・取得・`inspect`・`--asset`・`--text-column`・`--encoder`は、合成のdata・偽の転送・合成の小さなencoderを使う試験で確かめています。通信はしていません。
- **hubへの実接続**、redirect先のhost、metadata APIの応答の形、実在のencoder（実在のmodel）での埋め込みの実行、利用者の実データでの実行、Claude Codeからの依頼への応答は、記録が無い（未確認）です。
- 埋め込みのplugin `text-embed`の承認は、人が行います。許可一覧への項目は、この手順書の時点ではありません。

<!-- D08:end -->
