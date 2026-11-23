# ADR-0010: 公開資産の取得、資産台帳、独自の合成取引生成器

- 状態：採用（2026-11-14、D01）
- 実装：`src/mlops_factory/data/{fetch,materialize,fraud_generator}.py`、`assets/assets.yaml`、`assets/models.yaml`、`assets/assets.lock.json`

## 決定

- **取得元**：UCI（AI4I 2020、Bike Sharing、Online Retail、SMS Spam Collection）は`archive.ics.uci.edu/static/public/...`の公式zip。Fashion-MNISTは公式GitHubリポジトリ（`github.com` → `raw.githubusercontent.com`へのHTTPSリダイレクト）。S3のwebsite endpointはHTTPのみのため使わない。
- **取得の規則**：宣言済みURLだけ、`allowed_hosts`だけ（リダイレクトの各hopも検査）、HTTPS必須。サイズ上限とContent-Lengthの照合、`.partial`への書込みとSHA-256計算、pinned digest（`assets/assets.lock.json`）と公開MD5（Fashion-MNIST READMEの4値）の照合が通った後にだけ原子的renameする。失敗時は何も残さない。zipは宣言したmemberだけを展開し、絶対path・`..`・symlink・圧縮率200倍超・500 MiB超を拒否する。offlineでは通信せず、ローカルcopyをmanifestのdigestで検証する。
- **lock**：初回取得で各ファイルと展開物のdigestを`assets/assets.lock.json`に固定し（trust on first use）、以後は不一致を拒否する。lockはGitで追跡する。
- **公開モデル**：`assets/models.yaml`のrevision（commit SHA）とallow_patternsで`huggingface_hub.snapshot_download`し、`HF_HOME`をproject内に固定する。取得後にpickle系・ONNX等・コードを含む拡張子があれば全削除して失敗にする。huggingface_hub内部のリダイレクトは本実装の検査対象外であり、revision固定・safetensors限定・取得後digestのlockで補う。
- **合成取引 `fraud-transactions-v1`**：`fraud-gen/1.0.0`として**fraudモデルの開発前に固定**した（docstringに設計）。U02の結果を見て生成器を調整しない。変更は新しい版と新しいデータを作る。生成物のdigestもlockに固定し、再生成で一致しなければ「生成器またはパラメータが変わった」として拒否する。上流のFraud Detection Handbookは着想のみで、そのコード（GPL v3）・本文（CC BY-SA 4.0）・pickleは含まない。生成データは本プロジェクトのコードの出力としてApache-2.0で再生成できる。
  - 調整の経緯：初版のパラメータで不正率が6.4%（端末侵害が支配的）になった。現実的な1–2%へ下げ、liteの取引量を上限3万件内で増やした（受入期間の陽性が手続き上の下限50件を下回ると、構造的に`inconclusive`になるため）。モデル学習の前に行った調整であり、モデルの性能を見た調整ではない。
  - 実測（seed 20261114）：lite 22,555件・顧客100・端末20・60日・不正率1.50%（端末侵害137、アカウント乗っ取り146、カードのテスト利用55）、未到着ラベル507、訂正201、受入相当の最後20%期間の陽性88。standard 160,525件・不正率1.92%・同期間の陽性569。

## 実ファイルで確定した事実（2026-11-14取得）

| 資産 | 事実 | 設計文書との差 |
|---|---|---|
| Bike Sharing `hour.csv` | 17,379行。2011-01-01〜2012-12-31の17,544時間のうち165時間が欠測 | CLAUDE.md/04-cases-dataの17,389（UCIページの値）を17,379へ訂正 |
| AI4I 2020 | 10,000行、`Machine failure` 339件。故障モード列が立つが`Machine failure=0`が18行、`Machine failure=1`だがモードなしが9行 | 目的変数は`Machine failure`列とし、不一致はD02で件数を記録 |
| SMS Spam Collection | 5,574件（spam 747、ham 4,827） | 件数を確定 |
| Fashion-MNIST | train 60,000、test 10,000。4ファイルとも公開MD5と一致 | 一致 |
| Online Retail | `Online Retail.xlsx`（zip 23.7 MB） | 行数・除外はD02で記録 |

licenseは配布元の表示であり、data ownerの確認（各autonomy契約の`data-rights`）は未了のまま。

## 検証

`tests/integration/test_fetch.py`（ローカルHTTP serverで正常・許可リダイレクト・offline・checksum不一致・改ざんされたローカルcopy・不許可host/HTTP/loopback・500/404・途中切断・path traversal・絶対path・symlink・zip爆弾・サイズ上限）、`tests/unit/test_fraud_generator.py`、`tests/integration/test_local_assets.py`（実データのoffline検証、記録した件数、生成器の改変検出）。
