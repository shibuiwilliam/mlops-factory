# データセット・モデルとケース別の契約

> CLAUDE.md §5 から分割（2026-11-14）。目的・制約の正本の一部であり、要約はCLAUDE.mdにある。

オープンデータであっても、取得元、利用条件、加工、取得時刻、SHA-256、分割、制約を記録する。公開モデルはモデルカードのライセンスと重みrevisionを記録する。学習元コーパスの権利やモデルの正しさまで、その表示から保証しない。

| ID・用途 | 選定データ | 基準モデル → 比較モデル | 主指標・主な注意点 |
|---|---|---|---|
| `anomaly_demo` 設備の異常候補抽出 | UCI AI4I 2020、10,000行、人工データ、CC BY 4.0 | 正常学習データからの頑健な距離スコア → IsolationForest | Average Precision、アラート率制約下の再現率。故障種別列と目的変数を入力から排除 |
| `fraud_demo` 要確認取引の検出 | `fraud-transactions-v1`：下記の独自合成取引 | 金額ルール → class weight付きLogisticRegression / HistGradientBoosting | Average Precision、日次レビュー上限内のRecall、仮定した損失。顧客・端末・時刻・遅延ラベルを保持 |
| `forecast_demo` 翌1時間の需要 | UCI Bike Sharing `hour.csv`、17,379行（UCIページ記載は17,389。実ファイルで確定、[ADR-0010](../dev/adr/0010-data-assets-and-fraud-generator.md)）、CC BY 4.0 | 前週同時刻のseasonal naive → 過去lagと暦のHistGradientBoostingRegressor | MAE主、RMSE・時間帯別誤差副。行順shiftを時間lagと同一視しない |
| `recommendation_demo` 次の買物かごの商品 | UCI Online Retail、541,909行、CC BY 4.0 | 過去人気順 → 疎行列item-item cosine / TruncatedSVD 32次元 | Recall@10、NDCG@10、catalog coverage。暗黙フィードバックを扱う |
| `vision_demo` 衣料画像の10分類 | Fashion-MNIST、60,000 train / 10,000 test、MIT | 画素の線形分類 → 小型CNN。公開MobileNetV3の転移学習も比較 | macro-F1主、accuracy・クラス別Recall副。公式testは受入用 |
| `nlp_demo` 英語SMSのspam分類 | UCI SMS Spam Collection、CC BY 4.0、件数は実ファイルで確定 | TF-IDF + LogisticRegression → 固定MiniLM埋込み + LogisticRegression | spamのAverage Precision主、F1・hamの誤検知率副。同文・近重複を同一分割へ |

データ出典：[AI4I](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)、[Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)、[Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)、[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)、[SMS Spam](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)。表の用途・分割・評価方法は本プロジェクトの設計である。

**ケースidの改名（M20、[ADR-0086](../dev/adr/0086-rename-demo-cases.md)）**：上の表のidが現在のcase idである。旧名（`anomaly`・`fraud`・`forecast`・`recommendation`・`vision`・`nlp`）は、新しい入力としては拒否し、新しいidを示す。id・旧名・対応は`src/mlops_factory/caseids.py`の1か所にあり、使用中のidは`ACTIVE_CASES`である。旧名は、過去の記録（候補・台帳・lineage・manifest・MLflowの記録）を読むための名前として残し、記録は書き換えない。読むときは新しいcaseに対応づける。契約は`contracts/cases/anomaly_demo/`などidの名前のdirectoryに新しいfileとして足した（schemaの版はv2以降。値は旧と同じで、旧fileとv1の固定は変えない）。手順書とデータカードのfile名は、手順書は旧名のまま（`docs/user/guides/cases/anomaly.md`など）、データカードは新しいidのfileを足した（`docs/user/cards/data/anomaly_demo.md`など。旧名のfileは過去の生成物として残る）。評価基準・閾値・予算・禁止特徴・分割・主指標は変えていない。旧名で固定した候補は新しいidでは使えず、新しいidで固定し直す（[06](06-evaluation.md)）。

不正検知は、[Fraud Detection Handbookのシミュレーション設計](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html)を参考に、NumPyで独自の小規模生成器を実装する。取引金額・顧客行動・一時的な端末侵害を生成し、seed、生成器版、真のfraud、ラベル到着を分離する。上流notebookコードや配布pickleは取り込まない。上流は[コードがGPL v3、本文・図がCC BY-SA 4.0](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook/blob/main/README.md#license)であり、データの権利と混同しない。独自生成データはオープンな検証fixtureとして再生成可能にし、配布条件を資産台帳に明記する。人工的な規則の学習を、現実の金融不正の性能とは呼ばない。

公開事前学習モデルは、画像に[`timm/mobilenetv3_small_100.lamb_in1k`](https://huggingface.co/timm/mobilenetv3_small_100.lamb_in1k)（Apache-2.0、約2.5M parameters）、NLPに[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)（Apache-2.0、384次元埋込み）を選ぶ。画像は白黒を3チャネル化しモデルカードの224px変換を適用、backboneを凍結して分類headを学習する。MiniLMも標準では凍結する。事前学習モデルが単純な基準モデルを上回ることを前提にしない。

ケースごとの追加規則：

- AI4Iに実在設備の連続した時刻や個体履歴があると仮定しない。正常限定学習・混合検証・混合受入の固定分割を作り、ラベルを使う点と合成データの限界を開示する。
- 合成取引は時間順に分割し、顧客履歴はその時点までの観測だけを使う。`fraud_scenario`、未到着のfraudラベル、生成器の潜在状態は入力禁止。
- 需要予測は予測起点`t`から区間`[t,t+1h)`の需要を予測する。原データの時刻は集計区間の開始を表すものとして扱い、`[t-1h,t)`の需要が`t`に確定するという再生上の仮定を置く。将来の実測天気、`casual`、`registered`、予測対象区間の`cnt`は禁止。欠けた時間の扱いを固定し、rollingの前に時間軸とshiftを検査する。
- 推薦は請求書単位で分割し、同一basketを境界で分断しない。購入済み商品の再推薦を許すnext-basket仕様とする。未来の品揃え・購入を特徴に使わず、新規顧客には人気順へ退避する。未来の未登録商品を正解から黙って削除しない。
- 画像の公式train内でtrain/devを作る。liteの学習標本もclassを保って固定する。強調・回転等のaugmentationはtrainに限定する。
- SMSには電話番号等が含まれ得る。生本文をログやLLMへ出さない。送信者や時刻を推測で補わず、正規化した重複群を分割単位にする。日本語への有効性は対象外とする。

**M7で加えた比較モデル（実装済み、dev評価だけ）**：fraud_demoとforecast_demoの比較モデルに、XGBoost・LightGBMの候補を足した（dependency group `tabular`、M02・M03）。M7では評価基準・禁止特徴・分割・主指標を変えていない。受入評価は実行していない。他のケースの基準・比較モデルは変えていない（[ADR-0070](../dev/adr/0070-tabular-models-and-serving-backends.md)）。

**M17で加えたcaseの記述子（V10で実装、`tasks/V10.yaml`）**：組み込みの6case（上の表）は、`src/mlops_factory/contracts/case_descriptors.py`の1つの表（`BUILTIN_CASES`。id・課題・主指標・取得する資産・分割の元）にまとめた。今までの一覧（契約v1の`CaseId`、コンソール、`LOADERS`など）は残し、記述子と一致することを試験で縛る。本体の外のcaseは、manifestの種類が`case`のpluginで、人が持つ許可一覧にidと配布物のdigestがあるものだけを、登録したprocessの間だけ登録できる。そのcaseは本体のprocessでimportせず、工場が取得・分割するdataを持たない。契約v1のcaseは閉じた列挙のままなので、pluginのcaseは固定・受入評価・配備に通らない（caseの契約の新しい版は作っていない。通すかは人の決定）。pluginのcaseを登録する製品の呼び出し元もまだ無い。6caseの禁止特徴・分割・主指標・評価基準は変えていない（[ADR-0084](../dev/adr/0084-m17-versioned-changes.md)）。

**Hugging Faceのdataset・modelの取込み（M21、[ADR-0087](../dev/adr/0087-huggingface-import.md)。D05〜D08で実装・記述。状態の正本は`tasks/<ID>.yaml`）**：取得元は、UCIとGitHubの許可一覧と固定の2件の公開model（`assets/models.yaml`）に加えて、**人が`contracts/hf/allow-list.yaml`（保護path）へ登録したHugging Faceのrepoだけ**になった。この取込みは6ケースの契約・固定・受入評価・配備には接続せず、dev評価のquick（[設計18](18-quick-modeling.md)の12A章）だけが使う。6ケースの禁止特徴・分割・主指標・評価基準は変えていない。コードは`src/mlops_factory/data/hf_allowlist.py`（許可一覧と関門）・`data/hf.py`（`inspect`と取得）・`data/hf_cli.py`（命令）にある。

- **許可一覧**（`factory.hf-allow-list/v1`。必須の項目と省略時の既定は一覧のfile先頭の説明に従い、定義の無い項目は拒否する。YAMLのanchorとaliasは拒否する）：`allowed_licenses`（人が許可するSPDX idの集合。空が既定で、空なら何も通らない）と`entries`。一覧は空で始まり、項目の追加とライセンスの集合の決定は人が行う。agentは編集しない。一覧のfileが無いときは空の一覧として扱い、読めない一覧・検証に失敗する一覧は空にせずエラーにする（編集の誤りに気づくため）。
- **項目の内容**：`id`・`kind`（`dataset`または`model`）・`repo`（`owner/name`）・`commit`（40桁の小文字16進のcommit SHA。branchとtagは動くので拒否する）・`files`（fileごとに`name`・`size`・`sha256`。`size`はそのfileのdownloadの上限でもある）・`license`・`purpose`・`personal_data`（`no`・`yes`・`unknown`）・`personal_data_accepted_by`・`gated`・`approver`・`date`。
- **asset kindごとに取れるfile**：

| kind | 取れるfile | 拒否するfile | 使い道 |
|---|---|---|---|
| `dataset` | Parquet（`.parquet`）とCSV（`.csv`） | それ以外 | `factory quick run --asset hf:<id>`。quickは1項目につきdata fileがちょうど1つの項目だけを受け付ける |
| `model` | `.safetensors`、設定とtokenizerのjson（`config.json`・`tokenizer.json`など）、`vocab.txt`・`merges.txt`・`tokenizer.model`・`spiece.model` | pickleと実行codeと圧縮の形式（`.pkl`・`.bin`・`.pt`・`.joblib`・`.py`・`.zip`など） | 文章の列の埋め込み（`--text-column`と`--encoder hf:<id>`）。`model.safetensors`・`config.json`・`tokenizer.json`を全て持つ項目だけ |

- **関門**（`check_entry`。取得の前に、通信なしで検査する）：`gated`（private・gatedは拒否。tokenは送らない）、ライセンス（無し・`other`・不明・非商用・gatedや独自条件の語を含むものは、許可の集合に入れても拒否する。許可の集合に無いものも拒否する）、個人データ（`personal_data`が`no`でないときは`personal_data_accepted_by`を人が書かなければ拒否する）、file名と種類（上の表。絶対path・`..`・使える文字の外は拒否する）、大きさ（datasetは1fileあたり512 MiB、modelは1fileあたり2 GiB、1項目の合計4 GiB、1項目あたり64 file。8 MiBを超えるjsonは中身を検査できないので拒否する）。ライセンスの表示は、学習データの権利の確認ではない。権利は人が確認する。
- **取得**：`uv run factory fetch --asset hf:<id>`。一覧にある`repo`・commit SHA・fileだけを、既存のdownload経路（許可host・HTTPS・redirectの検査・fileごとの上限・SHA-256を受信中に計算）で取り、大きさ・SHA-256・中身の枠（Parquetとsafetensorsの枠、jsonに`auto_map`・`trust_remote_code`・`custom_pipelines`が無いこと）に通ったものを、`.factory/data/raw/hf-<id>/`へ一度のrenameで公開する。失敗したら何も残さない。木には取得したfile、`provenance.json`、`manifest.json`が入る。`provenance.json`は、repo・commit・fileの名前・大きさ・SHA-256・ライセンス・`purpose`・`personal_data`・`personal_data_accepted_by`・承認者・承認日・項目のdigest・`source_url`・取得時刻・redirect先のhost・`anonymous`・`rights_note`を持つ。`manifest.json`は、出所のURL・ライセンス・repoの所有者名・fileのdigestと大きさ・取得時刻と、承認者・承認日・`purpose`・`personal_data`を書いた`notes`を持つ。`purpose`・承認者・`personal_data_accepted_by`は、人が許可一覧に書いた文字列のまま保存する（データの値ではないが、個人名を含みうる。quickの記録だけが承認者を`<redacted>`の規則に通す。[設計10](10-security.md)）。tokenとqueryは記録しない。同じ項目で大きさ・digest・木の中身が全て一致する複製は、再取得せず`cached`とする。
- **登録の案**：`uv run factory hf inspect <owner/name> --revision <commit SHA> --kind dataset`は、hubのmetadataだけを読み、項目の案をYAMLで出す。行・cardの本文は出さない。何も登録しない。出力は`note`・`entry`・`verdicts`・`refused_files`で、人は`entry`を使う。案の`id`・`purpose`・`approver`・`date`は空で、`personal_data`は`unknown`、hubがSHA-256を返さないfile（LFSでない小さなfileなど）の`sha256`は`null`である。人が空の項目を埋め、`personal_data`を決め（`no`以外は`personal_data_accepted_by`が要る。`unknown`のままでは、取得の関門が`personal_data`で拒否する）、ライセンスとデータの権利を確認してから、一覧へ書く。拒否は`refused (<code>)`、通信の失敗は`FAILED: ...`と標準エラーに出て、どちらも終了1（使い方の誤りは64）。
- **quickの入力にするときの上限**：取得の上限（datasetの1fileは512 MiB）とは別に、`factory quick run`のprofileごとの上限が掛かる（`lite`：100 MiB・500,000行・300列、`standard`：500 MiB・2,000,000行・500列、`extended`：1,024 MiB・5,000,000行・1,000列。さらに、行×使う列×8 bytes×4が`rss_target_gib`の半分を超えると拒否する）。`lite`では、取得できたdatasetでも、100 MiBを超えれば`quick run --asset`が`too_large_for_profile`（終了1）で拒否する（[設計18](18-quick-modeling.md)の12A.4）。
- **扱わないもの**：private・gatedのrepo（tokenを送らない）、画像・音声、入れ子の列、fine-tuning、取り込んだmodelの受入・配備への接続。`datasets`ライブラリは使わず、loading scriptは実行しない。
- **未確認**：hubへの**実接続は一度も確認していない**（一覧は空であり、実接続は人が行う。手順は[手順書](../user/guides/huggingface.md)の末尾）。fileのredirect先のhost（`data/hf.py`の`HF_DOWNLOAD_HOSTS`）と、metadataのAPIの応答の形は、実測していない仮定である。実測で違えば、hostの追加は人が決める。

<!-- D08:end -->
