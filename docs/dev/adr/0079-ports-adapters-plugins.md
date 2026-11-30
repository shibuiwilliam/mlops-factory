# ADR-0079: ports・adapters・pluginsへの再設計（M14・M16・M17）

- 関連：[ADR-0001](0001-project-boundary-and-storage.md)、[ADR-0014](0014-parallel-subagents.md)、[ADR-0066](0066-separate-dev-and-user-materials.md)、[ADR-0068](0068-temporal-orchestration.md)、[ADR-0070](0070-tabular-models-and-serving-backends.md)
- 仕様：[設計19](../../design/19-ports-and-plugins.md)。計画：[m14.md](../plan/m14.md)・[m16.md](../plan/m16.md)・[m17.md](../plan/m17.md)

## 状態

提案（実装前）。2026-11-30に、依頼者の依頼により起草した。この文書は結果を主張しない。

## 背景

依頼（2026-11-30、依頼者の言葉）：「アーキテクチャを再設計し、実行環境として各種クラウドや各MLライブラリをサポートできるように抽象化せよ。具体的にはコア機能、周辺機能、外部接続インターフェイス、プラグイン機能を分けて、それぞれを疎結合に独立して開発できるように再設計せよ。」

調査の結果（コードを読んだ範囲。2026-11-30）：

- `src/mlops_factory`は509 file・約17.6万行。遅延importを含めると、21 packageが1つの循環にまとまる。依存の向きの検査は、製品→開発の1方向だけである。
- 実行環境への結合：`FactoryPaths`の参照が209 fileにある。SQLiteの接続は18 fileで30か所、SQLの実行は62 fileで486か所で、repositoryの抽象は無い。processの起動と管理は33 module。portは固定で、loopbackだけを許す。依存の解決はmacOSだけで、Linuxの実行環境は無い。
- MLライブラリへの結合：caseの登録が複数のfileに重複する。推論backendのfactoryは`backends/`の中に限り、外のpluginは設計上拒否される。boosterを1つ足すと、契約・backend・case・pipeline・コンソールの語彙まで直す。
- 動かすと何かが無効になる箇所：`pipeline.yaml`の`code_deps`（82 file。`uv.lock`を含む）はstage cacheの鍵に入る。評価器のdigestは16 fileにまたがる。recommendationの読込みは固定したmoduleの変更で拒否される。契約v1の20 schemaのうち16はcaseの列挙を埋め込む。

## 決定

1. **ファイルは動かさない。** ports（接続の口）・adapters（実装）・plugin host を、今のコードの横に足し、依存の境界の検査を段階的に厳しくする。理由：pathの固定（task定義・試験・digest）が多く、移動は大量の無効化を招く。
2. 層は`kernel → domain → application → ports ← adapters・plugins`にする。CLIとコンソールは入口で、adapterをimportするのは組み立ての1か所（composition root）だけにする。
3. 口（port）は、ObjectStore・StateStore・Orchestrator・ComputeRunner・ExperimentTracker・ModelRegistry・ServingTarget・DataSource・SecretProvider・AgentProviderの10個から始める。各口は、偽の実装・今のlocal実装・（あれば）vendorの実装に、同じ適合試験をかける。
4. **pluginは信頼しないcodeとして扱う。** 読み込み前に読めるdata だけのmanifestを持ち、人が持つ許可一覧にあるidと配布物のdigestだけを読み込む。別processで動かし、file（JSON・Parquet・npz）で受け渡す。pickle・joblib・`trust_remote_code`・候補のdataから来るmodule名は使わない。
5. **手元に残すもの**：受入評価とholdoutのlabel、操作者の鍵、permitの発行・失効と:8200、正本の台帳、予算とkill switch、候補の固定とdigestの検証、認証の無いコンソール。外の部品はbyteとdigestを返し、手元で再検証する。
6. **まず無効化を伴わない範囲をやる**（M14は挙動を変えない。M16は実証）。契約の新しい版・Linuxのlock・caseのplugin化・評価器の分離は、無効化が1回で済むようにまとめ、人の決定を前提にする（M17）。
7. 実証は2つ。**ライブラリ**：quickのモデル族を記述子にし、torchの表形式モデルを別processのpluginで足す（torchは固定済みで、契約も固定fileも変えない）。**クラウド**：S3互換のObjectStore（内容addressで不変なので、提供者を信頼しなくてよい。台帳やpermitの意味に触れない。偽の転送で試験できる）。SDKはpluginの別環境に置き、本体の`uv.lock`を変えない。

## 却下した案

- packageの大きな引越し：固定したdigestと証拠を一度に壊す。
- cloudの計算や台帳から始める：Linuxのlockと、正本の移動が要り、権限と整合の設計が先に必要になる。
- entry pointsで見つけたpluginを自動で読み込む：任意のcodeの実行になる。

## 人の決定が要るもの

- pluginの許可一覧（`contracts/`配下。保護path）の持ち主と承認の手順。
- 外部のSDKの依存・network・資格情報（実接続の試験は人が行う。skipは成功にしない）。
- M17の全て：契約の新しい版、stage cacheの全無効化、評価器の再固定、M5の候補の扱い。
- どのcloud・どのライブラリを次に支えるか。

## 限界・未確認

- 実行していない（静的な読み取り）。import graphは動的importを含まない。TypeScriptは分析していない。
- Linuxのwheel、container、cloudのSDK、別環境のpluginと`uv run`・snapshot・materialsの規則の共存は未検証。
- stage cacheの環境の事実はOS・arch・imageを含まない。remoteの実行とcacheを共有する前に直す（V09）。
