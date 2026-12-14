# docs/ の案内：利用者と開発者

この工場の文書は、**利用者**と**開発者**（工場自体を開発・検証する人とClaude Code）で分けてある（[ADR-0066](dev/adr/0066-separate-dev-and-user-materials.md)）。全ファイルの分類は[materials.md](dev/materials.md)。

**主な入口は Claude Code です。** 利用者は、プロジェクトで `claude` を起動し、機械学習の作業を自然文で依頼します（手順は[はじめて使う](user/guides/getting-started.md)）。CLI（`make` と `uv run factory …`）は補助の入口です。

## 利用者

全体像から読むなら [MLOPS_FACTORY.md](../MLOPS_FACTORY.md)（機械学習の開発の流れ、自動で行うことと人が決めること、各段階の証拠、できないこと）。

1. [README](../README.md)：何ができるか、動かし方、確認状況の印。できないことと確認していないことは、[全体像](../MLOPS_FACTORY.md)の 6 章。
2. [はじめて使う](user/guides/getting-started.md)：必要なもの、用語、最初の 30 分の手順、よくあるエラー。
3. [サンプルを動かす](user/guides/samples.md)：6 ケースの小さな確認、`make demo` の待機、結果の読み方、通しの例。
4. [ケース別の手順書](user/guides/cases/README.md)：6ケースの構築・学習・評価・実行・停止・削除（Claude Code 併用）。
5. [応用](user/guides/advanced.md)：探索、実験ループ、バッチ推論、非同期の推論、管理コンソール。
6. [表形式データの素早い検証（quick）](user/guides/quick-modeling.md)：手元の CSV の目的変数を、dev の評価として素早く見る。6 ケースとは別の砂場です。Hugging Face の dataset・encoder を使う手順は[Hugging Face の取込み](user/guides/huggingface.md)。
   KPI の改善など目的の形の依頼から施策の案と dev の評価へ進む手順は[目的から始める検討（discovery）](user/guides/discovery.md)。
7. [管理コンソール](user/guides/console.md)：状態の閲覧に加えて、quick・MLflow の記録・評価の報告・データと記録・推論・実行の時系列を読む。
8. [運用のrunbook](user/runbooks/operations.md)：起動・停止・再開・rollback・人の承認・kill switch・復旧。ほかのrunbookは`docs/user/runbooks/`。
9. [Data Card](user/cards/data/)：ケースごとのデータの出典・分割・EDAの要約。
10. Claude Code 以外の agent：[OpenAI Codex](user/guides/agents/codex.md)（T0 の助言だけ。guard の動作は未確認）、[OpenCode](user/guides/agents/opencode.md)（T0 の助言だけ。この工場では導入しておらず、動作は未確認）。
11. 保存先と実行先の adapter（既定は手元のまま。選ぶのは人）：[S3 互換の ObjectStore](user/guides/plugins/s3-objectstore.md)（実際の S3・MinIO への接続は未確認）、[remote の ComputeRunner](user/guides/plugins/remote-runner.md)（実際の cloud での実行は未確認）、[container の ComputeRunner](user/guides/plugins/container-runner.md)（container で実行してよい操作がまだ宣言されておらず、設定で選んでも拒否される）。
12. 結果と限界（開発者向けの記録）：[M7 の結果](dev/report/m7-results.md)、[実機確認の記録](dev/report/m7-usage-check.md)、[検証報告](dev/report/verification-report.md)（M5）、[ADR-0065](dev/adr/0065-m5-results.md)（M5）。

## 開発者

構成の全体像は [ARCHITECTURE.md](../ARCHITECTURE.md)（開発者向け。層、依存の向き、状態機械、ポート、保護 path、拡張の入口）。

1. [DEVELOPMENT.md](../DEVELOPMENT.md)：開発者向けREADME（入口）。タスクの`verify`→`done`、検査の階層、並列開発、コードと資料の地図。
2. [CLAUDE.md](../CLAUDE.md)：常に守る開発契約（Claude Codeがルートから読む）。
3. [PLAN.md](dev/PLAN.md)：計画の索引。[タスク一覧](dev/plan/status.md)（生成物）、[M7の計画](dev/plan/m7.md)、[M11の計画](dev/plan/m11.md)（quick）、[M12の計画](dev/plan/m12.md)（コンソールの記録の表示）、[M13の計画](dev/plan/m13.md)（高速化・ty）から[M18の計画](dev/plan/m18.md)（英語版）まで（再設計と多agent対応を含む）。実装した範囲と限界は[M13・M14](dev/report/m14-results.md)・[M15](dev/report/m15-results.md)・[M16](dev/report/m16-results.md)・[M17](dev/report/m17-results.md)・[M18](dev/report/m18-results.md)の結果の文書にあり、状態の正本は`tasks/`。
4. [最新の引継ぎ](dev/handoff/)：状態・未解決・次の操作。
5. [ADR](dev/adr/)・[開発のrunbook](dev/runbooks/parallel-development.md)・[調査](dev/research/README.md)（設計の根拠。調査レポートは非公開）。

## 両方が参照する

[docs/design/](design/01-purpose.md)：目的・資源・構成・ケース・契約・評価・推論・ハーネス・人・セキュリティ・コマンド・ドリフト検知・説明可能性・portとplugin・agentの操作面の**仕様の正本**。

[docs/en/](en/README.md)：英語版（README・全体像・利用者の手順書・仕様・開発者の入口）。日本語の文書が正本で、食い違うときは日本語が正しい。
