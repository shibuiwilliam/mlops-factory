# M18の結果（文書の英語版）

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`、一覧は[status.md](../plan/status.md)。この文書は状態を主張しない。決定は[ADR-0081](../adr/0081-english-documents-and-comments.md)、計画は[m18.md](../plan/m18.md)。2026-12-05に記録した。全件回帰（T18）は2026-12-05に3回目で通った（結果の正本は`tasks/T18.yaml`）。

## 実装したもの

| task | 内容 |
|---|---|
| K16 | 英語版の置き場（`README.en.md`・`docs/en/`）、鮮度と対応の検査（`scripts/dev/doc_i18n.py status [--strict]`）、規則と対訳表（`docs/en/README.md`） |
| K17 | `README.en.md`・`docs/en/MLOPS_FACTORY.md`・`docs/en/user/guides/getting-started.md`。`README.md`の先頭に英語版への1行 |
| K18 | `docs/user/`の全32件の英語版と、`docs/README.md`の英語版（`docs/en/docs-map.md`） |
| K19 | `docs/design/`の全20件の英語版 |
| K20 | `docs/en/DEVELOPMENT.md`・`docs/en/ARCHITECTURE.md`・`docs/en/CONTRIBUTING.md`（`DEVELOPMENT.md`から書いた手引き） |

英語版は58件。全て、元のsha256を先頭に持ち、元のcode block・inline code・URLが一字一句同じで、相対linkが解決する（`status`で58件が新しい）。

## 進め方

依頼者の「速く完了させる」指示（2026-12-05）で、翻訳は11のsubagentで並行して行い、検査は機械で確かめられること（digest・code・URL・link・見出しの構造）に絞った。独立レビューは行っていない。

## 限界と、決めていないこと

- 英語の文章は機械では確かめない（2026-12-05に依頼者が確認した）。正本は日本語のまま。
- anchor（`#…`）は検査しない。他の英語版の見出しの訳を変えると、そこへのanchorが切れうる。
- 元の文書が変わると英語版は「古い」と一覧に出るだけで、通常の検査は失敗にしない（公開の前に`--strict`で確かめる）。
- `docs/user/guides/cases/fraud.md`の閉じていないbacktickを直した（元の文書の誤り）。

## 人の決定（2026-12-05）

- 英語の文章の確認：依頼者が確認した（OK）。
- 正本の言語：日本語のまま（依頼者の確認）。
