# M20の結果：case idの改名（`<case>_demo`）

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`。この文書は状態を主張しない。決定は[ADR-0086](../adr/0086-rename-demo-cases.md)、計画は[m20.md](../plan/m20.md)。

## 実施したtask（すべてレーンで検証し、完了を記録した）

| task | 内容 | 検証の要点 |
|---|---|---|
| V13 | `caseids.py`：旧名と新名の対応を1か所に。`ACTIVE_NAMING`の切替の守り（flip guard） | 単体試験 |
| V14 | 評価器のholdout識別を旧名のまま引き継ぐ。`factory evaluation refreeze`（人だけ、評価責任者だけ、独立再計算、`change_evaluator`のpolicy関門） | 49試験 |
| V15 | `contracts/cases/<c>_demo/`と契約の新しい版（business・data・evaluation・deployment・autonomy v2、experiment v3・v4）。v1は不変 | 187試験 |
| V16 | 切替：`cases/<c>`・`pipelines/<c>`を`<c>_demo`へ。case名を持つ表と文字列を新idへ。旧名の記録は`caseids`を通して読む | 21試験＋回帰 |
| V17 | CLI・Makefile・コンソール（Python・TS）・sample入力：新しいidだけを受け、旧名は新しいidを示して拒否。旧名の記録は同じcaseにまとめる | 48試験＋console-check |
| V18 | 文書（日英）、設計04・06、`contract.md`と生成物、skill、ADR-0086の状態 | 84試験 |
| T20 | 全件回帰 | pytest 12,588件、失敗0（1,802秒）、`factory check --static`合格 |

## 変えなかったもの

評価基準の値、承認policy、予算上限、v1の契約とJSON schema、M5の証拠、乱数seed・salt・分割（分割の行idの集合は、新旧で同じ値を試験で固定した）。

## 独立レビューで見つけて直した欠陥（完了の前）

| task | 欠陥 |
|---|---|
| V13 | `naming=`が未検証、V16が1か所の切替で済まない |
| V14 | refreezeにpolicy関門が無い、TOCTOU、`CaseIdError`で落ちる |
| V15 | ADRの根拠が誤り、autonomyの写しの説明不足 |
| V16 | 旧記録の件数の過小計上（`controller.py`・`tuning/report.py`）、旧idの記録を評価器が黙って飛ばす、旧idの記録で`KeyError`、表示名の置き換えすぎ、v1整合試験（C03）が新しいidを読んでいた、pinsの文言（「挙動は同じ」が不正確） |
| V17 | 他のCLIが旧名を検査しない、overviewで同じcaseが2行、旧名のcardが新名のdirectoryに隠れる、2つのreaderが1つの名前だけ数える |
| V18 | 手順書の確認状況の印（旧名での実行記録）が新しいidでの再実行に見える、skillが存在しないguide fileを指す |

## 回帰T20の経過

| 回 | 結果 | 原因と対処 |
|---|---|---|
| 1 | 不合格（13件） | `--case`の共通helperを`cli/`に置き、下の層が上の層をimportした（層の試験）。`future`のcaseで69を返す試験が`--case`の検査に先に拒まれた。V16でskipにした試験は、レーンでは「合格していない」と数えられる |
| 2 | 不合格（lint） | 試験の書き換えのimport順と行長 |
| 3 | 不合格（11件） | 負荷で不安定な試験（`test_h20`・`test_i02`、単独では合格）と、`ARCHITECTURE.md`のmodule一覧に`caseargs.py`が無い |
| 4 | **合格** | 12,588件、再実行なし |

## 限界・人の決定が要るもの

- 旧idで固定した候補とholdout（M5と2026-12-11のrecommendationの候補）は使えない。新しいidで固定し直す。`factory evaluation refreeze`は人の操作。台帳・Registryの旧idの行は書き換えず、コンソールが名前の対応で新しいcaseの下にまとめて示す。
- V11の2試験は、旧評価器が作った旧idの証拠を現在のprojectに移して確かめる形に書き直した。再計算の確認は`recheck_report`の写しをテスト側に持つ（本体とずれうる）。M5の凍結候補の予測の同値（`test_v03`）は、旧idの候補が拒否されるため、サービスできる候補だけを比べる。
- `m20`・`m20_contracts`・`m20_switch`の決定文はClaudeが書いた。依頼者の確認が要る。`_demo/autonomy.yaml`は旧の判断の写しで、新しい人の決定ではない。
- v1のrecord model（`CandidateManifest`等）は`_demo`のidも受け入れるが、固定したJSON schemaは旧6件のまま。schemaを広げるのはv1ファイルの変更で、依頼者の決定。
- 手順書の確認状況の印（○）は改名の前の実行の記録を含み、新しいidでの再実行ではない。サンプルの出力は新しいidへ書き換えたものがあり、実測ではない。日本語の文言は人の確認が要る。
- `docs/user/cards/data/<旧名>.md`と`docs/dev/report/cards/<旧名>/`は旧名の記録として残した。MLflow・Temporalへのリンクの実ブラウザの確認は未実施。
- 保護pathの変更（承認済み）：`evaluation/`（`case_adapters.py`、`cases.py`、`gate.py`、`acceptance.py`の旧id読み取り）、`contracts/`、`cli/main.py`、`contract.md`と生成物、pins（`contracts/pins/accepted-changes.yaml`）。
