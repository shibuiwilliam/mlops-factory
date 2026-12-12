# M19の結果：コンソールの実行状況の欄・MLflow/Temporalへのリンク・自然文のプロンプト・Claude Codeのcase用skill・HFモデルの固定

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`。この文書は状態を主張しない。決定は[ADR-0085](../adr/0085-console-activity-and-tool-links.md)、計画は[m19.md](../plan/m19.md)。

## 実施したtask（すべてレーンで検証し、完了を記録した）

| task | 内容 | 検証の要点 |
|---|---|---|
| H17 | M19〜M22の計画の土台（milestone、ADR-0085〜0088の起票） | 先に完了 |
| D04 | HFモデルの固定（manifest・lock・entryの照合、`token=False`、公開endpointだけ、公開前に再hash） | 21試験 |
| K21 | 手順書「2. Claude Codeに頼む」を自然文の依頼に（日英・6ケース・guide） | 自然文化の検査 |
| G16 | `factory-case` skill（9手順、拒否の節、注入への対処） | 32試験 |
| Y39 | `GET /api/activity/now`（実行中、無ければ直近の失敗と完了。理由・引数・値は返さない） | 39試験 |
| Y40 | ヘッダ下の欄（`ActivityPane`、en/ja、`data-activity-state`） | pytest＋console-check |
| Y41 | MLflowへのリンク（experiment・run・登録モデルの版）。loopbackだけ、serverの生存をpid・token・HOME・listen socketで確認 | 71試験×2＋33 |
| Y42 | Temporalへのリンク（pipeline・tuning・非同期推論のworkflow。run idが記録にあるときだけ） | 76試験×2 |
| Y43 | 設計17と手順書（日英）、e2eの巡回（欄とリンク）、MLflow/Temporal UIは認証なしで書けることの注意 | 18試験＋console-check |
| T19 | 全件回帰 | pytest 12,325件、失敗0（2,083秒）、`factory check --static`合格 |

## 独立レビューで見つけて直した欠陥（完了の前）

| task | 欠陥 |
|---|---|
| Y39 | 無音の時間窓、quickを名前で拾う、受入の数、refusedを失敗に数える、heartbeatが一度しか書かれず実行中のjobがstale/idleに見える、unboundedなORDER BY、孤児のstage job |
| Y41 | serverの生存の証明が弱い（記録だけで足りてしまう）、port 1〜9、serverより長く残るlink、y18の免除が広すぎる |
| Y42 | 試験の偶然一致（`generated_at`の数字に短いpidが含まれる）、Pipelinesの欄がリンクの根拠より弱い確認で「running」と出る（欄を新しいrouteの答えに合わせた）、`.`だけの区間を通すpath |
| Y43 | 文書の過大な記述（登録versionの存在確認はrunだけ、注意書きは全画面ではない、`unverified`の原因の記述不足）、e2eの無音のskip、origin判定が部分一致 |

## 回帰T19の経過

| 回 | 結果 | 原因と対処 |
|---|---|---|
| 1 | 不合格（4件＋ruff） | M19の変更に追随していない試験：Y29（書き換えたTemporalの注意文）、Y14（`run_id`の追加）、Y04のruffの行長。それぞれ直した |
| 2・3 | 不合格（`test_q04_report`の1件） | 負荷だと誤診して待ち時間を伸ばした（のちに戻した）。実際の原因は、私が`nohup … &`でレーンを起動したため、子processがSIGINTを無視し、サービスの停止（SIGINT）が効かずSIGKILLになったこと。製品の欠陥ではない |
| 4 | 不合格（`test_i02`の4件） | 機械の負荷（他のproject、ウイルス対策）で「固まり検出」の制限時間90〜120秒を超えた（空いていれば7秒）。制限を300秒にした |
| 5 | **合格** | 12,325件、再実行なし |

教訓：レーンの起動は`nohup … &`ではなく、harnessの背景実行で行う。

## 実装した範囲・しなかった範囲・限界

- 欄とリンクは**読み取りだけ**。MLflowとTemporalのUIは認証が無く、MLflowはrunの削除、Temporalはworkflowの終了・削除ができる。コンソールの読み取り専用の保証はそれらに及ばない（設計17 §9に記載）。
- **実ブラウザでMLflow・Temporalのページが開くことは確認していない**。Y43のe2eはサーバの答えを差し替えて欄とリンクの形を調べるだけで、リンクをたどらない。Temporalのrun idの無いアドレスが最新のrunを開くことも未確認（ADR-0085の限界）。URLの形は同梱のUIのbundleの調査による。
- ブラウザの検査はchromiumだけ。Firefox・WebKitは未実施。
- 「実行中」はledgerと記録に基づく。Temporalには問い合わせない。
- Y42のPipelinesの欄のbadgeと注記は、従来の弱い確認（ownerの確認）に由来し、リンクの根拠（`GET /api/temporal/server`）とずれうる。そのときは理由の文が併記される。共有試験（Y05・Y38）を直せば一本化できる。
- 自然文のプロンプトへの**Claude Codeの実際の応答は確認していない**（K21・G16）。
- Claudeが書いた日本語（用語集`metric.running_count`、Y40・Y41・Y42の新しいja文言、手順書・設計の日本語）は人のレビューが要る。

## 人の決定が要るもの

- 日本語の文言の確認。
- 手順書のfile名（`cases/anomaly.md`など）を改名に合わせて変えるか（既定は変えない）。
- 実ブラウザでのリンク先の確認（人が見る）。
