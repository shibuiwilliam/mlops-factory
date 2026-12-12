# ADR-0085: コンソールの実行状況の欄と、MLflow・Temporalの画面へのリンク。依頼文を自然な言葉にする（M19）

- 関連：[ADR-0071](0071-management-console.md)、[ADR-0073](0073-console-usability.md)、[ADR-0074](0074-claude-code-first-and-console-i18n.md)、[ADR-0077](0077-console-visibility.md)
- 仕様：[設計17](../../design/17-management-console.md)（M19のY43で追記する）。計画：[m19.md](../plan/m19.md)

## 状態

採用・実装済み（2026-12-12、Y39〜Y43・T19が完了。結果と限界は[m19-results.md](../report/m19-results.md)）。依頼（2026-12-11）に基づく。実装の状態の正本は`tasks/<ID>.yaml`で、この文書は結果を主張しない。

## 背景（現状の調査）

- ヘッダには操作の主体・Project・kill switchはあるが、実行中のjobを示す欄は無い。`GET /api/activity`は全ての元データを読み直し、開始時刻しか持たないので、全画面からの定期取得には使えない。
- MLflowのrun idとRegistryの版は候補と評価の読み取りにあるが、MLflowの画面のURLは返していない。
- TemporalのUIのURLはpipelineの画面に文字列として出していて、リンクにしていないのは意図した設計である（試験が固定している）。
- 外部へのanchorは、今の試験（`xss.test.tsx`、リンクの巡回）が禁じている。
- 手順書の依頼の型（`型：`）の多くはコマンドを書いている。

## 決定

1. **実行状況の欄**：専用の軽い読み取り`GET /api/activity/now`を足す。返すのは、実行中の項目。無ければ、直近の失敗と直近の完了。各項目は種類・状態・開始と終了の時刻・関係する資源へのリンク（種類とid）だけを持つ。理由の本文・引数・値は返さない。読む量に上限を持ち、読めない元は「読めない」と示す（0件にしない）。対象にrelease操作を含める。
2. 欄はヘッダの下に置き、全画面で同じ内容（Projectで絞らない）。開閉の状態はブラウザに保存しない。「実行中」は記録に基づくもので、Temporalには問い合わせないことを画面に書く。
3. **外部リンク**：文字列で出す設計を、次の条件の下でリンクに改める。専用の部品だけが外部のanchorを作る。行き先はbackendが返す**loopbackの**base URLと、コンソールが自分で読んだidだけから組み立てる（bundleに`http://`を書かない）。`rel="noopener noreferrer"`。serverが止まっている、またはidの記録が無いときは、リンクを出さずに理由を示す。MLflowのserverの記録のownership tokenは返さない。iframeは使わない。
4. **MLflow**：experiment・run・登録モデルの版にリンクする。受入評価の記録はMLflowに無いので、評価の画面は候補のrunと版にリンクし、受入の記録はコンソール側にあると示す。
5. **Temporal**：workflow idが記録にあるもの（pipeline、tuning、非同期の推論job。run idがあれば付ける）にだけリンクする。batchは、Temporalで実行したと記録から判別できる場合に限る。quick・case run・受入はidが無いのでリンクしない。
6. **依頼文**：利用者向け文書の`型：`の行は、目的・制約・報告してほしいことを自然な言葉で書き、コマンドを書かない。コマンドは手順書の「CLI（補助）」の節に残す。自然な依頼から正しい手順を実行できるように、project skill（`.claude/skills/factory-case/`）に手順を持たせる（`.claude/`は保護path）。

## 限界

- MLflowとTemporalの画面は認証なしで書き込み（削除・terminate）ができる。リンクを足すとそこへ行きやすくなる。手順書に書く。コンソール自身の操作は増やさない。
- MLflowとTemporalのURLの形は、同梱のUIの調査による。実ブラウザでの確認は行っていない（Y43のe2eはサーバの答えを差し替えて欄とリンクの形を調べるだけで、リンクをたどらない。設計17 §9.7）。
- 自然な依頼に対するClaude Codeの応答は、実Claudeの記録が無い限り未確認と書き続ける。

## 検証

[m19.md](../plan/m19.md)の各taskの受入シナリオと、回帰T19。
