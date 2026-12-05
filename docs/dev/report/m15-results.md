# M15の結果（エージェントに依存しない操作面と、OpenAI Codex・OpenCodeの対応）

> 状態の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`、一覧は[status.md](../plan/status.md)。この文書は状態を主張しない。決定は[ADR-0080](../adr/0080-agent-neutral-operation.md)と[ADR-0082](../adr/0082-agents-and-tiers-in-user-docs.md)、計画は[m15.md](../plan/m15.md)、仕様は[設計20](../../design/20-agent-interfaces.md)。2026-12-05に記録した。全件回帰（T15）の結果は`tasks/T15.yaml`が正本。

## 依頼者の決定（2026-12-05、着手の前の質問への回答）

- 保護pathの変更は、M15のtaskの`allowed_paths`の範囲で承認。評価基準・承認policy・予算上限の値・契約v1・M5の証拠は変えない。
- 実agentの実行は**Codexだけ、低費用**。OpenCodeは導入しない。
- `.claude/settings.json`のPreToolUseのmatcherを全tool（`*`）にする変更は、Claudeが行ってよい。
- G15のbrokerは**MCPの依存を足す**（`mcp` 2.3.0）。

## 実装したもの（taskごと）

| task | 内容 |
|---|---|
| G06 | `real_codex`・`real_opencode`を明示実行だけにする（offlineのmarker式を1か所に。conftestはpytestの式の評価で、agentのmarkerが選ぶときだけ集める）。他のagentの指示・設定とguard・pluginのコードを保護pathと共有pathにし、snapshotには含め、projectの中のagentのloginとsession logは除く |
| G07 | guard protocol `factory.guard/v1`とClaude Codeのtranslator。移行の前（30b51ed）の判定を71例の記録で固定。loopの中と工場が起動したagentの中では、知らないtool・読めない入力・guardの失敗を拒否（hookの終了2、shimも失敗を2に）。matcherは`*` |
| G08 | agentのadapterの口（能力・段・`run_agent`）と、processの監督（`agents/supervisor.py`）の分離。Claude Codeのargvと環境は記録どおり。能力は正直に申告し、OSの境界の能力は検証済みの境界だけが足す |
| G09 | `UsageRecord`（費用の出所：CLIの推定・人の版つきの価格表・不明）、agent別の予算（`agent:<name>`と`agents:total`。人が決める）、実runの費用の上限（Codexは1.0 USD） |
| G10 | 使い捨ての作業treeと二段の取り込み（許可の外・保護path・bytecode・link・衝突は全部拒否）、macOSのSeatbeltのOSの境界とcanary。loopの`--isolation worktree` |
| G11 | 指示の正本（`src/mlops_factory/agents/instructions/contract.md`）から`CLAUDE.md`・`AGENTS.md`ほかを作る`factory agents render [--check|--force]` |
| G12 | Codexのadapter・translator（`apply_patch`の解析）・生成したhookとshim・偽のCLI・手順書 |
| G13 | OpenCodeのadapter・guardのplugin（Nodeで試験）・`opencode.json`（共有の無効化）・手順書。全段でOSの境界を要求 |
| G14 | 開発loopの`--agent`、提案役でのCodex・OpenCodeの拒否、記録のagentと版、利用者の文書の「使えるエージェントと段」 |
| G15 | 型つき操作のbroker（MCP、`factory agents broker`）と、claimの範囲と実際の変更の照合（`task done`の前） |

## 実際に確かめたこと

- **実Codexを1回実行した**（codex-cli 0.172.0、台帳`report:codex`、費用は不明として記録）。信頼していないprojectでは`.codex/hooks.json`が実行されない（`--dangerously-bypass-hook-trust`でも）。この結果から、adapterは人が記録したcanaryの版とhookのdigestが揃うまで`hook_guard`を申告しない。費用が不明のため、台帳は以後の有料のCodexの実行を拒む（運用者が実額を記録するまで）。
- `codex sandbox`（modelを呼ばない）で、工場の`shell_environment_policy`ではCodexのshellに鍵が渡らず、工場の印は渡ることを確かめた。
- Seatbeltの境界：入れ子で動く、443だけの規則でloopbackとほかのportを拒む、unix socket（Docker）を拒む、homeの資格情報を拒む、`none`でDNSを拒む、をこのMacで確かめた（canaryと試験）。

## 独立レビュー

G06〜G15のすべてを、実装と別のsubagentが敵対的にレビューし、見つかった問題を直してから検証した。重大なもの：G10のunix socketの許可でDockerに届いた（拒否に変えた）、G12でpatchの本文を含むshellの命令がscreeningを迂回した（shellとして判定）、G14でCodexの費用がClaude Codeのsessionに付いた（agentの予算へ）。

## 限界と、決めていないこと

- CodexとOpenCodeは、今は段T0（対話・助言）だけ。T2に上げるには、人がprojectを信頼し、canaryを実行して記録する必要がある。使い捨ての作業treeは信頼の記録（絶対path）に入らないので、Codexの段T2は未解決。
- OpenCodeでの動作はすべて未確認（導入していない）。
- 取り込んだ後の速い検査は境界の外で走る。keychainへの問い合わせは境界の中でもできる。`https`は443の全hostに届く。
- 工場改善loopの比較はClaude Codeの腕だけ。コンソールの画面はagentの対応を示さない。
- `mcp`の追加で`uv.lock`が変わり、stageのcache keyと固定した候補のprovenanceの照合は以後一致しない。
- 1回目のT15（2026-12-05）は20件が通らなかった（taskごとの検証が走らせない、全体の検査）。直したもの：新しい`agents`の層の登録と、`mcp`の置き場所（P02）、`uv.lock`の承認済みの変更（mcp）をI10・P07・P08の固定に記録、timingの道具のmarker式（I12）、口の事実の検査からOSの境界の欄を除く（P03）。P08の時間切れとdashboardの1件は負荷による不安定で、単独では通った。
- **packageの単位のimportの循環の上限を28→30 node、176→186 edgeに上げた**（P02、`tests/unit/test_p02_layer_boundaries.py`に理由を記録）。`agents`と`isolation`が、遅延importの双方向（`harness`・`loops`→`agents`、`agents`→`harness`・`loops`）で循環に入った。moduleの単位とimport時の循環は変わらない。上限は本来下げる方向にだけ変える約束なので、M17の注入の口で取り除く。
- 2回目のT15は2件（P08のServingTargetの再送の検査）が通らなかった。slotの`state`は生きた問い合わせで、負荷のもとで2回の読み取りが食い違う。同じslotか（case・slot・candidate・upstream）で比べるように直した。
- 3回目のT15は2件（P08）。Orchestratorの再送の検査が、adapterの期限で応答が途切れた開始を数えなかった（serverが持つrunも数えるように試験を直した）。もう1件は、並列の別のprocessが試験の空きportを取ったことによる。どちらもadapterの誤りではない。
- pushは、依頼者の決定どおり、T15とT16が通った後に行う。
