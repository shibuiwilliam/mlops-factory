# ADR-0082: 支えるエージェントと段を利用者に示す（ADR-0074の「主な入口」の範囲を改める）（M15・G14）

- 関連：[ADR-0074](0074-claude-code-first-and-console-i18n.md)（Claude Codeを主な入口にする）、[ADR-0080](0080-agent-neutral-operation.md)（エージェントに依存しない操作面）
- 仕様：[設計20](../../design/20-agent-interfaces.md)。計画：[m15.md](../plan/m15.md)のG14

## 状態

採用（2026-12-05）。G06〜G13の実装の後に書いた。実装の状態の正本は`tasks/<ID>.yaml`。

## 背景

ADR-0074は「機械学習・MLOps開発の主な入口はClaude Code」と決めた。M15で、OpenAI CodexとOpenCodeに対して、指示（`AGENTS.md`）・guard・adapter・OSの境界を足した。ただし、工場が起動して任せる段（T1提案・T2限定loop・T3並列）は、adapterが申告する能力で決まり、2026-12-05の時点では次のとおりである。

| agent | T0 対話 | T1 提案 | T2 限定loop | T3 並列 |
|---|---|---|---|---|
| Claude Code | 使える（hookのguardが働く） | 今のloopが使う（adapterの申告では`no_tools`を持たない） | 使える（既定は隔離なし。隔離した作業treeとOSの境界も選べる） | 使える（subagent） |
| OpenAI Codex | 使える（助言だけ） | 拒否（toolなしの実行と1回の費用の上限が無い） | 拒否（hookのcanaryの記録が無い。projectの信頼が要る） | 拒否 |
| OpenCode | 使える（助言だけ。sandboxではない） | 拒否 | 拒否（pluginのcanaryの記録が無い。OSの境界が必須） | 拒否 |

## 決定

1. **主な入口はClaude Codeのまま**とする。理由：T1〜T3を実際に使えるのはClaude Codeだけで、ほかのagentを「同等」と書くことは事実に反する。
2. ADR-0074の「Claude Codeを主な入口にする」を、「**能力を満たすcoding agent**を入口にする。今それを満たすのはClaude Codeだけ」と読み替える。利用者向けの文書には、支えるagent・使える段・できないことを1か所の表で示し、agentごとの手順書（`docs/user/guides/agents/`）へ導く。
3. 文書の中の「Claude Code」という語は、Claude Codeについて書いた箇所では置き換えない（過去の記録と同じく、事実の記述だから）。agentの名前を一般化するのは、どのagentにも当てはまる記述だけにする。
4. 開発loopは`--agent`（`claude`・`codex`・`opencode`）でagentを選べる。Claude Code以外は、隔離した作業treeとOSの境界（`--isolation worktree`）の中でだけ、adapterの能力がT2に届くときに動く。届かなければ、理由つきで開始しない。実験loopの提案役にCodex・OpenCodeを選ぶと、T1に足りない能力を理由に拒否する。工場改善loopの比較は、Claude Codeの腕だけを比べる（各runの記録にはagentと版が残る）。
5. 実agentでの確認（Codexの`real_codex`、OpenCodeの`real_opencode`）は人が実行し、記録がある版だけが段を得る。

## 限界

- Codex・OpenCodeでのguardの動作は未確認（Codexは1回の実行で、信頼していないprojectではhookが動かないことだけを確かめた）。
- 工場改善loopで、agentを腕として比べることはしていない（腕の版の形を変えると、過去の比較の再開に響くため）。
- 対話のCodex・OpenCodeは、人が起動するとagentのsessionとして検出されない。人の操作者tokenを読める環境では、人の操作も技術的には止まらない。
