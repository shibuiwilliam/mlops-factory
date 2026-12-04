# ADR-0080: エージェントに依存しない操作面（Claude Code・OpenAI Codex・OpenCode）（M15）

- 関連：[ADR-0006](0006-claude-adapter-and-hooks.md)、[ADR-0014](0014-parallel-subagents.md)、[ADR-0072](0072-console-open-read.md)、[ADR-0073](0073-console-usability.md)（D-3の限界）、[ADR-0074](0074-claude-code-first-and-console-i18n.md)（Claude Codeを主な入口にする。この決定の「主な入口」の範囲を、実装の後に改める）
- 仕様：[設計20](../../design/20-agent-interfaces.md)。計画：[m15.md](../plan/m15.md)。安全の先行修正は[m13.md](../plan/m13.md)のG05

## 状態

採用。2026-11-30に起草し、2026-12-05にM15（G06〜G15）で実装した。実装した範囲と限界は[m15-results.md](../report/m15-results.md)、利用者への示し方は[ADR-0082](0082-agents-and-tiers-in-user-docs.md)。状態の正本は`tasks/<ID>.yaml`。

## 背景

依頼（2026-11-30、依頼者の言葉）：「Claude Code以外でMLOps Factoryを操作してMLモデルやMLOps開発できるように再設計せよ、具体的にはOpenAI CodexやOpenCodeをサポートできるように設計せよ。」

### コードを読んで分かった穴（2026-11-30。実行して確かめてはいない）

1. 今のhook（`harness/hooks.py`）はClaude Codeのtool名と入力の形だけを見る。他のagentに接続すると、知らないtoolは**黙って許可される**。
2. loopがagentのsession内で動かないことを見る印は、`CLAUDECODE`と`FACTORY_CLAUDE_CHILD`だけ（`loops/refusals.py`）。他のagentの下では、`human-resume`・`abandon`が自己申告の主体を受け付ける。
3. `permit actor-add`は、対話端末と確認の入力だけを要求し、認証が無い（`approval/cli.py`。主会話で該当箇所を読んで確認した）。擬似端末を使えるagentは、操作者のtokenを作れる可能性がある。
4. `resume`（kill switch）・`acceptance`・`task done`は認証が無い。対話のsessionでは、保護pathへの書込みはClaude Codeでも拒否されない。subagentの書込み範囲はhookだけが守り、`complete()`は変更と宣言した範囲を比べない。

### 他のagentの機能（公式文書の調査。2026-11-30。binaryは実行していない。版で変わる）

| 機能 | Claude Code | Codex | OpenCode |
|---|---|---|---|
| 指示file | CLAUDE.md | AGENTS.md（合計32 KiBの上限） | AGENTS.md（無ければCLAUDE.md） |
| OSのsandbox | shellのみ | macOSのSeatbelt。既定でnetwork無効 | **無い**（permissionは「sandboxではない」） |
| toolの事前拒否 | hook | hook（「完全な強制境界ではない」） | plugin・permission |
| hookの失敗 | 終了2だけが拒否 | 不正な出力は続行。未信頼のhookは実行されない | 未文書化 |
| 非対話の実行 | `-p`（JSON） | `exec --json` | `run --format json` |
| 結果のschema | あり | あり | 見つからない |
| 費用の上限 | `--max-budget-usd`（推定） | 文書に無い（tokenの報告のみ） | 見つからない |

出典（調査時の閲覧）：[Codex hooks](https://learn.chatgpt.com/docs/hooks)、[Codex approvals and security](https://learn.chatgpt.com/docs/agent-approvals-security)、[Codex AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md.md)、[Codex non-interactive](https://learn.chatgpt.com/docs/non-interactive-mode.md)、[OpenCode permissions](https://opencode.ai/docs/permissions/)、[OpenCode rules](https://opencode.ai/docs/rules/)、[OpenCode CLI](https://opencode.ai/docs/cli/commands.md)、[OpenCodeのSECURITY.md](https://raw.githubusercontent.com/anomalyco/opencode/refs/heads/dev/SECURITY.md)、[Claude Code sandboxing](https://code.claude.com/docs/en/sandboxing.md)。要約を介して読んだので、実装の前に原文を確かめる。

## 決定

1. **保証は、controllerかOSの境界が強制するものだけを数える。** hookは早い通知であり、保証にしない（CLAUDE.md §3の原則を、全agentに広げる）。
2. 上の穴のうち、人の操作の認証（2・3・4の一部）は、他のagentの対応を待たずに直す（G05、M13）。コンソールの操作は、ADR-0073のとおり認証しないまま残る（限界）。
   実agentのadapterより先に、guardとpluginのコードを保護pathにし、`real_codex`・`real_opencode`の試験が通常の検査で選ばれないように登録する（G06）。除外の条件は`harness/tasks.py`・`cli/main.py`・`loops/checks.py`・`Makefile`・`harness/failures.py`・`tests/conftest.py`に分かれて書かれている。
   今の`.claude/settings.json`のPreToolUseは`Read|…|Bash`だけを対象にし、ほかのtoolはhookに届かない。全toolを対象にする変更は人が行う（G07）。
3. agentに依存しない層を置く：指示の正本（そこから各agent向けのfileを生成し、差分を検査する）、guard protocol（`factory.guard/v1`。agentごとのtool呼び出しを共通の形に変換して判定する）、adapter（能力の申告・起動・結果と使用量の解析）、supervisor（process・時間・停止）、使用量の記録と予算。
4. **段（tier）を分け、能力の足りないagentには許さない。** T0：対話（助言のみ。保証が無いことを明示）。T1：toolを持たない非対話の提案（空のdirectory）。T2：回数と時間を限った開発loop（隔離した作業tree・OSの境界・人の操作の認証が必要）。T3：並列・対話の同等（型つき操作のbrokerが必要）。
5. **OpenCodeは、OSの境界でprocess全体を包むことを必須にする**（自身はsandboxではないため）。
6. 順番は、共通層 → Codex → OpenCode。Claude Codeの挙動は変えない。過去の証拠と保存した名前（`claude_*`のevent等）は書き換えず、読める状態を保つ。
7. 実agentの呼び出しは費用と外部送信を伴うので、明示のmarker（`real_codex`・`real_opencode`）でだけ実行し、台帳の費用の上限をかける。通常の検査は偽のCLIで行う。

## 人の決定が要るもの

- 支える agent と版、許す最高の段。認証の方式（API key か subscription）と鍵の保管。
- 1回・session・全体の費用の上限、価格表、提供者側の上限。
- どの提供者へsourceを送ってよいか、保持と学習利用の条件（OpenCodeの共有機能は無効にする）。licenseと利用条件の確認（Codex本体はApache-2.0、OpenCodeはMIT。modelの利用条件は別）。
- 保護pathの変更（hooks・claude_adapter・protected・autonomyの新しい版）。
- 人の命令にtokenを必須にすることによる、運用の手順の変更。

## 限界・未確認

- CodexとOpenCodeは実行していない。hookの入力の形、hookが動いている確認の方法、入れ子のsandbox、sandbox内のloopbackと`uv`の書込みは未確認で、実装の最初に確かめる（G07・G10）。
- 同じOSのユーザーで動くagentに対する限界は残る（別ユーザーかVMを使わない限り）。
