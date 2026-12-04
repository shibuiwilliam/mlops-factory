# OpenAI CodexでMLOps Factoryを使う（未確認の部分を含む）

> この手順書は、OpenAI Codex（`codex` CLI）からこの工場を操作するときの、できること・できないこと・人が決めることをまとめる。仕様は[設計20](../../../design/20-agent-interfaces.md)。**Codexの上でのguardの動作は未確認である**（下の「確かめたこと」と「未確認のこと」）。

## 1. 位置づけ

- 主な入口はこれまでどおりClaude Codeである。Codexは、同じ契約（`AGENTS.md`）を読み、同じ`factory`の命令を道具として使う、もう一つの入口として扱う。
- 保証は、controller（固定したdigest・証拠・台帳）、人の操作者token、OSの境界が強制するものだけを数える。Codexのhookとsandboxの設定は早い通知である。
- 工場がCodexを起動して任せる段（tier）は、adapterが申告する能力で決まる。足りなければ、理由を示して拒否する。

| 段 | 内容 | Codexでの扱い（codex-cli 0.172.0） |
|---|---|---|
| T0 対話 | 人と一緒の作業 | 使える。ただし**助言だけ**で、保護pathへの書込みも`task done`も止めるものは無い |
| T1 提案 | toolなし・非対話の提案 | **拒否**：Codexは常にshellを持ち、1回の費用の上限（`--max-budget-usd`に当たるもの）が無い |
| T2 限定loop | 回数と時間を限った開発loop | **拒否**（今）：guardのhookが働くことを、人が記録したcanaryで確かめるまで。確かめた後も、OSの境界（G10）の中でだけ |
| T3 並列 | 並列の実装役 | **拒否**：subagentの識別が無い |

## 2. 人が決めること

- 支える版（今は`codex-cli 0.172.0`）、認証の方式（API keyかsubscription）と鍵の保管。
- 費用の上限。Codexはtokenの数だけを報告し、費用を返さない。価格表（`contracts/policy/agent_prices.yaml`、人が版つきで書く）が無ければ費用は「不明」で、台帳はその後の有料の操作を拒む（運用者が実額を記録するまで）。
- どの提供者へsourceを送ってよいか。Codexへの依頼は、作業treeの内容をOpenAIへ送る。
- このprojectをCodexが「信頼」すること（`codex exec --trust`は利用者自身のCodexの設定に記録される）。信頼しなければ、projectの`.codex/hooks.json`は読まれない。

## 3. 準備

1. 生成物を最新にする：`uv run factory agents render --check`（差分があれば`uv run factory agents render`）。`AGENTS.md`、`.codex/hooks.json`、`.codex/hooks/factory_guard.sh`ができる。手で変えない。
2. 人がprojectを信頼するかを決める。信頼した場合だけ、Codexはprojectのhook（全toolをguardへ渡す）を実行する。guardが見つからないとき（exit 2）と、loopの中・工場が起動したagentの中でguardが失敗したときは拒否する。**対話でguardが失敗したとき（exit 1）と、hookが時間切れのときは、Codexは呼び出しを続ける**（文書）。Codexの設定にはhookごとの信頼の記録もあるらしく（binaryの文字列からの推測、未確認）、hookの内容を変えると信頼をやり直す必要があるかもしれない。工場が起動する呼び出しは`--ignore-user-config`を使わない（projectの信頼も読まれなくなり、hookが動かないため）。
3. guardが働くことの確認（人が実行する。費用とsourceの外部送信を伴う）：`uv run --frozen pytest -m real_codex tests/security/test_g12_codex_guard.py`。呼び出しが成功し、Codexが「PreToolUseのhookに止められた」と出力し、かつ書込みが無かったときだけ、`.factory/agents/codex/hook-canary.json`に版とhookのfileのdigestとともに記録され、adapterはその版とそのhookに限って`hook_guard`を申告する（hookかshimを変えると記録は数えない）。この記録は同じOSのユーザーなら書けるので、強制ではなく人の確認の記録である。（開発者向けのfileを含む）

## 4. 確かめたこと（2026-12-05、実行1回、台帳`report:codex`に記録）

- `codex exec --json`はJSON linesを出す：`thread.started`、`turn.started`、`item.started`／`item.completed`（`agent_message`・`command_execution`・`file_change`・`error`）、`turn.completed`（`input_tokens`・`cached_input_tokens`・`cache_write_input_tokens`・`output_tokens`・`reasoning_output_tokens`）。最後の答えは最後の`agent_message`にある。adapterと偽のCLIの試験はこの形を再生する。
- **projectを信頼していないと、`.codex/hooks.json`は実行されない**（`--dangerously-bypass-hook-trust`を付けても、「Untrusted project-local configuration is disabled」）。この実行では、拒否するはずのhookが動かず、命令はそのまま実行された。
- 小さな依頼でも入力は約7万token（うち約5万がcache）だった。費用はCLIから得られず「不明」として記録した。
- （modelを呼ばずに、2026-12-05）`codex sandbox`で確かめた：工場の指定（`shell_environment_policy`：核の変数だけ、`*KEY*`・`*TOKEN*`・`*SECRET*`・`OPENAI_*`などを除き、`FACTORY_AGENT_SESSION`と呼び出しのidを足す）では、Codexが起動するshellに`OPENAI_API_KEY`も`*_PAT`も渡らず、工場の印は渡る。Codexの既定では、どちらの鍵も渡った。
- 工場が起動した呼び出しで「Untrusted project-local configuration is disabled」が出たら、adapterはその結果を答えとして扱わない（hookが動かず、guardなしで走ったため）。

## 5. 未確認のこと

- hookの入力の形（`tool_name`が`Bash`・`apply_patch`、`tool_input.command`、MCPの`mcp__<server>__<tool>`）は公式文書の記述で、実物では見ていない。guardの変換と拒否の試験は、文書の形の例で行っている。
- 信頼したprojectで、guardの拒否がCodexに効くこと。hookが時間切れや不正な出力のときは呼び出しが続く（文書）ので、shimは失敗を拒否（exit 2）にしているが、実物では未確認。
- OSの境界（Seatbelt）の中でCodexを動かすこと（入れ子のSeatbeltはこのMacで動くことを確かめたが、Codexの実行は未確認）。

## 6. 限界

- 1回の費用の上限が無い。台帳の予約、壁時計の時間、提供者側の上限だけが歯止めになる。
- 同じOSのユーザーで動くagentは、読めるtokenを使える。人の操作者tokenを要する操作も、tokenを読める環境では技術的には止まらない（管理コンソールの限界と同じ）。
- Codexが起動するshellは`HOME`を受け継ぐので、OSの境界の外では`~/.codex/auth.json`（Codexのlogin）を読める。境界（G10）の中ではhomeは読めない。
- projectの信頼は絶対pathで記録されるので、使い捨ての作業tree（G10）は信頼されず、そこではhookが動かない。Codexを段T2で動かすには、この点を人が解決する必要がある（未解決）。
- 実agentの試験は`real_codex` markerの明示だけで実行し、通常の検査（`make test`・`factory check`・taskの検証・開発loop）には含めない。
