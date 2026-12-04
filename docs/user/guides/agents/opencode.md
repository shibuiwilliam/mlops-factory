# OpenCodeでMLOps Factoryを使う（未確認）

> この手順書は、OpenCode（`opencode` CLI）からこの工場を操作するときの、できること・できないこと・人が決めることをまとめる。仕様は[設計20](../../../design/20-agent-interfaces.md)。**OpenCodeはこの作業では導入していない**（依頼者の決定、2026-12-05）。ここに書くOpenCodeの上での動作は、すべて**未確認**である。

## 1. 位置づけ

- **OpenCodeはsandboxではない。** 公式文書は、shellが「利用者のfile・process・networkの権限で動く」と述べ、権限（permissions）の既定はほぼすべてを許す。そのため工場は、OpenCodeを**検証済みのOSの境界（G10のSeatbelt）の中でだけ**起動する。境界が無いか、境界のcanaryが通らなければ、どの段も拒否する（adapterが`read_deny`・`write_confinement`・`network_block`を常に要求する）。
- 保証は、controller（固定したdigest・証拠・台帳）、人の操作者token、OSの境界が強制するものだけを数える。pluginによるguardは早い通知である。
- OpenCodeは同じ契約（`AGENTS.md`）を読む。ディレクトリに`AGENTS.md`があれば`CLAUDE.md`より優先される。工場が起動するときは`OPENCODE_DISABLE_CLAUDE_CODE=1`で`.claude`のskillを読ませない。（開発者向けのfileを含む）

| 段 | Codexとの違いを含むOpenCodeでの扱い |
|---|---|
| T0 対話 | 使える。ただし**助言だけ**で、保護pathへの書込みも`task done`も止めるものは無い（OpenCodeはsandboxではない） |
| T1 提案 | **拒否**：toolを持たない実行と1回の費用の上限が無く、OSの境界も要る |
| T2 限定loop | **拒否**（今）：pluginのguardが働くことを、人が記録したcanaryで確かめるまで。確かめた後も、OSの境界の中でだけ |
| T3 並列 | **拒否**：subagentの識別が無い |

## 2. 人が決めること

- 導入するかどうかと、支える版（版の系列で設定とpluginの形が違う：1.xは`filePath`・`bash`・`permission`、2.xは`path`・`shell`・`permissions`）。この工場のpluginと変換は両方の名前を受けるが、どちらの系列でも動作は未確認。
- どの提供者の鍵を渡すか（adapterは既定で鍵を渡さない。`key_env`で人が選んだものだけを渡す）、費用の上限、どの提供者へsourceを送ってよいか。工場が起動する呼び出しは、OpenCodeの設定・data（保存したlogin）の場所を呼び出しごとの空のdirにするので、全体の設定のpluginやMCP serverも、保存したloginも読まない（未確認）。
- `share`（sessionを公開のlinkにする機能）は`opencode.json`で`"disabled"`にしてある。変えない。

## 3. 準備

1. 生成物を最新にする：`uv run factory agents render --check`で確かめ、差分があれば`uv run factory agents render`。`AGENTS.md`、`opencode.json`（`share: "disabled"`）、`.opencode/plugins/factory-guard.js`ができる。手で変えない。
2. pluginは、toolの呼び出しの前に工場のguard（`python -I -m mlops_factory.agents.opencode`）に問い合わせ、拒否・guardが動かない・答えが読めない・guardが見つからない、のどれでも例外を投げて呼び出しを止める。この振る舞いはNodeで試験しているが、OpenCodeの中では未確認。
3. guardが働くことの確認（人が、版を決めて導入した後に実行する）：`uv run --frozen pytest -m real_opencode tests/security/test_g13_opencode_guard.py`。今は、OpenCodeを導入していないので、この試験は「実行していない」と失敗するように書いてある。拒否を確かめた版だけが`.factory/agents/opencode/plugin-canary.json`に記録され、adapterはその版に限って`hook_guard`を申告する。（開発者向けのfileを含む）

## 4. 未確認のこと

- pluginの`tool.execute.before`の入力（`input.tool`、`output.args`）と、例外による拒否。pluginを書く手順のページは取得できなかった（2026-12-05）。
- pluginの**読込みに失敗したとき**のOpenCodeの振る舞い（文書に無い）。失敗が黙って無視されれば、guardは無いのと同じになる。そのため、canaryの記録が無い限り`hook_guard`を申告しない。
- `opencode run --format json`の出力の形（`text`と`step_finish`の部品、tokenと費用）。adapterは防御的に読み、費用が無ければ「不明」とする。
- 入れ子のsandboxの中でのOpenCodeの動作。
- MCPのtoolとsubagent（`task`）の呼び出しが`tool.execute.before`に届くか。ほかのpluginが、この工場のpluginの確認の後に引数を変えられるか（pluginの順は文書に無い）。
- `opencode run`が`--`の後を依頼の本文として扱うか。`share`の鍵が2.xの設定で有効か、知らない鍵があるとOpenCodeが起動を拒むか。
- OpenCodeが起動のときにpluginの依存（`.opencode/package.json`・`node_modules`など）を書くか。作業treeで書けば、保護pathの変更として取り込みは全部拒否される。
- 依頼の本文は引数で渡すので、同じユーザーの`ps`から見え、128 KiBを超える依頼は拒否する。

## 5. 限界

- OpenCodeが報告する費用は、提供者の価格表からの推定である。報告が無いときは「不明」で、台帳はその後の有料の操作を拒む。
- 同じOSのユーザーで動くagentは、読めるtokenを使える（管理コンソールの限界と同じ）。
- 実agentの試験は`real_opencode` markerの明示だけで実行し、通常の検査には含めない。
