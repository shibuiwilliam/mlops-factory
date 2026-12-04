# 20. エージェントに依存しない操作面（Claude Code・OpenAI Codex・OpenCode）

> **この文書は仕様であり、実装済みの状態を主張しない。** 2026-11-30に、[ADR-0080](../dev/adr/0080-agent-neutral-operation.md)に基づいて書いた。実装の状況の正本は`tasks/<ID>.yaml`と`tasks/evidence/<ID>.json`である。他のagentの機能は公式文書の調査で、実行して確かめていない。

## 1. 原則

1. 保証は、controller（台帳・policy・検証）かOSの境界が強制するものだけを数える。hookとagentの権限設定は、早い通知である。
2. agentの能力が足りないとき、黙って弱い保証で動かさず、拒否して理由を示す。
3. 過去の証拠と保存した名前は書き換えない。

## 2. 今の保証と、依存先

| 保証 | agentに依存せず強制されるもの | Claude Codeに依存するもの |
|---|---|---|
| subagentの編集範囲 | 排他で重ならないclaim。`task done`の前に、claimの時点から変わったfileをclaimと照合する（G15。外の変更は拒否か、記録つきの了承） | 書込みの制限（hook。shellは回避できる） |
| `verify`・`done`は主担当だけ | 証拠の合格とsourceの一致 | 呼べる者の制限（hook） |
| 保護pathの書込み（対話） | 無し（後からのdigestとgitで検出） | `.factory`などの一部だけ |
| 保護path（開発loop） | 固定digestと差分の検査（検出） | 防止（hook・sandbox） |
| 操作者の領域・holdoutの読取り拒否 | 同じOSのユーザーには無い | 設定の拒否とhook（file tool） |
| permit | tokenと役割 | 独立。`permit actor-add`は最初の登録を除き人のtokenで認証（G05） |
| CLIのkill switchの解除・受入評価・開発loopの人の判断 | 人の操作者token（G05。同じユーザーが読めるtokenは使える。コンソールは認証しない） | 子processの印があると拒否 |
| `task done` | **認証が無い** | 運用の約束だけ |
| 予算・時間・停止（loop） | 台帳の予約とprocessの停止 | 1回の費用の上限と費用の値はCLI由来 |

## 3. 層

```text
指示の正本 ──生成──▶ CLAUDE.md / AGENTS.md / .claude / .codex / .opencode
agent の tool 呼び出し ──translator──▶ factory.guard/v1 ──▶ allow | deny(理由)
controller ──▶ adapter(probe・build・parse) ──▶ supervisor(process・時間・停止) ──▶ agent CLI
                        └──▶ UsageRecord ──▶ 台帳の予算
```

### 3.1 指示の正本と生成

- agentに依存しない契約を1つ持ち、`factory agents render`で各agent向けのfileを作る。`--check`は差分があれば失敗する。
- AGENTS.mdは、Codexの合計32 KiBの上限より十分小さくする（目標16 KiB未満）。`CLAUDE.md`の120行の上限は保つ。
- 生成したfileと設定（`AGENTS.md`・`.codex/`・`.opencode/`・`.agents/`・`opencode.json`）と、guard・pluginのコード（`src/mlops_factory/agents/`・`plugins/`）は、保護pathと共有pathに入れる。

### 3.2 guard protocol（`factory.guard/v1`）

入力（案）：`{agent, event, tool_kind: read|write|patch|shell|network|mcp|unknown, paths[], command, session_id, subagent_id}`。出力：`allow`か`deny(reason)`。

- hookの設定は全てのtool（MCPなど未知のものを含む）をguardへ渡す。今のClaude Codeの設定は一部のtoolだけを対象にする（変更は人が行う）。
- agentごとのtranslatorが、tool名と入力を共通の形にする（Codexの`apply_patch`はpatchの本文からpathを読む。OpenCodeはpluginからPythonを呼び、拒否と失敗で例外にする）。
- **loopの中では、知らないtool・読めない入力・guardの失敗は拒否する。** 対話では、助言にとどまることを明示する。
- 起動のとき、拒否されるはずの操作（canary）を試して、hookが実際に働くことを確かめる。働かなければ、その段を許さない。

### 3.3 adapterとsupervisor

- `probe() -> Capabilities`、`build(request) -> argv・env・stdin・config`、`parse(output) -> 構造化した結果・使用量・費用・費用の出所・失敗の分類`。
- 能力（Capabilities）：結果のschema、toolなしの実行、費用の上限、使用量の報告、読取りの拒否、書込みの閉じ込め、networkの遮断、hookとその失敗の振る舞い、subagentの識別、設定の分離。要求に足りなければ、呼ばない。
- supervisor（processの群の停止、call id、残ったprocess、時間の上限）は、今の`claude_adapter`から取り出して共通にする（module pathは保つ）。
- 子の環境変数は許可一覧。agentの鍵は、そのagentの呼出しにだけ渡す。

### 3.4 使用量と予算

`UsageRecord {input, cached_input, output, reasoning, usd, source: cli_estimate | price_table | unknown}`。価格表は人が持つ版つきのfile。費用が分からない場合は、従来どおり次の有料の操作を拒む。agent別の予算と、全体の上限を持つ。

### 3.5 隔離

- 実行ごとの使い捨てのworktree（操作者の領域とdataを含まない）。controllerは、差分が許可の中で保護pathの外のときだけ取り込む。
- OSの境界（agentのsandbox、またはFactoryが持つcontainer・VM）で、本体の`.factory`・holdout・資格情報を読めなくし、model APIへの経路以外のnetworkを拒む。**OpenCodeはprocess全体を包むことが必須。**
- agentに台帳を直接書かせない。型つきの操作（broker。MCPかsocket）を通す。人の操作は含めない。

## 4. 段（tier）

| 段 | できること | 必要な条件 |
|---|---|---|
| T0 対話 | 人と一緒の作業 | 指示の生成。保証は助言だけと明示 |
| T1 提案 | 非対話・toolなし・空のdirectory | adapterの能力（schema・使用量）、費用の上限 |
| T2 限定loop | 回数と時間を限った開発loop | 人の操作の認証、guard、worktree、OSの境界 |
| T3 並列・対話の同等 | 並列の実装役 | 型つき操作のbroker、subagentの識別 |

## 5. 検査

- `real_codex`・`real_opencode`は明示実行のmarkerとして登録し、通常の検査・verify・開発loopの検査の除外条件の全てに足す。
- agentごとの偽のCLI（版つきのevent fixtureを再生）と、1つのparametrize した適合試験（正常、壊れたJSON、schema違反、使用量なし、時間切れ、子・常駐process、flagの欠落、hookが無効）。
- hookの入力のgolden fixtureから、guardの判定を確かめる。生成fileの差分の試験。modelを呼ばないsandboxのcanaryは明示のmarker。
- 実agentは`real_codex`・`real_opencode`の明示だけで、台帳の費用の上限つき。通常の検査に含めない。

## 6. 未確認

Codex・OpenCodeのhookの入力の形、失敗時の振る舞いの一部、入れ子のsandbox、sandbox内のloopback・`uv`のcache、非対話の終了コード、OpenCodeの安定版の系列は未確認である（G07・G10で最初に確かめる）。

## 7. 実装の記録（M15、2026-12-05）

この節は実装の所在と、§1〜§6から変えた点を記す。状態の正本は`tasks/<ID>.yaml`、結果は[m15-results.md](../dev/report/m15-results.md)。

- 所在：`src/mlops_factory/agents/`（`guard.py`・`claude_code.py`・`claude_code_adapter.py`・`adapter.py`・`supervisor.py`・`usage.py`・`worktree.py`・`render.py`・`codex.py`・`opencode.py`・`broker.py`・`mcp_broker.py`）、`src/mlops_factory/isolation/agent_boundary.py`、`src/mlops_factory/loops/dev.py`（`--agent`・`--isolation`）。
- 段の要求（`agents/adapter.py`の`TIER_REQUIRES`）：T1は構造化した答え・toolなし・使用量・1回の費用の上限。T2は構造化した答え・使用量・guardと、OSの境界が足す読取りの拒否・書込みの閉じ込め・networkの遮断。T3はT2とsubagentの識別。境界の能力は、canaryの通った境界だけが足す（agentのhookや設定では足さない）。
- guardのhookが働くことの確認（§3.2のcanary）は、人の`real_codex`・`real_opencode`の実行の記録（版とhookのfileのdigestに結びつける）とした。起動のたびの自動のcanaryは、費用と外部送信を伴うので行わない。
- §5の「modelを呼ばないsandboxのcanaryは明示のmarker」は採らなかった。境界のcanaryはloopbackとlocalのfileだけを使い、費用も外部送信も無いので、通常の検査で走り、skipしない。
- §3.5の隔離：作業treeの中の`.claude`・`.codex`・`.opencode`・`.venv`は境界の中で読取り専用。agentの状態は呼び出しごとの専用dir（`CLAUDE_CONFIG_DIR`、OpenCodeのXDG）。取り込んだ後の速い検査とシナリオは境界の外で走る（限界）。

