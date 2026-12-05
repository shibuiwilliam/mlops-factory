# English editions of the documents

The Japanese documents are canonical ([ADR-0081](../dev/adr/0081-english-documents-and-comments.md)). The files here (and [README.en.md](../../README.en.md) at the root) are **added English editions**: if an edition and its original differ, the original is right. Checking the English wording is a person's job; the tool below checks only what a machine can.

## Where the editions live

| original | English edition |
|---|---|
| `README.md` | `README.en.md` |
| `MLOPS_FACTORY.md`, `DEVELOPMENT.md`, `ARCHITECTURE.md` | `docs/en/<same name>` |
| `docs/README.md` | `docs/en/docs-map.md` |
| `docs/user/<rest>` | `docs/en/user/<rest>` |
| `docs/design/<rest>` | `docs/en/design/<rest>` |

ADRs, plans, handoffs and past reports are not translated (a human decision would change that). `docs/en/CONTRIBUTING.md` is a contribution guide derived from `DEVELOPMENT.md`, not a line-by-line translation.

## The header and freshness

Every edition starts with a header naming its original and the sha256 of the original's bytes at the time of translation:

```
<!-- translation-of: docs/user/guides/tuning.md sha256:<64 hex> -->
```

(`derived-from:` for a derived guide.) When the original changes, the edition becomes **stale**:

```bash
uv run python scripts/dev/doc_i18n.py status            # lists every edition: fresh, stale, missing or a problem
uv run python scripts/dev/doc_i18n.py status --strict   # before publishing: stale and missing fail too
```

The ordinary checks never fail because an original changed; they fail on a **problem**: no header, a missing original, a broken relative link, or code that differs from the original.

## What must match the original

- Every fenced code block, every inline code span and every URL, byte for byte — the commands, paths, numbers and markers live there. Japanese text inside code stays Japanese.
- Every relative link resolves. A link to a document that has an English edition points to the edition; any other link (ADRs, code, tests, images) points to the original file.
- The structure (headings, lists, tables) is one to one, and every claim keeps its strength: "unverified" stays unverified, a plan stays a plan.

## Terms

The console glossary (`console/src/glossary/entries/` and `console/src/glossary/entries/en/`) is the source of the English names of console terms. Project terms used throughout:

| Japanese | English |
|---|---|
| 台帳 | control ledger |
| 証拠 | evidence |
| 受入評価 | acceptance evaluation |
| 保護path | protected path |
| 候補 | candidate |
| 固定（候補を固定する） | freeze |
| 固定（digestを固定する） | pin |
| 再固定 | re-pin |
| 予算上限 | budget limit |
| 人の決定 | human decision |
| 依頼者 | requester |
| 未確認 | unverified |
| 楽観的 | optimistic |
| 工場 | factory |
| 開発loop | development loop |
| 手順書 | guide |
| 引継ぎ | handoff |
| 全件回帰 | full regression |
| 鮮度 | freshness |
| 砂場 | sandbox |
| 配備 | deployment |
| 許可一覧 | allow-list |
| 監督process | supervising process |
| 実行先 | execution target |
| 記述子 | descriptor |
| 開発者向け | For developers |
