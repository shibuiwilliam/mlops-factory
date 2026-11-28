"""K11 (M10): the Mermaid diagrams of the six documents are well formed, say true things, and fit their reader.

K11-S1  README.md has no section about the current state (it was removed on purpose; the limits are in
        MLOPS_FACTORY.md chapter 6.2); its しくみ and 典型的な流れ and the three views of 全体像（利用者と開発者）
        are Mermaid diagrams; every ```mermaid block of the six documents passes a conservative STRUCTURAL check
        (below), has a caption (an explanatory sentence just before it), draws only things that exist (packages,
        ports, states of the table, the human-only acts), and a user document draws no development document.

The structural checker is conservative: it is a small set of pure functions that accept only the subset of the
syntax the documents use and reject everything else (unquoted labels with special characters, unbalanced subgraphs,
edges to undefined nodes, ...). The diagrams were also rendered with mermaid-cli (mmdc 11.12.0, installed on the
developer's Mac outside the project) during review on 2026-11-28; the test does not depend on it (it uses no network
and no Mermaid tool). A block that passes has the structure the checks name; it is not proof that GitHub renders it.
Each checker is exercised by a doctored input at the end (self-checks), so that it can be seen to fail.
"""

# ruff: noqa: E501  (prose lines and long literals)

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "mlops_factory"

README = ROOT / "README.md"
CASES = ROOT / "docs/user/guides/cases/README.md"
STARTED = ROOT / "docs/user/guides/getting-started.md"
OVERVIEW = ROOT / "MLOPS_FACTORY.md"
ARCH = ROOT / "ARCHITECTURE.md"
DEVDOC = ROOT / "DEVELOPMENT.md"
DOCS_README = ROOT / "docs/README.md"
CLAUDE = ROOT / "CLAUDE.md"

USER_DOCS: dict[str, Path] = {
    "README.md": README,
    "docs/user/guides/cases/README.md": CASES,
    "docs/user/guides/getting-started.md": STARTED,
    "MLOPS_FACTORY.md": OVERVIEW,
}
DEV_DOCS: dict[str, Path] = {"ARCHITECTURE.md": ARCH, "DEVELOPMENT.md": DEVDOC}
SIX: dict[str, Path] = {**USER_DOCS, **DEV_DOCS}

# the number of diagrams each document has now (counted with grep when K11 was written); a document may gain
# diagrams, it must not lose one
MIN_BLOCKS: dict[str, int] = {
    "README.md": 5,
    "docs/user/guides/cases/README.md": 3,
    "docs/user/guides/getting-started.md": 3,
    "MLOPS_FACTORY.md": 4,
    "ARCHITECTURE.md": 6,
    "DEVELOPMENT.md": 4,
}

MAX_NODES = 16
FLOW_DIRECTIONS = ("LR", "TB", "TD", "RL", "BT")
# characters that end or change a node label unless the label is double-quoted
SPECIAL = set('()[]{}:;,/.|#&<>"')
HTML_TAG = re.compile(r"<\s*/?\s*[A-Za-z!][^>]*>")
ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
ARROW = re.compile(r"\s*(-\.->|-->|==>|---)(?:\|(\"[^\"]*\"|[^|\"]*)\|)?\s*")
CLOSER = {"[": "]", "(": ")", "{": "}"}

# the development-document words that a user document must not draw (copied from test_k08_m10_docs.DEV_MENTION;
# test_dev_mention_is_the_one_of_k08 pins equality with that file)
DEV_MENTION = re.compile(
    r"(?:^|[^A-Za-z0-9_])dev/|tasks/|tests/|src/|\.claude/|DEVELOPMENT\.md|CLAUDE\.md|ARCHITECTURE\.md|AUDIT\.md|ADR-?\d{4}"
)

# ARCHITECTURE.md's first diagram pre-exists (K09, read by test_k09_overview_docs.py) with simple unquoted labels
# and is kept verbatim: a change must be a deliberate edit of this constant too
ARCH_FIRST_BLOCK = """flowchart LR
    CLI[cli] --> CTRL[control 台帳・policy]
    CLI --> ORCH[orchestration Temporal]
    ORCH --> PIPE[pipelines stage]
    PIPE --> CASES[cases・data]
    CASES --> LIN[lineage 候補の固定]
    LIN --> EVAL[evaluation 受入評価器]
    EVAL --> APP[approval permit]
    APP --> REL[release・runtime]
    REL --> SRV[serving・backends]
    SRV --> MON[monitoring・feedback・labeling]
    CONS[console FastAPI] --> CTRL
    CONS --> REL
"""

ARCH_STATES = frozenset(
    {
        "Contracted",
        "Exploring",
        "Frozen",
        "Evaluating",
        "WaitingHuman",
        "Deploying",
        "Operating",
        "Restored",
        "Rejected",
        "Inconclusive",
        "Stopped",
    }
)


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------------------- fences and sections


@dataclass(frozen=True)
class Block:
    start: int  # 1-based line number of the opening fence
    lines: tuple[str, ...]  # the lines between the fences
    closed: bool

    @property
    def body(self) -> str:
        return "\n".join(self.lines) + "\n"


def find_blocks(doc: str) -> tuple[list[Block], list[str]]:
    """Every ```mermaid block, and the fence problems of the whole document (unclosed or nested fences)."""
    blocks: list[Block] = []
    problems: list[str] = []
    opened: tuple[int, str, list[str]] | None = None  # (line, info, collected lines)
    for no, line in enumerate(doc.splitlines(), 1):
        stripped = line.strip()
        is_fence = stripped.startswith("```")
        if opened is None:
            if is_fence:
                opened = (no, stripped[3:].strip(), [])
            continue
        start, info, collected = opened
        if is_fence and stripped == "```":
            if info == "mermaid":
                blocks.append(Block(start, tuple(collected), True))
            opened = None
        elif is_fence:
            problems.append(
                f"line {no}: a fence opens inside the fence that opened on line {start} (not closed)"
            )
            if info == "mermaid":
                blocks.append(Block(start, tuple(collected), False))
            opened = (no, stripped[3:].strip(), [])
        else:
            collected.append(line)
    if opened is not None:
        problems.append(f"line {opened[0]}: the fence is never closed")
        if opened[1] == "mermaid":
            blocks.append(Block(opened[0], tuple(opened[2]), False))
    return blocks, problems


def headings(doc: str) -> list[tuple[int, str, int]]:
    """(level, title, 1-based line) of every heading that is outside a fence."""
    out: list[tuple[int, str, int]] = []
    fenced = False
    for no, line in enumerate(doc.splitlines(), 1):
        if line.strip().startswith("```"):
            fenced = not fenced
            continue
        m = re.match(r"(#{1,6})\s+(.*\S)\s*$", line)
        if m and not fenced:
            out.append((len(m.group(1)), m.group(2), no))
    return out


def section(doc: str, title_regex: str, level: int) -> str | None:
    """The text of the section (heading line included) up to the next heading of the same or a higher level."""
    lines = doc.splitlines()
    heads = headings(doc)
    for i, (lv, title, no) in enumerate(heads):
        if lv == level and re.search(title_regex, title):
            end = len(lines) + 1
            for lv2, _t, no2 in heads[i + 1 :]:
                if lv2 <= level:
                    end = no2
                    break
            return "\n".join(lines[no - 1 : end - 1]) + "\n"
    return None


def subheadings(sec: str, level: int) -> list[str]:
    return [t for lv, t, _no in headings(sec) if lv == level]


# ------------------------------------------------------------------------------------------- flowchart


@dataclass
class Node:
    label: str | None
    quoted: bool
    subgraph: str | None  # the id of the innermost subgraph that holds the node


@dataclass
class Flow:
    direction: str = ""
    nodes: dict[str, Node] = field(default_factory=dict)
    subgraphs: dict[str, str] = field(default_factory=dict)  # id -> title
    edges: list[tuple[str, str, str | None]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def members(self, subgraph: str) -> list[str]:
        """The node ids that sit (directly or in a nested subgraph) in `subgraph`."""
        return [i for i, n in self.nodes.items() if n.subgraph == subgraph]


def label_problems(label: str, quoted: bool, where: str) -> list[str]:
    if not label.strip():
        return [f"{where}: empty label"]
    if quoted:
        return [f"{where}: a double quote inside a quoted label"] if '"' in label else []
    bad = sorted(c for c in set(label) if c in SPECIAL)
    if bad:
        return [f"{where}: the unquoted label {label!r} has {' '.join(bad)} (it must be double-quoted)"]
    return []


def parse_node(s: str, i: int, where: str, problems: list[str]) -> tuple[str, str | None, bool, int] | None:
    """(id, label or None, quoted, next position), or None when no node starts at i."""
    m = ID.match(s, i)
    if not m:
        return None
    j = m.end()
    label: str | None = None
    quoted = False
    if j < len(s) and s[j] in CLOSER:
        close = CLOSER[s[j]]
        if s.startswith('"', j + 1):
            k = s.find('"', j + 2)
            if k < 0 or s[k + 1 : k + 2] != close:
                problems.append(f'{where}: the quoted label of {m.group()} is not terminated by "{close}')
                return None
            label, quoted, j = s[j + 2 : k], True, k + 2
        else:
            k = s.find(close, j + 1)
            if k < 0:
                problems.append(f"{where}: the label of {m.group()} is not closed with {close}")
                return None
            label, quoted, j = s[j + 1 : k], False, k + 1
    return m.group(), label, quoted, j


def parse_flowchart(lines: Sequence[str]) -> Flow:
    flow = Flow()
    stack: list[str] = []
    seen_header = False
    for no, raw in enumerate(lines, 1):
        s = raw.strip()
        where = f"line {no}"
        if not s:
            continue
        if not seen_header:
            m = re.fullmatch(r"flowchart (\w+)", s)
            if not m or m.group(1) not in FLOW_DIRECTIONS:
                flow.problems.append(
                    f"{where}: the header must be 'flowchart {'|'.join(FLOW_DIRECTIONS)}': {s}"
                )
            else:
                flow.direction = m.group(1)
            seen_header = True
            continue
        if s == "end":
            if not stack:
                flow.problems.append(f"{where}: 'end' without an open subgraph")
            else:
                stack.pop()
            continue
        m = re.fullmatch(r"subgraph\s+([A-Za-z_][A-Za-z0-9_]*)(?:\[(.*)\])?", s)
        if m:
            sid, title = m.group(1), m.group(2)
            if sid == "end":
                flow.problems.append(f"{where}: a subgraph id must not be 'end'")
            if sid in flow.subgraphs or sid in flow.nodes:
                flow.problems.append(f"{where}: the id {sid} is used twice")
            if title is None:
                title = sid
            elif title.startswith('"') and title.endswith('"') and len(title) >= 2:
                flow.problems += label_problems(title[1:-1], True, f"{where} (title of {sid})")
                title = title[1:-1]
            else:
                flow.problems += label_problems(title, False, f"{where} (title of {sid})")
            flow.subgraphs[sid] = title
            stack.append(sid)
            continue
        # a statement: node (arrow node)*
        parsed = parse_node(s, 0, where, flow.problems)
        if parsed is None:
            if not any(p.startswith(where) for p in flow.problems):
                flow.problems.append(f"{where}: cannot parse the statement: {s}")
            continue
        pos = 0
        prev: str | None = None
        pending: str | None = None
        while parsed is not None:
            nid, label, quoted, pos = parsed
            if nid == "end":
                flow.problems.append(f"{where}: a node id must not be 'end'")
            if label is not None:
                flow.problems += label_problems(label, quoted, f"{where} (node {nid})")
                if nid in flow.nodes and flow.nodes[nid].label is not None:
                    flow.problems.append(f"{where}: the node {nid} is defined twice")
                elif nid in flow.subgraphs:
                    flow.problems.append(f"{where}: the id {nid} is a subgraph and a node")
                else:
                    flow.nodes[nid] = Node(label, quoted, stack[-1] if stack else None)
            elif nid not in flow.nodes and nid not in flow.subgraphs:
                flow.nodes[nid] = Node(None, False, stack[-1] if stack else None)
            if prev is not None:
                flow.edges.append((prev, nid, pending))
            am = ARROW.match(s, pos)
            if not am:
                break
            pending = None
            if am.group(2) is not None:
                raw_label: str = am.group(2)
                edge_label: str = raw_label[1:-1] if raw_label.startswith('"') else raw_label
                flow.problems += label_problems(
                    edge_label, raw_label.startswith('"'), f"{where} (edge label)"
                )
                pending = edge_label
            prev = nid
            parsed = parse_node(s, am.end(), where, flow.problems)
            if parsed is None:
                flow.problems.append(f"{where}: an arrow is not followed by a node: {s}")
                break
        if parsed is not None and s[pos:].strip():
            flow.problems.append(f"{where}: unparsed text after the statement: {s[pos:].strip()[:40]}")
    if not seen_header:
        flow.problems.append("the block is empty")
    if stack:
        flow.problems.append(f"{len(stack)} subgraph(s) are not closed with 'end': {', '.join(stack)}")
    return flow


def flowchart_problems(lines: Sequence[str]) -> list[str]:
    flow = parse_flowchart(lines)
    out = list(flow.problems)
    for nid in flow.nodes:
        if nid in flow.subgraphs:
            out.append(f"the id {nid} is a node and a subgraph")
    defined = {i for i, n in flow.nodes.items() if n.label is not None} | set(flow.subgraphs)
    for src, dst, _l in flow.edges:
        for end in (src, dst):
            if end not in defined:
                out.append(f"an edge uses the undefined node {end}")
    labelled = [i for i, n in flow.nodes.items() if n.label is not None]
    if len(labelled) > MAX_NODES:
        out.append(f"{len(labelled)} nodes (more than {MAX_NODES}): split the diagram")
    return sorted(set(out), key=out.index)


# ---------------------------------------------------------------------------- sequence and state diagrams

MESSAGE = re.compile(r"(\w+)(->>|-->>)(\w+):\s*(.+)")
DECLARE = re.compile(r"(participant|actor)\s+(\w+)\s+as\s+([^\"\s][^\"]*)")
NOTE = re.compile(r"Note\s+(?:over\s+(\w+)(?:,(\w+))?|(?:left|right)\s+of\s+(\w+)):\s*(.+)")
BLOCK_OPEN = ("loop ", "alt ", "opt ", "par ", "critical ", "break ", "rect ")


def sequence_problems(lines: Sequence[str]) -> list[str]:
    out: list[str] = []
    declared: set[str] = set()
    depth = 0
    first = True
    for no, raw in enumerate(lines, 1):
        s = raw.strip()
        if not s:
            continue
        where = f"line {no}"
        if first:
            first = False
            if s != "sequenceDiagram":
                out.append(f"{where}: the header must be 'sequenceDiagram'")
            continue
        if (m := DECLARE.fullmatch(s)) is not None:
            if m.group(2) in declared:
                out.append(f"{where}: {m.group(2)} is declared twice")
            declared.add(m.group(2))
        elif s.startswith(("participant", "actor")):
            out.append(f"{where}: declare a participant as: participant ID as text (no quotes): {s}")
        elif (m := MESSAGE.fullmatch(s)) is not None:
            for who in (m.group(1), m.group(3)):
                if who not in declared:
                    out.append(f"{where}: {who} is used in a message but not declared")
            if re.search(r"[;#]", m.group(4)):
                out.append(f"{where}: ';' and '#' end or change a message")
            if m.group(4).lstrip().startswith('"'):
                out.append(f"{where}: a message is plain text: a quote would be shown as it is")
        elif (m := NOTE.fullmatch(s)) is not None:
            for who in (m.group(1), m.group(2), m.group(3)):
                if who and who not in declared:
                    out.append(f"{where}: the note names {who}, which is not declared")
            if re.search(r"[;#]", m.group(4)):
                out.append(f"{where}: ';' and '#' end or change a note")
            if m.group(4).lstrip().startswith('"'):
                out.append(f"{where}: a note is plain text: a quote would be shown as it is")
        elif s.startswith(BLOCK_OPEN):
            depth += 1
        elif s == "end":
            depth -= 1
            if depth < 0:
                out.append(f"{where}: 'end' without an open block")
                depth = 0
        else:
            out.append(f"{where}: cannot parse (messages use ->> or -->>): {s}")
    if first:
        out.append("the block is empty")
    if depth:
        out.append(f"{depth} block(s) are not closed with 'end'")
    if not declared:
        out.append("no participant is declared")
    return out


STATE_ID = r"[A-Za-z_][A-Za-z0-9_]*"
TRANSITION = re.compile(rf"(\[\*\]|{STATE_ID})\s+-->\s+(\[\*\]|{STATE_ID})(?:\s+:\s+(\S.*))?")


def parse_states(lines: Sequence[str]) -> tuple[set[str], list[tuple[str, str]], list[str]]:
    states: set[str] = set()
    edges: list[tuple[str, str]] = []
    out: list[str] = []
    first = True
    for no, raw in enumerate(lines, 1):
        s = raw.strip()
        if not s:
            continue
        where = f"line {no}"
        if first:
            first = False
            if s != "stateDiagram-v2":
                out.append(f"{where}: the header must be 'stateDiagram-v2'")
            continue
        m = TRANSITION.fullmatch(s)
        if m is None:
            out.append(f"{where}: cannot parse (a transition is 'A --> B' or 'A --> B : label'): {s}")
            continue
        src, dst, label = m.group(1), m.group(2), m.group(3)
        if src == "[*]" and dst == "[*]":
            out.append(f"{where}: [*] to [*]")
        if label is not None and re.search(r"[;<>]", label):
            out.append(f"{where}: the label has ; < or >")
        for st in (src, dst):
            if st != "[*]":
                states.add(st)
        edges.append((src, dst))
    if first:
        out.append("the block is empty")
    return states, edges, out


def state_problems(lines: Sequence[str]) -> list[str]:
    states, edges, out = parse_states(lines)
    if not any(src == "[*]" for src, _d in edges):
        out.append("no start transition from [*]")
    reached = {"[*]"}
    grew = True
    while grew:
        grew = False
        for src, dst in edges:
            if src in reached and dst not in reached:
                reached.add(dst)
                grew = True
    for st in sorted(states - reached):
        out.append(f"the state {st} cannot be reached from [*]")
    return out


# ------------------------------------------------------------------------------------------ the dispatcher


def block_problems(block: Block) -> list[str]:
    """The structural problems of one mermaid block (an empty list when the block passes)."""
    out: list[str] = []
    if not block.closed:
        out.append("the fence is not closed")
    first = next((ln.strip() for ln in block.lines if ln.strip()), "")
    if not first:
        return [*out, "the block is empty"]
    kind = first.split()[0]
    if kind not in ("flowchart", "sequenceDiagram", "stateDiagram-v2"):
        return [
            *out,
            f"the first line must start with flowchart, sequenceDiagram or stateDiagram-v2: {first}",
        ]
    for no, ln in enumerate(block.lines, 1):
        if "%%" in ln:
            out.append(f"line {no}: a Mermaid comment (%%)")
        if HTML_TAG.search(ln):
            out.append(f"line {no}: an HTML tag: {ln.strip()[:40]}")
        if ln.count('"') % 2:
            out.append(f"line {no}: the double quotes are not balanced")
    if kind == "flowchart":
        out += flowchart_problems(block.lines)
    elif kind == "sequenceDiagram":
        out += sequence_problems(block.lines)
    else:
        out += state_problems(block.lines)
    return out


# ----------------------------------------------------------------------------------------------- captions

CAPTION_WINDOW = 6  # a caption is within this many non-empty lines before the fence, in the same section
CAPTION_MIN = 15


def caption_problem(doc_lines: Sequence[str], fence_line: int) -> str | None:
    """None when an explanatory sentence stands just before the fence (1-based line `fence_line`)."""
    seen = 0
    for idx in range(fence_line - 2, -1, -1):
        s = doc_lines[idx].strip()
        if not s:
            continue
        if s.startswith("#"):
            return f"line {fence_line}: a heading comes before any explanatory sentence"
        if s.startswith("```"):
            return f"line {fence_line}: another fence comes before any explanatory sentence"
        seen += 1
        prose = not s.startswith(("|", "- ", "* ", ">", "（開発者向け")) and not re.match(r"\d+\. ", s)
        if prose and s.endswith("。") and len(s) >= CAPTION_MIN:
            return None
        if seen >= CAPTION_WINDOW:
            break
    return f"line {fence_line}: no explanatory sentence within the {CAPTION_WINDOW} lines before the diagram"


def doc_problems(doc: str, name: str, minimum: int) -> list[str]:
    """Fences, block count, captions and structure of every mermaid block of one document."""
    blocks, fence_problems = find_blocks(doc)
    out = [f"{name}: {p}" for p in fence_problems]
    if len(blocks) < minimum:
        out.append(f"{name}: {len(blocks)} mermaid block(s), at least {minimum} expected")
    lines = doc.splitlines()
    for b in blocks:
        out += [f"{name}:{b.start}: {p}" for p in block_problems(b)]
        cap = caption_problem(lines, b.start)
        if cap:
            out.append(f"{name}: {cap}")
    return out


def reader_problems(blocks: Iterable[Block], name: str) -> list[str]:
    """A user document draws no development document (the words of DEV_MENTION)."""
    out = []
    for b in blocks:
        for no, ln in enumerate(b.lines, 1):
            found = sorted({m.strip() or m for m in DEV_MENTION.findall(ln)})
            if found:
                out.append(
                    f"{name}:{b.start + no}: a diagram names a development document ({', '.join(found)})"
                )
    return out


# --------------------------------------------------------------------------------------------- the tests


def blocks_of(path: Path) -> list[Block]:
    return find_blocks(text(path))[0]


def test_every_mermaid_block_of_the_six_documents_is_well_formed_and_captioned() -> None:
    problems: list[str] = []
    for name, path in SIX.items():
        problems += doc_problems(text(path), name, MIN_BLOCKS[name])
    assert problems == []


# the counts that K11 promised, written out here on purpose: lowering MIN_BLOCKS (the constant the checker reads)
# without a deliberate edit of this literal too fails the test below
PROMISED_MIN_BLOCKS: dict[str, int] = {
    "README.md": 5,
    "docs/user/guides/cases/README.md": 3,
    "docs/user/guides/getting-started.md": 3,
    "MLOPS_FACTORY.md": 4,
    "ARCHITECTURE.md": 6,
    "DEVELOPMENT.md": 4,
}
MERMAID_FENCE_LINE = re.compile(r"^[ \t]*```mermaid[ \t]*$", re.M)


def test_minimum_block_counts_are_not_lowered_and_are_met_by_the_documents() -> None:
    # the constant that the checker reads is the promise (a literal of this test), not a lower number
    assert MIN_BLOCKS == PROMISED_MIN_BLOCKS
    assert set(PROMISED_MIN_BLOCKS) == set(SIX)
    for name, path in SIX.items():
        # the count of opening fences is made by a regular expression over the raw text, and is independent
        # of find_blocks (which reads the same document line by line and is the checker's own parser)
        fences = len(MERMAID_FENCE_LINE.findall(text(path)))
        assert fences >= PROMISED_MIN_BLOCKS[name], f"{name}: {fences} mermaid fence(s) in the text"
        assert len(blocks_of(path)) == fences, f"{name}: find_blocks disagrees with the fence count"


def test_selfcheck_block_count_is_independent_of_the_parser() -> None:
    doc = "a\n```mermaid\nflowchart TB\n```\n```text\nx\n```\n```mermaid\nflowchart TB\n```\n"
    assert len(MERMAID_FENCE_LINE.findall(doc)) == len(find_blocks(doc)[0]) == 2
    assert len(MERMAID_FENCE_LINE.findall("```mermaid-x\n```\n")) == 0


def test_architecture_first_diagram_is_kept_verbatim() -> None:
    first = blocks_of(ARCH)[0]
    assert first.body == ARCH_FIRST_BLOCK
    # test_k09_overview_docs.fact_flowchart_modules reads exactly this block (the first one of the document)
    assert text(ARCH).split("```mermaid", 1)[1].split("```", 1)[0].strip("\n") == ARCH_FIRST_BLOCK.strip("\n")


def test_dev_mention_is_the_one_of_k08() -> None:
    source = text(ROOT / "tests/unit/test_k08_m10_docs.py")
    m = re.search(r'DEV_MENTION = re\.compile\(\n\s+r"(.*)"\n\)', source)
    assert m, "DEV_MENTION is not found in test_k08_m10_docs.py"
    assert m.group(1) == DEV_MENTION.pattern


def test_user_documents_draw_no_development_document() -> None:
    problems: list[str] = []
    for name, path in USER_DOCS.items():
        problems += reader_problems(blocks_of(path), name)
    assert problems == []


def test_readme_has_no_current_state_section() -> None:
    doc = text(README)
    assert not [t for _lv, t, _no in headings(doc) if "現在の状態" in t]
    assert "現在の状態" not in doc


def test_nothing_links_to_the_removed_readme_anchor() -> None:
    encoded = quote("現在の状態")
    for path in (*SIX.values(), DOCS_README, CLAUDE):
        body = text(path)
        for needle in ("#現在の状態", "現在の状態（正直な現状）", encoded):
            assert needle not in body, f"{path.name} still has {needle!r}"


def test_readme_how_it_works_and_typical_flow_are_diagrams() -> None:
    doc = text(README)
    how = section(doc, r"^しくみ$", 2)
    assert how is not None
    assert "```text" not in how and "```" in how
    assert len(find_blocks(how)[0]) >= 1
    flow = section(doc, r"^典型的な流れ$", 2)
    assert flow is not None and len(find_blocks(flow)[0]) >= 1


def test_readme_overview_has_the_three_views_with_a_diagram_each() -> None:
    sec = section(text(README), r"^全体像（利用者と開発者）$", 2)
    assert sec is not None
    assert subheadings(sec, 3) == ["利用者の視点", "開発の流れ", "開発者の視点（構成）"]
    for title in subheadings(sec, 3):
        sub = section(sec, f"^{re.escape(title)}$", 3)
        assert sub is not None
        assert len(find_blocks(sub)[0]) == 1, title
    # the two developer views point to the developer documents on a line that says so (K08 rule)
    for title in ("開発の流れ", "開発者の視点（構成）"):
        sub = section(sec, f"^{re.escape(title)}$", 3) or ""
        assert "開発者向け" in sub, title


def test_readme_leads_to_the_limits_in_the_overview_chapter() -> None:
    doc = text(README)
    assert "MLOPS_FACTORY.md" in doc
    assert "6 章" in doc


LIMITS_62: dict[str, str] = {
    "one Mac": r"1 台だけ",
    "no real-data training": r"実データでの取得と学習[^\n]*未測定",
    "deploy and rollback not run": r"配備と rollback。\*\*\s*実行していません",
    "acceptance inconclusive": r"受入評価の結果。\*\*[^\n]*inconclusive",
    "no human approval recorded": r"人による承認。\*\*[^\n]*まだ出ていません[^\n]*まだ行われていません",
    "Claude Code responses unverified": r"Claude Code の応答。\*\*[^\n]*確認していません",
    "Firefox and WebKit": r"Firefox と WebKit は未確認",
}


def limits_problems(sec: str | None) -> list[str]:
    if sec is None:
        return ["MLOPS_FACTORY.md has no section 6.2"]
    return [f"6.2 does not state: {k}" for k, rx in LIMITS_62.items() if not re.search(rx, sec)]


def test_overview_chapter_6_2_still_carries_the_limits() -> None:
    assert limits_problems(section(text(OVERVIEW), r"^6\.2 ", 3)) == []


# ------------------------------------------------------------------------------------------ reality: ARCH


def layer_names(label: str) -> list[str]:
    """The package names a layer-diagram label starts with: 'control・policy（…）' -> control, policy;
    a trailing slash (console/) names a directory at the repository root."""
    m = re.match(r"([a-z_]+(?:・[a-z_]+)*)(/?)", label.strip())
    if not m:
        return []
    return [n + m.group(2) for n in m.group(1).split("・")]


def package_exists(name: str) -> bool:
    if name.endswith("/"):
        return (ROOT / name.rstrip("/")).is_dir()
    return (SRC / name / "__init__.py").is_file() or (SRC / f"{name}.py").is_file()


def layer_diagram_problems(flow: Flow) -> list[str]:
    out = []
    count = 0
    for nid, node in flow.nodes.items():
        names = layer_names(node.label or "")
        if not names:
            out.append(f"node {nid}: the label does not start with a package name: {node.label!r}")
        for n in names:
            count += 1
            if not package_exists(n):
                out.append(f"node {nid}: {n!r} is not under src/mlops_factory/ (or the repository root)")
    if count < 10:
        out.append("the layer diagram names fewer than 10 packages")
    return out


def test_architecture_layer_diagrams_name_only_existing_packages() -> None:
    blocks = blocks_of(ARCH)
    # the first diagram (stages in order) and the second (layers of the table in 2.1)
    stage = parse_flowchart(blocks[0].lines)
    layers = parse_flowchart(blocks[1].lines)
    assert layer_diagram_problems(stage) == []
    assert layer_diagram_problems(layers) == []
    names = {n for node in layers.nodes.values() for n in layer_names(node.label or "")}
    assert {
        "cli",
        "control",
        "evaluation",
        "orchestration",
        "serving",
        "release",
        "console",
        "console/",
    } <= names


# the README developer diagram (構成) has prose labels: each node stands for these packages
README_STRUCTURE_PACKAGES: dict[str, tuple[str, ...]] = {
    "CC": (),  # Claude Code is the agent that runs the CLI, not a package
    "CLI": ("cli",),
    "CSL": ("console",),
    "CON": ("contracts", "canonical"),
    "LDG": ("control", "policy"),
    "EVL": ("evaluation",),
    "TMP": ("orchestration", "pipelines"),
    "OPT": ("tuning",),
    "MLF": ("tracking",),
    "SRV": ("serving", "backends", "release", "runtime"),
    "MON": ("monitoring", "feedback", "explain"),
    "HAR": ("harness", "loops"),
}


def test_readme_structure_diagram_stands_for_existing_packages() -> None:
    sec = section(text(README), r"^開発者の視点（構成）$", 3)
    assert sec is not None
    flow = parse_flowchart(find_blocks(sec)[0][0].lines)
    assert set(flow.nodes) == set(README_STRUCTURE_PACKAGES), (
        "a node has no mapping to packages (or the reverse)"
    )
    for nid, pkgs in README_STRUCTURE_PACKAGES.items():
        for pkg in pkgs:
            assert package_exists(pkg), f"{nid}: {pkg} does not exist"
    # the development tooling is drawn outside the product, as a dashed check of it
    assert flow.nodes["HAR"].subgraph == "DEVX"
    assert ("HAR", "SRV", "検査する") in flow.edges


def state_table_states(doc: str) -> set[str]:
    sec = section(doc, r"^5\.1 ", 3) or ""
    rows = [ln for ln in sec.splitlines() if ln.startswith("|")][2:]  # header and separator
    out: set[str] = set()
    for row in rows:
        first = row.split("|")[1].strip()
        out |= {s.strip() for s in first.split("・")}
    return out


def test_architecture_state_diagram_states_are_the_states_of_the_table() -> None:
    doc = text(ARCH)
    table = state_table_states(doc)
    assert table == set(ARCH_STATES)
    diagram = next(b for b in blocks_of(ARCH) if b.lines and b.lines[0].strip() == "stateDiagram-v2")
    states, _edges, problems = parse_states(diagram.lines)
    assert problems == []
    assert states == table


STATE_MACHINES = ROOT / "docs/dev/plan/state-machines.md"
# the lenient reader of the canonical file: its labels are written 'A --> B: label' (no space before the colon),
# which the strict checker (TRANSITION) rejects on purpose for the documents of this task
CANONICAL_TRANSITION = re.compile(rf"(\[\*\]|{STATE_ID})\s*-->\s*(\[\*\]|{STATE_ID})\s*(?::\s*(.*\S))?")


def canonical_state_graph(doc: str) -> tuple[set[str], set[tuple[str, str]]] | None:
    """(states, transitions) of the first stateDiagram-v2 block of a document (the [*] start is a transition from
    '[*]', not a state), or None when the document has no such block or a line of it cannot be read."""
    for block in find_blocks(doc)[0]:
        body = [ln.strip() for ln in block.lines if ln.strip()]
        if not body or body[0] != "stateDiagram-v2":
            continue
        states: set[str] = set()
        edges: set[tuple[str, str]] = set()
        for ln in body[1:]:
            m = CANONICAL_TRANSITION.fullmatch(ln)
            if m is None:
                return None
            edges.add((m.group(1), m.group(2)))
            states |= {x for x in (m.group(1), m.group(2)) if x != "[*]"}
        return states, edges
    return None


KEY_TRANSITIONS = (
    ("Contracted", "Exploring"),
    ("Exploring", "Frozen"),
    ("Frozen", "Evaluating"),
    ("Evaluating", "WaitingHuman"),
    ("WaitingHuman", "Deploying"),
    ("Deploying", "Operating"),
    ("Deploying", "Restored"),
)


def state_comparison_problems(
    arch: tuple[set[str], set[tuple[str, str]]], canonical: tuple[set[str], set[tuple[str, str]]]
) -> list[str]:
    """What the ARCHITECTURE.md diagram says that the canonical state machine does not."""
    out = []
    if arch[0] != canonical[0]:
        out.append(
            f"the state sets differ: only in ARCHITECTURE.md {sorted(arch[0] - canonical[0])}, "
            f"only in state-machines.md {sorted(canonical[0] - arch[0])}"
        )
    for src, dst in sorted(arch[1] - canonical[1]):
        out.append(f"ARCHITECTURE.md draws {src} --> {dst}, which state-machines.md does not")
    for key in KEY_TRANSITIONS:
        if key not in arch[1]:
            out.append(f"ARCHITECTURE.md does not draw the key transition {key[0]} --> {key[1]}")
    return out


def test_architecture_state_diagram_agrees_with_the_canonical_state_machine() -> None:
    arch = canonical_state_graph(text(ARCH))
    canonical = canonical_state_graph(text(STATE_MACHINES))
    assert arch is not None, "ARCHITECTURE.md: the state diagram has a line that the reader cannot parse"
    assert canonical is not None, "state-machines.md: the diagram has a line that the reader cannot parse"
    # the strict parser (the one of the structural check) reads the same transitions of ARCHITECTURE.md
    strict_states, strict_edges, strict_problems = parse_states(
        next(b for b in blocks_of(ARCH) if b.lines[0].strip() == "stateDiagram-v2").lines
    )
    assert strict_problems == [] and strict_states == arch[0] and set(strict_edges) == arch[1]
    assert canonical[0] == set(ARCH_STATES)
    assert ("[*]", "Contracted") in canonical[1] and ("[*]", "Contracted") in arch[1]
    assert state_comparison_problems(arch, canonical) == []
    # not compared: the labels of the transitions (they are worded differently on purpose), the order of the lines,
    # and the rule 'stop, cancel, expire and invalidate apply to every active state' (prose in both documents,
    # not drawn)


def test_selfcheck_state_comparison_fails_on_doctored_input() -> None:
    canonical = canonical_state_graph(text(STATE_MACHINES))
    arch = canonical_state_graph(text(ARCH))
    assert canonical is not None and arch is not None
    assert state_comparison_problems(arch, canonical) == []
    # a transition that ARCHITECTURE.md draws and the canonical file does not
    extra = (arch[0], arch[1] | {("Frozen", "Operating")})
    assert any("Frozen --> Operating" in p for p in state_comparison_problems(extra, canonical))
    # a state that only one of them has
    assert state_comparison_problems((arch[0] | {"Invented"}, arch[1]), canonical)
    assert state_comparison_problems((arch[0] - {"Stopped"}, arch[1]), canonical)
    # a key transition that is not drawn
    for key in KEY_TRANSITIONS:
        assert state_comparison_problems((arch[0], arch[1] - {key}), canonical), key
    # the lenient reader reads both spellings of a label and refuses a line it cannot read
    assert canonical_state_graph(
        "```mermaid\nstateDiagram-v2\n    [*] --> A\n    A --> B: x\n    B --> C : y\n```\n"
    ) == (
        {"A", "B", "C"},
        {("[*]", "A"), ("A", "B"), ("B", "C")},
    )
    assert canonical_state_graph("```mermaid\nstateDiagram-v2\n    A -> B\n```\n") is None
    assert canonical_state_graph("no diagram") is None


# ------------------------------------------------------------------- semantic: the direction of the evidence
#
# Convention of both captions (ARCHITECTURE.md 4.2 and MLOPS_FACTORY.md chapter 4): an arrow goes from the EARLIER
# evidence to the LATER evidence that refers to it ('A --> B' means: B refers to A). So the candidate (fixed first)
# has an arrow to the report, the report has none back, and the permit receives an arrow from both the candidate
# and the report.

EVIDENCE_CONVENTION = "矢印は、前の証拠から、それを参照する後の証拠への向きです"


def find_cycle(edges: Iterable[tuple[str, str]]) -> list[str] | None:
    """A cycle of the directed graph as a list of nodes (the first node repeated at the end), or None (DFS)."""
    graph: dict[str, list[str]] = {}
    for src, dst in edges:
        graph.setdefault(src, []).append(dst)
        graph.setdefault(dst, [])
    done: set[str] = set()
    path: list[str] = []
    on_path: set[str] = set()

    def visit(node: str) -> list[str] | None:
        if node in on_path:
            return [*path[path.index(node) :], node]
        if node in done:
            return None
        on_path.add(node)
        path.append(node)
        for nxt in graph[node]:
            found = visit(nxt)
            if found is not None:
                return found
        path.pop()
        on_path.discard(node)
        done.add(node)
        return None

    for start in list(graph):
        found = visit(start)
        if found is not None:
            return found
    return None


def reaches(edges: Iterable[tuple[str, str]], src: str, dst: str) -> bool:
    graph: dict[str, set[str]] = {}
    for a, b2 in edges:
        graph.setdefault(a, set()).add(b2)
    seen: set[str] = set()
    todo = [src]
    while todo:
        node = todo.pop()
        for nxt in graph.get(node, ()):
            if nxt == dst:
                return True
            if nxt not in seen:
                seen.add(nxt)
                todo.append(nxt)
    return False


def evidence_direction_problems(
    flow: Flow, cand: str = "CAND", rep: str = "REP", perm: str = "PERM"
) -> list[str]:
    """The semantic checks of the 'reference direction' diagram under the convention above."""
    edges = {(s, d) for s, d, _l in flow.edges}
    out = []
    for nid in (cand, rep, perm):
        if nid not in flow.nodes:
            return [f"the diagram has no node {nid}"]
    if (cand, rep) not in edges:
        out.append("the report is not drawn as referring to the candidate (no candidate -> report)")
    if reaches(edges, rep, cand):
        out.append("the candidate is reachable from the report: the report would come before the candidate")
    if reaches(edges, perm, cand) or reaches(edges, perm, rep):
        out.append("the candidate or the report is reachable from the permit: it would come after the permit")
    if (cand, perm) not in edges or (rep, perm) not in edges:
        out.append("the permit does not refer to both the candidate and the report")
    if (perm, rep) in edges or (perm, cand) in edges:
        out.append("an arrow leaves the permit towards the candidate or the report")
    cycle = find_cycle(edges)
    if cycle is not None:
        out.append(f"the graph has a cycle: {' -> '.join(cycle)}")
    return out


def evidence_diagrams() -> dict[str, tuple[Flow, str]]:
    """document -> (the flowchart that has CAND, REP and PERM, the text of the 8 lines before its fence)."""
    found: dict[str, tuple[Flow, str]] = {}
    for name, path in (("ARCHITECTURE.md", ARCH), ("MLOPS_FACTORY.md", OVERVIEW)):
        lines = text(path).splitlines()
        for blk in blocks_of(path):
            flow = parse_flowchart(blk.lines)
            if {"CAND", "REP", "PERM"} <= set(flow.nodes) and flow.nodes["CAND"].label is not None:
                found[name] = (flow, "\n".join(lines[max(0, blk.start - 9) : blk.start - 1]))
    return found


def test_evidence_reference_diagrams_have_the_right_direction_and_no_cycle() -> None:
    diagrams = evidence_diagrams()
    assert set(diagrams) == {"ARCHITECTURE.md", "MLOPS_FACTORY.md"}
    for name, (flow, caption) in diagrams.items():
        assert flow.problems == [], name
        # the convention is the one stated in the caption, which this test pins
        assert EVIDENCE_CONVENTION in caption, f"{name}: the caption does not state the arrow convention"
        assert "候補を先に固定し" in caption and "両方を参照" in caption, name
        assert evidence_direction_problems(flow) == [], name
        # the dotted edge says what it means
        assert ("CAND", "PERM", "permit も候補を参照") in flow.edges, name
        edges = {(s, d) for s, d, _l in flow.edges}
        assert (("CAND", "REP") in edges) and (("REP", "PERM") in edges), name
        assert ("REP", "CAND") not in edges, f"{name}: the report is drawn before the candidate"
        assert find_cycle(edges) is None, name


def test_selfcheck_evidence_direction_checks_fail_on_doctored_diagrams() -> None:
    good = (
        "flowchart LR",
        '    CAND["c"]',
        '    REP["r"]',
        '    PERM["p"]',
        "    CAND --> REP --> PERM",
        '    CAND -.->|"x"| PERM',
    )
    assert evidence_direction_problems(parse_flowchart(good)) == []
    # a cycle (the report points back to the candidate), also through the permit
    back = parse_flowchart((*good, "    REP --> CAND"))
    problems = evidence_direction_problems(back)
    assert any("cycle" in p for p in problems) and any("reachable from the report" in p for p in problems)
    loop = parse_flowchart((*good, '    REL["d"]', "    PERM --> REL", "    REL --> CAND"))
    assert any("cycle" in p for p in evidence_direction_problems(loop))
    # the permit refers to only one of the two
    assert evidence_direction_problems(parse_flowchart(good[:-1]))  # no CAND --> PERM
    assert evidence_direction_problems(parse_flowchart((*good[:4], "    CAND --> REP", "    CAND --> PERM")))
    # the arrows of the report and the candidate reversed (the other convention) are refused
    assert evidence_direction_problems(
        parse_flowchart(
            (
                "flowchart LR",
                '    CAND["c"]',
                '    REP["r"]',
                '    PERM["p"]',
                "    REP --> CAND",
                "    PERM --> REP",
                "    PERM --> CAND",
            )
        )
    )
    assert evidence_direction_problems(parse_flowchart(("flowchart LR", '    CAND["c"]')))  # missing nodes
    # the DFS itself
    assert find_cycle([("A", "B"), ("B", "C")]) is None
    assert find_cycle([("A", "B"), ("B", "C"), ("C", "A")]) == ["A", "B", "C", "A"]
    assert find_cycle([("A", "A")]) == ["A", "A"]
    assert find_cycle([("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]) is None, "a diamond is not a cycle"
    assert reaches([("A", "B"), ("B", "C")], "A", "C") and not reaches([("A", "B")], "B", "A")


def table_ports(doc: str) -> dict[str, str]:
    """name (first cell) -> the cell of the default port, of the table in section 6."""
    sec = section(doc, r"^6 ", 2) or ""
    rows = [ln for ln in sec.splitlines() if ln.startswith("|")][2:]
    return {r.split("|")[1].strip(): r.split("|")[3].strip() for r in rows}


# port -> (the word that the diagram label and the table row both start with)
PORT_OWNER = {
    "5001": "MLflow",
    "8200": "review",
    "8101": "Blue",
    "8102": "Green",
    "8000": "router",
    "17233": "Temporal",
    "17234": "Temporal",
    "8300": "管理コンソール",
}


def test_architecture_process_diagram_ports_are_those_of_the_section_6_table() -> None:
    doc = text(ARCH)
    block = next(b for b in blocks_of(ARCH) if "5001" in b.body)
    flow = parse_flowchart(block.lines)
    assert flow_problems_ok(block)
    table = table_ports(doc)
    drawn: dict[str, str] = {}  # port -> node label
    for node in flow.nodes.values():
        for port in re.findall(r"\b\d{4,5}\b", node.label or ""):
            drawn[port] = node.label or ""
    assert set(drawn) == set(PORT_OWNER)
    for port, owner in PORT_OWNER.items():
        assert drawn[port].startswith(owner), f"{port}: the node {drawn[port]!r} is not {owner}"
        rows = [cell for name, cell in table.items() if name.startswith(owner)]
        assert rows, f"the section 6 table has no row for {owner}"
        assert any(port in cell for cell in rows), f"{port} is not in the section 6 row of {owner}"
    # the supervisor starts the parts in the order the text of section 6 says: MLflow, review, worker, router
    chain = [(s, d) for s, d, _l in flow.edges]
    assert chain == [("MLF", "REV"), ("REV", "BLU"), ("BLU", "RTR")]
    assert flow.nodes["MLF"].subgraph == flow.nodes["RTR"].subgraph == "SUP"
    assert flow.nodes["GRN"].subgraph is None, "Green starts at the switch, not under the supervisor"


def flow_problems_ok(block: Block) -> bool:
    return block_problems(block) == []


def test_development_diagrams_name_existing_test_dirs_and_make_targets() -> None:
    body = " ".join(b.body for b in blocks_of(DEVDOC))
    for d in sorted(set(re.findall(r"tests/([a-z]+)", body))):
        assert (ROOT / "tests" / d).is_dir(), d
    assert {"unit", "property", "integration", "scenarios", "security"} <= set(
        re.findall(r"tests/([a-z]+)", body)
    )
    makefile = text(ROOT / "Makefile")
    for target in sorted(set(re.findall(r"make (\w+)", body))):
        assert re.search(rf"^{target}:", makefile, re.M), f"make {target} does not exist"


# ------------------------------------------------------------------------- reality: the human-only acts

HUMAN_ONLY = (
    "permit の発行と失効",
    "操作者の token の入力",
    "permit actor-add",
    "受入評価",
    "審査画面（:8200）",
)


def human_subgraph_problems(flow: Flow, subgraph: str, agent_ids: Iterable[str]) -> list[str]:
    """The human-only subgraph lists exactly the human acts, and no edge joins the agent to it."""
    out = []
    labels = [flow.nodes[i].label or "" for i in flow.members(subgraph)]
    if len(labels) != len(HUMAN_ONLY) or not all(
        any(lab.startswith(h) for lab in labels) for h in HUMAN_ONLY
    ):
        out.append(f"the human-only subgraph lists {labels}, expected the acts {list(HUMAN_ONLY)}")
    group = {subgraph, *flow.members(subgraph)}
    for src, dst, _l in flow.edges:
        for agent in agent_ids:
            if (src == agent and dst in group) or (dst == agent and src in group):
                out.append(f"an edge joins {agent} and the human-only subgraph: {src} -> {dst}")
    return out


def test_readme_user_diagram_keeps_the_human_only_acts_apart_from_claude_code() -> None:
    sec = section(text(README), r"^利用者の視点$", 3)
    assert sec is not None
    flow = parse_flowchart(find_blocks(sec)[0][0].lines)
    assert flow.problems == []
    assert flow.subgraphs["HUM"].startswith("人だけが行う")
    # the console is shown as a place to look and to act, and as having no login (not only 'viewing')
    console = flow.nodes["CSL"].label or ""
    assert "閲覧と操作" in console and "ログインなし" in console, console
    assert console != "管理コンソール（閲覧）"
    assert human_subgraph_problems(flow, "HUM", ["CC", "CLI"]) == []
    # the person reaches the human acts directly, and the acts end in the ledger
    assert ("U", "HUM", None) in flow.edges
    assert [e for e in flow.edges if e[0] == "HUM"] == [("HUM", "LDG", "permit や判定を記録")]
    assert ("U", "CC", "自然文で依頼") in flow.edges and (
        "CC",
        "CLI",
        "factory を道具として実行",
    ) in flow.edges


def test_other_user_diagrams_do_not_hand_human_acts_to_claude_code() -> None:
    """In the diagrams that group by actor, the subgraph that Claude Code is asked to do holds none of the acts
    that a human performs (acceptance evaluation, approval, deletion)."""
    for path in (CASES, OVERVIEW):
        found = False
        for b in blocks_of(path):
            flow = parse_flowchart(b.lines)
            ask = [s for s, t in flow.subgraphs.items() if t.startswith("Claude Code に依頼")]
            human = [s for s, t in flow.subgraphs.items() if t.startswith("人が")]
            if not (ask and human):
                continue
            found = True
            asked = " ".join(flow.nodes[i].label or "" for s in ask for i in flow.members(s))
            for word in ("受入評価", "承認", "削除", "permit を発行", "permit（配備の許可）"):
                assert word not in asked, f"{path.name}: Claude Code is asked to do {word!r}"
            humans = " ".join(flow.nodes[i].label or "" for s in human for i in flow.members(s))
            assert "受入評価" in humans and "permit" in humans, path.name
        assert found, f"{path.name} has no diagram that groups the acts by actor"


# ----------------------------------------------------------------------------------------- self-checks


def b(*lines: str) -> Block:
    return Block(1, tuple(lines), True)


GOOD_FLOW = ("flowchart TB", '    A["one"]', '    B["two"]', "    A --> B")


def test_selfcheck_a_good_flowchart_passes() -> None:
    assert block_problems(b(*GOOD_FLOW)) == []
    ok = b(
        "flowchart LR",
        '    subgraph S["group (a)"]',
        '        A["one: (1)"]',
        "    end",
        '    B["two"]',
        '    A -->|"x, y"| B',
        "    A -.->|plain label| B",
    )
    assert block_problems(ok) == []


def test_selfcheck_unquoted_label_with_special_characters_fails() -> None:
    assert block_problems(b("flowchart TB", "    A[one (a)]", '    B["two"]', "    A --> B"))
    assert block_problems(b("flowchart TB", "    A[one: two]", '    B["two"]', "    A --> B"))
    assert block_problems(b("flowchart TB", '    A["one"]', '    B["two"]', "    A -->|a, b| B"))
    assert block_problems(b("flowchart TB", "    subgraph S[a/b]", '    A["one"]', "    end"))
    assert block_problems(b("flowchart TB", '    A["he said "no""]'))
    # a plain unquoted label without special characters is accepted (the first diagram of ARCHITECTURE.md)
    assert block_problems(b("flowchart TB", "    A[one two] --> B[three]")) == []


def test_selfcheck_unbalanced_subgraph_fails() -> None:
    assert block_problems(b("flowchart TB", '    subgraph S["s"]', '    A["one"]'))
    assert block_problems(b("flowchart TB", '    A["one"]', "    end"))
    assert block_problems(b("flowchart TB", '    subgraph S["s"]', '    A["one"]', "    end", "    end"))


def test_selfcheck_edge_to_an_undefined_node_fails() -> None:
    assert block_problems(b("flowchart TB", '    A["one"]', "    A --> Z"))
    assert block_problems(b("flowchart TB", '    A["one"]', "    Q --> A"))
    # a subgraph id is a valid endpoint
    assert (
        block_problems(
            b("flowchart TB", '    subgraph S["s"]', '    A["one"]', "    end", '    B["b"]', "    B --> S")
        )
        == []
    )


def test_selfcheck_other_flowchart_defects_fail() -> None:
    assert block_problems(b("flowchart XX", '    A["one"]'))
    assert block_problems(b("graph TB", '    A["one"]'))
    assert block_problems(b())
    assert block_problems(b("", "  "))
    assert block_problems(b("flowchart TB", '    A["one"]', '    A["again"]'))  # duplicate id
    assert block_problems(b("flowchart TB", '    end["x"]'))
    assert block_problems(
        b("flowchart TB", '    A["one"]', '    B["two"]', '    A --> B["three"]')
    )  # redefinition
    assert block_problems(b("flowchart TB", '    A["one"]', "    A --> <br>"))
    assert block_problems(b("flowchart TB", '    A["one<br>two"]'))
    assert block_problems(b("flowchart TB", "    %% comment", '    A["one"]'))
    assert block_problems(b("flowchart TB", '    A["one]'))  # quotes not balanced
    assert block_problems(b("flowchart TB", '    A["one"]', "    A ==> B[ok]", "    A ~~> B"))
    assert block_problems(b("flowchart TB", '    A["one"] extra'))
    assert block_problems(Block(1, GOOD_FLOW, False)), "an unclosed fence"
    many = ("flowchart TB", *[f'    N{i}["n{i}"]' for i in range(MAX_NODES + 1)])
    assert block_problems(b(*many)), "too many nodes"
    assert block_problems(b(*many[:-1])) == [], "exactly the limit passes"
    sub = ("flowchart TB", '    subgraph S["s"]', *[f'    N{i}["n{i}"]' for i in range(MAX_NODES)], "    end")
    assert block_problems(b(*sub)) == [], "a subgraph id is not counted as a node"
    assert block_problems(b("mindmap", "  root"))


def test_selfcheck_sequence_diagram_checks() -> None:
    good = (
        "sequenceDiagram",
        "    participant A as a",
        "    actor B as b",
        "    A->>B: go",
        "    B-->>A: back",
        "    Note over A,B: n",
        "    loop retry",
        "    A->>B: x",
        "    end",
    )
    assert block_problems(b(*good)) == []
    assert block_problems(b(*good[:3], "    A->>C: go")), "an undeclared participant"
    assert block_problems(b(*good[:3], "    A->B: go")), "a wrong arrow"
    assert block_problems(b(*good[:3], "    Note over A,Z: n"))
    assert block_problems(b(*good[:3], "    loop x", "    A->>B: x")), "an open loop"
    assert block_problems(b(*good[:3], "    end"))
    assert block_problems(b("sequenceDiagram", "    A->>B: x")), "no declaration"
    assert block_problems(b("sequenceDiagram", "    participant A as a")) == [], "a plain alias is right"
    assert block_problems(b(*good[:3], "    A->>B: a; b"))
    assert block_problems(b(*good[:3], '    A->>B: "go"')), "a quoted message shows its quotes"
    assert block_problems(b(*good[:3], '    Note over A,B: "n"')), "a quoted note shows its quotes"
    assert block_problems(b("sequenceDiagram", '    participant A as "a"', "    A->>A: x")), "a quoted alias"


def test_selfcheck_state_diagram_checks() -> None:
    good = ("stateDiagram-v2", "    [*] --> S1", "    S1 --> S2 : go", "    S2 --> [*]")
    assert block_problems(b(*good)) == []
    assert block_problems(b("stateDiagram-v2", "    S1 -> S2")), "a wrong arrow"
    assert block_problems(b("stateDiagram-v2", "    S1 --> S2")), "no start"
    assert block_problems(b("stateDiagram-v2", "    [*] --> S1", "    S2 --> S3")), "unreachable"
    assert block_problems(b("stateDiagram-v2", "    [*] --> [*]"))
    assert block_problems(b("stateDiagram-v2", "    [*] --> S1 : a;b"))
    # the state set of a doctored diagram differs from the table
    doctored = ("stateDiagram-v2", "    [*] --> Contracted", "    Contracted --> Invented : x")
    states, _e, _p = parse_states(doctored)
    assert states != set(ARCH_STATES)
    assert state_table_states(
        "### 5.1 x\n\n| 状態 | 条件 |\n|---|---|\n| A | x |\n| B・C | y |\n### 5.2 z\n"
    ) == {"A", "B", "C"}


def test_selfcheck_a_missing_caption_fails() -> None:
    fence = "```mermaid"
    ok = [
        "## 節",
        "",
        "この図は、仕事が次へ進む向きを矢印で示した絵です。",
        "",
        fence,
        "flowchart TB",
        '    A["x"]',
        "```",
    ]
    assert caption_problem(ok, 5) is None
    assert caption_problem(["## 節", "", fence], 3), "right after a heading"
    assert caption_problem(["短い。", fence], 2), "too short to explain anything"
    assert caption_problem(["説明の文ですが句点がありません、図です", fence], 2)
    assert caption_problem(
        ["| a | b |", "|---|---|", "| 表の行です。表の行です。表の行です。 | x |", fence], 4
    )
    far = [
        "この図は、仕事が次へ進む向きを矢印で示した絵です。",
        *[f"行{i}" for i in range(CAPTION_WINDOW)],
        fence,
    ]
    assert caption_problem(far, len(far)), "a sentence farther than the window"
    near = [
        "この図は、仕事が次へ進む向きを矢印で示した絵です。",
        *[f"行{i}" for i in range(CAPTION_WINDOW - 1)],
        fence,
    ]
    assert caption_problem(near, len(near)) is None
    assert caption_problem(["```text", "x", "```", fence], 4), "another fence comes first"
    doc = "# t\n\n## s\n\n" + fence + '\nflowchart TB\n    A["x"]\n```\n'
    assert any("no explanatory" in p or "heading" in p for p in doc_problems(doc, "d.md", 1))
    assert doc_problems(doc, "d.md", 3), "fewer blocks than the minimum"


def test_selfcheck_user_document_blocks_that_name_development_documents_fail() -> None:
    for word in (
        "tasks/T01.yaml",
        "tests/unit",
        "src/mlops_factory",
        ".claude/agents",
        "docs/dev/plan",
        "ADR-0074",
        "CLAUDE.md",
        "DEVELOPMENT.md",
        "ARCHITECTURE.md",
        "AUDIT.md",
    ):
        blk = b("flowchart TB", f'    A["see {word}"]')
        assert block_problems(blk) == []
        assert reader_problems([blk], "u.md"), word
    assert reader_problems([b("flowchart TB", '    A["タスク定義と tasks の話（path なし）"]')], "u.md") == []
    # the pattern is the one of K08, so that a developer document is not judged by it
    assert reader_problems([b("flowchart TB", '    A[".factory と dev 以外"]')], "u.md") == []


def test_selfcheck_unclosed_and_nested_fences_are_found() -> None:
    blocks, problems = find_blocks("a\n```mermaid\nflowchart TB\n")
    assert problems and not blocks[0].closed
    blocks, problems = find_blocks("```mermaid\nflowchart TB\n```mermaid\nflowchart TB\n```\n")
    assert problems
    blocks, problems = find_blocks('```text\nplain\n```\n```mermaid\nflowchart TB\n    A["x"]\n```\n')
    assert problems == [] and len(blocks) == 1 and blocks[0].start == 4


def test_selfcheck_layer_and_human_checks_fail_on_doctored_input() -> None:
    flow = parse_flowchart(("flowchart TB", '    A["nosuchpackage（x）"]', '    B["control・policy（x）"]'))
    assert layer_diagram_problems(flow), "a package that does not exist (and too few packages)"
    assert layer_names("console/（TypeScript）") == ["console/"] and layer_names("日本語") == []
    assert package_exists("console/") and package_exists("canonical") and not package_exists("nosuch")
    human = (
        "flowchart TB",
        '    CC["Claude Code"]',
        '    subgraph HUM["人だけ"]',
        *[f'        H{i}["{h}"]' for i, h in enumerate(HUMAN_ONLY)],
        "    end",
    )
    assert human_subgraph_problems(parse_flowchart(human), "HUM", ["CC"]) == []
    joined = parse_flowchart((*human, "    CC --> HUM"))
    assert human_subgraph_problems(joined, "HUM", ["CC"]), "an edge from Claude Code to the subgraph"
    joined = parse_flowchart((*human, "    CC --> H0"))
    assert human_subgraph_problems(joined, "HUM", ["CC"]), "an edge from Claude Code to a member"
    joined = parse_flowchart((*human, "    H2 --> CC"))
    assert human_subgraph_problems(joined, "HUM", ["CC"]), "an edge from a member to Claude Code"
    short = parse_flowchart((*human[:3], *human[3:5], "    end"))
    assert human_subgraph_problems(short, "HUM", ["CC"]), "an act is missing"
    assert limits_problems(None) and limits_problems("配備と rollback。** 実行していません")
    full = "\n".join(
        [
            "実測は 1 台だけです",
            "実データでの取得と学習 は 未測定です",
            "**配備と rollback。** 実行していません",
            "**受入評価の結果。** すべて inconclusive",
            "**人による承認。** まだ出ていません。まだ行われていません",
            "**Claude Code の応答。** 確認していません",
            "Firefox と WebKit は未確認",
        ]
    )
    assert limits_problems(full) == []
    assert limits_problems(full.replace("inconclusive", "pass"))
    assert limits_problems(full.replace("Firefox と WebKit は未確認", ""))


def test_selfcheck_section_helpers() -> None:
    doc = "# t\n\n## A\n\nx\n\n### A1\n\n```bash\n# not a heading\n```\n\n## B\n\ny\n"
    assert subheadings(section(doc, "^A$", 2) or "", 3) == ["A1"]
    assert "not a heading" in (section(doc, "^A$", 2) or "")
    assert "y" not in (section(doc, "^A$", 2) or "")
    assert section(doc, "^C$", 2) is None
    assert [t for _l, t, _n in headings(doc)] == ["t", "A", "A1", "B"]


def test_mapping_helpers_are_mappings() -> None:
    assert isinstance(MIN_BLOCKS, Mapping) and isinstance(README_STRUCTURE_PACKAGES, Mapping)
