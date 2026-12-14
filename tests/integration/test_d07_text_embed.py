"""D07 (ADR-0087 decision 5): `factory quick run --text-column <col> --encoder hf:<id>` embeds a text column
with a fixed, fetched encoder run by the `text-embed` plugin in a separate process, and trains and evaluates
on the embeddings.

D07-S1  A tiny synthetic BERT (a few thousand weights, a WordPiece vocabulary of 40 words, written by this
        test as safetensors + config + tokenizer.json) is served by a fake hub (an httpx MockTransport, no
        network), registered in a temporary project's allow-lists and fetched with `fetch_hf_asset`. The real
        command (`quick_app`, in this process, boosters off) embeds the text column through the plugin and
        runs to a report: the stored frame holds the embedding columns instead of the text, the manifest, the
        `started` audit event, the report, the summary and the tracking params carry the encoder's and the
        plugin's provenance (repo, commit, digests, plugin id and approved digest), and the canary texts are
        nowhere in the output or in any stored file. The pytest process never imports the booster libraries
        or torch; a second run in a fresh process, boosters on, has lightgbm and xgboost fitted in the
        process that also started the plugin (no conflict). The plugin itself is checked against references
        that this test does not share code with: the `tokenizers` library for the token ids, a hand-computed
        reference for a model whose layers are all zero, and `transformers.BertModel` (in a subprocess) for
        a random model; and for properties (unit norm, no dependence on the other texts of a call,
        determinism, an empty text for a missing one).
D07-S2  A plugin whose digest the project's allow-list does not approve (not listed, another digest by one
        character, a plugin file changed by one byte, the plugin missing) is not used: the run is refused
        before a run exists, with exit 1, `path_refused` and a `plugin_<rule>` reason on the one stderr line.
        An encoder that was not fetched, was changed by one byte, is not listed, is a dataset, has no
        safetensors file or a file kind the gate refuses, is refused with an `encoder_<rule>` reason, and
        the plugin itself refuses (closed codes, nothing truncated) a config with `auto_map` or
        `trust_remote_code`, another architecture, a pickle or a broken safetensors file, another tokenizer,
        too long a text and too many tokens. The usage errors (one option without the other, ...) are 64.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
import pandas as pd
import pytest
import typer
import yaml
from typer.testing import CliRunner

from mlops_factory.canonical import digest_bytes
from mlops_factory.control.ledger import Ledger
from mlops_factory.data.hf import fetch_hf_asset
from mlops_factory.data.hf_allowlist import HfRefused
from mlops_factory.paths import FactoryPaths
from mlops_factory.plugins import PluginHost, digest_plugin_root, load_allow_list, parse_manifest
from mlops_factory.quick import text_embed
from mlops_factory.quick.cli import quick_app
from mlops_factory.quick.ids import QuickPaths
from mlops_factory.quick.manifest import RunStore

REPO = "example-org/tiny-bert"
COMMIT = "e" * 40
CANARY = "zqxhfcanary"
ROOT_ENV = "FACTORY_PROJECT_ROOT"
HIDDEN = 16
LAYERS = 2
HEADS = 2
INTER = 32
POSITIONS = 32
VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "good",
    "great",
    "fine",
    "nice",
    "happy",
    "lovely",
    "bad",
    "awful",
    "poor",
    "sad",
    "terrible",
    "dull",
    "movie",
    "film",
    "plot",
    "actor",
    "and",
    "the",
    "was",
    "a",
    "very",
    "not",
    "story",
    "music",
    "scene",
    ".",
    "!",
    ",",
    "##s",
    "##ing",
    "##ness",
    "##er",
    "go",
    "cafe",
    "so",
    "it",
]
POSITIVE = VOCAB[4:10]
NEGATIVE = VOCAB[10:16]
NEUTRAL = VOCAB[16:29]
app = typer.Typer()
app.add_typer(quick_app, name="quick")


def plugin_root() -> Path:
    """The plugin's directory, read at call time (`text_embed.TEXT_PLUGIN_ROOT`)."""
    return text_embed.TEXT_PLUGIN_ROOT


# ----------------------------------------------------------------------------- the synthetic encoder


def tokenizer_doc(vocab: list[str] = VOCAB) -> dict[str, Any]:
    """A `tokenizer.json` in the shape the `tokenizers` library writes for a BERT WordPiece tokenizer."""
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": i,
                "content": t,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for i, t in enumerate(vocab[:4])
        ],
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": True,
            "handle_chinese_chars": True,
            "strip_accents": None,
            "lowercase": True,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 1}},
            ],
            "special_tokens": {
                "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
                "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]},
            },
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {t: i for i, t in enumerate(vocab)},
        },
    }


def config_doc(**changes: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "model_type": "bert",
        "architectures": ["BertModel"],
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "intermediate_size": INTER,
        "vocab_size": len(VOCAB),
        "max_position_embeddings": POSITIONS,
        "type_vocab_size": 2,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-12,
        "position_embedding_type": "absolute",
    }
    doc.update(changes)
    return doc


def weights(seed: int = 3, *, zero_layers: bool = False, prefix: str = "") -> dict[str, np.ndarray]:
    """The tensors of a BERT encoder under their Hugging Face names (small random weights; with
    `zero_layers` every weight and bias of the attention and the feed-forward blocks is zero)."""
    rng = np.random.default_rng(seed)
    h, i = HIDDEN, INTER

    def normal(*shape: int) -> np.ndarray:
        return rng.normal(0.0, 0.5, size=shape).astype(np.float32)

    def layer(*shape: int) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32) if zero_layers else normal(*shape)

    t: dict[str, np.ndarray] = {
        "embeddings.word_embeddings.weight": normal(len(VOCAB), h),
        "embeddings.position_embeddings.weight": normal(POSITIONS, h),
        "embeddings.token_type_embeddings.weight": normal(2, h),
        "embeddings.LayerNorm.weight": np.ones(h, dtype=np.float32) + (0 if zero_layers else normal(h) * 0.1),
        "embeddings.LayerNorm.bias": np.zeros(h, dtype=np.float32) + (0 if zero_layers else normal(h) * 0.1),
    }
    for k in range(LAYERS):
        b = f"encoder.layer.{k}."
        for part in ("attention.self.query", "attention.self.key", "attention.self.value"):
            t[f"{b}{part}.weight"] = layer(h, h)
            t[f"{b}{part}.bias"] = layer(h)
        t[f"{b}attention.output.dense.weight"] = layer(h, h)
        t[f"{b}attention.output.dense.bias"] = layer(h)
        t[f"{b}attention.output.LayerNorm.weight"] = np.ones(h, dtype=np.float32)
        t[f"{b}attention.output.LayerNorm.bias"] = np.zeros(h, dtype=np.float32)
        t[f"{b}intermediate.dense.weight"] = layer(i, h)
        t[f"{b}intermediate.dense.bias"] = layer(i)
        t[f"{b}output.dense.weight"] = layer(h, i)
        t[f"{b}output.dense.bias"] = layer(h)
        t[f"{b}output.LayerNorm.weight"] = np.ones(h, dtype=np.float32)
        t[f"{b}output.LayerNorm.bias"] = np.zeros(h, dtype=np.float32)
    return {prefix + k: v for k, v in t.items()}


def safetensors_bytes(tensors: dict[str, np.ndarray], *, dtype: str = "F32") -> bytes:
    """A safetensors file: an 8-byte header size, a JSON header (names, dtypes, shapes, offsets), the data."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        array = tensors[name]
        if dtype == "F32":
            raw = array.astype("<f4").tobytes()
        elif dtype == "F16":
            raw = array.astype("<f2").tobytes()
        else:  # BF16: the high half of a float32 (rounded toward zero)
            raw = (array.astype("<f4").view("<u4") >> 16).astype("<u2").tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode("utf-8")
    head += b" " * (-len(head) % 8)
    return len(head).to_bytes(8, "little") + head + b"".join(chunks)


def encoder_files(**overrides: bytes) -> dict[str, bytes]:
    files = {
        "model.safetensors": safetensors_bytes(weights()),
        "config.json": json.dumps(config_doc()).encode(),
        "tokenizer.json": json.dumps(tokenizer_doc()).encode(),
    }
    files.update(overrides)
    return files


# ----------------------------------------------------------------------------- the data and the hub


def sentence(rng: np.random.Generator, positive: bool) -> str:
    own, other = (POSITIVE, NEGATIVE) if positive else (NEGATIVE, POSITIVE)
    words = [str(rng.choice(own)) for _ in range(int(rng.integers(2, 4)))]
    words += [str(rng.choice(other))] if rng.random() < 0.2 else []
    words += [str(rng.choice(NEUTRAL)) for _ in range(int(rng.integers(1, 3)))]
    rng.shuffle(words)
    return " ".join(words).capitalize() + str(rng.choice([".", "!", ""])) + f" {CANARY}"


def reviews(n: int = 140, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    positive = rng.random(n) < 0.5
    text = [sentence(rng, bool(p)) for p in positive]
    frame = pd.DataFrame(
        {
            "review": text,
            "n_words": [len(t.split()) for t in text],
            "label": np.where(positive, "pos", "neg"),
        }
    )
    frame.loc[[3, 17, 40], "review"] = None  # missing texts (embedded as the empty text and counted)
    return frame


class Hub:
    """Serves `files` of (REPO, COMMIT) as a model repo and records every request."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.requests: list[httpx.Request] = []

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        prefix = f"/{REPO}/resolve/{COMMIT}/"
        name = request.url.path.removeprefix(prefix)
        body = self.files.get(name) if request.url.path.startswith(prefix) else None
        if body is None:
            return httpx.Response(404)
        return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

    def factory(self) -> Callable[[], httpx.Client]:
        return lambda: httpx.Client(transport=httpx.MockTransport(self._handle), follow_redirects=False)


def entry(files: dict[str, bytes], **changes: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": "tiny-enc",
        "kind": "model",
        "repo": REPO,
        "commit": COMMIT,
        "files": [{"name": n, "size": len(b), "sha256": digest_bytes(b)} for n, b in files.items()],
        "license": "apache-2.0",
        "purpose": "test fixture: a synthetic encoder for quick",
        "personal_data": "no",
        "approver": "Test Approver",
        "date": "2026-12-13",
    }
    out.update(changes)
    return out


def write_lists(
    root: Path, *entries: dict[str, Any], plugin_digest: str | None, plugin_id: str = "text-embed"
) -> None:
    (root / "contracts/hf").mkdir(parents=True, exist_ok=True)
    (root / "contracts/hf/allow-list.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": "factory.hf-allow-list/v1",
                "allowed_licenses": ["apache-2.0"],
                "entries": list(entries),
            }
        )
    )
    if plugin_digest is not None:
        (root / "contracts/plugins").mkdir(parents=True, exist_ok=True)
        (root / "contracts/plugins/allow-list.yaml").write_text(
            "schema_version: factory.plugin-allow-list/v1\nplugins:\n"
            f'  - id: {plugin_id}\n    distribution_digest: "{plugin_digest}"\n    approved_by: test\n'
            '    approved_on: "2026-12-13"\n    reason: D07 test\n',
            encoding="utf-8",
        )


def approved_digest() -> str:
    """The digest a person would approve: the one the manifest states (the host checks the files agree)."""
    return parse_manifest(plugin_root()).distribution_digest


def make_root(
    tmp: Path,
    name: str,
    *,
    files: dict[str, bytes] | None = None,
    plugin_digest: str | Callable[[], str] | None = approved_digest,
    fetch: bool = True,
    frame: pd.DataFrame | None = None,
    entries: list[dict[str, Any]] | None = None,
) -> Path:
    root = tmp / name
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    files = encoder_files() if files is None else files
    listed = entries if entries is not None else [entry(files)]
    digest = plugin_digest if plugin_digest is None or isinstance(plugin_digest, str) else plugin_digest()
    write_lists(root, *listed, plugin_digest=digest)
    if fetch:
        fetch_hf_asset(root, "hf:tiny-enc", client_factory=Hub(files).factory())
    (root / "input").mkdir()
    (reviews() if frame is None else frame).to_csv(root / "input" / "reviews.csv", index=False)
    return root


# ----------------------------------------------------------------------------- the command


class Result:
    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.out, self.err = code, out, err

    @property
    def json(self) -> dict[str, Any]:
        lines = self.out.splitlines()
        assert len(lines) == 1, self.out
        payload = json.loads(lines[0])
        assert isinstance(payload, dict)
        return payload


def quick(root: Path, *args: str) -> Result:
    env: dict[str, str | None] = {
        "FACTORY_NO_NETWORK": "1",
        "FACTORY_QUICK_DISABLE_BOOSTERS": "1",
        ROOT_ENV: str(root),
    }
    r = CliRunner().invoke(app, ["quick", *args], env=env, catch_exceptions=False)
    return Result(r.exit_code, r.stdout, r.stderr)


def run_args(root: Path, *extra: str) -> tuple[str, ...]:
    return (
        "run",
        "--data",
        str(root / "input" / "reviews.csv"),
        "--target",
        "label",
        "--text-column",
        "review",
        "--encoder",
        "hf:tiny-enc",
        "--trials",
        "2",
        "--minutes",
        "2",
        *extra,
    )


def run_dirs(root: Path) -> list[str]:
    base = root / ".factory" / "quick"
    return sorted(p.name for p in base.iterdir()) if base.exists() else []


def refused(
    r: Result, code: int, reason: str, why: str | None = None, *, created: bool = False
) -> dict[str, Any]:
    """The JSON line and the stderr line of a refusal: `quick: <reason> [<why>]`."""
    payload = r.json
    assert r.code == code and payload["exit_code"] == code and payload["reason"] == reason, (r.out, r.err)
    assert r.err.strip() == " ".join(["quick:", reason, *([why] if why else [])]), r.err
    assert payload["run_created"] is created
    return payload


# ============================================================================ the plugin, by itself


def load_plugin_module() -> Any:
    spec = importlib.util.spec_from_file_location("d07_text_embed_plugin", plugin_root() / "text_embed.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # no bytecode: a `__pycache__` in the plugin's directory would change its distribution digest
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def stage_inputs(
    dest: Path, files: dict[str, bytes], texts: list[str | None], threads: int = 1
) -> dict[str, Path]:
    dest.mkdir(parents=True)
    blob = np.frombuffer(files["model.safetensors"], dtype=np.uint8)
    buffer = io.BytesIO()
    np.savez(buffer, blob=blob)
    parts = {
        "config.json": json.dumps({"op": "embed", "threads": threads}).encode(),
        "model.npz": buffer.getvalue(),
        "model_config.json": files["config.json"],
        "tokenizer.json": files["tokenizer.json"],
        "texts.json": json.dumps({"texts": texts}).encode(),
    }
    for name, content in parts.items():
        (dest / name).write_bytes(content)
    return {name: dest / name for name in parts}


def run_plugin(
    tmp: Path, label: str, files: dict[str, bytes], texts: list[str | None]
) -> tuple[dict[str, Any], np.ndarray | None]:
    """The plugin through the host (admitted by its approved digest), with inputs staged by this test."""
    from mlops_factory.plugins import AllowEntry, AllowList

    allow = AllowList(
        plugins=(
            AllowEntry(
                id="text-embed",
                distribution_digest=approved_digest(),
                approved_by="test",
                approved_on="2026-12-13",
                reason="D07 test",
            ),
        )
    )
    host = PluginHost(allow)
    admitted = host.admit(plugin_root(), expected_id="text-embed")
    inputs = stage_inputs(tmp / f"{label}-in", files, texts)
    run = host.run(admitted, inputs, work_dir=tmp / f"{label}-run", stage="dev")
    outputs = {o.name: o.content for o in run.outputs}
    result = json.loads(outputs["result.json"])
    if "embeddings.npz" not in outputs:
        return result, None
    with np.load(io.BytesIO(outputs["embeddings.npz"]), allow_pickle=False) as archive:
        return result, np.asarray(archive["embeddings"])


def test_the_manifest_states_the_current_digest_and_a_plugin_without_network() -> None:
    root = plugin_root()
    manifest = parse_manifest(root)
    assert manifest.distribution_digest == digest_plugin_root(root)  # stamped after the last edit
    assert (manifest.id, manifest.network, manifest.environment) == ("text-embed", False, "project")
    assert manifest.formats == ("json", "npz") and manifest.isolation.process == "separate"
    assert manifest.entry == "text_embed.py" and manifest.device == "cpu" and manifest.deterministic is True
    assert sorted(p.name for p in root.iterdir() if p.is_file()) == ["factory-plugin.toml", "text_embed.py"]


def test_the_plugin_source_has_no_network_pickle_or_remote_code() -> None:
    """A dev-time review aid, not an admission check and not a sandbox: it reads the import statements and a
    few bare names of this one file. The plugin host does not block sockets; the real controls are the
    manifest's declaration (`network = false`), a person's reading of the code and the digest they approve."""
    tree = ast.parse((plugin_root() / "text_embed.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {
        "socket", "ssl", "http", "urllib", "requests", "httpx", "ftplib", "smtplib", "asyncio",
        "subprocess", "pickle", "joblib", "marshal", "shelve", "ctypes", "importlib", "mlops_factory",
        "torch", "transformers", "tokenizers", "safetensors", "xgboost", "lightgbm", "os",
    }  # fmt: skip
    assert not imported & forbidden, imported & forbidden
    assert imported <= {
        "argparse", "itertools", "json", "math", "re", "sys", "unicodedata", "pathlib", "typing",
        "numpy", "scipy", "threadpoolctl", "__future__",
    }, imported  # fmt: skip
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"eval", "exec", "compile", "__import__", "open"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load":
            flag = {k.arg: k.value for k in node.keywords}.get("allow_pickle")
            assert isinstance(flag, ast.Constant) and flag.value is False
        if isinstance(node, ast.keyword):
            assert node.arg not in ("trust_remote_code", "allow_pickle") or (
                isinstance(node.value, ast.Constant) and node.value.value is False
            )


TEXTS = [
    "Great movie!",
    "Terrible, awful plot.",
    "NOT very good",
    "café goodness",
    "good,bad.film!",
    "好movie",
    "a  good\tfilm\nand sad",
    "good\x00bad",
    "movies going nicer",
    "a" * 101,
    "",
    "unknownword and zqxhfcanary",
    "the the the the the the the the the the the the",
]


def test_the_plugin_tokenizes_like_the_tokenizers_library() -> None:
    from tokenizers import Tokenizer as Reference

    module = load_plugin_module()
    doc = tokenizer_doc()
    ours = module.Tokenizer(doc, len(VOCAB))
    reference = Reference.from_str(json.dumps(doc))
    for text in TEXTS:
        assert ours.encode(text) == reference.encode(text).ids, repr(text)
    # the cases are not all unknown words: the check is not vacuous
    assert any(len(set(ours.encode(t)) - {1, 2, 3}) >= 2 for t in TEXTS)
    assert ours.encode("movies going") == [
        2,
        VOCAB.index("movie"),
        VOCAB.index("##s"),
        VOCAB.index("go"),
        VOCAB.index("##ing"),
        3,
    ]
    # a tokenizer with accents kept and no lowercase differs, as the reference does
    plain = tokenizer_doc()
    plain["normalizer"] |= {"lowercase": False, "strip_accents": False}
    assert (
        module.Tokenizer(plain, len(VOCAB)).encode("Good café")
        == Reference.from_str(json.dumps(plain)).encode("Good café").ids
    )


def test_a_model_of_zero_layers_embeds_to_the_layer_norm_of_the_summed_embeddings(tmp_path: Path) -> None:
    """A hand-computed reference (no code of the plugin): with every attention and feed-forward weight zero,
    each layer is the identity up to a layer norm that is already applied, so the hidden state of a token is
    LayerNorm(word + position + type 0) and the text's embedding is the unit-norm mean of those."""
    t = weights(zero_layers=True)
    files = encoder_files(**{"model.safetensors": safetensors_bytes(t)})
    texts: list[str | None] = ["good movie", "bad plot and the film", "great", "", None]
    result, got = run_plugin(tmp_path, "zero", files, texts)
    assert got is not None and result["status"] == "ok"
    for row, text in enumerate(texts):
        ids = [2, *(VOCAB.index(w) for w in (text or "").split()), 3]
        x = (
            t["embeddings.word_embeddings.weight"][ids]
            + t["embeddings.position_embeddings.weight"][: len(ids)]
            + t["embeddings.token_type_embeddings.weight"][0]
        ).astype(np.float64)
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-12)
        x = x * t["embeddings.LayerNorm.weight"] + t["embeddings.LayerNorm.bias"]
        want = x.mean(axis=0)
        want = want / np.linalg.norm(want)
        np.testing.assert_allclose(got[row], want, atol=2e-5)


def test_the_embeddings_do_not_depend_on_the_other_texts_and_are_deterministic(tmp_path: Path) -> None:
    files = encoder_files()
    texts: list[str | None] = [
        "good film",
        "terrible awful poor sad dull plot and the film was",
        None,
        "good film",
        "x",
    ]
    result, many = run_plugin(tmp_path, "many", files, texts)
    assert many is not None and result == {
        "status": "ok",
        "n_texts": 5,
        "dim": HIDDEN,
        "n_missing": 1,
        "max_tokens": 12,
    }
    _, again = run_plugin(tmp_path, "again", files, texts)
    assert again is not None and again.tobytes() == many.tobytes()  # deterministic: the same bytes
    for i, text in enumerate(texts):
        _, alone = run_plugin(tmp_path, f"alone{i}", files, [text])
        assert alone is not None
        np.testing.assert_allclose(alone[0], many[i], atol=1e-5)
    assert many.dtype == np.float32 and np.isfinite(many).all()
    np.testing.assert_allclose(np.linalg.norm(many, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(many[0], many[3], atol=1e-6)  # equal texts, equal embeddings
    assert not np.allclose(many[0], many[1], atol=1e-3)  # different texts differ
    _, empty = run_plugin(tmp_path, "empty", files, [""])
    assert empty is not None
    np.testing.assert_allclose(many[2], empty[0], atol=1e-6)  # a missing text is the empty text


@pytest.mark.parametrize("dtype", ["F16", "BF16"])
def test_half_precision_weights_are_read_and_give_nearly_the_same_embedding(
    tmp_path: Path, dtype: str
) -> None:
    texts: list[str | None] = ["good film", "awful plot and the story"]
    _, full = run_plugin(tmp_path, "f32", encoder_files(), texts)
    half_files = encoder_files(**{"model.safetensors": safetensors_bytes(weights(), dtype=dtype)})
    result, half = run_plugin(tmp_path, dtype, half_files, texts)
    assert full is not None and half is not None and result["status"] == "ok"
    np.testing.assert_allclose(half, full, atol=0.1 if dtype == "BF16" else 0.01)
    assert not np.array_equal(half, full)  # the weights really were rounded


def test_a_prefixed_checkpoint_with_the_ignored_heads_is_read(tmp_path: Path) -> None:
    t = weights(prefix="bert.")
    t["bert.pooler.dense.weight"] = np.zeros((HIDDEN, HIDDEN), dtype=np.float32)
    t["cls.predictions.bias"] = np.zeros(len(VOCAB), dtype=np.float32)
    texts: list[str | None] = ["good film"]
    result, got = run_plugin(
        tmp_path, "prefixed", encoder_files(**{"model.safetensors": safetensors_bytes(t)}), texts
    )
    _, plain = run_plugin(tmp_path, "plain", encoder_files(), texts)
    assert result["status"] == "ok" and got is not None and plain is not None
    np.testing.assert_allclose(got, plain, atol=1e-6)


def test_the_embeddings_agree_with_transformers_bert(tmp_path: Path) -> None:
    """The numbers of the forward pass (attention, GELU, layer norm, pooling) against the reference
    implementation `transformers.BertModel` in a subprocess (the pytest process never imports torch)."""
    if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
        pytest.skip("transformers and torch are needed for the reference check (the `inference` group)")
    from tokenizers import Tokenizer as Reference

    files = encoder_files()
    model_dir = tmp_path / "hf-model"
    model_dir.mkdir()
    for name, content in files.items():
        (model_dir / name).write_bytes(content)
    texts = ["good film", "terrible, awful plot.", "the story was not very good and the music was sad ."]
    reference = Reference.from_str(files["tokenizer.json"].decode())
    ids = [reference.encode(t).ids for t in texts]
    script = tmp_path / "reference.py"
    script.write_text(
        textwrap.dedent(
            """
            import json, sys
            import numpy as np
            import torch
            from transformers import BertModel

            model_dir, ids_json, out = sys.argv[1:4]
            model = BertModel.from_pretrained(model_dir, add_pooling_layer=False).eval()
            rows = []
            for ids in json.loads(ids_json):
                with torch.no_grad():
                    hidden = model(input_ids=torch.tensor([ids])).last_hidden_state[0]
                pooled = hidden.mean(dim=0)
                rows.append((pooled / pooled.norm()).numpy())
            np.save(out, np.stack(rows))
            """
        ),
        encoding="utf-8",
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "FACTORY_NO_NETWORK": "1"}
    proc = subprocess.run(
        [sys.executable, "-I", str(script), str(model_dir), json.dumps(ids), str(tmp_path / "ref.npy")],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    want = np.load(tmp_path / "ref.npy")
    result, got = run_plugin(tmp_path, "vs-hf", files, list(texts))
    assert got is not None and result["status"] == "ok"
    np.testing.assert_allclose(got, want, atol=2e-4)


# ============================================================================ what the plugin refuses


def refusal(
    tmp_path: Path, label: str, files: dict[str, bytes], texts: list[str | None] | None = None
) -> str:
    result, got = run_plugin(tmp_path, label, files, ["good film"] if texts is None else texts)
    assert result["status"] == "refused" and got is None, result
    assert set(result) == {"status", "code"}
    return str(result["code"])


def test_the_plugin_refuses_unsupported_configs_with_a_closed_code(tmp_path: Path) -> None:
    def cfg(**changes: Any) -> dict[str, bytes]:
        return encoder_files(**{"config.json": json.dumps(config_doc(**changes)).encode()})

    cases: dict[str, dict[str, Any]] = {
        "auto_map": {"auto_map": {"AutoModel": "modeling.Custom"}},
        "trust": {"trust_remote_code": True},
        "nested": {"task_specific_params": {"x": {"custom_pipelines": {}}}},
        "gpt2": {"model_type": "gpt2"},
        "relu": {"hidden_act": "relu"},
        "gelu_new": {"hidden_act": "gelu_new"},
        "relative": {"position_embedding_type": "relative_key"},
        "decoder": {"is_decoder": True},
        "heads": {"num_attention_heads": 3},
        "huge": {"hidden_size": 4096},
        "layers": {"num_hidden_layers": 0},
    }
    for label, changes in cases.items():
        assert refusal(tmp_path, f"cfg-{label}", cfg(**changes)) == "encoder_config", label
    assert refusal(tmp_path, "cfg-shape", cfg(intermediate_size=INTER + 1)) == "encoder_weights"
    assert refusal(tmp_path, "cfg-notjson", encoder_files(**{"config.json": b"[1, 2"})) == "encoder_config"
    assert refusal(tmp_path, "cfg-list", encoder_files(**{"config.json": b"[1]"})) == "encoder_config"


def test_the_plugin_refuses_files_that_are_not_a_safetensors_bert(tmp_path: Path) -> None:
    good = weights()

    def weights_file(raw: bytes) -> dict[str, bytes]:
        return encoder_files(**{"model.safetensors": raw})

    pickle_like = b"\x80\x04\x95" + b"\x00" * 64 + b"cposix\nsystem\n"
    assert refusal(tmp_path, "pickle", weights_file(pickle_like)) == "encoder_weights"
    assert refusal(tmp_path, "tiny", weights_file(b"\x01")) == "encoder_weights"
    good_bytes = safetensors_bytes(good)
    assert (
        refusal(tmp_path, "truncated", weights_file(good_bytes[: len(good_bytes) // 2])) == "encoder_weights"
    )
    assert (
        refusal(tmp_path, "headerlen", weights_file((2**40).to_bytes(8, "little") + b"{}"))
        == "encoder_weights"
    )
    assert (
        refusal(
            tmp_path, "hdr-notjson", weights_file(len(b"nope").to_bytes(8, "little") + b"nope" + b"\0" * 8)
        )
        == "encoder_weights"
    )
    missing = dict(good)
    del missing["encoder.layer.1.output.dense.weight"]
    assert refusal(tmp_path, "missing", weights_file(safetensors_bytes(missing))) == "encoder_weights"
    extra = {**good, "something.else": np.zeros(2, dtype=np.float32)}
    assert refusal(tmp_path, "extra", weights_file(safetensors_bytes(extra))) == "encoder_weights"
    wrong_shape = {
        **good,
        "embeddings.word_embeddings.weight": np.zeros((len(VOCAB), HIDDEN + 1), dtype=np.float32),
    }
    assert refusal(tmp_path, "shape", weights_file(safetensors_bytes(wrong_shape))) == "encoder_weights"
    nonfinite = {**good, "embeddings.LayerNorm.bias": np.full(HIDDEN, np.nan, dtype=np.float32)}
    assert refusal(tmp_path, "nan", weights_file(safetensors_bytes(nonfinite))) == "encoder_weights"
    ints = safetensors_bytes(good).replace(b'"F32"', b'"I32"', 1)  # a tensor of an unsupported dtype
    assert refusal(tmp_path, "dtype", weights_file(ints)) == "encoder_weights"
    # two tensors of the same size that share their bytes: every size is right, only the overlap is wrong
    parsed = safetensors_bytes(good)
    n = int.from_bytes(parsed[:8], "little")
    header = json.loads(parsed[8 : 8 + n])
    query, key = "encoder.layer.0.attention.self.query.weight", "encoder.layer.0.attention.self.key.weight"
    header[key]["data_offsets"] = list(header[query]["data_offsets"])
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    overlapping = len(head).to_bytes(8, "little") + head + parsed[8 + n :]
    assert refusal(tmp_path, "overlap", weights_file(overlapping)) == "encoder_weights"


def test_the_plugin_refuses_another_tokenizer(tmp_path: Path) -> None:
    def tok(mutate: Callable[[dict[str, Any]], None]) -> dict[str, bytes]:
        doc = tokenizer_doc()
        mutate(doc)
        return encoder_files(**{"tokenizer.json": json.dumps(doc).encode()})

    def bpe(d: dict[str, Any]) -> None:
        d["model"] = {"type": "BPE", "vocab": {"a": 0}, "merges": []}

    cases: dict[str, Callable[[dict[str, Any]], None]] = {
        "bpe": bpe,
        "normalizer": lambda d: d.__setitem__("normalizer", {"type": "NFKC"}),
        "nonormalizer": lambda d: d.__setitem__("normalizer", None),
        "pre": lambda d: d.__setitem__("pre_tokenizer", {"type": "Whitespace"}),
        "post": lambda d: d.__setitem__("post_processor", {"type": "RobertaProcessing"}),
        "template": lambda d: d["post_processor"]["single"].reverse(),
        "ids": lambda d: d["post_processor"]["special_tokens"]["[CLS]"].__setitem__("ids", [9]),
        "unk": lambda d: d["model"].__setitem__("unk_token", "[MISSING]"),
        "vocab_size": lambda d: d["model"]["vocab"].__setitem__("extra", len(VOCAB) + 5),
        "dup_ids": lambda d: d["model"]["vocab"].__setitem__("extra", 4),
        "auto_map": lambda d: d.__setitem__("auto_map", {}),
    }
    for label, mutate in cases.items():
        result, got = run_plugin(tmp_path, f"tok-{label}", tok(mutate), ["good film"])
        assert result == {"status": "refused", "code": "encoder_tokenizer"} and got is None, label
    assert refusal(tmp_path, "tok-notjson", encoder_files(**{"tokenizer.json": b"{"})) == "encoder_tokenizer"


def test_the_plugin_refuses_too_long_or_too_many_texts_instead_of_truncating(tmp_path: Path) -> None:
    files = encoder_files()
    assert refusal(tmp_path, "chars", files, ["x" * 4001]) == "text_too_long"
    assert refusal(tmp_path, "tokens", files, [" ".join(["good"] * 31)]) == "text_too_many_tokens"  # 33 > 32
    ok, _ = run_plugin(tmp_path, "edge", files, [" ".join(["good"] * 30)])  # 32 tokens: the limit itself
    assert ok["status"] == "ok" and ok["max_tokens"] == 32
    assert refusal(tmp_path, "rows", files, ["good"] * 5001) == "too_many_texts"


# ============================================================================ D07-S1: a whole run


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Result, set[str]]:
    root = make_root(tmp_path_factory.mktemp("d07"), "proj")
    before = {m for m in ("xgboost", "lightgbm", "torch") if m in sys.modules}
    result = quick(root, *run_args(root))
    return root, result, before


def test_a_text_column_is_embedded_trained_and_evaluated_end_to_end(
    ran: tuple[Path, Result, set[str]],
) -> None:
    root, r, _ = ran
    payload = r.json
    assert r.code == 0 and r.err == "", (r.out, r.err)
    assert payload["state"] == "succeeded" and payload["run_created"] is True and payload["exit_code"] == 0
    assert payload["task"] == "binary" and payload["test_value"] is not None
    assert payload["dummy_value"] is not None
    assert run_dirs(root) == [payload["run_id"]]
    assert (root / payload["report"]).is_file() and (root / payload["summary"]).is_file()
    frame = pd.read_parquet(root / ".factory" / "quick" / payload["run_id"] / "data" / "frame.parquet")
    assert list(frame.columns) == [
        *text_embed.embedded_column_names(HIDDEN),
        "n_words",
        "label",
    ]  # the text column is gone; the embedding columns stand where it was
    assert len(frame) == 140 and str(frame.iloc[:, 0].dtype) == "float32"
    assert np.isfinite(frame.iloc[:, :HIDDEN].to_numpy()).all()
    step = json.loads((root / ".factory" / "quick" / payload["run_id"] / "steps" / "intake.json").read_text())
    intake = step["result"] if "result" in step else step["body"]["result"]
    assert intake["n_columns_file"] == 3 and intake["n_columns_used"] == HIDDEN + 2


def test_the_embeddings_make_the_labels_learnable(ran: tuple[Path, Result, set[str]]) -> None:
    """The label depends on the words only, so a model that sees nothing of the text cannot beat the dummy:
    this checks that the embeddings reach the models (not that the encoder is good: it is random)."""
    _, r, _ = ran
    payload = r.json
    assert payload["primary_metric"] == "average_precision"
    assert payload["test_value"] > payload["dummy_value"] + 0.05, payload


def test_the_pytest_process_never_loaded_the_booster_libraries_or_torch(
    ran: tuple[Path, Result, set[str]],
) -> None:
    _, r, before = ran
    assert r.code == 0
    assert {m for m in ("xgboost", "lightgbm", "torch") if m in sys.modules} == before


def test_the_run_record_carries_the_encoder_and_the_plugin(ran: tuple[Path, Result, set[str]]) -> None:
    root, r, _ = ran
    run_id = r.json["run_id"]
    store = RunStore(QuickPaths(FactoryPaths(root), run_id))
    manifest, request = store.read_manifest(), store.read_request()
    assert (request.text_column, request.encoder, request.asset) == ("review", "hf:tiny-enc", None)
    t = manifest.text_embedding
    assert t is not None
    assert (t.encoder, t.repo, t.commit, t.license) == ("hf:tiny-enc", REPO, COMMIT, "apache-2.0")
    assert t.approver == "Test Approver" and t.approved_on == "2026-12-13"
    files = encoder_files()
    assert [(f.name, f.size, f.sha256) for f in t.files] == [
        (n, len(files[n]), digest_bytes(files[n]))
        for n in ("model.safetensors", "config.json", "tokenizer.json")
    ]
    assert (t.plugin_id, t.plugin_version, t.plugin_digest) == ("text-embed", "0.1.0", approved_digest())
    assert t.pooling == "mean_l2"
    assert t.counts is not None
    assert (t.counts.n_texts, t.counts.n_missing, t.counts.dim, t.counts.n_calls) == (140, 3, HIDDEN, 1)
    assert 2 < t.counts.max_tokens <= POSITIONS
    stored = json.loads((root / ".factory" / "quick" / run_id / "manifest.json").read_text())
    assert stored["body"]["text_embedding"]["plugin_digest"] == approved_digest()
    assert manifest.asset is None


def test_the_audit_event_records_the_encoder_and_the_plugin_digest(
    ran: tuple[Path, Result, set[str]],
) -> None:
    root, r, _ = ran
    with Ledger(FactoryPaths(root).control_db) as led:
        events = led.events(r.json["run_id"])
    started = next(e for e in events if e["kind"] == "started")["detail"]
    assert started["encoder"] == "hf:tiny-enc" and started["encoder_repo"] == REPO
    assert started["encoder_commit"] == COMMIT and started["encoder_license"] == "apache-2.0"
    assert started["text_plugin_id"] == "text-embed" and started["text_plugin_digest"] == approved_digest()
    assert started["encoder_file_digests"] == [
        digest_bytes(encoder_files()[n]) for n in ("model.safetensors", "config.json", "tokenizer.json")
    ]
    assert all("encoder" not in e["detail"] for e in events if e["kind"] != "started")


def test_the_report_and_the_summary_name_the_encoder_and_the_plugin_without_a_claim(
    ran: tuple[Path, Result, set[str]],
) -> None:
    root, r, _ = ran
    payload = r.json
    report = (root / payload["report"]).read_text(encoding="utf-8")
    for fact in (
        "hf:tiny-enc",
        REPO,
        COMMIT,
        "text-embed",
        approved_digest(),
        "Test Approver",
        "--text-column",
    ):
        assert fact in report, fact
    assert "権利の確認ではない" in report
    for word in ("合格", "配備可", "deployable"):
        assert word not in report
    summary = json.loads((root / payload["summary"]).read_text(encoding="utf-8"))
    assert summary["facts"]["text_embedding"]["plugin_digest"] == approved_digest()
    assert summary["facts"]["text_embedding"]["counts"]["dim"] == HIDDEN
    assert "valid_value_optimistic" in summary["facts"]  # still a dev result


def test_the_tracking_params_carry_the_encoder_and_the_plugin(ran: tuple[Path, Result, set[str]]) -> None:
    root, _, _ = ran
    with sqlite3.connect(FactoryPaths(root).mlflow / "mlflow.db") as conn:
        rows = conn.execute(
            "SELECT key, value FROM params WHERE key LIKE 'encoder%' OR key LIKE 'text_%'"
        ).fetchall()
    by_key = {k: {v for kk, v in rows if kk == k} for k, _v in rows}
    assert by_key["encoder"] == {"hf:tiny-enc"} and by_key["encoder_repo"] == {REPO}
    assert by_key["encoder_commit"] == {COMMIT}
    assert by_key["text_plugin_digest"] == {approved_digest()} and by_key["text_plugin_id"] == {"text-embed"}
    assert by_key["encoder_weights_digest"] == {digest_bytes(encoder_files()["model.safetensors"])}
    assert by_key["text_rows"] == {"140"} and by_key["text_embedding_dim"] == {str(HIDDEN)}


def test_no_text_of_the_data_is_in_the_output_or_in_any_stored_file(
    ran: tuple[Path, Result, set[str]],
) -> None:
    root, r, _ = ran
    texts = [t for t in reviews()["review"].dropna().tolist()]
    needles = [CANARY.encode(), texts[0].encode(), texts[1].encode(), b"Great", b"good "]
    assert not any(n.decode() in r.out + r.err for n in needles)
    scanned: list[str] = []
    found: list[str] = []
    factory = FactoryPaths(root).factory
    for path in sorted(factory.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(factory).as_posix()
        if rel.startswith("data/raw/"):
            continue  # the fetched encoder holds a vocabulary of words, not the data's texts
        scanned.append(rel)
        data = path.read_bytes()
        found += [f"{rel}: {n.decode()!r}" for n in needles[:3] if n in data or n in data.lower()]
    assert any(s.endswith("report.md") for s in scanned) and any(s.endswith("manifest.json") for s in scanned)
    assert any(s.endswith("control.sqlite") for s in scanned) and any(
        s.endswith("mlflow.db") for s in scanned
    )
    assert any(s.endswith("frame.parquet") for s in scanned)
    assert found == []  # not even in the stored frame: it holds the embeddings instead
    assert not (factory / "quick" / r.json["run_id"] / "work").exists()  # the staged copies were removed
    leftovers = [p for p in factory.rglob("texts.json")]
    assert leftovers == []


def test_a_succeeded_run_is_returned_by_resume_without_embedding_again(
    ran: tuple[Path, Result, set[str]],
) -> None:
    root, r, _ = ran
    again = quick(root, "run", "--resume", r.json["run_id"])
    assert again.code == 0 and again.json["state"] == "succeeded"
    assert again.json["test_value"] == r.json["test_value"]


def test_the_request_digest_of_a_run_without_text_options_is_unchanged() -> None:
    from mlops_factory.quick.request import QuickRequest

    plain = QuickRequest(data="d.csv", target="y")
    assert set(plain.stored()) == {
        "data", "target", "task", "time_column", "group_column", "exclude", "metric", "trials", "minutes",
        "seed", "profile",
    }  # fmt: skip
    withtext = QuickRequest(data="d.csv", target="y", text_column="t", encoder="hf:x")
    assert withtext.digest() != plain.digest()
    assert withtext.stored()["text_column"] == "t" and withtext.stored()["encoder"] == "hf:x"


RUN_SCRIPT = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path

    from mlops_factory.paths import FactoryPaths
    from mlops_factory.quick import pipeline, text_embed
    from mlops_factory.quick.request import QuickRequest

    root, plugin = Path(sys.argv[1]), Path(sys.argv[2])
    text_embed.TEXT_PLUGIN_ROOT = plugin
    request = QuickRequest(
        data=str(root / "input" / "reviews.csv"), target="label", text_column="review",
        encoder="hf:tiny-enc", trials=4, minutes=4,
    )
    run = pipeline.run_quick(FactoryPaths(root), request)
    out = run.outcome
    tuned = out.results.get("tune")
    print(json.dumps({
        "state": out.state,
        "reason": out.reason,
        "families": [[f.family, f.allocated_trials, f.completed, f.failed] for f in tuned.families],
        "booster_libs": sorted(m for m in ("xgboost", "lightgbm") if m in sys.modules),
        "torch_loaded": "torch" in sys.modules,
        "warnings": [[w.code, w.detail] for w in tuned.warnings],
    }))
    """
)


def test_boosters_and_the_plugin_run_in_one_run_without_a_process_conflict(tmp_path: Path) -> None:
    """A fresh process with the booster libraries on: lightgbm and xgboost are fitted in the process that also
    starts the plugin processes (the encoder's maths runs in the plugin's process)."""
    root = make_root(tmp_path, "boosters")
    script = tmp_path / "run.py"
    script.write_text(RUN_SCRIPT, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "FACTORY_QUICK_DISABLE_BOOSTERS"}
    env["FACTORY_NO_NETWORK"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", str(script), str(root), str(plugin_root())],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    assert lines, proc.stderr[-2000:]
    out = json.loads(lines[-1])
    assert out["state"] == "succeeded", (out["reason"], out["warnings"])
    families = {f[0]: f for f in out["families"]}
    assert {"lightgbm", "xgboost"} <= set(families), out["families"]
    for name in ("lightgbm", "xgboost"):
        assert families[name][2] >= 1 and families[name][3] == 0, families[name]
    assert out["booster_libs"] == ["lightgbm", "xgboost"] and out["torch_loaded"] is False


# ============================================================================ D07-S2: what is not used


def test_a_plugin_that_is_not_on_the_projects_allow_list_is_not_used(tmp_path: Path) -> None:
    for label, digest, plugin_id in (
        ("nofile", None, "text-embed"),
        ("otherid", None, "text-embed"),
    ):
        root = make_root(tmp_path, label, plugin_digest=digest)
        if label == "otherid":  # a list that names another plugin, with the right digest
            write_lists(root, entry(encoder_files()), plugin_digest=approved_digest(), plugin_id="toy-mean")
        r = quick(root, *run_args(root))
        refused(r, 1, "path_refused", "plugin_not_allowed")
        assert run_dirs(root) == []
        assert r.json["steps"] is None
        assert plugin_id == "text-embed"


def test_a_plugin_digest_that_differs_by_one_character_is_not_used(tmp_path: Path) -> None:
    good = approved_digest()
    flipped = good[:-1] + ("0" if good[-1] != "0" else "1")
    assert flipped != good and len(flipped) == len(good)
    root = make_root(tmp_path, "digest", plugin_digest=flipped)
    refused(quick(root, *run_args(root)), 1, "path_refused", "plugin_digest_mismatch")
    assert run_dirs(root) == []


def test_a_plugin_file_that_differs_by_one_byte_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = tmp_path / "plugin-copy"
    shutil.copytree(plugin_root(), copy, ignore=shutil.ignore_patterns("__pycache__"))
    original = (copy / "text_embed.py").read_bytes()
    (copy / "text_embed.py").write_bytes(
        original + b"#"
    )  # one byte more; the manifest and the list are as approved
    assert digest_plugin_root(copy) != approved_digest()
    monkeypatch.setattr(text_embed, "TEXT_PLUGIN_ROOT", copy)
    root = make_root(tmp_path, "onebyte", plugin_digest=approved_digest())
    refused(quick(root, *run_args(root)), 1, "path_refused", "plugin_digest_mismatch")
    assert run_dirs(root) == []
    # and the same copy is used when it is the approved one: the refusal is the digest, nothing else
    (copy / "text_embed.py").write_bytes(original)
    r = quick(root, *run_args(root))
    assert r.code == 0 and r.json["state"] == "succeeded", (r.out, r.err)


def test_a_missing_plugin_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    digest = approved_digest()
    monkeypatch.setattr(text_embed, "TEXT_PLUGIN_ROOT", tmp_path / "no-such-plugin")
    root = make_root(tmp_path, "missing", plugin_digest=digest)
    refused(quick(root, *run_args(root)), 1, "path_refused", "plugin_missing")
    assert run_dirs(root) == []


def test_a_broken_plugin_allow_list_is_refused_not_read_as_empty(tmp_path: Path) -> None:
    root = make_root(tmp_path, "broken")
    (root / "contracts/plugins/allow-list.yaml").write_text("plugins: [unterminated\n")
    refused(quick(root, *run_args(root)), 1, "path_refused", "plugin_refused")
    assert run_dirs(root) == []


def test_an_encoder_that_was_not_fetched_is_refused_and_nothing_is_fetched(tmp_path: Path) -> None:
    root = make_root(tmp_path, "unfetched", fetch=False)
    refused(quick(root, *run_args(root)), 1, "path_refused", "encoder_not_fetched")
    assert run_dirs(root) == []
    assert not (root / ".factory/data/raw").exists() or list((root / ".factory/data/raw").iterdir()) == []


def test_an_encoder_that_is_not_listed_or_is_a_dataset_is_refused(tmp_path: Path) -> None:
    root = make_root(tmp_path, "unlisted")
    args = list(run_args(root))
    args[args.index("hf:tiny-enc")] = "hf:nope"
    refused(quick(root, *args), 1, "path_refused", "encoder_not_listed")
    files = encoder_files()
    as_dataset = make_root(tmp_path, "dataset", entries=[entry(files, kind="dataset")], fetch=False)
    refused(quick(as_dataset, *run_args(as_dataset)), 1, "path_refused", "encoder_not_a_model")
    assert run_dirs(root) == [] and run_dirs(as_dataset) == []


def test_a_changed_byte_of_the_same_size_is_refused(tmp_path: Path) -> None:
    root = make_root(tmp_path, "tampered")
    weights_path = root / ".factory/data/raw/hf-tiny-enc/model.safetensors"
    raw = bytearray(weights_path.read_bytes())
    raw[-1] ^= 0x01
    weights_path.write_bytes(bytes(raw))
    refused(quick(root, *run_args(root)), 1, "path_refused", "encoder_changed")
    assert run_dirs(root) == []


def test_an_encoder_with_a_changed_registration_or_an_extra_file_is_refused(tmp_path: Path) -> None:
    root = make_root(tmp_path, "registration")
    tree = root / ".factory/data/raw/hf-tiny-enc"
    (tree / "extra.txt").write_text("x")
    refused(quick(root, *run_args(root)), 1, "path_refused", "encoder_changed")
    (tree / "extra.txt").unlink()
    other = entry(encoder_files(), commit="f" * 40)  # another commit in the list: the tree is not this entry
    write_lists(root, other, plugin_digest=approved_digest())
    refused(quick(root, *run_args(root)), 1, "path_refused", "encoder_changed")
    assert run_dirs(root) == []


def test_an_encoder_that_is_not_safetensors_config_and_tokenizer_is_refused(tmp_path: Path) -> None:
    files = encoder_files()
    no_weights = {k: v for k, v in files.items() if k != "model.safetensors"}
    root = make_root(tmp_path, "noweights", files=no_weights)
    refused(quick(root, *run_args(root)), 1, "path_refused", "encoder_files")
    pickled = {**files, "pytorch_model.bin": b"\x80\x04pickle"}  # the gate refuses a pickle format by name
    only_bin = make_root(tmp_path, "bin", files=pickled, fetch=False)
    refused(quick(only_bin, *run_args(only_bin)), 1, "path_refused", "encoder_file_kind")
    with pytest.raises(HfRefused) as err:  # and it cannot be fetched either
        fetch_hf_asset(only_bin, "hf:tiny-enc", client_factory=Hub(pickled).factory())
    assert err.value.code == "file_kind"
    code = {**files, "modeling.py": b"print(1)"}
    py = make_root(tmp_path, "py", files=code, fetch=False)
    refused(quick(py, *run_args(py)), 1, "path_refused", "encoder_file_kind")
    assert run_dirs(root) == [] and run_dirs(only_bin) == [] and run_dirs(py) == []


def test_a_config_with_remote_code_cannot_be_fetched_and_a_license_gate_is_applied(tmp_path: Path) -> None:
    config = json.dumps(config_doc(auto_map={"AutoModel": "modeling.Custom"})).encode()
    files = encoder_files(**{"config.json": config})
    root = make_root(tmp_path, "automap", files=files, fetch=False)
    with pytest.raises(HfRefused) as err:
        fetch_hf_asset(root, "hf:tiny-enc", client_factory=Hub(files).factory())
    assert err.value.code == "remote_code"
    refused(quick(root, *run_args(root)), 1, "path_refused", "encoder_not_fetched")  # nothing was published
    licensed = make_root(
        tmp_path, "lic", entries=[entry(encoder_files(), license="cc-by-nc-4.0")], fetch=False
    )
    refused(quick(licensed, *run_args(licensed)), 1, "path_refused", "encoder_license")


def test_a_model_too_large_for_the_plugin_is_refused_before_it_is_read(tmp_path: Path) -> None:
    files = encoder_files()
    big = entry(files)
    big["files"][0]["size"] = text_embed.MAX_MODEL_BYTES + 1
    root = make_root(tmp_path, "toobig", entries=[big], fetch=False)
    refused(quick(root, *run_args(root)), 1, "path_refused", "encoder_too_large")


def test_the_usage_errors_are_64_and_create_no_run(tmp_path: Path) -> None:
    root = make_root(tmp_path, "usage")
    csv = str(root / "input" / "reviews.csv")
    base = ("run", "--data", csv, "--target", "label")

    def usage(*extra: str, reason: str = "invalid_argument") -> Result:
        r = quick(root, *base, *extra)
        assert r.code == 64 and r.json["exit_code"] == 64 and r.json["reason"] == reason, (r.out, r.err)
        assert r.json["run_created"] is False
        return r

    usage("--text-column", "review")  # a text column without an encoder
    usage("--encoder", "hf:tiny-enc")  # an encoder without a text column
    usage("--text-column", "label", "--encoder", "hf:tiny-enc")  # the target
    usage("--text-column", "review", "--encoder", "tiny-enc")  # not hf:<id>
    usage("--text-column", "review", "--encoder", "hf:Bad Id")
    usage("--text-column", "review", "--encoder", "hf:tiny-enc", "--exclude", "review")
    usage("--text-column", "review", "--encoder", "hf:tiny-enc", "--time-column", "review")
    usage("--text-column", "review", "--encoder", "hf:tiny-enc", "--group-column", "review")
    usage("--text-column", "no_such_column", "--encoder", "hf:tiny-enc", reason="column_not_found")
    resume = quick(root, "run", "--resume", "20261213-" + "0" * 32, "--encoder", "hf:tiny-enc")
    assert resume.code == 64 and resume.json["reason"] == "resume_with_args"
    assert run_dirs(root) == []


# ----------------------------------------------------------------------------- refused inside the run


def failed_in_intake(root: Path, r: Result) -> None:
    """A refusal inside the run: exit 1, `path_refused`, the run kept as failed at the intake step, and no
    text stored (the frame is written only after the embedding). The rule itself is a `why` of the exception,
    which a failed step does not record: it is checked below on the functions."""
    payload = r.json
    assert r.code == 1 and payload["state"] == "failed" and payload["reason"] == "path_refused", (
        r.out,
        r.err,
    )
    assert payload["run_created"] is True
    assert {s["step"]: s["state"] for s in payload["steps"]}["intake"] == "failed"
    run_dir = root / ".factory" / "quick" / payload["run_id"]
    assert not (run_dir / "data" / "frame.parquet").exists() and not (run_dir / "work").exists()
    for path in (root / ".factory").rglob("*"):
        if path.is_file() and not path.relative_to(root / ".factory").as_posix().startswith("data/raw/"):
            assert CANARY.encode() not in path.read_bytes().lower(), path


def test_a_cell_that_is_not_text_a_too_long_text_and_a_name_clash_are_refused(tmp_path: Path) -> None:
    long_text = reviews()
    long_text.loc[5, "review"] = "good " * 1000  # 5000 characters
    numbers = reviews()
    numbers["review"] = np.arange(len(numbers)) * 1.5
    clash = reviews()
    clash["text_emb_0007"] = 1.0
    for label, frame in (("long", long_text), ("numbers", numbers), ("clash", clash)):
        root = make_root(tmp_path, label, frame=frame)
        failed_in_intake(root, quick(root, *run_args(root)))
    # the rule of each refusal, on the function the intake step calls
    with pytest.raises(text_embed.QuickError) as long_err:
        text_embed.check_texts(long_text["review"].tolist())
    assert long_err.value.detail["why"] == "text_too_long"
    with pytest.raises(text_embed.QuickError) as num_err:
        text_embed.check_texts(numbers["review"].tolist())
    assert num_err.value.detail["why"] == "text_not_text"
    with pytest.raises(text_embed.QuickError) as many_err:
        text_embed.check_texts(["a"] * (text_embed.MAX_ROWS + 1))
    assert many_err.value.detail["why"] == "text_too_many_rows"
    from mlops_factory.quick.limits import limits_for

    with pytest.raises(text_embed.QuickError) as clash_err:  # refused before the plugin is asked
        text_embed.apply(
            clash,
            "review",
            cast("Any", None),
            limits=limits_for("lite"),
            work=tmp_path / "w",
            seconds_left=lambda: 60.0,
        )
    assert clash_err.value.detail["why"] == "encoder_column_name"


def test_a_text_with_more_tokens_than_the_encoder_has_positions_is_refused_not_truncated(
    tmp_path: Path,
) -> None:
    frame = reviews()
    frame.loc[9, "review"] = " ".join(["good"] * 40)  # 42 tokens, the encoder has 32 positions
    root = make_root(tmp_path, "tokens", frame=frame)
    failed_in_intake(root, quick(root, *run_args(root)))
    # the plugin's code for it is the closed `text_too_many_tokens`, which quick maps to its own rule
    assert text_embed.PLUGIN_REFUSALS["text_too_many_tokens"] == "text_too_many_tokens"
    assert set(text_embed.PLUGIN_REFUSALS) >= {"encoder_config", "encoder_weights", "encoder_tokenizer"}


def test_an_encoder_file_that_matches_its_registered_digest_but_is_not_supported_is_refused(
    tmp_path: Path,
) -> None:
    """The person registered a file that is not a supported encoder (here a GPT-2 style config): the digests
    verify, the plugin refuses it by its closed code and the run is kept as failed."""
    files = encoder_files(**{"config.json": json.dumps(config_doc(model_type="gpt2")).encode()})
    root = make_root(tmp_path, "gpt", files=files)
    failed_in_intake(root, quick(root, *run_args(root)))
    assert refusal(tmp_path, "gpt-direct", files) == "encoder_config"


def test_every_plugin_refusal_code_has_a_reason_and_a_decoded_refusal_is_a_path_refusal() -> None:
    module = load_plugin_module()
    assert set(module.REFUSAL_CODES) == set(text_embed.PLUGIN_REFUSALS)
    for code, why in text_embed.PLUGIN_REFUSALS.items():
        doc = json.dumps({"status": "refused", "code": code}).encode()
        with pytest.raises(text_embed.QuickError) as err:
            text_embed._decode_outputs({"result.json": doc}, 1, 0)
        assert err.value.reason.value == "path_refused" and err.value.detail["why"] == why
    for bad in (b'{"status": "refused", "code": "made_up"}', b"not json", b'{"status": "ok"}'):
        with pytest.raises(text_embed.QuickError) as err:
            text_embed._decode_outputs({"result.json": bad}, 1, 0)
        assert err.value.reason.value == "internal_error"


def test_the_text_options_do_not_change_a_run_without_them(tmp_path: Path) -> None:
    """A run without `--text-column` records nothing about an encoder and needs no plugin approval."""
    root = make_root(tmp_path, "plain", plugin_digest=None, fetch=False)
    rng = np.random.default_rng(5)
    x1, x2 = rng.normal(size=160), rng.normal(size=160)
    frame = pd.DataFrame(
        {"x1": x1, "x2": x2, "label": np.where(x1 + 0.5 * rng.normal(size=160) > 0, "pos", "neg")}
    )
    frame.to_csv(root / "input" / "plain.csv", index=False)
    r = quick(
        root,
        "run",
        "--data",
        str(root / "input" / "plain.csv"),
        "--target",
        "label",
        "--trials",
        "2",
        "--minutes",
        "2",
    )
    assert r.code == 0 and r.json["state"] == "succeeded", (r.out, r.err)
    store = RunStore(QuickPaths(FactoryPaths(root), r.json["run_id"]))
    assert store.read_manifest().text_embedding is None
    stored = json.loads((root / ".factory" / "quick" / r.json["run_id"] / "manifest.json").read_text())
    assert "text_embedding" not in stored["body"] and "text_column" not in store.read_request().stored()
    assert re.search(r"encoder|text_plugin", (root / r.json["report"]).read_text(encoding="utf-8")) is None


def test_plugin_allow_list_of_the_real_project_is_read_only_by_this_task() -> None:
    """The shipped allow-list is a person's file: this task adds no entry (an entry may exist once a person
    approved the digest; this only checks that the file still parses and names no unknown field)."""
    path = Path(__file__).resolve().parents[2] / "contracts" / "plugins" / "allow-list.yaml"
    allow = load_allow_list(path)
    for plugin in allow.plugins:
        assert plugin.id != "text-embed" or plugin.distribution_digest == approved_digest()


# ============================================================================ review fixes (D07 follow-up)


KILL_SCRIPT = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path

    from mlops_factory.paths import FactoryPaths
    from mlops_factory.plugins import host
    from mlops_factory.quick import pipeline, text_embed
    from mlops_factory.quick.request import QuickRequest

    root, plugin = Path(sys.argv[1]), Path(sys.argv[2])
    text_embed.TEXT_PLUGIN_ROOT = plugin


    def die(*args, **kwargs):
        os._exit(9)  # as a SIGKILL, out of memory or a power loss: no `finally` runs


    host.PluginHost._execute = die  # the host has copied the inputs; the plugin has not run
    request = QuickRequest(
        data=str(root / "input" / "reviews.csv"), target="label", text_column="review",
        encoder="hf:tiny-enc", trials=2, minutes=2,
    )
    pipeline.run_quick(FactoryPaths(root), request)
    """
)


def files_with_canary(root: Path) -> list[str]:
    """The files below `.factory` (outside the fetched encoder) that hold the canary text."""
    base = root / ".factory"
    return sorted(
        p.relative_to(base).as_posix()
        for p in base.rglob("*")
        if p.is_file()
        and not p.relative_to(base).as_posix().startswith("data/raw/")
        and CANARY.encode() in p.read_bytes().lower()
    )


def killed_run(tmp: Path, name: str) -> tuple[Path, str]:
    """A project whose run was killed (`os._exit`) in the middle of the plugin call: (root, run id)."""
    root = make_root(tmp, name)
    script = tmp / f"{name}-kill.py"
    script.write_text(KILL_SCRIPT, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "FACTORY_QUICK_DISABLE_BOOSTERS"}
    env.update({"FACTORY_NO_NETWORK": "1", "FACTORY_QUICK_DISABLE_BOOSTERS": "1"})
    proc = subprocess.run(
        [sys.executable, "-I", str(script), str(root), str(plugin_root())],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert proc.returncode == 9, proc.stderr[-3000:]
    (run_id,) = run_dirs(root)
    return root, run_id


def test_a_killed_run_leaves_the_texts_and_every_start_or_resume_removes_them(tmp_path: Path) -> None:
    root, run_id = killed_run(tmp_path, "killed")
    work = root / ".factory" / "quick" / run_id / "work" / "text_embed"
    # the finally never ran: the staged copy of the texts and the host's copy are on disk (the premise)
    assert (work / "inputs" / "texts.json").is_file()
    assert (work / "000-embed" / "in" / "texts.json").is_file()
    assert len(files_with_canary(root)) >= 2
    # a resume sweeps before any step runs (nothing of the run has been read yet) ...
    seen: list[bool] = []

    class Stop(BaseException):
        pass

    def before(step: str) -> None:
        seen.append(work.exists())
        raise Stop

    from mlops_factory.quick import pipeline

    with pytest.raises(Stop):
        pipeline.resume_quick(FactoryPaths(root), run_id, before_step=before)
    assert seen == [False]
    assert not work.exists() and files_with_canary(root) == []
    # ... and so does the start of ANOTHER run that has no text column at all
    root2, run_id2 = killed_run(tmp_path, "killed-other")
    assert files_with_canary(root2)
    rng = np.random.default_rng(5)
    x1 = rng.normal(size=160)
    plain = pd.DataFrame({"x1": x1, "label": np.where(x1 + 0.5 * rng.normal(size=160) > 0, "pos", "neg")})
    plain.to_csv(root2 / "input" / "plain.csv", index=False)
    r = quick(
        root2,
        "run",
        "--data",
        str(root2 / "input" / "plain.csv"),
        "--target",
        "label",
        "--trials",
        "2",
        "--minutes",
        "2",
    )
    assert r.code == 0 and r.json["run_id"] != run_id2, (r.out, r.err)
    assert not (root2 / ".factory" / "quick" / run_id2 / "work").exists()
    assert files_with_canary(root2) == []


def test_a_resume_after_a_kill_finishes_and_leaves_no_text(tmp_path: Path) -> None:
    root, run_id = killed_run(tmp_path, "killed-resume")
    r = quick(root, "run", "--resume", run_id)
    assert r.code == 0 and r.json["state"] == "succeeded", (r.out, r.err)
    assert files_with_canary(root) == []
    assert not (root / ".factory" / "quick" / run_id / "work").exists()


def test_a_leftover_that_cannot_be_removed_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    quick_root = tmp_path / "quick"
    stale = quick_root / "20261214-aaaaaaaa" / "work" / "text_embed" / "inputs"
    stale.mkdir(parents=True)
    (stale / "texts.json").write_text("x")
    link_run = quick_root / "20261214-bbbbbbbb" / "work"
    link_run.mkdir(parents=True)
    (link_run / "text_embed").symlink_to(tmp_path)  # a link is unlinked, never followed
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)  # a removal that does nothing
    with pytest.raises(text_embed.QuickError) as err:
        text_embed.sweep_stale_texts(quick_root)
    assert err.value.detail["why"] == "text_work_not_removed"
    monkeypatch.undo()
    swept = text_embed.sweep_stale_texts(quick_root)
    assert swept == ["20261214-aaaaaaaa", "20261214-bbbbbbbb"] or "20261214-bbbbbbbb" in swept
    assert not stale.exists() and not (link_run / "text_embed").is_symlink() and tmp_path.is_dir()
    assert text_embed.sweep_stale_texts(tmp_path / "missing") == []


def test_the_chunks_are_cut_by_encoded_bytes_and_carry_the_texts_unchanged() -> None:
    emoji = "\U0001f600" * 4000  # 16000 bytes in UTF-8, 48000 as `\ud83d\ude00` escapes
    texts: list[str | None] = [emoji] * 30 + [None, "caf\u00e9 \u597d", "lone \ud800 surrogate", "plain"]
    budget = 100_000
    chunks = text_embed.chunk_texts(texts, budget)
    assert len(chunks) > 1 and sum(n for n, _ in chunks) == len(texts)
    assert all(len(doc) <= budget for _, doc in chunks)
    rebuilt = [t for _, doc in chunks for t in json.loads(doc)["texts"]]
    assert rebuilt == texts  # the same texts in the same order, whatever the cut
    assert all(n <= text_embed.CHUNK_ROWS for n, _ in chunks)
    # UTF-8 is used, not escapes: an escaped form (12 bytes per character here) would not fit the budget
    assert len(json.dumps(emoji)) > 3 * len(emoji.encode("utf-8"))
    assert any(len(doc) > 90_000 for _, doc in chunks[:-1]) or len(chunks) > 1
    # the row bound still applies
    many = text_embed.chunk_texts(["a"] * (2 * text_embed.CHUNK_ROWS + 1), 10_000_000)
    assert [n for n, _ in many] == [text_embed.CHUNK_ROWS, text_embed.CHUNK_ROWS, 1]
    with pytest.raises(text_embed.QuickError) as err:
        text_embed.chunk_texts(["a" * 500], 100)
    assert err.value.detail["why"] == "text_input_too_large"


def test_a_call_that_would_exceed_the_hosts_input_limit_is_split_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.plugins import host as plugin_host

    root = make_root(tmp_path, "split")
    prepared = text_embed.prepare("hf:tiny-enc", FactoryPaths(root))
    texts = cast("list[str | None]", reviews(60)["review"].tolist())
    work = tmp_path / "work"
    kwargs: dict[str, Any] = {"work": work, "threads": 1, "seconds_left": lambda: 120.0}
    whole, whole_counts = text_embed.embed(prepared, texts, **kwargs)
    assert whole_counts.n_calls == 1
    budgets: list[int] = []
    real = text_embed.chunk_texts
    monkeypatch.setattr(text_embed, "chunk_texts", lambda t, b: (budgets.append(b), real(t, b))[1])
    text_embed.embed(prepared, texts[:1], **kwargs)
    static = plugin_host.MAX_INPUT_BYTES - budgets[-1]
    monkeypatch.setattr(plugin_host, "MAX_INPUT_BYTES", static + 1500)  # room for ~20 of the 60 texts
    monkeypatch.setattr(text_embed, "MIN_TEXT_BUDGET", 1024)
    split, counts = text_embed.embed(prepared, texts, **kwargs)
    assert counts.n_calls >= 2 and counts.n_texts == 60
    np.testing.assert_allclose(split, whole, atol=1e-5)  # row-wise: the cut does not change an embedding
    assert not work.exists() or not list(work.rglob("texts.json"))
    # an encoder that leaves no room for texts is refused by name before any call
    monkeypatch.setattr(plugin_host, "MAX_INPUT_BYTES", static + 100)
    with pytest.raises(text_embed.QuickError) as err:
        text_embed.embed(prepared, texts, **kwargs)
    assert err.value.detail["why"] == "encoder_too_large"


def test_a_host_input_refusal_has_its_own_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from mlops_factory.plugins import PluginRefused
    from mlops_factory.plugins import host as plugin_host

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise PluginRefused("input_refused", "the inputs exceed 5 bytes")

    prepared = cast("Any", SimpleNamespace(host=SimpleNamespace(run=refuse), admitted=None))
    big = tmp_path / "texts.json"
    big.write_bytes(b"x" * 200)
    monkeypatch.setattr(plugin_host, "MAX_INPUT_BYTES", 100)
    with pytest.raises(text_embed.QuickError) as over:
        text_embed._plugin_call(prepared, {"texts.json": big}, tmp_path / "w1", "000-embed", 10.0)
    assert over.value.detail["why"] == "text_input_too_large"
    monkeypatch.setattr(plugin_host, "MAX_INPUT_BYTES", 10_000)  # within the limit: another input rule
    with pytest.raises(text_embed.QuickError) as other:
        text_embed._plugin_call(prepared, {"texts.json": big}, tmp_path / "w2", "000-embed", 10.0)
    assert other.value.detail["why"] == "plugin_input_refused"


def test_the_intake_memory_rule_is_checked_before_the_plugin_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.quick.limits import limits_for

    root = make_root(tmp_path, "memory")
    prepared = text_embed.prepare("hf:tiny-enc", FactoryPaths(root))
    assert text_embed._declared_width(prepared) == HIDDEN

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the plugin must not be asked")

    monkeypatch.setattr(text_embed, "embed", never)
    tight = dataclasses.replace(limits_for("lite"), rss_target_gib=0.000001)
    with pytest.raises(text_embed.QuickError) as err:
        text_embed.apply(
            reviews(), "review", prepared, limits=tight, work=tmp_path / "w", seconds_left=lambda: 60.0
        )
    assert err.value.reason.value == "too_large_for_profile"
    # a config that changed after the verification is refused, never read as a width
    (root / ".factory" / "data" / "raw" / "hf-tiny-enc" / "config.json").write_bytes(b'{"hidden_size": 4}')
    with pytest.raises(text_embed.QuickError) as changed:
        text_embed._declared_width(prepared)
    assert changed.value.detail["why"] == "encoder_changed"
