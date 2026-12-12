"""Temporary NLP projects for tests and `make smoke CASE=nlp` (U06).

The messages are synthetic SMS look-alikes composed from the phrase pools of
`mlops_factory.testing.fixtures` (`HAM`, `SPAM`) and the templates below: no real message, no real
phone number (the numbers are random digits in the shape of UK premium/short codes). Some messages
are repeated with other digits or letter case (the same near-duplicate group), and lengths span the
three length slices. Structure checks only, never performance evidence.

The encoder is a **stand-in**, generated offline: a tiny randomly initialised BERT (seeded) with a
WordPiece tokenizer over letters, digits, punctuation and the pool words, written in the file layout
of all-MiniLM-L6-v2 (config.json, model.safetensors, tokenizer.json and the sentence-transformers
module files) with its own manifest (`kind: fixture`). Nothing is downloaded. Test projects lower the
token limit (`max_seq_length` 48) so that truncation is frequent and observable.
"""

from __future__ import annotations

import atexit
import copy
import functools
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.data.build import build_case
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines import stage
from mlops_factory.pipelines.runner import render
from mlops_factory.testing import fixtures
from mlops_factory.tracking.mlflow_adapter import MlflowTracking

ROOT = Path(__file__).resolve().parents[3]  # repository root (src layout)
CASE = "nlp_demo"
N_MESSAGES = 400
PKG = "src/mlops_factory/cases/nlp_demo"
GENERIC = (
    "pyproject.toml",
    "uv.lock",
    "src/mlops_factory/pipelines/stage.py",
    "src/mlops_factory/data/validate.py",
    "src/mlops_factory/data/cases.py",
)
ENCODER_DIRNAME = "all-MiniLM-L6-v2"
ENCODER_ASSET = "model-all-minilm-l6-v2"
STAND_IN_REVISION = "fixture-stand-in-1"
TEST_MAX_SEQ_LENGTH = 48
TEST_MAX_TRAIN_ROWS = 180

HAM_EXTRA = [
    "are we still on for dinner tonight",
    "i will be home around 7, keep some food for me",
    "can you pick up milk on the way back",
    "the meeting is moved to thursday morning",
    "did you see the match last night",
    "call me when you get this",
    "lol that was so funny",
    "what time does the film start",
    "i left my keys at your place again",
    "good luck with the exam tomorrow",
    "mum says hi and wants to know if you are coming on sunday",
    "the train is delayed by 20 minutes, start without me",
]
HAM_OPENERS = ["", "hey ", "hi ", "ok ", "sorry, ", "thanks! ", "morning, "]
HAM_CLOSERS = ["", " see you", " x", " cheers", " talk later", " :)"]
SPAM_TEMPLATES = [
    "URGENT! You have won a {amount} prize. Call {phone} now to claim, valid {days} days only",
    "Free entry into our weekly draw: text WIN to {short} to receive {amount} cash",
    "Your mobile number has been selected for a {amount} bonus. Reply YES to {short}",
    "Congratulations! You are awarded a free holiday. Call {phone} before it expires",
    "Claim your free ringtone now, text TONE to {short}, cost {pence}p per msg",
    "PRIVATE! Your account statement shows {amount} unclaimed. Call {phone} to identify",
]
SPAM_TAILS = [
    " T&Cs apply, 18+ only.",
    " Stop? txt STOP to {short}.",
    " Box {box}, customer services {phone}.",
    " Offer ends soon, do not miss out on this once in a lifetime chance to win big.",
]
TOKEN_WORDS = [
    "you",
    "your",
    "the",
    "to",
    "a",
    "and",
    "i",
    "is",
    "are",
    "for",
    "call",
    "me",
    "on",
    "at",
    "now",
    "free",
    "win",
    "prize",
    "claim",
    "cash",
    "text",
    "reply",
    "see",
    "later",
    "home",
    "tonight",
    "mobile",
    "urgent",
    "draw",
    "stop",
    "txt",
    "week",
    "weekly",
    "holiday",
    "ringtone",
    "offer",
]


# --------------------------------------------------------------------------- messages


def _fill(template: str, rng: np.random.Generator) -> str:
    return template.format(
        amount=f"£{int(rng.integers(1, 50)) * 100}",
        phone="09" + "".join(str(int(d)) for d in rng.integers(0, 10, size=9)),
        short=str(int(rng.integers(10000, 89999))),
        pence=int(rng.integers(10, 150)),
        days=int(rng.integers(2, 14)),
        box=int(rng.integers(100, 999)),
    )


def _ham(rng: np.random.Generator) -> str:
    pool = [*fixtures.HAM, *HAM_EXTRA]
    parts = [str(rng.choice(pool)) for _ in range(int(rng.choice([1, 1, 1, 2, 3, 5])))]
    body = ". ".join(parts)
    return f"{rng.choice(HAM_OPENERS)}{body}{rng.choice(HAM_CLOSERS)}".strip()


def _spam(rng: np.random.Generator) -> str:
    if rng.random() < 0.2:
        return str(rng.choice(fixtures.SPAM))
    text = _fill(str(rng.choice(SPAM_TEMPLATES)), rng)
    for _ in range(int(rng.choice([0, 1, 1, 2, 3]))):
        text += _fill(str(rng.choice(SPAM_TAILS)), rng)
    return text


def _variant(text: str, rng: np.random.Generator) -> str:
    """A near duplicate: other digits and/or letter case (the same D02 group)."""
    out = "".join(str(int(rng.integers(0, 10))) if c.isdigit() else c for c in text)
    return out.upper() if rng.random() < 0.3 else out


def synthetic_messages(n: int = N_MESSAGES, seed: int = fixtures.SEED) -> pd.DataFrame:
    """`label` (ham/spam) and `text`; about a quarter spam, some near-duplicates."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, str]] = []
    for _ in range(n):
        if rows and rng.random() < 0.12:
            src = rows[int(rng.integers(0, len(rows)))]
            rows.append({"label": src["label"], "text": _variant(src["text"], rng)})
            continue
        spam = bool(rng.random() < 0.25)
        rows.append({"label": "spam" if spam else "ham", "text": _spam(rng) if spam else _ham(rng)})
    return pd.DataFrame(rows)


def sms_collection_bytes(frame: pd.DataFrame) -> bytes:
    """The UCI `SMSSpamCollection` layout: `label<TAB>text` per line."""
    for t in frame["text"]:
        if "\t" in t or "\n" in t or "\r" in t:
            raise ValueError("a synthetic text contains a tab or a line break")
    return "".join(f"{lab}\t{t}\n" for lab, t in zip(frame["label"], frame["text"], strict=True)).encode()


# --------------------------------------------------------------------------- stand-in encoder


def _vocab() -> list[str]:
    chars = list("abcdefghijklmnopqrstuvwxyz0123456789")
    punct = list("!?.,:;'-/+&()£$*#@%=_\"")
    return [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        *chars,
        *punct,
        *(f"##{c}" for c in chars),
        *TOKEN_WORDS,
    ]


def write_stand_in_encoder(directory: Path, *, seed: int = 0) -> dict[str, str]:
    """Write the tiny encoder files into `directory`; returns {relative path: digest}."""
    import torch
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
    from transformers import BertConfig, BertModel

    vocab = _vocab()
    ids = {t: i for i, t in enumerate(dict.fromkeys(vocab))}
    directory.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.WordPiece(ids, unk_token="[UNK]", max_input_chars_per_word=100))  # noqa: S106
    tok.normalizer = normalizers.BertNormalizer(
        clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True
    )
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", ids["[CLS]"]), ("[SEP]", ids["[SEP]"])],
    )
    tok.decoder = decoders.WordPiece(prefix="##")
    tok.save(str(directory / "tokenizer.json"))
    torch.manual_seed(seed)
    cfg = BertConfig(
        vocab_size=len(ids),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
        type_vocab_size=2,
        pad_token_id=0,
    )
    BertModel(cfg).save_pretrained(str(directory), safe_serialization=True)
    docs: dict[str, Any] = {
        "modules.json": [
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
            {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
        ],
        "sentence_bert_config.json": {"max_seq_length": 64, "do_lower_case": False},
        "1_Pooling/config.json": {
            "word_embedding_dimension": 16,
            "pooling_mode_cls_token": False,
            "pooling_mode_mean_tokens": True,
            "pooling_mode_max_tokens": False,
            "pooling_mode_mean_sqrt_len_tokens": False,
        },
        "config_sentence_transformers.json": {"__version__": {"note": "stand-in for tests"}},
        "tokenizer_config.json": {
            "do_lower_case": True,
            "model_max_length": 128,
            "tokenizer_class": "BertTokenizer",
        },
        "special_tokens_map.json": {
            "unk_token": "[UNK]",
            "sep_token": "[SEP]",
            "pad_token": "[PAD]",
            "cls_token": "[CLS]",
            "mask_token": "[MASK]",
        },
    }
    for rel, value in docs.items():
        (directory / rel).parent.mkdir(parents=True, exist_ok=True)
        (directory / rel).write_text(json.dumps(value, indent=2) + "\n")
    return {
        p.relative_to(directory).as_posix(): digest_file(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


@functools.lru_cache(maxsize=1)
def _stand_in_template() -> Path:
    base = Path(tempfile.mkdtemp(prefix="nlp-stand-in-encoder-"))
    # removed when the process exits, so nothing is left in TMPDIR (review of U07)
    atexit.register(shutil.rmtree, base, ignore_errors=True)
    write_stand_in_encoder(base / ENCODER_DIRNAME)
    return base / ENCODER_DIRNAME


def install_stand_in_encoder(root: Path) -> Path:
    """Copy the (once per process generated) stand-in into the project and write its manifest."""
    paths = FactoryPaths(root).ensure()
    target = paths.models / ENCODER_DIRNAME
    shutil.copytree(_stand_in_template(), target, dirs_exist_ok=True)
    files = sorted(p for p in target.rglob("*") if p.is_file())
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id=ENCODER_ASSET,
        kind="fixture",
        case=CASE,
        source=SourceRef(
            url=f"fixture://mlops_factory.testing.nlp_demo.stand_in_encoder/tree/{STAND_IN_REVISION}",
            license="generated test model (this project)",
            publisher="mlops-factory",
            generator="testing.nlp.write_stand_in_encoder/seed=0",
        ),
        files=[
            FileEntry(path=p.relative_to(target).as_posix(), digest=digest_file(p), bytes=p.stat().st_size)
            for p in files
        ],
        created_at=datetime(2026, 11, 14, tzinfo=UTC),
        notes=[
            f"revision {STAND_IN_REVISION}",
            "a tiny random BERT in the all-MiniLM-L6-v2 layout; not a language model",
        ],
    )
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / f"{ENCODER_ASSET}.manifest.json").write_text(man.model_dump_json(indent=1))
    return target


# --------------------------------------------------------------------------- projects


def project_params(**train_overrides: Any) -> dict[str, Any]:
    """The package's PARAMS with the test token limit and a subset smaller than the fixture train split."""
    from mlops_factory.cases.nlp_demo import PARAMS

    p = copy.deepcopy(PARAMS)
    p["train"]["max_train_rows"] = TEST_MAX_TRAIN_ROWS
    p["train"]["minilm"]["max_seq_length"] = TEST_MAX_SEQ_LENGTH
    p["train"].update(train_overrides)
    return p


def make_project(
    base: Path,
    *,
    n: int = N_MESSAGES,
    seed: int = fixtures.SEED,
    extra: list[tuple[str, str]] | None = None,
    params: dict[str, Any] | None = None,
) -> Path:
    """A project root with synthetic messages as the `sms-spam` asset, its D02 split and the stand-in
    encoder. `extra` appends (label, text) rows (e.g. canary texts) after the synthetic ones."""
    root = base / "proj"
    from mlops_factory.cases.nlp_demo import STAGE_DEPS

    # the stage code the trial key hashes (every .py dependency) and the whole adapter package
    code = {d for deps in STAGE_DEPS.values() for d in deps if d.endswith(".py")}
    code |= {str(p.relative_to(ROOT)) for p in (ROOT / PKG).glob("*.py")}
    for rel in (*GENERIC, *sorted(code)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts" / "cases" / CASE, root / "contracts" / "cases" / CASE)
    paths = FactoryPaths(root).ensure()
    frame = synthetic_messages(n, seed)
    if extra:
        frame = pd.concat([frame, pd.DataFrame(extra, columns=["label", "text"])], ignore_index=True)
    raw = paths.raw / "sms-spam" / "extracted" / "SMSSpamCollection"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(sms_collection_bytes(frame))
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id="sms-spam",
        kind="fixture",
        case=CASE,
        source=SourceRef(
            url="fixture://mlops_factory.testing.nlp_demo.synthetic_messages",
            license="generated test data (this project)",
            publisher="mlops-factory",
            generator=f"testing.nlp.synthetic_messages/n={n}/seed={seed}/extra={len(extra or [])}",
        ),
        files=[
            FileEntry(path="extracted/SMSSpamCollection", digest=digest_file(raw), bytes=raw.stat().st_size)
        ],
        created_at=datetime(2026, 11, 14, tzinfo=UTC),
    )
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / "sms-spam.manifest.json").write_text(man.model_dump_json(indent=1))
    install_stand_in_encoder(root)
    build_case(root, CASE)
    render(root, CASE, params if params is not None else project_params())
    return root


def params(root: Path) -> dict[str, Any]:
    return stage._params(root, CASE)


def work(root: Path) -> Path:
    return FactoryPaths(root).work / CASE


def stage_inputs(root: Path) -> None:
    """validate -> split -> features, in-process (the same functions the pipeline stages run)."""
    w, p = work(root), params(root)
    w.mkdir(parents=True, exist_ok=True)
    for name in ("validate", "split", "features"):
        getattr(stage, f"stage_{name}")(root, CASE, w, p)


def local_store(root: Path) -> MlflowTracking:
    return MlflowTracking.local(FactoryPaths(root).mlflow)


def train(root: Path, store: MlflowTracking, models: list[str] | None = None) -> dict[str, dict[str, Any]]:
    from mlops_factory.cases.nlp_demo import pipeline as npl

    out: dict[str, dict[str, Any]] = npl.train(root, work(root), params(root), tracking=store, models=models)
    if models is None:
        npl.predict_dev(root, work(root), params(root))
    return out


def run_smoke(base: Path) -> dict[str, Any]:
    """`make smoke CASE=nlp`: fixture project -> validate/split/features -> train both models -> dev
    predictions -> freeze -> verified load through the serving loader -> predict built requests and
    edge texts. Structure check only: synthetic data and a stand-in encoder, never performance evidence.
    The output holds counts and digests only (no text)."""
    from mlops_factory.cases.nlp_demo import MODELS
    from mlops_factory.cases.nlp_demo.builder import build_requests
    from mlops_factory.cases.nlp_demo.candidate import freeze_candidate
    from mlops_factory.interfaces.predictor import InvalidInput
    from mlops_factory.serving.loader import load_predictor

    root = make_project(base)
    stage_inputs(root)
    store = local_store(root)
    docs = train(root, store)
    paths = FactoryPaths(root)
    dev = pd.read_parquet(work(root) / "features" / "dev.parquet")
    records = build_requests(dev.head(32))
    out: dict[str, Any] = {
        "case": CASE,
        "data": "synthetic fixture and a stand-in encoder (not performance evidence)",
        "models": {},
    }
    for model in MODELS:
        fc = freeze_candidate(root, model, store, request_id="req-smoke", budget_reservation_id="res-smoke")
        loaded = load_predictor(paths, fc.digest)
        preds = loaded.predictor.predict(records)
        if len(preds) != len(records) or loaded.predictor.predict(records) != preds:
            raise RuntimeError(f"{model}: predictions are not one-per-record and deterministic")
        refused = 0
        for bad in ("", "   ", "a\x00b", "x" * 2001):
            try:
                loaded.predictor.predict([{"text": bad}])
            except InvalidInput:
                refused += 1
        if refused != 4:
            raise RuntimeError(f"{model}: an N1-invalid text was scored")
        out["models"][model] = {
            "mlflow_run_id": docs[model]["mlflow_run_id"],
            "candidate": fc.digest,
            "model_version": fc.manifest.run.mlflow_model_version,
            "predicted": len(preds),
            "labelled_spam": sum(p["label"] == "spam" for p in preds),
            "refused_invalid": refused,
            "threshold": fc.manifest.inference_config["threshold"],
            "ham_fpr_cap_status": fc.manifest.inference_config["ham_fpr_cap_status"],
        }
    return out


# --------------------------------------------------------------------------- serving / batch helpers


def free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_worker(root: Path, candidate: str, log: Path) -> tuple[Any, int]:
    """The S01 worker for `candidate` on a free loopback port, its output into `log`."""
    import os
    import subprocess
    import sys

    port = free_port()
    cmd = [
        sys.executable,
        "-m",
        "mlops_factory.serving.worker",
        "--candidate",
        candidate,
        "--port",
        str(port),
    ]
    with log.open("wb") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "FACTORY_PROJECT_ROOT": str(root)}
        )
    return proc, port


def wait_ready(client: Any, proc: Any, timeout: float = 600.0) -> dict[str, Any]:
    import time

    import httpx

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"worker exited early with {proc.returncode}")
        try:
            r = client.get("/readyz")
            if r.status_code == 200:
                body: dict[str, Any] = r.json()
                return body
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise AssertionError("worker did not become ready")


def stop_worker(proc: Any) -> int:
    import subprocess

    proc.terminate()
    try:
        return int(proc.wait(30))
    except subprocess.TimeoutExpired:
        proc.kill()
        return int(proc.wait(10))


def set_batch_tolerance(root: Path, rate: float) -> None:
    """A new deployment contract version in the temporary project (as its owner would write it)."""
    import yaml

    p = root / "contracts" / "cases" / CASE / "deployment.yaml"
    data = yaml.safe_load(p.read_text())
    data["batch_max_failed_row_rate"] = rate
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def ledger_rows(paths: FactoryPaths, tables: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    """Every row of the given control-ledger tables (as dicts)."""
    import sqlite3

    conn = sqlite3.connect(paths.control_db)
    conn.row_factory = sqlite3.Row
    try:
        return {t: [dict(r) for r in conn.execute(f"SELECT * FROM {t}")] for t in tables}  # noqa: S608
    finally:
        conn.close()
