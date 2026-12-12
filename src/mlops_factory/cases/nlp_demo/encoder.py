"""The frozen all-MiniLM-L6-v2 sentence encoder of the comparison model (U06).

Source: the asset `model-all-minilm-l6-v2` fetched by `factory fetch --case nlp` (D01) into
`.factory/models/all-MiniLM-L6-v2/` (located with the lineage rule `lineage.docs.data_base`). Its
manifest pins the revision (source URL `.../tree/<revision>`, note `revision <sha>`) and the SHA-256
of every file. Before anything is read, each file this module uses is re-hashed and must equal the
manifest; training copies exactly these files into the model directory (`encoder/`), and the copy
inside a candidate bundle is what the Predictor loads (digests checked again at load).

Files used (all JSON or safetensors: no pickle, no code): `config.json`, `model.safetensors`,
`tokenizer.json`, and the sentence-transformers module files `modules.json`,
`sentence_bert_config.json`, `1_Pooling/config.json`. The module files are *checked*, not executed:
they must describe exactly Transformer -> mean Pooling -> Normalize. `config.json` must be a BERT
without `auto_map` (no remote code). The model is built from the config (`BertModel`) and the
safetensors weights are loaded strictly (only the known non-parameter buffer
`embeddings.position_ids` is ignored). Nothing is downloaded: there is no hub call at all. As defence
in depth the HF offline variables (`OFFLINE_ENV`) are set *only while* the encoder is imported and
built, then restored (`scoped_env`).

Encoding: the `tokenizers` tokenizer of `tokenizer.json` with truncation at `max_seq_length` tokens
(special tokens included; no padding), one text per forward pass on CPU with one torch thread, mean
pooling over the attention mask, L2 normalisation (identical to sentence-transformers' `encode` for
this model; ADR-0040). One text per pass makes an embedding independent of how requests are batched,
so online, batch and dev predictions agree exactly. Texts longer than the limit are truncated by the
tokenizer; `truncated()` counts them (the truncation rate recorded at training). The weights are
frozen: inference mode, `eval()`, nothing fitted.

Process-wide effects that remain (documented, review fix): torch's intra-op thread count is a
process setting; `encode` sets it to 1 for the duration of the call and restores the previous value
afterwards (`torch_threads`), so other torch work in another thread of the same process runs with one
thread during that window. If huggingface_hub / transformers are imported for the first time inside
the scoped environment, their import-time constants keep the offline values for the process (they
fail closed). Imported modules stay imported.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.cases.nlp_demo.artifacts import copy_verified, read_json
from mlops_factory.contracts.manifests import DataManifest
from mlops_factory.paths import FactoryPaths

ENCODER_VERSION = "nlp-minilm-encoder/1"
WEIGHTS = "model.safetensors"
ENCODER_FILES: tuple[str, ...] = (
    "1_Pooling/config.json",
    "config.json",
    WEIGHTS,
    "modules.json",
    "sentence_bert_config.json",
    "tokenizer.json",
)
EXPECTED_MODULES: tuple[tuple[str, str], ...] = (
    ("", "sentence_transformers.models.Transformer"),
    ("1_Pooling", "sentence_transformers.models.Pooling"),
    ("2_Normalize", "sentence_transformers.models.Normalize"),
)
IGNORED_WEIGHT_KEYS = frozenset({"embeddings.position_ids"})
TORCH_THREADS = 1
POOLING = "mean"
NORMALIZE = "l2"
# Set only while transformers / safetensors / tokenizers are imported and the encoder is built, then
# restored (review fix): nothing here calls the hub, the variables are defence in depth.
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


class EncoderError(RuntimeError):
    """The encoder files are missing, differ from their pinned digests or are not the expected model."""


@dataclass(frozen=True)
class EncoderSource:
    asset_id: str
    directory: Path
    manifest_digest: str
    source_url: str
    revision: str | None
    license: str | None
    files: dict[str, str]  # ENCODER_FILES -> digest

    def copy_to(self, dst: Path) -> dict[str, str]:
        for rel, digest in self.files.items():
            copy_verified(self.directory / rel, dst / rel, digest)
        return dict(self.files)


def _revision(man: DataManifest) -> str | None:
    for note in man.notes:
        if note.startswith("revision ") and note.split(" ", 1)[1].strip():
            return note.split(" ", 1)[1].strip()
    url = str(man.source.url)
    if "/tree/" in url:
        return url.rsplit("/tree/", 1)[1].strip("/") or None
    return None


def locate(paths: FactoryPaths, asset_id: str) -> EncoderSource:
    """The verified local copy of the encoder asset (every used file equals the manifest)."""
    from mlops_factory.lineage.docs import data_base

    mp = paths.data / "manifests" / f"{asset_id}.manifest.json"
    if not mp.is_file():
        raise EncoderError(f"{asset_id}: no manifest (run `factory fetch --case nlp`)")
    man = DataManifest.model_validate_json(mp.read_text(encoding="utf-8"))
    if man.asset_id != asset_id:
        raise EncoderError(f"{mp.name} describes {man.asset_id}, not {asset_id}")
    directory = data_base(paths, man)
    listed = {f.path: f.digest for f in man.files}
    missing = [rel for rel in ENCODER_FILES if rel not in listed]
    if missing:
        raise EncoderError(f"{asset_id}: the manifest does not pin {missing}")
    for rel in ENCODER_FILES:
        p = directory / rel
        if not p.is_file() or digest_file(p) != listed[rel]:
            raise EncoderError(f"{asset_id}/{rel} is missing or does not match its manifest digest")
    return EncoderSource(
        asset_id=asset_id,
        directory=directory,
        manifest_digest=man.content_digest(),
        source_url=str(man.source.url),
        revision=_revision(man),
        license=man.source.license,
        files={rel: listed[rel] for rel in ENCODER_FILES},
    )


def _check_configs(directory: Path, max_seq_length: int) -> dict[str, Any]:
    cfg = read_json(directory / "config.json")
    if not isinstance(cfg, dict) or cfg.get("model_type") != "bert":
        raise EncoderError("config.json does not describe a BERT encoder")
    if "auto_map" in cfg:
        raise EncoderError("config.json refers to remote code (auto_map); refused")
    arch = cfg.get("architectures")
    if arch is not None and arch != ["BertModel"]:
        raise EncoderError(f"config.json architectures {arch!r} are not ['BertModel']")
    modules = read_json(directory / "modules.json")
    if not isinstance(modules, list) or [(m.get("path"), m.get("type")) for m in modules] != list(
        EXPECTED_MODULES
    ):
        raise EncoderError("modules.json is not Transformer -> Pooling -> Normalize")
    pooling = read_json(directory / "1_Pooling" / "config.json")
    if not isinstance(pooling, dict) or pooling.get("pooling_mode_mean_tokens") is not True:
        raise EncoderError("1_Pooling/config.json is not mean pooling")
    others = [
        k
        for k, v in pooling.items()
        if k.startswith("pooling_mode_") and k != "pooling_mode_mean_tokens" and v
    ]
    if others:
        raise EncoderError(f"1_Pooling/config.json enables other pooling modes {others}")
    hidden = int(cfg.get("hidden_size", 0))
    if int(pooling.get("word_embedding_dimension", -1)) != hidden or hidden < 1:
        raise EncoderError("pooling dimension differs from the encoder's hidden size")
    sbert = read_json(directory / "sentence_bert_config.json")
    default_len = int(sbert.get("max_seq_length", 0)) if isinstance(sbert, dict) else 0
    max_pos = int(cfg.get("max_position_embeddings", 0))
    if not (2 < int(max_seq_length) <= max_pos):
        raise EncoderError(
            f"max_seq_length {max_seq_length} must be in 3..{max_pos} (max_position_embeddings)"
        )
    return {"dim": hidden, "max_position_embeddings": max_pos, "model_default_max_seq_length": default_len}


def identity(source: EncoderSource, max_seq_length: int) -> dict[str, Any]:
    """`encoder.json`: what the comparison model's frozen encoder is (no data facts)."""
    facts = _check_configs(source.directory, max_seq_length)
    return {
        "version": ENCODER_VERSION,
        "asset_id": source.asset_id,
        "manifest_digest": source.manifest_digest,
        "source_url": source.source_url,
        "revision": source.revision,
        "license": source.license,
        "files": dict(sorted(source.files.items())),
        "weights_digest": source.files[WEIGHTS],
        "max_seq_length": int(max_seq_length),
        **facts,
        "pooling": POOLING,
        "normalize": NORMALIZE,
        "forward": "one_text_per_pass",
        "torch_threads": TORCH_THREADS,
        "device": "cpu",
        "frozen": True,
    }


def identity_digest(doc: Mapping[str, Any]) -> str:
    return digest_json(dict(doc))


@contextmanager
def scoped_env(values: Mapping[str, str]) -> Iterator[None]:
    """Set environment variables for the block and restore the previous values (or absence)."""
    before = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextmanager
def torch_threads(torch: Any, n: int) -> Iterator[None]:
    """Run the block with `n` intra-op threads and restore the previous count afterwards."""
    before = int(torch.get_num_threads())
    if before != n:
        torch.set_num_threads(n)
    try:
        yield
    finally:
        if int(torch.get_num_threads()) != before:
            torch.set_num_threads(before)


class Encoder:
    """The frozen encoder loaded from a directory holding exactly the files of `doc["files"]`."""

    def __init__(self, directory: Path, doc: Mapping[str, Any]) -> None:
        if doc.get("version") != ENCODER_VERSION:
            raise EncoderError(f"encoder.json version {doc.get('version')!r} is not {ENCODER_VERSION}")
        if (doc.get("pooling"), doc.get("normalize"), doc.get("torch_threads")) != (
            POOLING,
            NORMALIZE,
            TORCH_THREADS,
        ):
            raise EncoderError("encoder.json pooling / normalisation / threads are not supported")
        files = doc.get("files")
        if not isinstance(files, Mapping) or sorted(files) != sorted(ENCODER_FILES):
            raise EncoderError("encoder.json does not list exactly the encoder files")
        for rel, digest in files.items():
            p = directory / rel
            if not p.is_file() or digest_file(p) != digest:
                raise EncoderError(f"encoder file {rel} is missing or does not match its digest")
        if files[WEIGHTS] != doc.get("weights_digest"):
            raise EncoderError("encoder.json weights digest disagrees with its file list")
        self.max_seq_length = int(doc["max_seq_length"])
        facts = _check_configs(directory, self.max_seq_length)
        self.dim = int(facts["dim"])
        if int(doc.get("dim", -1)) != self.dim:
            raise EncoderError("encoder.json dim disagrees with config.json")
        self.doc = dict(doc)
        self._lock = threading.Lock()
        with scoped_env(OFFLINE_ENV):
            self._tok, self._count, self._torch, self._model = self._build(directory)

    def _build(self, directory: Path) -> tuple[Any, Any, Any, Any]:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
        tok.no_padding()
        tok.enable_truncation(max_length=self.max_seq_length)
        count = Tokenizer.from_file(str(directory / "tokenizer.json"))
        count.no_padding()
        count.no_truncation()

        import torch
        from safetensors.torch import load_file
        from transformers import BertConfig, BertModel

        config = BertConfig.from_json_file(str(directory / "config.json"))
        with torch_threads(torch, TORCH_THREADS):
            model = BertModel(config, add_pooling_layer=True)
        state = load_file(str(directory / WEIGHTS), device="cpu")
        unexpected = sorted(set(state) - set(model.state_dict()) - IGNORED_WEIGHT_KEYS)
        if unexpected:
            raise EncoderError(f"{len(unexpected)} weight tensors are not part of the BERT encoder")
        try:
            model.load_state_dict(
                {k: v for k, v in state.items() if k not in IGNORED_WEIGHT_KEYS}, strict=True
            )
        except RuntimeError as exc:
            raise EncoderError(f"weights do not fit the encoder config ({type(exc).__name__})") from None
        model.eval()  # type: ignore[no-untyped-call]
        for p in model.parameters():
            p.requires_grad_(False)
        return tok, count, torch, model

    @classmethod
    def from_source(
        cls, source: EncoderSource, directory: Path, max_seq_length: int
    ) -> tuple[Encoder, dict[str, Any]]:
        """Copy the verified source files into `directory` and load the copy."""
        doc = identity(source, max_seq_length)
        source.copy_to(directory)
        return cls(directory, doc), doc

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """(n, dim) float64 embeddings, one forward pass per text."""
        torch = self._torch
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        # one intra-op thread while encoding (deterministic whatever the process uses), then restored
        with self._lock, torch_threads(torch, TORCH_THREADS), torch.inference_mode():
            for i, text in enumerate(texts):
                enc = self._tok.encode(text)
                ids = torch.tensor([enc.ids], dtype=torch.long)
                mask = torch.tensor([enc.attention_mask], dtype=torch.long)
                types = torch.tensor([enc.type_ids], dtype=torch.long)
                hidden = self._model(
                    input_ids=ids, attention_mask=mask, token_type_ids=types
                ).last_hidden_state
                m = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
                vec = torch.nn.functional.normalize(pooled, p=2, dim=1)
                out[i] = vec[0].numpy().astype(np.float64)
        return out

    def token_counts(self, texts: Sequence[str]) -> np.ndarray:
        """Tokens per text before truncation (special tokens included)."""
        with self._lock:
            return np.asarray([len(self._count.encode(t).ids) for t in texts], dtype=np.int64)

    def truncated(self, texts: Sequence[str]) -> np.ndarray:
        return self.token_counts(texts) > self.max_seq_length


def truncation_facts(encoder: Encoder, texts: Sequence[str]) -> dict[str, Any]:
    """Aggregates only: how many texts the token limit truncates."""
    counts = encoder.token_counts(texts)
    n = int(counts.size)
    cut = int((counts > encoder.max_seq_length).sum())
    return {
        "rows": n,
        "truncated": cut,
        "truncation_rate": (cut / n) if n else None,
        "max_seq_length": encoder.max_seq_length,
        "tokens_p50": float(np.percentile(counts, 50)) if n else None,
        "tokens_p99": float(np.percentile(counts, 99)) if n else None,
    }
