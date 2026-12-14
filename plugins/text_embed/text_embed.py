"""A fixed text encoder as a plugin of Quick modeling: texts in, one embedding per text out (task D07,
ADR-0087 decision 5, design 19 §4).

The plugin host starts this file in a separate process (`python -I -S -B`, `environment = "project"`: the
host puts the site-packages directory of the factory's locked environment on the path, which provides numpy,
scipy and threadpoolctl; the factory's own package is not on the path by default, and this file does not
import it). The process is DECLARED network-free and reviewed: the manifest says `network = false` and this
file imports no networking module and opens no socket, but the host does not block sockets, so this is not
enforced (the control is a person reading this code and approving its digest). It exchanges files only, in
its input and output directories.

Inputs (all of them, no other file):

- `config.json`: `{"op": "embed", "threads": int}`.
- `model.npz`: one member `blob`, a `uint8` vector holding the BYTES OF `model.safetensors` (the host only
  carries json, Parquet and npz files, so the caller wraps the verified file; this plugin parses the framing).
- `model_config.json`: the encoder's `config.json` as downloaded.
- `tokenizer.json`: the encoder's `tokenizer.json` as downloaded.
- `texts.json`: `{"texts": [str | null, ...]}` (a `null` is embedded as the empty text).

Outputs: `result.json` always, `embeddings.npz` (member `embeddings`: float32 (n, dim)) on success.
`result.json` is `{"status": "ok", "n_texts": int, "dim": int, "n_missing": int, "max_tokens": int}` or
`{"status": "refused", "code": <one of REFUSAL_CODES>}`: a refusal is a rule of this plugin that the input
breaks (it is reported with a closed code and exit code 0; nothing is truncated or guessed). A crash or an
unexpected input (a wrong member, a non-finite result) exits nonzero. Nothing is printed, and no text or
embedding value is written anywhere but `embeddings.npz`.

Supported encoder (everything else is refused with the code in brackets):

- `model_config.json`: `model_type` is `"bert"`, `hidden_act` is `"gelu"` (the exact, erf form), the position
  embeddings are absolute, it is not a decoder, and it has no `auto_map`, `trust_remote_code` or
  `custom_pipelines` key anywhere in it. `hidden_size <= 1024`, `num_hidden_layers <= 24`, a head count that
  divides `hidden_size`, `vocab_size <= 250000`. [encoder_config]
- `model.safetensors`: the tensors of a BERT encoder under their Hugging Face names (optionally all prefixed
  `bert.`; `LayerNorm.weight` / `LayerNorm.bias`), dtype F32, F16 or BF16, each of exactly the shape the
  config implies; the only other tensors allowed are `pooler.*`, `cls.*` and `embeddings.position_ids`
  (read for framing, never used). The safetensors framing is checked (header size, every offset and length
  inside the data, no overlap). Pickle is never read. [encoder_weights]
- `tokenizer.json`: a WordPiece tokenizer with `normalizer` type `BertNormalizer`, `pre_tokenizer` type
  `BertPreTokenizer`, `model.type` `WordPiece` (a `vocab` of at most `vocab_size` ids, an `unk_token` in it,
  `continuing_subword_prefix`, `max_input_chars_per_word`) and a `post_processor` that wraps one sentence as
  `[CLS] A [SEP]` (`TemplateProcessing` or `BertProcessing`, ids equal to the vocabulary's). Other keys
  (`truncation`, `padding`, `added_tokens`, `decoder`) are ignored; a special token written inside a text is
  tokenized as ordinary text. [encoder_tokenizer]

The embedding of a text: BERT tokens (WordPiece, `[CLS]` ... `[SEP]`), the encoder's hidden states (float32,
no dropout), the mean over all tokens, then scaled to unit L2 norm (an all-zero vector stays zero). Texts are
processed in batches of equal token length, so there is no padding and no attention mask, and the embedding
of a text does not depend on the other texts of the call.

Bounds (refused, never truncated or skipped): at most `MAX_TEXTS` texts per call [too_many_texts], at most
`MAX_TEXT_CHARS` characters per text [text_too_long], at most `min(max_position_embeddings, MAX_TOKENS)`
tokens per text including `[CLS]` and `[SEP]` [text_too_many_tokens].
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

MAX_TEXTS = 5000
MAX_TEXT_CHARS = 4000
MAX_TOKENS = 512
MAX_HIDDEN = 1024
MAX_LAYERS = 24
MAX_VOCAB = 250_000
MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_TENSORS = 5000
MAX_THREADS = 64
BATCH = 32
REFUSAL_CODES = (
    "encoder_config",
    "encoder_weights",
    "encoder_tokenizer",
    "too_many_texts",
    "text_too_long",
    "text_too_many_tokens",
)
FORBIDDEN_KEYS = frozenset({"auto_map", "trust_remote_code", "custom_pipelines"})
_NAME = re.compile(r"[A-Za-z0-9_.]{1,200}")


class Refused(Exception):
    """An input this plugin does not accept: `code` is one of REFUSAL_CODES (never a value or a text)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class Unexpected(Exception):
    """A wrong call of the plugin itself (a missing or malformed file of the exchange): exit code 3."""


# ------------------------------------------------------------------------------------------- files


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("a duplicate key")
        out[key] = value
    return out


def _read_json(path: Path, code: str | None = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object)
    except (OSError, ValueError, RecursionError):
        if code is not None:
            raise Refused(code) from None
        raise Unexpected(f"{path.name}: not readable JSON") from None


def _walk_forbidden(value: Any, depth: int = 0) -> bool:
    if depth > 100:
        raise RecursionError
    if isinstance(value, dict):
        return any(k in FORBIDDEN_KEYS or _walk_forbidden(v, depth + 1) for k, v in value.items())
    if isinstance(value, list):
        return any(_walk_forbidden(v, depth + 1) for v in value)
    return False


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")


def _read_config(in_dir: Path) -> int:
    raw = _read_json(in_dir / "config.json")
    if not isinstance(raw, dict) or set(raw) != {"op", "threads"} or raw["op"] != "embed":
        raise Unexpected("config")
    threads = raw["threads"]
    if not isinstance(threads, int) or isinstance(threads, bool) or not 1 <= threads <= MAX_THREADS:
        raise Unexpected("config.threads")
    return threads


def _read_texts(in_dir: Path) -> list[str | None]:
    raw = _read_json(in_dir / "texts.json")
    if not isinstance(raw, dict) or set(raw) != {"texts"} or not isinstance(raw["texts"], list):
        raise Unexpected("texts")
    texts = raw["texts"]
    if not texts:
        raise Unexpected("texts: none")
    if len(texts) > MAX_TEXTS:
        raise Refused("too_many_texts")
    for item in texts:
        if item is not None and not isinstance(item, str):
            raise Unexpected("texts: a cell is not text")
        if item is not None and len(item) > MAX_TEXT_CHARS:
            raise Refused("text_too_long")
    return texts


# --------------------------------------------------------------------------------- the model config


class Config:
    """The fields of a supported BERT `config.json`, validated."""

    def __init__(self, raw: Any) -> None:
        if not isinstance(raw, dict):
            raise Refused("encoder_config")
        try:
            if _walk_forbidden(raw):
                raise Refused("encoder_config")
        except RecursionError:
            raise Refused("encoder_config") from None
        if raw.get("model_type") != "bert" or raw.get("hidden_act", "gelu") != "gelu":
            raise Refused("encoder_config")
        if raw.get("position_embedding_type", "absolute") != "absolute" or raw.get("is_decoder", False):
            raise Refused("encoder_config")
        if raw.get("add_cross_attention", False):
            raise Refused("encoder_config")
        self.hidden = _int(raw, "hidden_size", 1, MAX_HIDDEN)
        self.layers = _int(raw, "num_hidden_layers", 1, MAX_LAYERS)
        self.heads = _int(raw, "num_attention_heads", 1, MAX_HIDDEN)
        self.inter = _int(raw, "intermediate_size", 1, 8 * MAX_HIDDEN)
        self.vocab = _int(raw, "vocab_size", 1, MAX_VOCAB)
        self.positions = _int(raw, "max_position_embeddings", 3, 1 << 20)
        self.types = _int(raw, "type_vocab_size", 1, 64) if "type_vocab_size" in raw else 2
        eps = raw.get("layer_norm_eps", 1e-12)
        if isinstance(eps, bool) or not isinstance(eps, int | float) or not 0 < eps < 1e-2:
            raise Refused("encoder_config")
        self.eps = float(eps)
        if self.hidden % self.heads != 0:
            raise Refused("encoder_config")
        self.max_tokens = min(self.positions, MAX_TOKENS)


def _int(raw: dict[str, Any], key: str, low: int, high: int) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise Refused("encoder_config")
    return value


# -------------------------------------------------------------------------------------- safetensors

_DTYPES = {"F32": 4, "F16": 2, "BF16": 2}


def _tensors(blob: np.ndarray, cfg: Config) -> tuple[dict[str, np.ndarray], str]:
    """(the tensors of the BERT encoder as float32, their name prefix), from the bytes of a safetensors file
    (framing checked)."""
    if blob.dtype != np.uint8 or blob.ndim != 1 or len(blob) < 10:
        raise Refused("encoder_weights")
    size = len(blob)
    head_len = int.from_bytes(bytes(blob[:8]), "little")
    if head_len < 2 or head_len > MAX_HEADER_BYTES or 8 + head_len > size:
        raise Refused("encoder_weights")
    try:
        header = json.loads(bytes(blob[8 : 8 + head_len]).decode("utf-8"), object_pairs_hook=_strict_object)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise Refused("encoder_weights") from None
    if not isinstance(header, dict):
        raise Refused("encoder_weights")
    header.pop("__metadata__", None)
    if len(header) > MAX_TENSORS:
        raise Refused("encoder_weights")
    data = blob[8 + head_len :]
    spans = sorted(_span(name, info, len(data)) for name, info in header.items())
    if any(b > c for (_, b), (c, _) in itertools.pairwise(spans)):
        raise Refused("encoder_weights")  # two tensors overlap
    prefix = _prefix(header)
    wanted = _expected_shapes(cfg, prefix)
    for name in header:
        if name not in wanted and not _ignored(name, prefix):
            raise Refused("encoder_weights")
    out: dict[str, np.ndarray] = {}
    for name, shape in wanted.items():
        info = header.get(name)
        if info is None or info["dtype"] not in _DTYPES or tuple(info["shape"]) != shape:
            raise Refused("encoder_weights")
        start, end = info["data_offsets"]
        out[name] = _decode(data[start:end], info["dtype"], shape)
    return out, prefix


def _span(name: str, info: Any, data_len: int) -> tuple[int, int]:
    if (
        not _NAME.fullmatch(name)
        or not isinstance(info, dict)
        or set(info) != {"dtype", "shape", "data_offsets"}
    ):
        raise Refused("encoder_weights")
    shape, offsets, dtype = info["shape"], info["data_offsets"], info["dtype"]
    if not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(offsets, list):
        raise Refused("encoder_weights")
    if len(offsets) != 2 or len(shape) > 8:
        raise Refused("encoder_weights")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in [*shape, *offsets]):
        raise Refused("encoder_weights")
    start, end = offsets
    if start > end or end > data_len:
        raise Refused("encoder_weights")
    if dtype in _DTYPES and math.prod(shape) * _DTYPES[dtype] != end - start:
        raise Refused("encoder_weights")
    return start, end


def _prefix(header: dict[str, Any]) -> str:
    if "embeddings.word_embeddings.weight" in header:
        return ""
    if "bert.embeddings.word_embeddings.weight" in header:
        return "bert."
    raise Refused("encoder_weights")


def _ignored(name: str, prefix: str) -> bool:
    return name.startswith((f"{prefix}pooler.", "cls.")) or name == f"{prefix}embeddings.position_ids"


def _expected_shapes(cfg: Config, p: str) -> dict[str, tuple[int, ...]]:
    h, i = cfg.hidden, cfg.inter
    shapes: dict[str, tuple[int, ...]] = {
        f"{p}embeddings.word_embeddings.weight": (cfg.vocab, h),
        f"{p}embeddings.position_embeddings.weight": (cfg.positions, h),
        f"{p}embeddings.token_type_embeddings.weight": (cfg.types, h),
        f"{p}embeddings.LayerNorm.weight": (h,),
        f"{p}embeddings.LayerNorm.bias": (h,),
    }
    for k in range(cfg.layers):
        base = f"{p}encoder.layer.{k}."
        for part in ("attention.self.query", "attention.self.key", "attention.self.value"):
            shapes[f"{base}{part}.weight"] = (h, h)
            shapes[f"{base}{part}.bias"] = (h,)
        shapes[f"{base}attention.output.dense.weight"] = (h, h)
        shapes[f"{base}attention.output.dense.bias"] = (h,)
        shapes[f"{base}attention.output.LayerNorm.weight"] = (h,)
        shapes[f"{base}attention.output.LayerNorm.bias"] = (h,)
        shapes[f"{base}intermediate.dense.weight"] = (i, h)
        shapes[f"{base}intermediate.dense.bias"] = (i,)
        shapes[f"{base}output.dense.weight"] = (h, i)
        shapes[f"{base}output.dense.bias"] = (h,)
        shapes[f"{base}output.LayerNorm.weight"] = (h,)
        shapes[f"{base}output.LayerNorm.bias"] = (h,)
    return shapes


def _decode(raw: np.ndarray, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    buffer = np.ascontiguousarray(raw)
    if dtype == "F32":
        values = buffer.view("<f4").astype(np.float32)
    elif dtype == "F16":
        values = buffer.view("<f2").astype(np.float32)
    else:  # BF16: the high half of a float32
        values = (buffer.view("<u2").astype(np.uint32) << 16).view(np.float32)
    values = values.reshape(shape)
    if not np.isfinite(values).all():
        raise Refused("encoder_weights")
    return values


# ---------------------------------------------------------------------------------------- tokenizer

_CJK = (
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0xF900, 0xFAFF),
    (0x2F800, 0x2FA1F),
)


def _is_cjk(cp: int) -> bool:
    return any(low <= cp <= high for low, high in _CJK)


def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_space(ch: str) -> bool:
    return ch in " \t\n\r" or unicodedata.category(ch) == "Zs"


class Tokenizer:
    """BERT's basic tokenization and WordPiece, from a `tokenizer.json` of the supported shape."""

    def __init__(self, raw: Any, vocab_size: int) -> None:
        try:
            self._load(raw, vocab_size)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError, RecursionError):
            raise Refused("encoder_tokenizer") from None

    def _load(self, raw: Any, vocab_size: int) -> None:
        if not isinstance(raw, dict) or _walk_forbidden(raw):
            raise Refused("encoder_tokenizer")
        norm = raw["normalizer"]
        if not isinstance(norm, dict) or norm.get("type") != "BertNormalizer":
            raise Refused("encoder_tokenizer")
        self.clean_text = _flag(norm, "clean_text", True)
        self.chinese = _flag(norm, "handle_chinese_chars", True)
        self.lowercase = _flag(norm, "lowercase", True)
        strip = norm.get("strip_accents")
        if strip is not None and not isinstance(strip, bool):
            raise Refused("encoder_tokenizer")
        self.strip_accents = self.lowercase if strip is None else strip
        pre = raw["pre_tokenizer"]
        if not isinstance(pre, dict) or pre.get("type") != "BertPreTokenizer":
            raise Refused("encoder_tokenizer")
        model = raw["model"]
        if not isinstance(model, dict) or model.get("type") != "WordPiece":
            raise Refused("encoder_tokenizer")
        vocab = model["vocab"]
        if not isinstance(vocab, dict) or not 1 <= len(vocab) <= vocab_size:
            raise Refused("encoder_tokenizer")
        ids = list(vocab.values())
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < vocab_size for v in ids):
            raise Refused("encoder_tokenizer")
        if len(set(ids)) != len(ids):
            raise Refused("encoder_tokenizer")
        self.vocab: dict[str, int] = vocab
        unk = model["unk_token"]
        if not isinstance(unk, str) or unk not in vocab:
            raise Refused("encoder_tokenizer")
        self.unk = vocab[unk]
        self.prefix = model.get("continuing_subword_prefix", "##")
        self.max_word = model.get("max_input_chars_per_word", 100)
        if (
            not isinstance(self.prefix, str)
            or isinstance(self.max_word, bool)
            or not isinstance(self.max_word, int)
        ):
            raise Refused("encoder_tokenizer")
        self.cls, self.sep = _wrap_ids(raw["post_processor"], vocab)

    # ---- the text to token ids
    def _normalize(self, text: str) -> str:
        out: list[str] = []
        for ch in text:
            cp = ord(ch)
            if self.clean_text:
                if cp == 0 or cp == 0xFFFD:
                    continue
                if _is_space(ch):
                    out.append(" ")
                    continue
                if unicodedata.category(ch).startswith("C"):
                    continue
            if self.chinese and _is_cjk(cp):
                out.extend((" ", ch, " "))
            else:
                out.append(ch)
        text = "".join(out)
        if self.lowercase:
            text = text.lower()
        if self.strip_accents:
            text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
        return text

    @staticmethod
    def _words(text: str) -> list[str]:
        words: list[str] = []
        for chunk in text.split():
            current: list[str] = []
            for ch in chunk:
                if _is_punct(ch):
                    if current:
                        words.append("".join(current))
                        current = []
                    words.append(ch)
                else:
                    current.append(ch)
            if current:
                words.append("".join(current))
        return words

    def _wordpiece(self, word: str) -> list[int]:
        if len(word) > self.max_word:
            return [self.unk]
        pieces: list[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            found: int | None = None
            while start < end:
                piece = word[start:end]
                if start > 0:
                    piece = self.prefix + piece
                if piece in self.vocab:
                    found = self.vocab[piece]
                    break
                end -= 1
            if found is None:
                return [self.unk]
            pieces.append(found)
            start = end
        return pieces

    def encode(self, text: str) -> list[int]:
        """`[CLS]`, the word pieces of every word, `[SEP]`."""
        ids = [self.cls]
        for word in self._words(self._normalize(text)):
            ids.extend(self._wordpiece(word))
        ids.append(self.sep)
        return ids


def _flag(doc: dict[str, Any], key: str, default: bool) -> bool:
    value = doc.get(key, default)
    if not isinstance(value, bool):
        raise Refused("encoder_tokenizer")
    return value


def _wrap_ids(post: Any, vocab: dict[str, int]) -> tuple[int, int]:
    """The `[CLS]` and `[SEP]` ids of a post-processor that wraps one sentence as `[CLS] A [SEP]`."""
    if not isinstance(post, dict):
        raise Refused("encoder_tokenizer")
    kind = post.get("type")
    if kind == "BertProcessing":
        sep, cls = post["sep"], post["cls"]
        names = (cls[0], sep[0])
        ids = (cls[1], sep[1])
    elif kind == "TemplateProcessing":
        single = post["single"]
        if not (
            isinstance(single, list)
            and len(single) == 3
            and set(single[0]) == {"SpecialToken"}
            and single[1] == {"Sequence": {"id": "A", "type_id": 0}}
            and set(single[2]) == {"SpecialToken"}
            and single[0]["SpecialToken"].get("type_id", 0) == 0
            and single[2]["SpecialToken"].get("type_id", 0) == 0
        ):
            raise Refused("encoder_tokenizer")
        special = post["special_tokens"]
        names = (single[0]["SpecialToken"]["id"], single[2]["SpecialToken"]["id"])
        if any(len(special[n]["ids"]) != 1 for n in names):
            raise Refused("encoder_tokenizer")
        ids = tuple(special[n]["ids"][0] for n in names)
    else:
        raise Refused("encoder_tokenizer")
    if tuple(names) != ("[CLS]", "[SEP]"):
        raise Refused("encoder_tokenizer")
    if any(vocab.get(n) != i for n, i in zip(names, ids, strict=True)):
        raise Refused("encoder_tokenizer")
    return int(ids[0]), int(ids[1])


# ------------------------------------------------------------------------------------------ the model


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(axis=-1, keepdims=True)
    return centered / np.sqrt(var + np.float32(eps)) * weight + bias


class Encoder:
    """The forward pass of a BERT encoder in numpy (float32)."""

    def __init__(self, cfg: Config, tensors: dict[str, np.ndarray], prefix: str) -> None:
        from scipy.special import erf  # exact (erf) GELU; scipy is a dependency of the locked environment

        self._erf = erf
        self.cfg = cfg
        self.t = tensors
        self.p = prefix

    def _gelu(self, x: np.ndarray) -> np.ndarray:
        inner = self._erf(x * np.float32(1 / math.sqrt(2)))
        return (x * np.float32(0.5) * (np.float32(1.0) + inner)).astype(np.float32)

    def _dense(self, x: np.ndarray, name: str) -> np.ndarray:
        return x @ self.t[f"{name}.weight"].T + self.t[f"{name}.bias"]

    def forward(self, ids: np.ndarray) -> np.ndarray:
        """Hidden states (batch, length, hidden) of a batch of token ids of one length (no padding)."""
        cfg, p, t = self.cfg, self.p, self.t
        batch, length = ids.shape
        x = (
            t[f"{p}embeddings.word_embeddings.weight"][ids]
            + t[f"{p}embeddings.position_embeddings.weight"][:length][None, :, :]
            + t[f"{p}embeddings.token_type_embeddings.weight"][0][None, None, :]
        )
        x = _layer_norm(x, t[f"{p}embeddings.LayerNorm.weight"], t[f"{p}embeddings.LayerNorm.bias"], cfg.eps)
        heads, size = cfg.heads, cfg.hidden // cfg.heads
        for k in range(cfg.layers):
            base = f"{p}encoder.layer.{k}"

            def split(y: np.ndarray) -> np.ndarray:
                return y.reshape(batch, length, heads, size).transpose(0, 2, 1, 3)

            q = split(self._dense(x, f"{base}.attention.self.query"))
            key = split(self._dense(x, f"{base}.attention.self.key"))
            v = split(self._dense(x, f"{base}.attention.self.value"))
            scores = (q @ key.transpose(0, 1, 3, 2)) * np.float32(1.0 / math.sqrt(size))
            scores = scores - scores.max(axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights = weights / weights.sum(axis=-1, keepdims=True)
            context = (weights @ v).transpose(0, 2, 1, 3).reshape(batch, length, cfg.hidden)
            attended = self._dense(context, f"{base}.attention.output.dense")
            x = _layer_norm(
                attended + x,
                t[f"{base}.attention.output.LayerNorm.weight"],
                t[f"{base}.attention.output.LayerNorm.bias"],
                cfg.eps,
            )
            hidden = self._gelu(self._dense(x, f"{base}.intermediate.dense"))
            x = _layer_norm(
                self._dense(hidden, f"{base}.output.dense") + x,
                t[f"{base}.output.LayerNorm.weight"],
                t[f"{base}.output.LayerNorm.bias"],
                cfg.eps,
            )
        return x.astype(np.float32)


def embed(encoder: Encoder, tokenizer: Tokenizer, texts: list[str | None]) -> tuple[np.ndarray, int]:
    """(embeddings (n, hidden) float32, the longest token count). Batches of equal length: no padding."""
    cfg = encoder.cfg
    encoded = [tokenizer.encode(text or "") for text in texts]
    longest = max(len(e) for e in encoded)
    if longest > cfg.max_tokens:
        raise Refused("text_too_many_tokens")
    by_length: dict[int, list[int]] = {}
    for index, ids in enumerate(encoded):
        by_length.setdefault(len(ids), []).append(index)
    out = np.zeros((len(texts), cfg.hidden), dtype=np.float32)
    for length in sorted(by_length):
        members = by_length[length]
        for start in range(0, len(members), BATCH):
            chunk = members[start : start + BATCH]
            ids = np.asarray([encoded[i] for i in chunk], dtype=np.int64)
            pooled = encoder.forward(ids).mean(axis=1)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = np.where(norms > 0, pooled / np.where(norms > 0, norms, 1.0), pooled)
            out[chunk] = pooled.astype(np.float32)
    if not np.isfinite(out).all():
        raise Unexpected("non-finite embedding")
    return out, longest


# ------------------------------------------------------------------------------------------- main


def _load_blob(in_dir: Path) -> np.ndarray:
    try:
        with np.load(in_dir / "model.npz", allow_pickle=False) as archive:
            if archive.files != ["blob"]:
                raise Unexpected("model.npz members")
            return np.asarray(archive["blob"])
    except (OSError, ValueError):
        raise Unexpected("model.npz") from None


def run(in_dir: Path, out_dir: Path) -> None:
    threads = _read_config(in_dir)
    try:
        texts = _read_texts(in_dir)
        cfg = Config(_read_json(in_dir / "model_config.json", "encoder_config"))
        tokenizer = Tokenizer(_read_json(in_dir / "tokenizer.json", "encoder_tokenizer"), cfg.vocab)
        tensors, prefix = _tensors(_load_blob(in_dir), cfg)
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=threads):
            embeddings, longest = embed(Encoder(cfg, tensors, prefix), tokenizer, texts)
    except Refused as refusal:
        _write_json(out_dir / "result.json", {"status": "refused", "code": refusal.code})
        return
    np.savez(out_dir / "embeddings.npz", embeddings=embeddings)
    _write_json(
        out_dir / "result.json",
        {
            "status": "ok",
            "n_texts": len(texts),
            "dim": int(embeddings.shape[1]),
            "n_missing": sum(1 for t in texts if t is None),
            "max_tokens": int(longest),
        },
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="text-embed")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        run(Path(args.input_dir), Path(args.output_dir))
    except Unexpected as exc:
        sys.stderr.write(f"unexpected input: {exc}\n")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
