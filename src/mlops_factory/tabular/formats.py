"""Strict, pure-Python validation of native model bytes BEFORE a native library parses them (M01).

Why: measured on xgboost 3.4.1 / lightgbm 4.7.0, a truncated or corrupted model file does not always
raise. Truncated LightGBM text aborts the process (exit 134, a C++ exception inside an OpenMP region)
and a truncated UBJSON file killed it with SIGBUS (exit 138). A refusal must be an exception, so the
bytes are parsed here first, as data, with bounds on every length, and only a complete well-formed
file reaches the library:

- XGBoost JSON: `json.loads`; UBJSON: a complete parser of the UBJSON draft 12 subset XGBoost writes
  (no trailing bytes, depth limit, every length checked against the bytes left); then the same
  structure check (`learner`, `version`, gradient booster `gbtree`).
- LightGBM text: header keys, `tree_sizes` against the real tree blocks, the trailer, and per tree the
  array lengths, child/feature indices, no categorical splits, and a connected acyclic tree (a cycle
  would hang prediction).

This reduces, but cannot prove away, the risk of a hostile file reaching a native parser. A candidate
bundle pins the file digest (`io.load_model(expected_digest=...)`), which is the control for files
that were not produced by this package.
"""

from __future__ import annotations

import json
import os
import re
import stat
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from mlops_factory.canonical import digest_bytes
from mlops_factory.interfaces.predictor import PredictorLoadError

_MAX_DEPTH: Final = 32


class ModelFormatError(PredictorLoadError):
    """A model file is not an accepted native file (wrong, corrupt, foreign or oversized)."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"model file refused [{reason}]: {detail}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.reason, self.detail))


def _corrupt(detail: str) -> ModelFormatError:
    return ModelFormatError("corrupt", detail)


# --------------------------------------------------------------------------------------- UBJSON

_FIXED: Final[dict[int, tuple[str | None, int]]] = {
    ord("i"): (">b", 1),
    ord("U"): (">B", 1),
    ord("I"): (">h", 2),
    ord("l"): (">i", 4),
    ord("L"): (">q", 8),
    ord("d"): (">f", 4),
    ord("D"): (">d", 8),
    ord("C"): (None, 1),
}
_NP_DTYPES: Final[dict[int, str]] = {
    ord("i"): ">i1",
    ord("U"): ">u1",
    ord("I"): ">i2",
    ord("l"): ">i4",
    ord("L"): ">i8",
    ord("d"): ">f4",
    ord("D"): ">f8",
}
_INT_MARKERS: Final = frozenset(ord(c) for c in "iUIlL")
_NO_PAYLOAD: Final = frozenset(ord(c) for c in "ZTF")


class _Typed:
    """A UBJSON optimised numeric array: a read-only view of the bytes, nothing is copied."""

    def __init__(self, values: np.ndarray[Any, Any]) -> None:
        self.values = values


class _Ubjson:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def _need(self, n: int) -> int:
        if n < 0 or self.pos + n > len(self.data):
            raise _corrupt("UBJSON ends before the value is complete")
        start = self.pos
        self.pos += n
        return start

    def _marker(self) -> int:
        return self.data[self._need(1)]

    def _peek(self) -> int:
        if self.pos >= len(self.data):
            raise _corrupt("UBJSON ends inside a container")
        return self.data[self.pos]

    def _length(self) -> int:
        marker = self._marker()
        if marker not in _INT_MARKERS:
            raise _corrupt("UBJSON length is not an integer")
        value = self._scalar(marker)
        if not isinstance(value, int) or value < 0 or value > len(self.data):
            raise _corrupt("UBJSON length is negative or larger than the file")
        return value

    def _scalar(self, marker: int) -> Any:
        fmt, size = _FIXED[marker]
        start = self._need(size)
        raw = self.data[start : start + size]
        if fmt is None:
            return raw.decode("latin-1")
        return struct.unpack(fmt, raw)[0]

    def _string(self) -> str:
        size = self._length()
        start = self._need(size)
        try:
            return self.data[start : start + size].decode("utf-8")
        except UnicodeDecodeError:
            raise _corrupt("UBJSON string is not UTF-8") from None

    def _container_header(self) -> tuple[int | None, int | None]:
        """(element type marker or None, count or None) of an optimised container."""
        element: int | None = None
        count: int | None = None
        if self._peek() == ord("$"):
            self._marker()
            element = self._marker()
            if self._marker() != ord("#"):
                raise _corrupt("UBJSON typed container has no count")
            count = self._length()
        elif self._peek() == ord("#"):
            self._marker()
            count = self._length()
        return element, count

    def value(self, marker: int, depth: int = 0) -> Any:
        if depth > _MAX_DEPTH:
            raise _corrupt("UBJSON is nested too deeply")
        if marker in _FIXED:
            return self._scalar(marker)
        if marker == ord("Z"):
            return None
        if marker == ord("T"):
            return True
        if marker == ord("F"):
            return False
        if marker in (ord("S"), ord("H")):
            return self._string()
        if marker == ord("["):
            return self._array(depth)
        if marker == ord("{"):
            return self._object(depth)
        raise _corrupt(f"UBJSON marker {marker!r} is not accepted")

    def _array(self, depth: int) -> Any:
        element, count = self._container_header()
        if count is None:
            items: list[Any] = []
            while self._peek() != ord("]"):
                items.append(self.value(self._marker(), depth + 1))
            self._marker()
            return items
        if element in _FIXED:
            _, size = _FIXED[element]
            start = self._need(count * size)
            dtype = _NP_DTYPES.get(element)
            if dtype is None:  # 'C' characters: counted, not used
                return _Typed(np.zeros(count))
            return _Typed(np.frombuffer(self.data, dtype=dtype, count=count, offset=start))
        if element in _NO_PAYLOAD:
            if count > len(self.data):
                raise _corrupt("UBJSON array count is larger than the file")
            return _Typed(np.zeros(count))
        return [
            self.value(element if element is not None else self._marker(), depth + 1) for _ in range(count)
        ]

    def _object(self, depth: int) -> dict[str, Any]:
        element, count = self._container_header()
        out: dict[str, Any] = {}

        def read_pair() -> None:
            key = self._string()
            if key in out:
                raise _corrupt(f"UBJSON object repeats the key {key!r}")
            out[key] = self.value(element if element is not None else self._marker(), depth + 1)

        if count is None:
            while self._peek() != ord("}"):
                read_pair()
            self._marker()
        else:
            for _ in range(count):
                read_pair()
        return out

    def parse(self) -> Any:
        if self._marker() != ord("{"):
            raise _corrupt("UBJSON model does not start with an object")
        document = self._object(0)
        if self.pos != len(self.data):
            raise _corrupt("UBJSON has bytes after the document")
        return document


# ----------------------------------------------------------------------------------- XGBoost
#
# Allowlist, not denylist: the loader reads every field below, so each one is checked to the exact
# value (or bounded range) xgboost 3.x writes for the models this package trains (single-output gbtree,
# numeric splits). Unknown keys are refused. A reviewer reproduced a segfault from an unvalidated
# `tree_param.size_leaf_vector`; the exact-key checks close that whole class.

_XGB_OBJECTIVES: Final = frozenset({"binary:logistic", "reg:squarederror"})
_INT32_MAX: Final = 2**31 - 1
_MAX_NODES: Final = 10_000_000
_MAX_FEATURES: Final = 1_000_000
_MAX_TREES: Final = 100_000
_XGB_NUMBER: Final = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_XGB_TREE_KEYS: Final = frozenset(
    {
        "base_weights",
        "categories",
        "categories_nodes",
        "categories_segments",
        "categories_sizes",
        "default_left",
        "id",
        "left_children",
        "loss_changes",
        "parents",
        "right_children",
        "split_conditions",
        "split_indices",
        "split_type",
        "sum_hessian",
        "tree_param",
    }
)
_XGB_FEATURE_TYPES: Final = frozenset({"float", "int", "i", "q"})


def _bad(detail: str) -> ModelFormatError:
    return ModelFormatError("bad_structure", detail)


def _array(value: Any, name: str, *, integer: bool = False) -> np.ndarray[Any, Any]:
    """A numeric 1-D array from a UBJSON typed array or a JSON/UBJSON list; else refused."""
    if isinstance(value, _Typed):
        arr = np.asarray(value.values, dtype=np.float64)
    elif isinstance(value, list) and all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in value
    ):
        try:
            arr = np.asarray(value, dtype=np.float64)
        except (OverflowError, ValueError):
            raise _bad(f"'{name}' holds a number out of range") from None
    else:
        raise _bad(f"'{name}' is not a numeric array")
    if integer and (not np.isfinite(arr).all() or (arr != np.floor(arr)).any()):
        raise _bad(f"'{name}' holds a non-integer")
    return arr


def _mapping(value: Any, keys: frozenset[str] | set[str], what: str, *, exact: bool = True) -> dict[str, Any]:
    """`value` as a dict whose keys are exactly `keys` (or a subset when not exact)."""
    if not isinstance(value, dict):
        raise _bad(f"'{what}' is not an object")
    found = set(value)
    if found != set(keys) if exact else not found <= set(keys):
        raise _bad(f"'{what}' has unexpected or missing keys")
    return value


def _text_int(mapping: dict[str, Any], key: str, low: int, high: int) -> int:
    text = mapping.get(key)
    if not isinstance(text, str) or not re.fullmatch(r"-?[0-9]{1,12}", text):
        raise _bad(f"'{key}' is not an integer text")
    value = int(text)
    if not low <= value <= high:
        raise _bad(f"'{key}' is out of range")
    return value


def _number_text(text: Any, what: str, *, positive: bool = False) -> float:
    if not isinstance(text, str) or not _XGB_NUMBER.fullmatch(text):
        raise _bad(f"'{what}' is not a number text")
    value = float(text)
    if not np.isfinite(value) or (positive and value <= 0.0):
        raise _bad(f"'{what}' is out of range")
    return value


def _check_tree(tree: Any, index: int, num_feature: int) -> None:
    tree = _mapping(tree, _XGB_TREE_KEYS, f"tree {index}")
    param = _mapping(
        tree["tree_param"], {"num_deleted", "num_feature", "num_nodes", "size_leaf_vector"}, "tree_param"
    )
    nodes = _text_int(param, "num_nodes", 1, _MAX_NODES)
    if _text_int(param, "num_feature", 1, _MAX_FEATURES) != num_feature:
        raise _bad(f"tree {index} num_feature differs from the model")
    # exact values xgboost writes for single-output scalar-leaf trees; other values crash the loader
    if _text_int(param, "size_leaf_vector", 0, _INT32_MAX) != 1 or _text_int(
        param, "num_deleted", 0, _INT32_MAX
    ):
        raise _bad("tree_param.size_leaf_vector must be 1 and num_deleted 0")
    if tree["id"] != index or isinstance(tree["id"], bool):
        raise _bad(f"tree {index} has the wrong id")
    ints = {
        name: _array(tree[name], name, integer=True)
        for name in ("left_children", "right_children", "parents", "split_indices", "default_left")
    }
    floats = {
        name: _array(tree[name], name)
        for name in ("split_conditions", "base_weights", "loss_changes", "sum_hessian")
    }
    split_type = _array(tree["split_type"], "split_type", integer=True)
    for name, arr in (*ints.items(), *floats.items(), ("split_type", split_type)):
        if arr.shape != (nodes,):
            raise _bad(f"tree {index} '{name}' has {arr.size} values, not {nodes}")
    if split_type.any():
        raise ModelFormatError("unsupported_structure", "categorical splits are not accepted")
    for name in ("categories", "categories_nodes", "categories_segments", "categories_sizes"):
        if _array(tree[name], name).size:
            raise ModelFormatError("unsupported_structure", "categorical splits are not accepted")
    for arr in floats.values():
        if not np.isfinite(arr).all():
            raise _bad(f"tree {index} holds a non-finite value")
    left, right, parents = ints["left_children"], ints["right_children"], ints["parents"]
    if (ints["default_left"] > 1).any() or (ints["default_left"] < 0).any():
        raise _bad(f"tree {index} default_left is not 0/1")
    if parents[0] != _INT32_MAX:
        raise _bad(f"tree {index} root has a parent")
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        lo, hi = int(left[node]), int(right[node])
        if (lo == -1) != (hi == -1):
            raise _bad(f"tree {index} node {node} has one child")
        if lo == -1:
            continue
        if not 0 <= int(ints["split_indices"][node]) < num_feature:
            raise _bad(f"tree {index} node {node} splits on a feature outside the model")
        for child in (lo, hi):
            if not 0 < child < nodes or child in seen or int(parents[child]) != node:
                raise _bad(f"tree {index} has a bad, repeated or mis-parented child")
            seen.add(child)
            stack.append(child)
    if len(seen) != nodes:
        raise _bad(f"tree {index} is not one connected tree")


def _check_xgboost_document(document: Any) -> None:
    top = _mapping(document, {"learner", "version"}, "document")
    version = _array(top["version"], "version", integer=True)
    if version.shape != (3,) or version[0] != 3 or (version < 0).any():
        raise _bad("'version' must be [3, minor, patch] (xgboost 3.x layout)")
    learner = _mapping(
        top["learner"],
        {
            "attributes",
            "feature_names",
            "feature_types",
            "gradient_booster",
            "learner_model_param",
            "objective",
        },
        "learner",
    )
    if learner["attributes"] != {}:
        raise _bad("'attributes' must be empty")
    objective = _mapping(learner["objective"], {"name", "reg_loss_param"}, "objective")
    if not isinstance(objective["name"], str) or objective["name"] not in _XGB_OBJECTIVES:
        raise _bad("only the binary:logistic and reg:squarederror objectives are accepted")
    loss = _mapping(objective["reg_loss_param"], {"scale_pos_weight"}, "reg_loss_param")
    _number_text(loss["scale_pos_weight"], "scale_pos_weight", positive=True)
    param = _mapping(
        learner["learner_model_param"],
        {"base_score", "boost_from_average", "num_class", "num_feature", "num_target"},
        "learner_model_param",
    )
    num_feature = _text_int(param, "num_feature", 1, _MAX_FEATURES)
    _text_int(param, "num_class", 0, 0)
    _text_int(param, "num_target", 1, 1)
    _text_int(param, "boost_from_average", 0, 1)
    score = param["base_score"]
    if not isinstance(score, str) or not (score.startswith("[") and score.endswith("]")):
        raise _bad("'base_score' is not the vector text xgboost 3 writes")
    _number_text(score[1:-1], "base_score")
    for key in ("feature_names", "feature_types"):
        names = learner[key]
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise _bad(f"'{key}' is not a list of strings")
        if names and len(names) != num_feature:
            raise _bad(f"'{key}' does not match num_feature")
    if not set(learner["feature_types"]) <= _XGB_FEATURE_TYPES:
        raise _bad("only numeric feature types are accepted")
    booster = _mapping(learner["gradient_booster"], {"model", "name"}, "gradient_booster")
    if booster["name"] != "gbtree":
        raise _bad("only the gbtree booster is accepted")
    model = _mapping(
        booster["model"],
        {"cats", "gbtree_model_param", "iteration_indptr", "tree_info", "trees"},
        "model",
    )
    cats = _mapping(model["cats"], {"enc", "feature_segments", "sorted_idx"}, "cats")
    if any(_array(v, "cats").size for v in cats.values()):
        raise ModelFormatError("unsupported_structure", "categorical features are not accepted")
    gparam = _mapping(model["gbtree_model_param"], {"num_parallel_tree", "num_trees"}, "gbtree_model_param")
    _text_int(gparam, "num_parallel_tree", 1, 1)
    num_trees = _text_int(gparam, "num_trees", 1, _MAX_TREES)
    trees = model["trees"]
    if not isinstance(trees, list) or len(trees) != num_trees:
        raise _bad("num_trees does not match the tree list")
    if _array(model["tree_info"], "tree_info", integer=True).tolist() != [0] * num_trees:
        raise _bad("tree_info must assign every tree to output 0")
    indptr = _array(model["iteration_indptr"], "iteration_indptr", integer=True)
    if indptr.size < 2 or indptr[0] != 0 or indptr[-1] != num_trees or (np.diff(indptr) <= 0).any():
        raise _bad("iteration_indptr is not an increasing partition of the trees")
    for index, tree in enumerate(trees):
        _check_tree(tree, index, num_feature)


def _guarded(check: Callable[[], None], what: str) -> None:
    """Run a validator; whatever a malformed input provokes surfaces as `ModelFormatError`."""
    try:
        check()
    except ModelFormatError:
        raise
    except Exception as exc:  # noqa: BLE001 - KeyError/TypeError/ValueError/RecursionError/MemoryError...
        raise ModelFormatError("corrupt", f"{what} is malformed ({type(exc).__name__})") from None


def validate_xgboost(suffix: str, data: bytes) -> None:
    def check() -> None:
        if suffix.lower() == ".json":
            try:
                document = json.loads(data)
            except (ValueError, RecursionError) as exc:
                raise _corrupt(f"not valid JSON ({type(exc).__name__})") from None
        else:
            document = _Ubjson(data).parse()
        _check_xgboost_document(document)

    _guarded(check, "XGBoost model")


# ----------------------------------------------------------------------------------- LightGBM
#
# Header, trees and trailer are checked against what lightgbm 4.x writes for binary / regression
# models with numeric splits. The accepted objectives are written down here, and nothing else:
#   `binary sigmoid:1`  (objective=binary, default sigmoid)   `regression`  (L2)

_LGB_OBJECTIVES: Final = {"binary sigmoid:1": "binary", "regression": "regression"}
_LGB_HEADER_KEYS: Final = frozenset(
    {
        "num_class",
        "num_tree_per_iteration",
        "label_index",
        "max_feature_idx",
        "objective",
        "feature_names",
        "feature_infos",
        "tree_sizes",
    }
)
_MAX_LGB_TREES: Final = 100_000
_MAX_LGB_LEAVES: Final = 131_072
_TREE_INTERNAL: Final = (
    "split_feature",
    "split_gain",
    "threshold",
    "decision_type",
    "left_child",
    "right_child",
    "internal_value",
    "internal_weight",
    "internal_count",
)
_TREE_LEAF: Final = ("leaf_value", "leaf_weight", "leaf_count")
_INT_ARRAYS: Final = frozenset(
    {"split_feature", "decision_type", "left_child", "right_child", "internal_count", "leaf_count"}
)

# LightGBM's own number parser rejects what Python accepts (".5", "1_0", "+3", " 7"): a rejected token
# makes the library abort inside an OpenMP region. Only the forms it writes are accepted.
_INT_TOKEN: Final = re.compile(r"-?[0-9]+")
_NUM = r"-?(?:[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|inf|nan)"
_FLOAT_TOKEN: Final = re.compile(_NUM)
_FEATURE_NAME: Final = re.compile(r"[A-Za-z0-9_.\-]{1,128}")
_FEATURE_INFO: Final = re.compile(rf"none|\[{_NUM}:{_NUM}\]")
_PARAM_LINE: Final = re.compile(r"\[[a-z_0-9]+: [^\]\n]*\]")
_IMPORTANCE_LINE: Final = re.compile(r"[A-Za-z0-9_.\-]{1,128}=[0-9]+")


def _int_token(text: str, what: str) -> int:
    if not _INT_TOKEN.fullmatch(text) or len(text) > 12:
        raise _corrupt(f"LightGBM {what} is not an integer")
    return int(text)


def _key_values(block: str, what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in block.split("\n"):
        if not line.strip():
            continue
        key, sep, value = line.partition("=")
        if not sep or key in out:
            raise _corrupt(f"LightGBM {what} has a malformed or repeated line")
        out[key] = value
    return out


def _numbers(text: str, integer: bool, what: str) -> list[float | int]:
    out: list[float | int] = []
    for token in text.split(" ") if text else []:
        if integer:
            out.append(_int_token(token, what))
        elif _FLOAT_TOKEN.fullmatch(token):
            out.append(float(token))
        else:
            raise _corrupt(f"LightGBM {what} holds a malformed number")
    return out


def _validate_tree(block: str, index: int, max_feature: int) -> None:
    lines = block.split("\n", 1)
    if lines[0] != f"Tree={index}" or len(lines) != 2:
        raise _corrupt(f"LightGBM tree {index} does not start with 'Tree={index}'")
    fields = _key_values(lines[1], f"tree {index}")
    allowed = {"num_leaves", "num_cat", "is_linear", "shrinkage", *_TREE_INTERNAL, *_TREE_LEAF}
    if not set(fields) <= allowed:
        raise _corrupt(f"LightGBM tree {index} has an unknown key")
    try:
        leaves = _int_token(fields["num_leaves"], "num_leaves")
        num_cat = _int_token(fields["num_cat"], "num_cat")
        is_linear = _int_token(fields.get("is_linear", "0"), "is_linear")
    except KeyError:
        raise _corrupt(f"LightGBM tree {index} lacks num_leaves/num_cat") from None
    if is_linear != 0:
        raise ModelFormatError("unsupported_structure", "linear trees are not accepted")
    if num_cat != 0:
        raise ModelFormatError("unsupported_structure", "categorical splits are not accepted")
    if len(_numbers(fields.get("shrinkage", "1"), False, "shrinkage")) != 1:
        raise _corrupt(f"LightGBM tree {index} has a bad shrinkage")
    if not 1 <= leaves <= _MAX_LGB_LEAVES:
        raise _corrupt(f"LightGBM tree {index} has an invalid num_leaves")
    internal = leaves - 1
    arrays: dict[str, list[float | int]] = {}
    for name in (*_TREE_INTERNAL, *_TREE_LEAF):
        if name not in fields:
            raise _corrupt(f"LightGBM tree {index} lacks '{name}'")
        values = _numbers(fields[name], name in _INT_ARRAYS, f"tree {index} {name}")
        # a single-leaf tree (constant labels, min_data_in_leaf too large) is written with empty
        # internal arrays and an empty leaf_weight: lightgbm writes it, so it is accepted
        allowed_sizes = {internal} if name in _TREE_INTERNAL else {leaves}
        if name == "leaf_weight" and leaves == 1:
            allowed_sizes = {0, 1}
        if len(values) not in allowed_sizes:
            raise _corrupt(f"LightGBM tree {index} '{name}' has {len(values)} values")
        arrays[name] = values
    for feature in arrays["split_feature"]:
        if not 0 <= int(feature) <= max_feature:
            raise _corrupt(f"LightGBM tree {index} splits on a feature outside the model")
    for flag in arrays["decision_type"]:
        if int(flag) & 1 or not 0 <= int(flag) <= 255:
            raise ModelFormatError("unsupported_structure", "categorical decision types are refused")
    if not internal:
        return
    children = [(int(a), int(b)) for a, b in zip(arrays["left_child"], arrays["right_child"], strict=True)]
    seen_internal: set[int] = {0}
    seen_leaf: set[int] = set()
    stack = [0]
    while stack:
        node = stack.pop()
        for child in children[node]:
            if child >= 0:
                if child >= internal or child in seen_internal:
                    raise _corrupt(f"LightGBM tree {index} has a bad or repeated child node")
                seen_internal.add(child)
                stack.append(child)
            else:
                leaf = -child - 1
                if leaf >= leaves or leaf in seen_leaf:
                    raise _corrupt(f"LightGBM tree {index} has a bad or repeated leaf")
                seen_leaf.add(leaf)
    if len(seen_internal) != internal or len(seen_leaf) != leaves:
        raise _corrupt(f"LightGBM tree {index} is not one connected tree")


def _decode(raw: bytes, what: str) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _corrupt(f"LightGBM {what} is not UTF-8") from None


def _validate_lightgbm(data: bytes) -> None:
    marker = b"\n\nTree=0\n"
    split = data.find(marker)
    if split < 0:
        raise _corrupt("LightGBM text has no trees")
    head_lines = _decode(data[:split], "header").split("\n")
    if head_lines[0] != "tree" or head_lines[1:2] != ["version=v4"]:
        raise _corrupt("LightGBM text lacks the 'tree' / 'version=v4' header")
    header = _key_values("\n".join(head_lines[2:]), "header")
    if set(header) != _LGB_HEADER_KEYS:
        raise _corrupt("LightGBM header has unexpected or missing keys")
    family = _LGB_OBJECTIVES.get(header["objective"])
    if family is None:
        raise ModelFormatError(
            "unsupported_structure",
            f"objective must be one of {sorted(_LGB_OBJECTIVES)} (binary or regression only)",
        )
    max_feature = _int_token(header["max_feature_idx"], "max_feature_idx")
    if (
        _int_token(header["num_class"], "num_class") != 1
        or _int_token(header["num_tree_per_iteration"], "num_tree_per_iteration") != 1
        or _int_token(header["label_index"], "label_index") != 0
        or not 0 <= max_feature < _MAX_FEATURES
    ):
        raise _corrupt("LightGBM header: num_class, num_tree_per_iteration, label_index or max_feature_idx")
    names = header["feature_names"].split(" ")
    infos = header["feature_infos"].split(" ")
    if len(names) != max_feature + 1 or len(infos) != max_feature + 1:
        raise _corrupt("LightGBM header feature_names/feature_infos do not match max_feature_idx")
    if not all(_FEATURE_NAME.fullmatch(n) for n in names) or not all(
        _FEATURE_INFO.fullmatch(i) for i in infos
    ):
        raise _corrupt("LightGBM header feature_names/feature_infos hold a malformed token")
    sizes = [int(v) for v in _numbers(header["tree_sizes"], True, "tree_sizes")]
    if not 1 <= len(sizes) <= _MAX_LGB_TREES:
        raise _corrupt("LightGBM tree_sizes count is out of range")
    position = split + 2
    for index, size in enumerate(sizes):
        if size <= 0 or position + size > len(data):
            raise _corrupt("LightGBM tree_sizes run past the end of the file")
        _validate_tree(_decode(data[position : position + size], f"tree {index}"), index, max_feature)
        position += size
    _validate_trailer(_decode(data[position:], "trailer"), family)


def _validate_trailer(trailer: str, family: str) -> None:
    lines = trailer.lstrip("\n").split("\n")
    if lines[:2] != ["end of trees", ""] or lines[2:3] != ["feature_importances:"]:
        raise _corrupt("LightGBM trees are not followed by the importances block")
    index = 3
    while index < len(lines) and lines[index]:
        if not _IMPORTANCE_LINE.fullmatch(lines[index]):
            raise _corrupt("LightGBM importances block is malformed")
        index += 1
    if lines[index : index + 2] != ["", "parameters:"]:
        raise _corrupt("LightGBM text lacks the parameters block")
    index += 2
    parameters: dict[str, str] = {}
    while index < len(lines) and lines[index : index + 2] != ["", "end of parameters"]:
        if not _PARAM_LINE.fullmatch(lines[index]):
            raise _corrupt("LightGBM parameters block is malformed")
        key, _, value = lines[index][1:-1].partition(": ")
        parameters[key] = value
        index += 1
    if lines[index : index + 4] != ["", "end of parameters", "", "pandas_categorical:null"]:
        raise _corrupt("LightGBM text is truncated or has a bad trailer")
    if any(lines[index + 4 :]):
        raise _corrupt("LightGBM text has data after the trailer")
    if parameters.get("objective", family) != family:
        raise _corrupt("LightGBM parameters objective differs from the header")
    if parameters.get("num_class", "1") != "1" or parameters.get("boosting", "gbdt") != "gbdt":
        raise _corrupt("LightGBM parameters must say num_class 1 and boosting gbdt")


def validate_lightgbm(data: bytes) -> None:
    _guarded(lambda: _validate_lightgbm(data), "LightGBM model")


# ----------------------------------------------------------------------------- reading a model file
# Everything below is pure Python (no xgboost, lightgbm or torch), so that the candidate verification can
# load this module on its own (`lineage.freeze` loads this file by path, without the package `__init__`).

Library = Literal["xgboost", "lightgbm"]

MAX_MODEL_BYTES: Final = 256 * 1024 * 1024
XGBOOST_SUFFIXES: Final = (".ubj", ".json")
LIGHTGBM_SUFFIXES: Final = (".txt",)
ALLOWED_SUFFIXES: Final = XGBOOST_SUFFIXES + LIGHTGBM_SUFFIXES


_LIGHTGBM_MAGIC: Final = b"tree\nversion="
_XGBOOST_JSON_START: Final = b"{"

# Containers and serialisers that must never be loaded (named for a precise reason code).
_FOREIGN_MAGIC: Final[tuple[tuple[bytes, str], ...]] = (
    (b"\x80", "pickle"),
    (b"PK\x03\x04", "zip"),
    (b"PK\x05\x06", "zip"),
    (b"\x93NUMPY", "numpy"),
    (b"\x1f\x8b", "gzip"),
    (b"\x89HDF", "hdf5"),
    (b"binf", "xgboost_legacy_binary"),
)


@dataclass(frozen=True)
class VerifiedModelFile:
    library: Library
    suffix: str
    size: int
    digest: str
    data: bytes


def library_for_suffix(suffix: str) -> Library:
    lowered = suffix.lower()
    if lowered in XGBOOST_SUFFIXES:
        return "xgboost"
    if lowered in LIGHTGBM_SUFFIXES:
        return "lightgbm"
    raise ModelFormatError(
        "unsupported_extension",
        f"extension {suffix!r} is not one of {list(ALLOWED_SUFFIXES)} (native formats only)",
    )


def _check_bytes(library: Library, suffix: str, data: bytes) -> None:
    """Refuse bytes that are not the complete native format for `library`/`suffix`."""
    if not data:
        raise ModelFormatError("empty", "the model file is empty")
    for magic, name in _FOREIGN_MAGIC:
        if data.startswith(magic):
            raise ModelFormatError("foreign_format", f"the file looks like a {name} container")
    if library == "lightgbm":
        if not data.startswith(_LIGHTGBM_MAGIC):
            raise ModelFormatError("bad_magic", "a LightGBM text model starts with 'tree\\nversion='")
        validate_lightgbm(data)
        return
    if not data.startswith(_XGBOOST_JSON_START):
        raise ModelFormatError("bad_magic", "an XGBoost JSON/UBJSON model starts with '{'")
    validate_xgboost(suffix, data)


def read_verified(
    path: str | os.PathLike[str],
    *,
    expected_digest: str | None = None,
    max_bytes: int = MAX_MODEL_BYTES,
) -> VerifiedModelFile:
    """Read a model file once, verify its format and (optionally) digest, and return the bytes."""
    p = Path(path)
    library = library_for_suffix(p.suffix)
    try:
        # O_NOFOLLOW: a symlink is refused at open time, not only by an earlier lstat (no swap window)
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        raise ModelFormatError("missing", f"{p.name} does not exist") from None
    except OSError:
        raise ModelFormatError("not_regular_file", f"{p.name} is a symlink or cannot be opened") from None
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ModelFormatError("not_regular_file", f"{p.name} is not a regular file")
        if info.st_size > max_bytes:
            raise ModelFormatError("too_large", f"{info.st_size} bytes exceeds the limit {max_bytes}")
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ModelFormatError("too_large", f"more than {max_bytes} bytes")
    digest = digest_bytes(data)
    if expected_digest is not None and digest != expected_digest:
        raise ModelFormatError("digest_mismatch", "the file digest differs from the recorded one")
    _check_bytes(library, p.suffix, data)
    return VerifiedModelFile(library, p.suffix.lower(), len(data), digest, data)
