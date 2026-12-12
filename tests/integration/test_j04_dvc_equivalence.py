"""J04-S1 / J04-S2 (integration): Temporal produces what DVC produced, and a v2 candidate says where from.

J04-S1  Equivalence with the retired DVC path, on real runs of the six cases' fixture projects
        (`mlops_factory.testing.<case>.make_project`, the projects the case tests train on).
        `DVC_BASELINE` holds, per case, the digest of every declared stage output as `dvc repro` wrote it on
        2026-11-21, before DVC was removed (docs/dev/report/m7-j04-equivalence.md). **DVC cannot be run now, so
        this table cannot be regenerated**: its source is that one recorded measurement (the run `dvc_a` of
        `<scratch>/J04-impl/out2_<case>`), and a mismatch has to be explained, not re-baselined.
        A byte file (parquet, npz, skops, safetensors, model files, predictions) is compared by its SHA-256.
        A JSON record is compared after removing EXACT fields (`MASKED`, by file and path, never by key name
        at any depth), each of which is a run-time fact or depends on the build time of the fixture when the
        baseline was recorded: `started_at`, `ended_at`, `resources`, `mlflow_run_id` (the run's own id and
        clock) and, because the baseline's fixture projects were stamped with their build time,
        `split.json:/split_manifest`, `train.json:/inputs/split_manifest`, and for the recommendation case
        `validate.json:/assets/online-retail` (the asset is an .xlsx whose bytes carry its creation time).
        `trial_key` (in `train.json` and fraud's `comparison.json`) is a hash that includes the stage code's
        digest, so it moves with that code. `train.json:/code_digest` is masked because it is the digest of the stage's
        own code, which moves with any legitimate edit of that code (added when another task changed a stage
        dependency after the baseline was recorded).
        Masked values are not left unchecked: the fixtures are now built with a frozen clock (the manifests of
        two builds are identical), and the test checks each identifier against an independent computation: the
        manifest digests against the manifest files, the asset digests against the manifest's file list, the
        `code_digest` against `cases.<case>.pipeline.code_digest` (the function the candidate freeze compares
        with), `trial_key` by shape and by being the same in `train.json` and `comparison.json` where both exist. Everything else in a JSON record must match the baseline exactly.
        The Temporal run must have the same files and the same digests; any other difference fails.
        The re-run behaviour is checked on the `fixture` case against what DVC re-ran for the same change
        (`DVC_RERUN`): every stage DVC re-ran is re-run, and the stages beyond them are exactly the ones the
        stage cache declares because the stage reads them (`EXTRA_RERUNS`, spec.DOCUMENTED_EXTRAS); a stage
        that DVC re-ran and Temporal reused would be a stale output and fails.

J04-S2  A candidate frozen from a Temporal run is `candidate.v2` and names the workflow and the stage cache
        keys; a project that moved on since the run, or has no run, cannot be frozen with a provenance; M5's
        `candidate.v1` (with its `dvc_lock`) is frozen and verified exactly as before (the toy project stands in
        for the M5 candidates; nothing here reads the real `.factory`).

The Temporal runs need the `temporal` CLI (Homebrew) on PATH and FAIL without it (never skipped).
"""

# ruff: noqa: E501  (the DVC baseline is a table of digests)
from __future__ import annotations

import contextlib
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time as _time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.contracts.registry import load_document
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration.spec import load_spec
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines import runner

ROOT = Path(__file__).resolve().parents[2]
SIX = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
STAGES = ["validate", "split", "features", "train", "predict_dev"]

# `sha256` of pipelines/<case>/dvc.lock as committed before J04 retired DVC (the last `dvc repro` of M5/M02).
RETIRED_DVC_LOCKS = {
    "anomaly_demo": "b2ba9080abf5fb19432c44190bfdcf7f733baea55c878609adc5dbff6be484e3",
    "fraud_demo": "d8b801882dc080eddd2304bd461e0665875312e9935f31e5d7c600a3de652929",  # stale since M02 (STAGE_DEPS)
    "forecast_demo": "d7c93372afb7d0fb1da2ca9bfe5763722eb1c4d317c958d96b32b700a39b0a96",
    "recommendation_demo": "678fdfa24645d033b14435475cfeb33692aa754b28b5a8a9543f6341577903d8",
    "vision_demo": "f04214b50391c40efbc85e31b19a3e91c4c75ffaed510535d4f0de7258e58d3f",
    "nlp_demo": "9c1a121be856c2a600efe45f1dc0b7bd8b66d717a700fb5de422d5c2b887f8c8",
}

# EXACT json paths removed before comparing a JSON record with the baseline (see the module docstring).
MASKED: dict[str, list[tuple[str, ...]]] = {
    "split.json": [("split_manifest",)],
    "model/*/train.json": [
        ("started_at",),
        ("ended_at",),
        ("resources",),
        ("mlflow_run_id",),
        ("inputs", "split_manifest"),
        ("code_digest",),
        ("trial_key",),
    ],
    "model/comparison.json": [("models", "*", "trial_key")],  # fraud: the same keys, listed per model
}
# masked for one case only: its asset is an .xlsx whose bytes carry the creation time of the build
CASE_MASKED: dict[str, dict[str, list[tuple[str, ...]]]] = {
    "recommendation_demo": {"validate.json": [("assets", "online-retail")]},
}
# V16 (ADR-0086): records that cannot be compared with `DVC_BASELINE` any more. Each holds the digest of a
# document whose content carries the case id or its paths (the split manifest `<case>_demo-split`, the
# `<case>_demo` contract documents, the encoder manifest), so its digest moved with the rename and the
# one recorded before it cannot be recomputed (DVC is gone). They are not skipped silently: the case ids in
# every other record are mapped back (`_as_before_the_rename`), and these records are checked by
# `_check_renamed_records` against the files they quote.
RENAMED_RECORDS: dict[str, tuple[str, ...]] = {
    "anomaly_demo": ("validate.json",),
    "fraud_demo": ("validate.json",),
    "forecast_demo": ("validate.json", "model/baseline/train.json", "model/hgb/train.json"),
    "recommendation_demo": ("validate.json",),
    "vision_demo": ("validate.json", "model/mobilenet/train.json"),
    "nlp_demo": ("validate.json", "model/minilm/encoder.json", "model/minilm/train.json"),
}


def _normal(rel: str) -> str:
    return re.sub(r"^model/[^/]+/train\.json$", "model/*/train.json", rel)


def _drop(node: Any, path: tuple[str, ...]) -> None:
    """Remove `path` from `node`; a `*` part stands for every key at that level."""
    if not isinstance(node, dict):
        return
    head, rest = path[0], path[1:]
    if not rest:
        for key in list(node) if head == "*" else [head]:
            node.pop(key, None)
        return
    for key in list(node) if head == "*" else [head]:
        _drop(node.get(key), rest)


def _mask(case: str, rel: str, doc: Any) -> Any:
    """`doc` without the masked paths of file `rel` (a deep copy; a path that is absent is fine)."""
    out = copy.deepcopy(doc)
    key = _normal(rel)
    for path in [*MASKED.get(key, []), *CASE_MASKED.get(case, {}).get(key, [])]:
        _drop(out, path)
    return out


DVC_BASELINE: dict[str, dict[str, str]] = {
    "anomaly_demo": {
        "features.json": "sha256:4fdb0e07e6cb9c0a3f07a3ac09a7e6764f7127e2d77eff089cad08354a0db0d4",
        "features/dev.parquet": "sha256:29c2987a12af6e9cc9f6b34665f794c217e5ff9b2e0126de221ad5081b0c4e3f",
        "features/train.parquet": "sha256:a697f74b4ab1ac2d40364024641b643cd11c5c58d1a3168b832e226d039e2fc7",
        "model/baseline/model.npz": "sha256:a138b66411df457c7ef43fb5bd9690bb43a32b8e06c39205e13831442cb95a21",
        "model/baseline/preprocess.json": "sha256:3482331ea43ea4fe88bc9d853d709185660eb3da3bfc621d7e5196b7ce442778",
        "model/baseline/threshold.json": "sha256:eb33b086605cafd1edd75d42cdd2c11c0398ef19a30fa216569cd55ed5ef48e8",
        "model/baseline/train.json": "sha256:6509af82fb7c5343ab83a344440d8c1abf48dbadde24346fa5fd3ac0c51f3d5e",
        "model/iforest/model.skops": "sha256:0c675f088692de831d6c27bce94fdac635a57733bda76d0e462902558a9c1fd9",
        "model/iforest/preprocess.json": "sha256:3482331ea43ea4fe88bc9d853d709185660eb3da3bfc621d7e5196b7ce442778",
        "model/iforest/threshold.json": "sha256:9df904b4d11764792a868d5b691c2b5dfe45b670b218fee12afb2bcffd13d1fe",
        "model/iforest/train.json": "sha256:d31f178616ed3243471b45a39bbc1d3f1802d831cd081fe9045bad9f6fa4bef4",
        "predictions/baseline/dev.parquet": "sha256:b319ca20613fb668d4d678051539fb9d6ee66cadc10b6b8f677d86ed96338514",
        "predictions/iforest/dev.parquet": "sha256:d4135d892248f385c2d9a21aa45dc52c5f74eef659e34871ca9a264a80db6683",
        "split.json": "sha256:792be8c9d4397e5c17bebcf4fccab489aa7addd10127452cbebd4c27c740c41c",
        "split/dev.parquet": "sha256:8e608552d7e5c3568e733c0ea9496c1a87aceb38acd6f82dcc59d8543e922997",
        "split/train.parquet": "sha256:f8e438bfb1fb2db74c9bb1e535bbfe6a18e938d26c0bbd271ebe726ca929e2b1",
        "validate.json": "sha256:6da201ccf3b9fdddc7d9e2087aa6e97aeb4ec97d94ccaee858e08a8216a14d61",
    },
    "fraud_demo": {
        "features.json": "sha256:1a79794db2829729ce778a6d04c20c41310a9d8606332dcaf75fe8ccf6b4fd56",
        "features/dev.parquet": "sha256:d9551fbdd00517e4f0a9b3d44e9576d0e7fdf4929058db56b9737fd51b48e7b8",
        "features/train.parquet": "sha256:4cd300cd6e553a68f5a0e1121d0a14e270cc652223a0a4d458b5df3a7098fa7b",
        "model/baseline/model.json": "sha256:2a103131842294d7df6437df607530dc4187740f325d87ff2cfc1df366b6d121",
        "model/baseline/preprocess.json": "sha256:070100ae39ae8a6d7fed5e19a7ee94b8169f4dd8a5038332ad6c7e768f78777b",
        "model/baseline/threshold.json": "sha256:69a14b74c7c379db71d1291641a50d69bcb13bf1d018f680e4f861fa6f3a29f4",
        "model/baseline/train.json": "sha256:6363a8fc4e17eb3c640a0d25e13ddd931fd0c29ed2a2787526918b1c540ff5a0",
        "model/comparison.json": "sha256:26b3b4ce676f9c81f35b7a47eb801c1ab2d62630ddd462b214f05b00ca9d1247",
        "model/hgb/model.skops": "sha256:85b566a71992838fbccd057069d0df2855247b6a261a5e48b15158f9a0bb62a1",
        "model/hgb/preprocess.json": "sha256:070100ae39ae8a6d7fed5e19a7ee94b8169f4dd8a5038332ad6c7e768f78777b",
        "model/hgb/threshold.json": "sha256:d64bd64d09526aaccb05d09a55fec5bcaccce3487f7f476e1c68abf481bbae57",
        "model/hgb/train.json": "sha256:4d72d8d36915a7a9239a2537470a438c427ff7742a0990c55967e8095cb122ac",
        "model/logreg/model.skops": "sha256:787c3ef1349335786b677d9f797f568e359302aa99ad41fe418b18a0b2846a29",
        "model/logreg/preprocess.json": "sha256:070100ae39ae8a6d7fed5e19a7ee94b8169f4dd8a5038332ad6c7e768f78777b",
        "model/logreg/threshold.json": "sha256:d93ec9d777a00f45559c052e3f0563a82edda617e50e049a879817ac11164cbd",
        "model/logreg/train.json": "sha256:bda1f0fc4336952d7188091070a876e4847d9d05f2c6e842c6a7f8ce0d2d9bef",
        "predictions/baseline/dev.parquet": "sha256:6fa664b8d4f41d38704b0f2f3b2cb64139e32689b8a2c611d7f28268988110e1",
        "predictions/hgb/dev.parquet": "sha256:c6e5b11b455f465b3f72df6d94ae7c40db25277d3ce39a97b374fab3a8f310ce",
        "predictions/logreg/dev.parquet": "sha256:2f937dde2f62a91c268663b24d2cc9b5d936982e2247e34e353a1b90fae40d74",
        "split.json": "sha256:eed8bf6ca7674f408f43aa095755100fa9cd7e3880db01b2a56b798cd13ffdcd",
        "split/dev.parquet": "sha256:f637f6bf9c6b1dc080e355650bbefd8e8b69cdec20fce322f68c8d27dc2f3cbe",
        "split/dev_label_events.parquet": "sha256:c959ec6417149ec916e1e851795c20c327be8309ea38fd0724bb6afa5b309b56",
        "split/train.parquet": "sha256:c2ee073a0f29555a4879eab1e657e618d339f65fd07e5f5a6903cce9e2bbe2fb",
        "split/train_label_events.parquet": "sha256:76acb6c8e4fe959c8db0f5965d5747ebb42eeef40ee38c9a0cd4fd0fe6362473",
        "validate.json": "sha256:98e6af10310d3434771185a049827de3f2e63f9b241bcb991f37683d54bae209",
    },
    "forecast_demo": {
        "features.json": "sha256:1d65e61da24de949c19d35e370fca4b018b87353e62269838f0dd4f4a9a575de",
        "features/dev.parquet": "sha256:1992492329cf6a51205d2cb1418cadfaee5338da24130d66405962dc08416497",
        "features/train.parquet": "sha256:a9325960fe7b93e2f728aa2664ad053fd820be3b7d58f23724d16b2f68f0b467",
        "model/baseline/dev_report.json": "sha256:67e253cd478d5eb4918ec779a3ac581a8d1e06d41e8f915d20fb3d5fafea7e56",
        "model/baseline/model.json": "sha256:08dbae680b62d83456ef8068e846dbf06eb4ac14e63e24c6592f1d62c150e3f1",
        "model/baseline/preprocess.json": "sha256:a2230c5cca2451000b831017de9eba1866f0dfc1d9acf72ba072e3df8c18a857",
        "model/baseline/train.json": "sha256:86c67d6ed35c0c9665662ed990d4cac3b7567df240b786624bbe42c9aed97548",
        "model/hgb/dev_report.json": "sha256:cac41238d59737c69f77bafd0e14964bb49ae3e490a316e9fa3037120665eaf6",
        "model/hgb/fallback.json": "sha256:08dbae680b62d83456ef8068e846dbf06eb4ac14e63e24c6592f1d62c150e3f1",
        "model/hgb/model.skops": "sha256:6c60fc0b5d44838eebef1472e4314eedba0192d63b98fe71989419746d08d9c6",
        "model/hgb/preprocess.json": "sha256:a2230c5cca2451000b831017de9eba1866f0dfc1d9acf72ba072e3df8c18a857",
        "model/hgb/train.json": "sha256:fb3067d34090b88085c209c09b85cbb5eb86c2acdb96a43f7fbb8d04f0364928",
        "predictions/baseline/dev.parquet": "sha256:9e984706d39006336e4b97f1d178b6e06ec50db4f31155c13a611c522f77645f",
        "predictions/hgb/dev.parquet": "sha256:d05143e00f2a3bf063d0b707de7f3db5e27f20a069d7bf2da66b462e2d72e433",
        "split.json": "sha256:1baa5a2b3a13e54facaeaf3edeba1f3a1a81f2a2eb5eceb991df7ba28950103f",
        "split/dev.parquet": "sha256:4818d9e953a3312a868dc69fb2df5b4521fbba77a3493ff07cdf4fadda8295c9",
        "split/train.parquet": "sha256:27716c94da27a45ecc23b1e502eb1c4ee64ca21de53c14a7a63ebadf29036609",
        "validate.json": "sha256:78db7e32e91559810f76a3fc1604f70ff9112a670d58e67cb2e41430ac7b609a",
    },
    "recommendation_demo": {
        "features.json": "sha256:6f76e57aea113204115ff6ba43652cf3c1a73a7aed915e28b24f655fc4cae9b7",
        "features/dev.parquet": "sha256:5b885a6f121d9f4050733ce84215610d2dad7441ae76954595c4cd452ed71590",
        "features/train.parquet": "sha256:126330df9a008b748310b034429b77198f4b32c621d7f132cf1aa74c9618b83f",
        "model/baseline/model.npz": "sha256:f3531f9c4e70feb0b7a54e7352e13d97bd6b8cf15c10f178f5010264c58d87f5",
        "model/baseline/preprocess.json": "sha256:416eb7a8669b510dfe03a1f06da6c76b901ca6a103f947bb09253f792eb9699a",
        "model/baseline/ranking.json": "sha256:17f34c9de67ebb468a153ea06ce13f9fee204b949658c760a86666a73e7a0d15",
        "model/baseline/train.json": "sha256:80e6deef6296b1d3b07f37727f8148a5918673a1bdd98be3f327f810a0b74681",
        "model/item-cosine/model.npz": "sha256:df0b017782f6f084a9e7a8fc8f38c1e3bd35326149224e9e16d684048678e1ab",
        "model/item-cosine/preprocess.json": "sha256:416eb7a8669b510dfe03a1f06da6c76b901ca6a103f947bb09253f792eb9699a",
        "model/item-cosine/ranking.json": "sha256:193d73f4fa7641871f074f85f7af13055549542870777d161bad33128aefe136",
        "model/item-cosine/train.json": "sha256:2c246b9fca0f69ba8c86854aa50a330147e87f65a1c593e372d7379d316e2d91",
        "model/svd-32/model.npz": "sha256:93f7d14d9366e53f0f350fdb65ce315466ae00b3eb499c3ca8d8648a2d1acfe1",
        "model/svd-32/preprocess.json": "sha256:416eb7a8669b510dfe03a1f06da6c76b901ca6a103f947bb09253f792eb9699a",
        "model/svd-32/ranking.json": "sha256:2bff3bd3de8b9fed3ee60f0d3ad7068666f9d243ebbf489e0bc05c9c7834fef9",
        "model/svd-32/train.json": "sha256:36beb7bf4dcab99488562a4234bc944fa3b325f53fbe868f45704c2d1d73d519",
        "predictions/baseline/dev.parquet": "sha256:e8671c1b74e353c8cca58e348255ab927477a244f7d4e1c2a9d75dd4533a7b43",
        "predictions/item-cosine/dev.parquet": "sha256:f9c4d0cf706e8284922b6682451e61c0c452c31c7915b2431f1104daa616b1fe",
        "predictions/svd-32/dev.parquet": "sha256:5884794a6c9ccf0dc115d2bffc071abd5cde1dfb72b3a989426bb9e80f275b7d",
        "split.json": "sha256:388f311457559e065571b2cfbe3614d81f307037e58205548e025114287c91b5",
        "split/dev.parquet": "sha256:629824c464369dcaba08dea4f3b570e70cf005017e6c15af7c08ec6208336366",
        "split/train.parquet": "sha256:e02d0cf8b5e63b2f2b000158bd7223b104e0364a00bfeedf2d1ba28d76e255ac",
        "validate.json": "sha256:853abd19826aece25f688c464dcfeeb4390f3a4c219dd45ad9fec2402501b1d1",
    },
    "vision_demo": {
        "features.json": "sha256:d2e0f4374e9652730e1abe766b64e230013c55b68ea7ac8d59a192c2e4d70934",
        "features/dev.npz": "sha256:ad08421350abf2ba5451157d01f487704f8fd8074598ed7e9de62aa622826d4c",
        "features/train.npz": "sha256:ca3c1abe9b500953defe639476fc6c6748b846bfdd561ff634b3b8c74835dab2",
        "model/baseline/dev_report.json": "sha256:b3cce0853a1e483bcc85ea292d73f7f6c11483d5976109a2a87ccd4bc5e3cf10",
        "model/baseline/model.json": "sha256:2511e35e162303d3fe5a97263d77219af380eda11905f9f5540f3796823aecd1",
        "model/baseline/model.skops": "sha256:2b95fda91d2ba10ce4b80a64739df83839361d3a913e77cf074f6b2d0123e9c8",
        "model/baseline/preprocess.json": "sha256:3d466dafec64babe929b3c0e57ce69e8694c4c952ac706d3aff90f19e55392f5",
        "model/baseline/train.json": "sha256:6a383859fb27ac4048d28c61a93396c9015e9c90b9bcc3e1e912e62893accffd",
        "model/cnn/dev_report.json": "sha256:66683718cd2481b9be9e601f14ea3fd98a838d3397f74be01a341867ba4c8076",
        "model/cnn/model.json": "sha256:438871dd24fc3afe8a48431dedefda61966ad41caa0c95d8a34777994b03625a",
        "model/cnn/model.safetensors": "sha256:603e729aa5946f557f4dc4ab8e38b1bca019ea732df82c440e3bcf0e9fb0c5df",
        "model/cnn/preprocess.json": "sha256:3d466dafec64babe929b3c0e57ce69e8694c4c952ac706d3aff90f19e55392f5",
        "model/cnn/train.json": "sha256:d9a8644d826ef6a9465dd371da18750a24b825b650fa4a8194cf52719219c2b1",
        "model/mobilenet/backbone.safetensors": "sha256:4839e0ac2636fb832673a55b7a1123f3a54d509922389fb166fa37286da50956",
        "model/mobilenet/dev_report.json": "sha256:275c199eb701d502244eeacd0780710315e08c78038454372a38d92462842de6",
        "model/mobilenet/head.safetensors": "sha256:12a6df8f8037053cd4ea66ee20e8e28018ab0e42601fcc6b342a4fcd1e0a375b",
        "model/mobilenet/model.json": "sha256:8c5c72f272e764aeb827a835e47e6c872d48a9cf0fa9fa52103ee68b7d5d25de",
        "model/mobilenet/preprocess.json": "sha256:d157bc9ac4d2f630661cea3913c715f755b724405383fe3c0ed6041c5012b7df",
        "model/mobilenet/train.json": "sha256:548ef08cfbcbdd19eedc06b6d124ca3d2d7254453967ebce50b61646591ad7f8",
        "predictions/baseline/dev.parquet": "sha256:7da48fb27c2a65830aa0272d43522d7c82cdefa2345724024e6b23aa2e022e37",
        "predictions/cnn/dev.parquet": "sha256:c5adb47a1fa007b631c67f1143d040c9acca1c24d34b1cf9ad7bef573ab9f2b0",
        "predictions/mobilenet/dev.parquet": "sha256:adb46a6469facb42c135a4a584e621f4d3b09e8e51269a16b13eb908c3d3b795",
        "split.json": "sha256:b3d348b26921403c9e31ed676897f0fa6ad3b128d20184e21507560570ce0bef",
        "split/dev.npz": "sha256:ad08421350abf2ba5451157d01f487704f8fd8074598ed7e9de62aa622826d4c",
        "split/train.npz": "sha256:ca3c1abe9b500953defe639476fc6c6748b846bfdd561ff634b3b8c74835dab2",
        "validate.json": "sha256:c4dd25f0cc28dde609b3a18779320de5f862da6e29e4d2c89c25ba0e286c8ee3",
    },
    "nlp_demo": {
        "features.json": "sha256:24b104aee8b0cf773f8fc4201b0b0f994f92c1c31c228393d88fa8506e5644b8",
        "features/dev.parquet": "sha256:3add59ff245577b10cd1ea3ce8ca801a1f558ab21a49c65396f6160192decb75",
        "features/train.parquet": "sha256:d96189cf0c78952d381a75ffb8d25be1e3e5125c3e422a4c708c09b46037e3e9",
        "model/minilm/encoder.json": "sha256:f521759bfc1d796590fb45e0c0818526875ff8636dc9e69e2a09a9403f92f1da",
        "model/minilm/encoder/1_Pooling/config.json": "sha256:a1e9c9b3f7b6e4381356f90571dd75585e3f64212e4b14213e5d27fbd552bd3d",
        "model/minilm/encoder/config.json": "sha256:66745fc62827b59dedabb508d8d5e40b757d2729878f8d8a5d4b03e3a33767f3",
        "model/minilm/encoder/model.safetensors": "sha256:bda4501ee76e964f356da509851ae3d48f5d849c33e3c918a2a8c6391675b0f6",
        "model/minilm/encoder/modules.json": "sha256:9144b392e4aeeb114f60717574507b13af38f74b0279260eec8f34537aa79039",
        "model/minilm/encoder/sentence_bert_config.json": "sha256:f9ad2b3599fdd499a89219855c0ecc2a091cefd5620274235c469509b07c9965",
        "model/minilm/encoder/tokenizer.json": "sha256:ca418ed37e9a1b2d43f77fc77ceb1fc39d1263b3bace4f7f4d2ff485fa61c663",
        "model/minilm/model.skops": "sha256:d2cb70fa0577727ac07dcc3bca5a5edecac80b67967dcfd5e116ba8117e75ae2",
        "model/minilm/preprocess.json": "sha256:c00a67938b85de1354508992b2a8452ae1002c9c391b6832d9b91ce6d8c9597e",
        "model/minilm/threshold.json": "sha256:bf66491f39b57fdbaf33a5b0a981b02f48c333e6ecdde757f19276f3fed7829a",
        "model/minilm/train.json": "sha256:e8986a9ce2c41b92f789ee5c10e2a6e045174f8514e5344281ae3959f655adab",
        "model/tfidf/model.skops": "sha256:ef2a1d37d5f66612e343d7bd18e024cd370e1fe62f3948913cfa7a13c7d121e8",
        "model/tfidf/preprocess.json": "sha256:51e9bafd70526558af9c27d2ac96b56938c54485256ed9bbf022043bdf826349",
        "model/tfidf/threshold.json": "sha256:39c54805b779dd9a4af0e4bc8f0db139ee5e07319b89791a83d4233691958fd8",
        "model/tfidf/train.json": "sha256:0893760765859b6e34255e35b956ae35d96383ec0334d4da4cc34ebe9b9d8591",
        "predictions/minilm/dev.parquet": "sha256:582f9a68b706f604bfb730772f60a9ba17fcdd4041d266f7407937c4033e0489",
        "predictions/tfidf/dev.parquet": "sha256:9208f9b4a00e0337692dd59dedb973cacf58a12ad8596e14f1e91651dcef2c8a",
        "split.json": "sha256:28c42968afffdb1cd1ad55fc1b43fcac0698621cfba05306dfbd92bb7c6a6eec",
        "split/dev.parquet": "sha256:f65c95e14699769885c75a40ce0deb63a308fe8b430a93b5ef5ec727a07d670b",
        "split/train.parquet": "sha256:40f3972bb7359d3217d7c361f7d66f5c7d11ffcf25a41111ae94cfe61d3f6154",
        "validate.json": "sha256:f89fbad97b211342084a6675a5e37696eb615d8aa51f5d81d85268bc3744386c",
    },
}


def _need_temporal() -> None:
    try:
        rt.resolve_binary(rt.layout_for(ROOT / ".factory").tools)
    except rt.TemporalRuntimeError as exc:
        pytest.fail(f"J04 tests need the `temporal` CLI (Homebrew) on PATH: {exc}", pytrace=False)


@contextlib.contextmanager
def frozen_clock() -> Iterator[None]:
    """The fixture builders stamp manifests with `datetime.now` (data/build.py), openpyxl stamps the creation time
    into an .xlsx and zipfile the time of every member: freeze all three, so that two builds of a project are
    byte-identical."""
    import datetime as dt

    import openpyxl.packaging.core as ocore
    import openpyxl.writer.excel as oexcel

    import mlops_factory.data.build as build

    fixed = dt.datetime(2026, 11, 21, tzinfo=dt.UTC)

    class Frozen(dt.datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return fixed.astimezone(tz) if tz else fixed.replace(tzinfo=None)

    class FrozenTime:
        """`time` as zipfile sees it: the modification time of an archive member written from a name is
        the clock (an .xlsx is a zip), everything else is the real module."""

        def time(self) -> float:
            return fixed.timestamp()

        def localtime(self, secs: float | None = None) -> _time.struct_time:
            return _time.gmtime(fixed.timestamp() if secs is None else secs)

        def __getattr__(self, name: str) -> Any:
            return getattr(_time, name)

    saved_from_file = zipfile.ZipInfo.__dict__["from_file"]  # the classmethod object
    original_from_file = zipfile.ZipInfo.from_file

    def from_file(cls: Any, filename: Any, arcname: Any = None, *, strict_timestamps: bool = True) -> Any:
        """A member written from a file (openpyxl's big sheet goes through a temp file) takes the file's mtime."""
        info = original_from_file.__func__(cls, filename, arcname, strict_timestamps=strict_timestamps)  # type: ignore[attr-defined]
        info.date_time = (2026, 11, 21, 0, 0, 0)
        return info

    frozen_dt = SimpleNamespace(datetime=Frozen, timezone=dt.timezone)
    saved = (build.datetime, ocore.datetime, oexcel.datetime, zipfile.time)  # type: ignore[attr-defined]
    zipfile.ZipInfo.from_file = classmethod(from_file)  # type: ignore[method-assign,assignment]
    build.datetime = Frozen  # type: ignore[misc,assignment]
    ocore.datetime = oexcel.datetime = frozen_dt  # type: ignore[assignment]
    zipfile.time = FrozenTime()  # type: ignore[attr-defined]
    try:
        yield
    finally:
        build.datetime, ocore.datetime, oexcel.datetime, zipfile.time = saved  # type: ignore[attr-defined]
        zipfile.ZipInfo.from_file = saved_from_file  # type: ignore[method-assign,assignment]


def _make(case: str, base: Path) -> Path:
    from mlops_factory.testing import anomaly_demo as anomaly
    from mlops_factory.testing import forecast_demo as forecast
    from mlops_factory.testing import fraud_demo as fraud
    from mlops_factory.testing import nlp_demo as nlp
    from mlops_factory.testing import recommendation_demo as recommendation
    from mlops_factory.testing import vision_demo as vision

    mod = {
        "anomaly_demo": anomaly,
        "fraud_demo": fraud,
        "forecast_demo": forecast,
        "recommendation_demo": recommendation,
        "vision_demo": vision,
        "nlp_demo": nlp,
    }[case]
    with frozen_clock():
        root: Path = mod.make_project(base)
    return root


_DEMO_NAME = re.compile(
    r"(?<![A-Za-z0-9_])(anomaly|fraud|forecast|recommendation|vision|nlp)_demo(?![A-Za-z0-9_])"
)


def _as_before_the_rename(node: Any) -> Any:
    """A JSON record with the `<case>_demo` ids written as the old ids (V16, ADR-0086).

    `DVC_BASELINE` is the one recorded measurement of the DVC era and cannot be regenerated; the six cases
    were renamed afterwards. The only difference between a record of today and the recorded one that the
    rename explains is the case id (in values and keys), so it is compared after mapping the ids back: any
    other difference still fails, and the masked identifiers are still checked below."""
    if isinstance(node, str):
        return _DEMO_NAME.sub(r"\1", node)
    if isinstance(node, list):
        return [_as_before_the_rename(x) for x in node]
    if isinstance(node, dict):
        return {_as_before_the_rename(k): _as_before_the_rename(v) for k, v in node.items()}
    return node


def _work_digests(root: Path, case: str) -> dict[str, str]:
    """Every file of every declared stage output, relative to `.factory/work/<case>` (JSON masked)."""
    work = FactoryPaths(root).work / case
    out: dict[str, str] = {}
    for st in load_spec(root, case).stages:
        for o in st.outputs:
            p = root / o
            for f in [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file()):
                rel = f.relative_to(work).as_posix()
                out[rel] = (
                    str(digest_json(_mask(case, rel, _as_before_the_rename(json.loads(f.read_text())))))
                    if f.suffix == ".json"
                    else str(digest_file(f))
                )
    return out


def _check_masked_identifiers(root: Path, case: str) -> None:
    """What the baseline comparison masks is still true of THIS run: each identifier is the independent
    computation over the project's own files."""
    from mlops_factory.cases import case_module

    work = FactoryPaths(root).work / case
    manifests = FactoryPaths(root).data / "manifests"
    split_digest = str(digest_json(json.loads((manifests / f"{case}-split.manifest.json").read_text())))
    assert json.loads((work / "split.json").read_text())["split_manifest"] == split_digest
    validate = json.loads((work / "validate.json").read_text())["assets"]
    for asset, got in validate.items():  # digest of the manifest's file list, recomputed from the manifest
        man = json.loads((manifests / f"{asset}.manifest.json").read_text())
        assert got == digest_json(man["files"]), asset
    expected_code = case_module(case, "pipeline").code_digest(root)  # what the candidate freeze compares with
    trains = sorted((work / "model").glob("*/train.json"))
    assert trains
    for t in trains:
        doc = json.loads(t.read_text())
        assert doc["inputs"]["split_manifest"] == split_digest, t.parent.name
        assert doc["code_digest"] == expected_code, t.parent.name
        assert re.fullmatch(r"[a-z0-9_]+(-[a-z0-9]+)+-[0-9a-f]{20}", doc["trial_key"]), doc["trial_key"]
        listed = work / "model" / "comparison.json"
        if listed.is_file():  # fraud lists every model's key in one place: the same keys
            assert json.loads(listed.read_text())["models"][doc["model_dir"]]["trial_key"] == doc["trial_key"]
        assert doc["mlflow_run_id"] and doc["started_at"] < doc["ended_at"]


def _check_renamed_records(root: Path, case: str) -> None:
    """The records `RENAMED_RECORDS` excuses from the DVC comparison are still true of THIS run."""
    work = FactoryPaths(root).work / case
    manifests = FactoryPaths(root).data / "manifests"
    validate = json.loads((work / "validate.json").read_text())
    assert validate["case"] == case
    assert set(validate["assets"]) == set(runner.case_params(case)["assets"])  # the assets the case declares
    assert f"{case}-split" in validate["assets"]
    for asset, got in validate["assets"].items():  # recomputed from the manifest's own file list
        man = json.loads((manifests / f"{asset}.manifest.json").read_text())
        assert got == digest_json(man["files"]), asset
    for rel in RENAMED_RECORDS[case]:
        if rel.endswith("train.json"):
            doc = json.loads((work / rel).read_text())
            assert doc["case"] == case
            for kind, digest in (doc.get("contracts") or {}).items():
                contract = load_document(root / "contracts" / "cases" / case / f"{kind}.yaml")
                assert digest == contract.content_digest(), (rel, kind)


def test_the_fixture_builds_are_deterministic_with_a_frozen_clock(tmp_path: Path) -> None:
    """Two builds are byte-identical in every manifest, the recommendation asset (an .xlsx) included: the
    reason the manifests, the asset digest and `split_manifest` can be checked against independent values."""
    for case in ("recommendation_demo", "anomaly_demo"):
        a, b = _make(case, tmp_path / case / "a"), _make(case, tmp_path / case / "b")
        names = sorted(p.name for p in (FactoryPaths(a).data / "manifests").glob("*.json"))
        assert names
        for name in names:
            assert (FactoryPaths(a).data / "manifests" / name).read_text() == (
                FactoryPaths(b).data / "manifests" / name
            ).read_text(), (case, name)


def test_the_mask_removes_exact_paths_only() -> None:
    comparison = {"models": {"a": {"trial_key": "k", "x": 1}, "b": {"trial_key": "j"}}, "trial_key": "top"}
    assert _mask("fraud_demo", "model/comparison.json", comparison) == {
        "models": {"a": {"x": 1}, "b": {}},
        "trial_key": "top",
    }
    doc = {
        "split_manifest": "x",
        "keep": {"split_manifest": "nested stays"},
        "inputs": {"split_manifest": "y"},
    }
    assert _mask("anomaly_demo", "split.json", doc) == {
        "keep": {"split_manifest": "nested stays"},
        "inputs": {"split_manifest": "y"},
    }
    train = {"trial_key": "t", "inputs": {"split_manifest": "y", "dev": "d"}, "resources": {"a": 1}, "m": 1}
    assert _mask("anomaly_demo", "model/xgb/train.json", train) == {"inputs": {"dev": "d"}, "m": 1}
    assert _mask("recommendation_demo", "model/svd-32/train.json", train) == {"inputs": {"dev": "d"}, "m": 1}
    vdoc = {"assets": {"online-retail": "d", "other": "e"}}
    assert _mask("recommendation_demo", "validate.json", vdoc) == {"assets": {"other": "e"}}
    assert _mask("anomaly_demo", "validate.json", vdoc) == vdoc  # the asset is masked for its own case only
    assert train["trial_key"] == "t"  # the input is not modified
    assert _mask("anomaly_demo", "features.json", {"trial_key": "t"}) == {
        "trial_key": "t"
    }  # other files: untouched


@pytest.mark.slow
@pytest.mark.timeout(900)
@pytest.mark.parametrize("case", SIX)
def test_s1_temporal_stage_outputs_have_the_digests_dvc_produced(case: str, tmp_path: Path) -> None:
    _need_temporal()
    root = _make(case, tmp_path)
    rec = runner.run(root, case)
    assert rec["exit_code"] == 0, rec["stderr_tail"]
    assert rec["state"] == "succeeded" and rec["ran"] == STAGES and rec["cache_hits"] == []
    assert rec["training_runs"] == 1 and sorted(rec["stage_cache_keys"]) == sorted(STAGES)
    got = _work_digests(root, case)
    want = DVC_BASELINE[case]
    assert sorted(got) == sorted(want), {
        "only_temporal": sorted(set(got) - set(want)),
        "only_dvc": sorted(set(want) - set(got)),
    }
    renamed = RENAMED_RECORDS[case]
    assert set(renamed) <= set(want), case  # a record that is not there cannot be excused
    differing = sorted(f for f in want if f not in renamed and got[f] != want[f])
    assert differing == [], f"{case}: outputs differ from DVC's: {differing}"
    assert sum(1 for f in want if not f.endswith(".json")) >= 5  # the check covers real model/data files
    _check_masked_identifiers(root, case)
    _check_renamed_records(root, case)


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_s1_a_second_run_is_all_cache_hits_and_trains_nothing(tmp_path: Path) -> None:
    _need_temporal()
    root = _make("anomaly_demo", tmp_path)
    first = runner.run(root, "anomaly_demo")
    assert first["exit_code"] == 0 and first["training_runs"] == 1, first["stderr_tail"]
    before = _work_digests(root, "anomaly_demo")
    second = runner.run(root, "anomaly_demo")
    assert second["exit_code"] == 0, second["stderr_tail"]
    assert second["stale_before"] == [] and second["ran"] == [] and second["cache_hits"] == STAGES
    assert second["training_runs"] == 0  # a cache hit is never reported as a new training
    assert second["workflow_id"] == first["workflow_id"] and second["run_id"] != first["run_id"]
    assert second["disposition"] == "revalidated"
    assert _work_digests(root, "anomaly_demo") == before


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_s1_deleted_outputs_are_rebuilt_not_reported_from_an_old_run(tmp_path: Path) -> None:
    """Same identity, finished workflow, but an output is gone. DVC restored it from its content-addressed
    cache and ran nothing (measured 2026-11-21: all five stages 'cached'). The stage cache keeps no copy of
    outputs, so it re-runs the stage that made it (`output_missing`) instead of reporting the old run: a
    DIFFERENCE from DVC, in the safe direction (more compute, never a stale or invented output). The model
    directory holds `train.json` (run id, times), so its digest moves and `predict_dev` follows; the rebuilt
    model files are byte-identical."""
    _need_temporal()
    root = _make("anomaly_demo", tmp_path)
    assert runner.run(root, "anomaly_demo")["exit_code"] == 0
    before = _work_digests(root, "anomaly_demo")
    shutil.rmtree(FactoryPaths(root).work / "anomaly_demo" / "model")
    again = runner.run(root, "anomaly_demo")
    assert again["exit_code"] == 0, again["stderr_tail"]
    assert again["ran"] == ["train", "predict_dev"] and again["cache_hits"] == [
        "validate",
        "split",
        "features",
    ]
    assert again["training_runs"] == 1  # the model was rebuilt: that IS a new training
    after = _work_digests(root, "anomaly_demo")
    # the rebuilt model, features and predictions are byte-identical (a JSON record may differ: the adapter
    # finds the earlier MLflow run of the same inputs and says so)
    byte_files = [f for f in before if not f.endswith(".json")]
    assert byte_files and {f: after[f] for f in byte_files} == {f: before[f] for f in byte_files}


# ----------------------------------------------------------------------------- the re-run behaviour

FEATS = ["Type", "Air temperature [K]", "Torque [Nm]"]
# What `dvc repro` re-ran for the same change on the same fixture project (second run), measured 2026-11-21
# with the DVC renderer of P01 (docs/dev/report/m7-j04-equivalence.md).
DVC_RERUN: dict[str, list[str]] = {
    "nothing": [],
    "params_train": ["train", "predict_dev"],
    "params_device": ["train", "predict_dev"],
    "params_features": ["features", "train"],
    "data": ["validate", "split", "features", "train"],
    "target_data": STAGES,
    "code": STAGES,
    "lock": STAGES,
}
# Stages the stage cache re-runs beyond DVC's set, and why: the stage reads what changed (spec.DOCUMENTED_EXTRAS;
# DVC's dvc.yaml did not declare it, so it reused the output). The fixture model (the target mean) is
# byte-identical after these changes, so DVC's reuse happened to be harmless here.
EXTRA_RERUNS: dict[str, dict[str, str]] = {
    "params_features": {"predict_dev": "predict_dev reads the features directory (declared in the spec)"},
    "data": {"predict_dev": "predict_dev reads the features directory (declared in the spec)"},
}


def _fixture_project(tmp_path: Path) -> Path:
    import pandas as pd

    from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef

    root = tmp_path / "proj"
    root.mkdir()
    for rel in (
        "pyproject.toml",
        "uv.lock",
        "src/mlops_factory/pipelines/stage.py",
        "src/mlops_factory/data/validate.py",
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts", root / "contracts")
    _split(root, _frame())
    runner.render(
        root,
        "fixture",
        {"assets": ["fixture-split"], "features": FEATS, "train": {"scale": 1.0}, "device": "cpu"},
        contract_case="anomaly_demo",
    )
    del pd, DataManifest, FileEntry, SourceRef
    return root


def _frame() -> Any:
    import pandas as pd

    df = pd.read_csv(ROOT / "fixtures/anomaly/clean.csv")
    df.insert(0, "row_id", df["UDI"].astype(str))
    return df


def _split(root: Path, df: Any) -> None:
    from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef

    paths = FactoryPaths(root).ensure()
    d = paths.data / "splits" / "fixture"
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, part in (("train", df.iloc[:200]), ("dev", df.iloc[200:])):
        f = d / f"{name}.parquet"
        part.to_parquet(f, index=False)
        entries.append(
            FileEntry(
                path=f.relative_to(paths.factory).as_posix(), digest=digest_file(f), bytes=f.stat().st_size
            )
        )
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id="fixture-split",
        kind="split",
        source=SourceRef(url="fixture://anomaly", license="synthetic", publisher="test"),
        files=entries,
        created_at="2026-11-14T00:00:00Z",
    )  # type: ignore[arg-type]
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / "fixture-split.manifest.json").write_text(man.model_dump_json(indent=1))


def _edit_params(root: Path, **changes: object) -> None:
    p = root / "pipelines/fixture/params.yaml"
    data = yaml.safe_load(p.read_text())
    data.update(changes)
    p.write_text(yaml.safe_dump(data, sort_keys=False))


def _change(root: Path, kind: str) -> None:
    if kind == "nothing":
        return
    if kind == "params_train":
        _edit_params(root, train={"scale": 2.0})
    elif kind == "params_device":
        _edit_params(root, device="mps")
    elif kind == "params_features":
        _edit_params(root, features=[*FEATS, "Tool wear [min]"])
    elif kind == "data":
        df = _frame()
        df.loc[0, "Torque [Nm]"] += 1.0
        _split(root, df)
    elif kind == "target_data":
        df = _frame()
        df.loc[0, "Machine failure"] = 1 - df.loc[0, "Machine failure"]
        _split(root, df)
    elif kind == "code":
        with (root / "src/mlops_factory/pipelines/stage.py").open("a") as fh:
            fh.write("\n# code change\n")
    elif kind == "lock":
        with (root / "uv.lock").open("a") as fh:
            fh.write("\n# dependency change\n")
    else:  # pragma: no cover
        raise AssertionError(kind)


@pytest.mark.slow
@pytest.mark.timeout(400)
@pytest.mark.parametrize("kind", list(DVC_RERUN))
def test_s1_a_change_re_runs_what_dvc_re_ran_and_only_what_reads_it(kind: str, tmp_path: Path) -> None:
    _need_temporal()
    root = _fixture_project(tmp_path)
    first = runner.run(root, "fixture")
    assert first["exit_code"] == 0 and first["ran"] == STAGES, first["stderr_tail"]
    _change(root, kind)
    again = runner.run(root, "fixture")
    assert again["exit_code"] == 0, again["stderr_tail"]
    dvc_set = set(DVC_RERUN[kind])
    ran = set(again["ran"])
    assert dvc_set <= ran, (
        f"{kind}: DVC re-ran {sorted(dvc_set - ran)} and the stage cache did not (a stale output)"
    )
    extras = ran - dvc_set
    assert extras == set(EXTRA_RERUNS.get(kind, {})), f"{kind}: unexplained extra re-runs {sorted(extras)}"
    assert sorted(again["cache_hits"] + again["ran"], key=STAGES.index) == STAGES
    assert again["training_runs"] == (1 if "train" in ran else 0)


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_s1_an_adapter_code_change_re_runs_the_stages_that_import_it(tmp_path: Path) -> None:
    """The real anomaly adapter: DVC (measured 2026-11-21) re-ran `train` and `predict_dev` and reused
    validate, split and features, both for `threshold.py` (a `train` dependency only; the model directory then
    changes, so `predict_dev` follows) and for `iforest.py` (a dependency of both)."""
    _need_temporal()
    root = _make("anomaly_demo", tmp_path)
    assert runner.run(root, "anomaly_demo")["exit_code"] == 0
    for rel in ("threshold.py", "iforest.py"):
        with (root / "src/mlops_factory/cases/anomaly_demo" / rel).open("a") as fh:
            fh.write("\n# J04 edit\n")
        again = runner.run(root, "anomaly_demo")
        assert again["exit_code"] == 0, again["stderr_tail"]
        assert again["ran"] == ["train", "predict_dev"], (rel, again["ran"])
        assert again["cache_hits"] == ["validate", "split", "features"], rel


def test_s1_the_extra_reruns_are_declared_reads_of_the_spec() -> None:
    """The stages beyond DVC's set are not an accident: each is a documented extra of the spec."""
    from mlops_factory.orchestration.spec import DOCUMENTED_EXTRAS

    declared = {(st, item) for st, kind, item, _why in DOCUMENTED_EXTRAS if kind == "deps"}
    assert ("predict_dev", "{work}/features") in declared
    for changes in EXTRA_RERUNS.values():
        for stage, why in changes.items():
            assert stage == "predict_dev" and "features directory" in why


def test_s1_the_retired_dvc_locks_are_recorded() -> None:
    assert set(RETIRED_DVC_LOCKS) == set(SIX)
    assert all(len(v) == 64 and int(v, 16) >= 0 for v in RETIRED_DVC_LOCKS.values())
    assert not any(
        (ROOT / "pipelines" / c / "dvc.lock").exists() for c in SIX
    )  # retired after they were recorded


# ----------------------------------------------------------------------------- J04-S2: candidate.v2 provenance

# A booster used in a process that imported torch crashes it (M01), and a pytest-xdist worker may have imported
# torch: the whole flow (project, pipeline run, provenance, freezing) runs in a FRESH interpreter. The stage
# processes of the Temporal run are fresh processes anyway; the freeze loads the booster in this child.
S2_FLOW = r"""
import json, os, sys
from pathlib import Path

base = Path(sys.argv[1])
os.environ.update({"FACTORY_NO_NETWORK": "1"})
os.environ.pop("FACTORY_PROFILE", None)
from mlops_factory.testing import fraud_demo as fx
from mlops_factory.pipelines import runner
from mlops_factory.paths import FactoryPaths
from mlops_factory.cases.fraud_demo.candidate import freeze_candidate
from mlops_factory.lineage import freeze as fr
from mlops_factory.lineage.docs import DocStore
from mlops_factory.lineage.freeze import FreezeRefused, verify_candidate, verify_candidate_any
from mlops_factory.orchestration.ledger import open_readonly, workflow_events

out = {}
root = fx.make_project(base, boosters=True)
paths = FactoryPaths(root)
rec = runner.run(root, "fraud_demo")
out["run"] = {k: rec[k] for k in ("exit_code", "state", "ran", "cache_hits", "workflow_id", "run_id", "stage_cache_keys", "training_runs")}
out["run"]["stderr_tail"] = rec["stderr_tail"]
assert rec["exit_code"] == 0, rec["stderr_tail"]

prov = fr.pipeline_provenance(root, "fraud_demo")
out["prov"] = prov.model_dump(mode="json")
store = fx.local_store(root)

out["v2"] = {}
for m in ("xgboost", "lightgbm"):
    fc = freeze_candidate(root, m, store, request_id="req-j04", budget_reservation_id="res-j04", pipeline=prov)
    doc = DocStore.for_paths(paths).find(fc.digest)
    check = verify_candidate_any(paths, fc.digest, data=True)
    out["v2"][m] = {
        "digest": fc.digest,
        "schema_version": fc.manifest.schema_version,
        "stored_schema_version": doc.schema_version,
        "has_dvc_lock": "dvc_lock" in fc.manifest.model_dump(),
        "pipeline": fc.manifest.pipeline.model_dump(mode="json"),
        "verify_ok": check.ok,
        "problems": list(check.problems),
        "v1_reader_refuses": bool(verify_candidate(paths, fc.digest).problems),
    }
fc1 = freeze_candidate(root, "hgb", store, request_id="req-j04", budget_reservation_id="res-j04")
out["v1"] = {
    "schema_version": fc1.manifest.schema_version,
    "dvc_lock": fc1.manifest.dvc_lock,
    "has_pipeline": hasattr(fc1.manifest, "pipeline"),
    "verify_ok": verify_candidate(paths, fc1.digest, data=True).ok,
}

# the ledger's mirror of the workflow: the same id and the keys the stage cache recorded
with open_readonly(paths.control_db) as led:
    evs = [e for e in workflow_events(led) if e["entity_id"] == rec["workflow_id"]]
out["events"] = [
    {"kind": e["kind"], "stage": e["detail"].get("stage"), "cache_key": e["detail"].get("cache_key"), "run_id": e["detail"].get("run_id")}
    for e in evs
]

# a project that moved on since the run cannot be frozen with a provenance (the record no longer matches)
lock = root / "uv.lock"
lock.write_text(lock.read_text() + "\n# moved on\n")
try:
    fr.pipeline_provenance(root, "fraud_demo")
    out["moved_on"] = "no refusal"
except FreezeRefused as exc:
    out["moved_on"] = exc.reason
try:
    freeze_candidate(root, "xgboost", store, request_id="req-j04", budget_reservation_id="res-j04", pipeline=prov)
    out["moved_on_freeze"] = "no refusal"
except FreezeRefused as exc:
    out["moved_on_freeze"] = exc.reason
print("RESULT " + json.dumps(out, sort_keys=True, default=str))
"""


@pytest.fixture(scope="module")
def s2(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    _need_temporal()
    base = tmp_path_factory.mktemp("j04-s2")
    env = {**os.environ, "FACTORY_NO_NETWORK": "1"}
    env.pop("FACTORY_PROJECT_ROOT", None)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", S2_FLOW, str(base)],
        capture_output=True,
        text=True,
        timeout=1500,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\n{proc.stderr[-3000:]}\n{proc.stdout[-1000:]}"
    line = next(x for x in reversed(proc.stdout.splitlines()) if x.startswith("RESULT "))
    doc: dict[str, Any] = json.loads(line.removeprefix("RESULT "))
    doc["base"] = str(base)
    return doc


@pytest.mark.slow
@pytest.mark.timeout(1600)
def test_s2_a_candidate_from_a_temporal_run_is_v2_with_workflow_id_and_stage_cache_keys(
    s2: dict[str, Any],
) -> None:
    run, prov = s2["run"], s2["prov"]
    assert run["state"] == "succeeded" and run["ran"] == STAGES and run["training_runs"] == 1
    assert prov["engine"] == "temporal" and prov["workflow_id"] == run["workflow_id"]
    assert run["workflow_id"].startswith("pipeline-fraud_demo-")
    assert sorted(prov["stage_cache_keys"]) == sorted(STAGES)
    assert all(k.startswith("sha256:") for k in prov["stage_cache_keys"].values())
    assert prov["code_digest"].startswith("sha256:")
    for m in ("xgboost", "lightgbm"):
        c = s2["v2"][m]
        assert c["schema_version"] == c["stored_schema_version"] == "factory.candidate/v2"
        assert c["pipeline"] == prov  # the candidate carries exactly the provenance of the run
        assert c["has_dvc_lock"] is False
        assert c["verify_ok"], c["problems"]
        assert c["v1_reader_refuses"] is True  # a v1 reader does not read v2 (ADR-0067)


@pytest.mark.slow
@pytest.mark.timeout(1600)
def test_s2_the_ledger_mirrors_the_same_workflow_and_keys(s2: dict[str, Any]) -> None:
    run = s2["run"]
    kinds = [e["kind"] for e in s2["events"]]
    assert (
        kinds[0] == "workflow_started"
        and kinds[-1] == "workflow_finished"
        and kinds.count("stage_recorded") == 5
    )
    recorded = {e["stage"]: e["cache_key"] for e in s2["events"] if e["kind"] == "stage_recorded"}
    assert recorded == run["stage_cache_keys"]  # what the workflow reported is what the ledger holds
    assert len({e["run_id"] for e in s2["events"]}) == 1


@pytest.mark.slow
@pytest.mark.timeout(1600)
def test_s2_a_model_of_the_m5_kind_is_still_v1_with_its_dvc_lock_field(s2: dict[str, Any]) -> None:
    v1 = s2["v1"]
    assert v1["schema_version"] == "factory.candidate/v1" and v1["verify_ok"]
    assert (
        v1["has_pipeline"] is False and v1["dvc_lock"] is None
    )  # no dvc.lock any more: the field is optional


@pytest.mark.slow
@pytest.mark.timeout(1600)
def test_s2_a_project_that_moved_on_cannot_be_frozen_with_a_provenance(s2: dict[str, Any]) -> None:
    assert s2["moved_on"] == "provenance_mismatch"
    assert s2["moved_on_freeze"] == "provenance_mismatch"


def test_s2_provenance_is_refused_without_a_run(tmp_path: Path) -> None:
    from mlops_factory.lineage.freeze import FreezeRefused, pipeline_provenance

    root = tmp_path / "proj"
    FactoryPaths(root).ensure()
    runner.render(root, "nlp_demo")
    with pytest.raises(FreezeRefused) as e1:
        pipeline_provenance(root, "nlp_demo")  # no params-matching records at all
    assert e1.value.reason == "provenance_missing"
    with pytest.raises(FreezeRefused) as e2:
        pipeline_provenance(tmp_path / "empty", "nlp_demo")  # no pipeline at all
    assert e2.value.reason == "provenance_missing"


def test_s2_v1_candidates_are_frozen_and_verified_as_before(tmp_path: Path) -> None:
    """The toy project stands in for the M5 candidates: a v1 freeze reads `dvc_lock` from the source snapshot
    exactly as before, and verifies; a v2-only reader (`verify_candidate_any`) also accepts it."""
    from mlops_factory.lineage.freeze import freeze, verify_candidate, verify_candidate_any
    from mlops_factory.lineage.toy import build_toy_project

    toy = build_toy_project(tmp_path)
    fc = freeze(toy.paths, toy.trials[0], toy.tracking)
    assert fc.manifest.schema_version == "factory.candidate/v1"
    assert fc.manifest.dvc_lock is not None and fc.manifest.dvc_lock.startswith("sha256:")  # type: ignore[union-attr]
    assert verify_candidate(toy.paths, fc.digest, data=True).ok
    assert verify_candidate_any(toy.paths, fc.digest, data=True).ok
