"""J02 (unit): payload refusals, stage-cache invalidation matrix, retry policy, spec equivalence with DVC.

J02-S1 (granularity, key level): the stages that miss after a change are exactly those the old DVC DAG
would re-run, for every dependency file and params key of two real case specs.
J02-S2: raw SMS-like text, image bytes, long strings, secret-looking tokens and home paths are refused
by the type and the guard on encode and on decode, and never appear in an exception.
"""

from __future__ import annotations

import ast
import base64
import copy
import enum
import inspect
import json
import os
import platform
import re
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
import temporalio.api.common.v1
import temporalio.api.failure.v1
import temporalio.common
import temporalio.exceptions
import yaml
from pydantic import ValidationError
from temporalio.exceptions import ApplicationError

from mlops_factory.contracts.pipeline_spec import PipelineSpec, PipelineSpecError
from mlops_factory.orchestration import activities as act_mod
from mlops_factory.orchestration import payloads as pl
from mlops_factory.orchestration import stagecache as sc
from mlops_factory.orchestration.activities import (
    STAGE_OPERATION,
    STAGE_RETRY_POLICY,
    stage_activity_options,
    worst_case_cleanup_seconds,
)
from mlops_factory.orchestration.spec import (
    DOCUMENTED_EXTRAS,
    DependencyView,
    assert_equivalent_to_dvc,
    default_params,
    dependency_differences,
    documented_extras,
    dvc_dependency_view,
    dvc_render_view,
    dvc_table_doc,
    extra_vs_dvc,
    load_pipeline_yaml,
    load_spec,
    missing_vs_dvc,
    spec_dependency_view,
    spec_for_case,
    undocumented_extras,
)

ROOT = Path(__file__).resolve().parents[2]


def _look(cache: sc.StageCache, spec: PipelineSpec, stage: str, key: str) -> sc.Lookup:
    return cache.lookup(stage, key, spec.stage(stage).outputs)


CASES = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
SMS = (
    "WINNER!! As a valued network customer you have been selected to receive a 900 pound prize reward! "
    "To claim call 09061701461. Claim code KL341. Valid 12 hours only."
)
NOTE_SMS = (
    "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005 Text FA to 87121 to receive entry"
)
SECRET = "sk-proj-AbCdEf0123456789xyzXYZ"
HOME_PATH = "/Users/alice/Documents/customers/history.csv"
IMAGE_BYTES = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4


def _leaks(exc: BaseException, *needles: str) -> list[str]:
    text = str(exc) + repr(exc) + "".join(traceback.format_exception(exc))
    return [n for n in needles if n in text]


# The `dvc.yaml` of each case as committed before J04 retired DVC (deps, params, outs per stage).
RETIRED_DVC_YAML: dict[str, str] = {
    "anomaly_demo": """\
stages:
  validate:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/data/manifests/ai4i2020.manifest.json
    - .factory/data/manifests/anomaly_demo-split.manifest.json
    params:
    - pipelines/anomaly_demo/params.yaml:
      - assets
    outs:
    - .factory/work/anomaly_demo/validate.json
  split:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/work/anomaly_demo/validate.json
    params: []
    outs:
    - .factory/work/anomaly_demo/split.json
    - .factory/work/anomaly_demo/split
  features:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - contracts/cases/anomaly_demo/data.yaml
    - .factory/work/anomaly_demo/split.json
    params:
    - pipelines/anomaly_demo/params.yaml:
      - features
    outs:
    - .factory/work/anomaly_demo/features.json
    - .factory/work/anomaly_demo/features
  train:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/anomaly_demo/__init__.py
    - src/mlops_factory/cases/anomaly_demo/artifacts.py
    - src/mlops_factory/cases/anomaly_demo/baseline.py
    - src/mlops_factory/cases/anomaly_demo/devmetrics.py
    - src/mlops_factory/cases/anomaly_demo/features.py
    - src/mlops_factory/cases/anomaly_demo/iforest.py
    - src/mlops_factory/cases/anomaly_demo/models.py
    - src/mlops_factory/cases/anomaly_demo/pipeline.py
    - src/mlops_factory/cases/anomaly_demo/threshold.py
    - contracts/cases/anomaly_demo/data.yaml
    - src/mlops_factory/evaluation/metrics.py
    - .factory/work/anomaly_demo/features.json
    params:
    - pipelines/anomaly_demo/params.yaml:
      - train
      - device
    outs:
    - .factory/work/anomaly_demo/model
  predict_dev:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/anomaly_demo/__init__.py
    - src/mlops_factory/cases/anomaly_demo/artifacts.py
    - src/mlops_factory/cases/anomaly_demo/baseline.py
    - src/mlops_factory/cases/anomaly_demo/features.py
    - src/mlops_factory/cases/anomaly_demo/iforest.py
    - src/mlops_factory/cases/anomaly_demo/models.py
    - src/mlops_factory/cases/anomaly_demo/pipeline.py
    - .factory/work/anomaly_demo/model
    params:
    - pipelines/anomaly_demo/params.yaml:
      - device
    outs:
    - .factory/work/anomaly_demo/predictions
""",
    "fraud_demo": """\
stages:
  validate:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/data/manifests/fraud-transactions-v1-lite.manifest.json
    - .factory/data/manifests/fraud_demo-split.manifest.json
    params:
    - pipelines/fraud_demo/params.yaml:
      - assets
    outs:
    - .factory/work/fraud_demo/validate.json
  split:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/work/fraud_demo/validate.json
    params: []
    outs:
    - .factory/work/fraud_demo/split.json
    - .factory/work/fraud_demo/split
  features:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - contracts/cases/fraud_demo/data.yaml
    - .factory/work/fraud_demo/split.json
    params:
    - pipelines/fraud_demo/params.yaml:
      - features
    outs:
    - .factory/work/fraud_demo/features.json
    - .factory/work/fraud_demo/features
  train:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/fraud_demo/__init__.py
    - src/mlops_factory/cases/fraud_demo/artifacts.py
    - src/mlops_factory/cases/fraud_demo/devmetrics.py
    - src/mlops_factory/cases/fraud_demo/features.py
    - src/mlops_factory/cases/fraud_demo/models.py
    - src/mlops_factory/cases/fraud_demo/pipeline.py
    - src/mlops_factory/cases/fraud_demo/requests.py
    - src/mlops_factory/cases/fraud_demo/threshold.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/evaluation/metrics.py
    - src/mlops_factory/interfaces/cases.py
    - src/mlops_factory/profiles.py
    - src/mlops_factory/tabular/__init__.py
    - src/mlops_factory/tabular/formats.py
    - src/mlops_factory/tabular/io.py
    - src/mlops_factory/tabular/params.py
    - src/mlops_factory/tabular/process.py
    - src/mlops_factory/tabular/train.py
    - contracts/cases/fraud_demo/autonomy.yaml
    - contracts/cases/fraud_demo/business.yaml
    - contracts/cases/fraud_demo/data.yaml
    - contracts/cases/fraud_demo/evaluation.yaml
    - .factory/work/fraud_demo/split.json
    - .factory/work/fraud_demo/features.json
    params:
    - pipelines/fraud_demo/params.yaml:
      - train
      - device
    outs:
    - .factory/work/fraud_demo/model
  predict_dev:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/fraud_demo/__init__.py
    - src/mlops_factory/cases/fraud_demo/artifacts.py
    - src/mlops_factory/cases/fraud_demo/devmetrics.py
    - src/mlops_factory/cases/fraud_demo/features.py
    - src/mlops_factory/cases/fraud_demo/models.py
    - src/mlops_factory/cases/fraud_demo/pipeline.py
    - src/mlops_factory/cases/fraud_demo/requests.py
    - src/mlops_factory/cases/fraud_demo/threshold.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/evaluation/metrics.py
    - src/mlops_factory/interfaces/cases.py
    - src/mlops_factory/profiles.py
    - src/mlops_factory/tabular/__init__.py
    - src/mlops_factory/tabular/formats.py
    - src/mlops_factory/tabular/io.py
    - src/mlops_factory/tabular/params.py
    - src/mlops_factory/tabular/process.py
    - src/mlops_factory/tabular/train.py
    - .factory/work/fraud_demo/split.json
    - .factory/work/fraud_demo/features.json
    - .factory/work/fraud_demo/model
    params:
    - pipelines/fraud_demo/params.yaml:
      - device
    outs:
    - .factory/work/fraud_demo/predictions
""",
    "forecast_demo": """\
stages:
  validate:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/data/manifests/bike-sharing.manifest.json
    - .factory/data/manifests/forecast_demo-split.manifest.json
    params:
    - pipelines/forecast_demo/params.yaml:
      - assets
    outs:
    - .factory/work/forecast_demo/validate.json
  split:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/work/forecast_demo/validate.json
    params: []
    outs:
    - .factory/work/forecast_demo/split.json
    - .factory/work/forecast_demo/split
  features:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - contracts/cases/forecast_demo/data.yaml
    - .factory/work/forecast_demo/split.json
    params:
    - pipelines/forecast_demo/params.yaml:
      - features
    outs:
    - .factory/work/forecast_demo/features.json
    - .factory/work/forecast_demo/features
  train:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/forecast_demo/__init__.py
    - src/mlops_factory/cases/forecast_demo/artifacts.py
    - src/mlops_factory/cases/forecast_demo/boosters.py
    - src/mlops_factory/profiles.py
    - src/mlops_factory/tabular/__init__.py
    - src/mlops_factory/tabular/formats.py
    - src/mlops_factory/tabular/io.py
    - src/mlops_factory/tabular/params.py
    - src/mlops_factory/tabular/process.py
    - src/mlops_factory/tabular/train.py
    - src/mlops_factory/cases/forecast_demo/features.py
    - src/mlops_factory/cases/forecast_demo/hgb.py
    - src/mlops_factory/cases/forecast_demo/models.py
    - src/mlops_factory/cases/forecast_demo/naive.py
    - src/mlops_factory/cases/forecast_demo/pipeline.py
    - src/mlops_factory/cases/forecast_demo/report.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/skops_io.py
    - src/mlops_factory/interfaces/cases.py
    - src/mlops_factory/contracts/base.py
    - src/mlops_factory/contracts/contracts.py
    - src/mlops_factory/contracts/registry.py
    - src/mlops_factory/evaluation/__init__.py
    - src/mlops_factory/evaluation/metrics.py
    - src/mlops_factory/evaluation/bootstrap.py
    - src/mlops_factory/interfaces/evaluation.py
    - contracts/cases/forecast_demo/data.yaml
    - contracts/cases/forecast_demo/evaluation.yaml
    - .factory/work/forecast_demo/features.json
    params:
    - pipelines/forecast_demo/params.yaml:
      - train
      - device
    outs:
    - .factory/work/forecast_demo/model
  predict_dev:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/forecast_demo/__init__.py
    - src/mlops_factory/cases/forecast_demo/artifacts.py
    - src/mlops_factory/cases/forecast_demo/boosters.py
    - src/mlops_factory/profiles.py
    - src/mlops_factory/tabular/__init__.py
    - src/mlops_factory/tabular/formats.py
    - src/mlops_factory/tabular/io.py
    - src/mlops_factory/tabular/params.py
    - src/mlops_factory/tabular/process.py
    - src/mlops_factory/tabular/train.py
    - src/mlops_factory/cases/forecast_demo/features.py
    - src/mlops_factory/cases/forecast_demo/hgb.py
    - src/mlops_factory/cases/forecast_demo/models.py
    - src/mlops_factory/cases/forecast_demo/naive.py
    - src/mlops_factory/cases/forecast_demo/pipeline.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/skops_io.py
    - src/mlops_factory/interfaces/cases.py
    - src/mlops_factory/contracts/base.py
    - src/mlops_factory/contracts/contracts.py
    - src/mlops_factory/contracts/registry.py
    - contracts/cases/forecast_demo/data.yaml
    - .factory/work/forecast_demo/model
    params:
    - pipelines/forecast_demo/params.yaml:
      - device
    outs:
    - .factory/work/forecast_demo/predictions
""",
    "recommendation_demo": """\
stages:
  validate:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/data/manifests/online-retail.manifest.json
    - .factory/data/manifests/recommendation_demo-split.manifest.json
    params:
    - pipelines/recommendation_demo/params.yaml:
      - assets
    outs:
    - .factory/work/recommendation_demo/validate.json
  split:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/work/recommendation_demo/validate.json
    params: []
    outs:
    - .factory/work/recommendation_demo/split.json
    - .factory/work/recommendation_demo/split
  features:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - contracts/cases/recommendation_demo/data.yaml
    - .factory/work/recommendation_demo/split.json
    params:
    - pipelines/recommendation_demo/params.yaml:
      - features
    outs:
    - .factory/work/recommendation_demo/features.json
    - .factory/work/recommendation_demo/features
  train:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/recommendation_demo/__init__.py
    - src/mlops_factory/cases/recommendation_demo/artifacts.py
    - src/mlops_factory/cases/recommendation_demo/cleaning.py
    - src/mlops_factory/cases/recommendation_demo/data.py
    - src/mlops_factory/cases/recommendation_demo/devmetrics.py
    - src/mlops_factory/cases/recommendation_demo/models.py
    - src/mlops_factory/cases/recommendation_demo/pipeline.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/interfaces/cases.py
    - src/mlops_factory/evaluation/metrics.py
    - src/mlops_factory/evaluation/bootstrap.py
    - contracts/cases/recommendation_demo/data.yaml
    - contracts/cases/recommendation_demo/evaluation.yaml
    - .factory/data/manifests/recommendation_demo-split.manifest.json
    - .factory/work/recommendation_demo/split.json
    - .factory/work/recommendation_demo/features.json
    params:
    - pipelines/recommendation_demo/params.yaml:
      - train
      - device
    outs:
    - .factory/work/recommendation_demo/model
  predict_dev:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/recommendation_demo/__init__.py
    - src/mlops_factory/cases/recommendation_demo/artifacts.py
    - src/mlops_factory/cases/recommendation_demo/cleaning.py
    - src/mlops_factory/cases/recommendation_demo/data.py
    - src/mlops_factory/cases/recommendation_demo/models.py
    - src/mlops_factory/cases/recommendation_demo/pipeline.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/interfaces/cases.py
    - .factory/work/recommendation_demo/features.json
    - .factory/work/recommendation_demo/model
    params:
    - pipelines/recommendation_demo/params.yaml:
      - device
    outs:
    - .factory/work/recommendation_demo/predictions
""",
    "vision_demo": """\
stages:
  validate:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/data/manifests/fashion-mnist.manifest.json
    - .factory/data/manifests/vision_demo-split.manifest.json
    params:
    - pipelines/vision_demo/params.yaml:
      - assets
    outs:
    - .factory/work/vision_demo/validate.json
  split:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/work/vision_demo/validate.json
    params: []
    outs:
    - .factory/work/vision_demo/split.json
    - .factory/work/vision_demo/split
  features:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - contracts/cases/vision_demo/data.yaml
    - .factory/work/vision_demo/split.json
    params:
    - pipelines/vision_demo/params.yaml:
      - features
    outs:
    - .factory/work/vision_demo/features.json
    - .factory/work/vision_demo/features
  train:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/vision_demo/__init__.py
    - src/mlops_factory/cases/vision_demo/artifacts.py
    - src/mlops_factory/cases/vision_demo/builder.py
    - src/mlops_factory/cases/vision_demo/cnn.py
    - src/mlops_factory/cases/vision_demo/data.py
    - src/mlops_factory/cases/vision_demo/devmetrics.py
    - src/mlops_factory/cases/vision_demo/linear.py
    - src/mlops_factory/cases/vision_demo/models.py
    - src/mlops_factory/cases/vision_demo/pipeline.py
    - src/mlops_factory/cases/vision_demo/png.py
    - src/mlops_factory/cases/vision_demo/preprocess.py
    - src/mlops_factory/cases/vision_demo/runtime.py
    - src/mlops_factory/cases/vision_demo/transfer.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/contracts/base.py
    - src/mlops_factory/contracts/manifests.py
    - src/mlops_factory/evaluation/metrics.py
    - src/mlops_factory/interfaces/cases.py
    - src/mlops_factory/lineage/docs.py
    - src/mlops_factory/paths.py
    - src/mlops_factory/skops_io.py
    - contracts/cases/vision_demo/data.yaml
    - contracts/cases/vision_demo/experiment.yaml
    - .factory/data/manifests/model-mobilenetv3_small_100.manifest.json
    - .factory/models/mobilenetv3_small_100/model.safetensors
    - .factory/models/mobilenetv3_small_100/config.json
    - .factory/work/vision_demo/features.json
    params:
    - pipelines/vision_demo/params.yaml:
      - train
      - device
    outs:
    - .factory/work/vision_demo/model
  predict_dev:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/vision_demo/__init__.py
    - src/mlops_factory/cases/vision_demo/artifacts.py
    - src/mlops_factory/cases/vision_demo/cnn.py
    - src/mlops_factory/cases/vision_demo/data.py
    - src/mlops_factory/cases/vision_demo/linear.py
    - src/mlops_factory/cases/vision_demo/models.py
    - src/mlops_factory/cases/vision_demo/pipeline.py
    - src/mlops_factory/cases/vision_demo/preprocess.py
    - src/mlops_factory/cases/vision_demo/runtime.py
    - src/mlops_factory/cases/vision_demo/transfer.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/interfaces/cases.py
    - src/mlops_factory/paths.py
    - src/mlops_factory/skops_io.py
    - .factory/work/vision_demo/model
    params:
    - pipelines/vision_demo/params.yaml:
      - device
    outs:
    - .factory/work/vision_demo/predictions
""",
    "nlp_demo": """\
stages:
  validate:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/data/manifests/sms-spam.manifest.json
    - .factory/data/manifests/nlp_demo-split.manifest.json
    params:
    - pipelines/nlp_demo/params.yaml:
      - assets
    outs:
    - .factory/work/nlp_demo/validate.json
  split:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - .factory/work/nlp_demo/validate.json
    params: []
    outs:
    - .factory/work/nlp_demo/split.json
    - .factory/work/nlp_demo/split
  features:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - contracts/cases/nlp_demo/data.yaml
    - .factory/work/nlp_demo/split.json
    params:
    - pipelines/nlp_demo/params.yaml:
      - features
    outs:
    - .factory/work/nlp_demo/features.json
    - .factory/work/nlp_demo/features
  train:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/nlp_demo/__init__.py
    - src/mlops_factory/cases/nlp_demo/artifacts.py
    - src/mlops_factory/cases/nlp_demo/devmetrics.py
    - src/mlops_factory/cases/nlp_demo/encoder.py
    - src/mlops_factory/cases/nlp_demo/linear.py
    - src/mlops_factory/cases/nlp_demo/minilm.py
    - src/mlops_factory/cases/nlp_demo/models.py
    - src/mlops_factory/cases/nlp_demo/pipeline.py
    - src/mlops_factory/cases/nlp_demo/text.py
    - src/mlops_factory/cases/nlp_demo/tfidf.py
    - src/mlops_factory/cases/nlp_demo/threshold.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/contracts/base.py
    - src/mlops_factory/contracts/contracts.py
    - src/mlops_factory/contracts/manifests.py
    - src/mlops_factory/contracts/registry.py
    - src/mlops_factory/data/cases.py
    - src/mlops_factory/evaluation/metrics.py
    - src/mlops_factory/interfaces/cases.py
    - src/mlops_factory/skops_io.py
    - src/mlops_factory/tracking/mlflow_adapter.py
    - contracts/cases/nlp_demo/data.yaml
    - contracts/cases/nlp_demo/autonomy.yaml
    - .factory/data/manifests/model-all-minilm-l6-v2.manifest.json
    - .factory/work/nlp_demo/features.json
    params:
    - pipelines/nlp_demo/params.yaml:
      - train
      - device
    outs:
    - .factory/work/nlp_demo/model
  predict_dev:
    deps:
    - src/mlops_factory/pipelines/stage.py
    - src/mlops_factory/data/validate.py
    - uv.lock
    - src/mlops_factory/cases/nlp_demo/__init__.py
    - src/mlops_factory/cases/nlp_demo/artifacts.py
    - src/mlops_factory/cases/nlp_demo/devmetrics.py
    - src/mlops_factory/cases/nlp_demo/encoder.py
    - src/mlops_factory/cases/nlp_demo/linear.py
    - src/mlops_factory/cases/nlp_demo/minilm.py
    - src/mlops_factory/cases/nlp_demo/models.py
    - src/mlops_factory/cases/nlp_demo/pipeline.py
    - src/mlops_factory/cases/nlp_demo/text.py
    - src/mlops_factory/cases/nlp_demo/tfidf.py
    - src/mlops_factory/cases/nlp_demo/threshold.py
    - src/mlops_factory/canonical.py
    - src/mlops_factory/contracts/base.py
    - src/mlops_factory/contracts/contracts.py
    - src/mlops_factory/contracts/manifests.py
    - src/mlops_factory/contracts/registry.py
    - src/mlops_factory/data/cases.py
    - src/mlops_factory/evaluation/metrics.py
    - src/mlops_factory/interfaces/cases.py
    - src/mlops_factory/skops_io.py
    - .factory/work/nlp_demo/model
    params:
    - pipelines/nlp_demo/params.yaml:
      - device
    outs:
    - .factory/work/nlp_demo/predictions
""",
}

# ----------------------------------------------------------------------------- J02-S2: payloads


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ({"sms": "ok"}, pl.FORBIDDEN_FIELD),
        ({"nested": {"image": "x"}}, pl.FORBIDDEN_FIELD),
        ({"ground_truth": 1}, pl.FORBIDDEN_FIELD),
        ({"labels": [0, 1]}, pl.FORBIDDEN_FIELD),
        ({"api_key": "x"}, pl.FORBIDDEN_FIELD),
        ({"customerHistory": "x"}, pl.FORBIDDEN_FIELD),
        ({"a": SMS}, pl.STRING_TOO_LONG),
        ({"a": NOTE_SMS}, pl.FREE_TEXT),
        ({"a": "z" * 300}, pl.STRING_TOO_LONG),
        ({"a": SECRET}, pl.SECRET_LIKE),
        ({"a": "password=hunter2"}, pl.SECRET_LIKE),
        ({"a": "Zm9vYmFyQmF6MTIzNDU2Nzg5MEFiQ2RFZg=="}, pl.SECRET_LIKE),
        ({"a": "a" * 40}, pl.SECRET_LIKE),  # an unprefixed hex run is not a digest
        ({"a": HOME_PATH}, pl.PATH_LIKE),
        ({"a": "see ~/secrets"}, pl.PATH_LIKE),
        ({"a": "../../etc/passwd"}, pl.PATH_LIKE),
        ({"a": "failed at /private/var/folders/x/y"}, pl.PATH_LIKE),
        ({"a": "bad\x00byte"}, pl.CONTROL_CHARS),
        ({"a": "iVBORw0KGgoAAAANSUhEUgAA"}, pl.BLOB_LIKE),
        ({"a": IMAGE_BYTES}, pl.TYPE_NOT_ALLOWED),
        ({"rows": [1]}, pl.FORBIDDEN_FIELD),
        ({"a": [{"x": 1}, {"x": 2}]}, pl.NESTED_ROWS),
        ({"a": float("nan")}, pl.NON_FINITE),
        ({"a": 2**60}, pl.INT_RANGE),
        ({"a": list(range(300))}, pl.TOO_MANY_ITEMS),
        ({"a": {"b": {"c": {"d": {"e": {"f": 1}}}}}}, pl.DEPTH_EXCEEDED),
        ({"bad key!": 1}, pl.KEY_INVALID),
    ],
)
def test_guard_refuses_and_names_a_code_never_the_value(value: dict[str, Any], code: str) -> None:
    with pytest.raises(pl.PayloadRefused) as ei:
        pl.ensure_value_safe(value)
    assert ei.value.code == code
    assert not _leaks(ei.value, SMS, SECRET, HOME_PATH, "hunter2", "alice", "Zm9vYmFy")


def test_guard_accepts_references_digests_and_status_codes() -> None:
    digest = "sha256:" + "ab" * 32
    pl.ensure_value_safe(
        {
            "case": "nlp_demo",
            "stage": "train",
            "cache_key": digest,
            "outputs": {".factory/work/nlp_demo/model": digest},
            "note": "exit 0",
            "n": 3,
            "ok": True,
            "scopes": ["profile:lite", "request:req-1"],
            "codes": ["ran", "cache_hit", 3],
            "job_id": "job-0123456789abcdef",
        }
    )


def test_payload_size_guard_refuses_a_payload_under_the_item_limits_but_over_the_byte_limit() -> None:
    # 20 lists of 256 large ints: every list and every number passes alone, the total is about 87 KB
    big = {f"k{i:02d}": [9_000_000_000_000_000 - j for j in range(256)] for i in range(20)}
    raw = len(json.dumps(big, separators=(",", ":")).encode())
    assert pl.MAX_PAYLOAD_BYTES < raw < 3 * 1024 * 1024  # far below what Temporal's server rejects
    with pytest.raises(pl.PayloadRefused) as ei:
        pl.ensure_value_safe(big)
    assert ei.value.code == pl.SIZE_EXCEEDED
    assert pl.MAX_PAYLOAD_BYTES <= 64 * 1024 < 2 * 1024 * 1024


def test_model_type_check_rejects_raw_data_without_echoing_it() -> None:
    for field, bad in (("case", SMS), ("stage", HOME_PATH), ("workflow_id", SECRET)):
        data = {"case": "nlp_demo", "stage": "train", field: bad}
        with pytest.raises(pl.PayloadRefused) as ei:
            pl.safe_validate(pl.StageRequest, data)
        assert ei.value.code == pl.INVALID_SCHEMA
        assert not _leaks(ei.value, SMS, HOME_PATH, SECRET)
        assert ei.value.__context__ is None and ei.value.__cause__ is None
    # the pydantic error itself hides inputs too (a direct construction is also safe to log)
    with pytest.raises(ValidationError) as ve:
        pl.StageRequest(case=SMS, stage="train")  # type: ignore[arg-type]
    assert not _leaks(ve.value, SMS)


@pytest.mark.parametrize("extra", ["text", "sms", "image", "labels", "history", "anything"])
def test_unknown_fields_are_refused_by_the_type(extra: str) -> None:
    with pytest.raises(pl.PayloadRefused) as ei:
        pl.safe_validate(pl.StageRequest, {"case": "nlp_demo", "stage": "train", extra: SMS})
    assert ei.value.code == pl.INVALID_SCHEMA
    assert not _leaks(ei.value, SMS)


def test_strict_types_do_not_coerce() -> None:
    for bad in (
        {"attempt": "1"},
        {"attempt": True},
        {"attempt": 0},
        {"profile": "huge"},
        {"budget_scopes": "x"},
    ):
        with pytest.raises(pl.PayloadRefused):
            pl.safe_validate(pl.StageRequest, {"case": "nlp_demo", "stage": "train", **bad})


def test_a_cache_hit_can_never_be_typed_as_a_new_training() -> None:
    with pytest.raises(ValidationError):
        pl.StageResult(
            case="nlp_demo", stage="train", status="hit", reason="cache_hit", cache="hit", trained=True
        )
    with pytest.raises(ValidationError):
        pl.StageResult(case="nlp_demo", stage="train", status="ran", reason="executed", trained=False)
    with pytest.raises(ValidationError):  # a stage that is not a training stage never counts as one
        pl.StageResult(case="nlp_demo", stage="split", status="ran", reason="executed", trained=True)
    ok = pl.StageResult(case="nlp_demo", stage="train", status="ran", reason="executed", trained=True)
    assert ok.trained
    hit = pl.StageResult(case="nlp_demo", stage="train", status="hit", reason="cache_hit", cache="hit")
    assert not hit.trained


def test_model_built_without_validation_is_still_refused() -> None:
    bad = pl.StageRequest.model_construct(case=SMS, stage="train", attempt=1, profile="lite")
    with pytest.raises(pl.PayloadRefused) as ei:
        pl.ensure_payload_safe(bad)
    assert not _leaks(ei.value, SMS)


def test_converter_guards_encode_and_decode() -> None:
    conv = pl.guarded_data_converter().payload_converter
    req = pl.StageRequest(case="nlp_demo", stage="train", attempt=2)
    [payload] = conv.to_payloads([req])
    assert conv.from_payloads([payload], [pl.StageRequest]) == [req]
    # encode: raw values, bytes, free text, secrets, other models
    for bad in (
        IMAGE_BYTES,
        {"sms": "x"},
        {"a": SMS},
        {"a": SECRET},
        {"a": HOME_PATH},
        temporalio.common.RawValue(payload),
    ):
        with pytest.raises(pl.PayloadRefused) as ei:
            conv.to_payloads([bad])
        assert not _leaks(ei.value, SMS, SECRET, HOME_PATH)
    # decode: a payload that was not produced by this converter (another client, a replay) is checked too
    for body in ({"sms": "hi"}, {"a": SMS}, {"a": SECRET}, {"a": HOME_PATH}):
        forged = temporalio.api.common.v1.Payload(
            metadata={"encoding": b"json/plain"}, data=json.dumps(body).encode()
        )
        with pytest.raises(pl.PayloadRefused) as ei:
            conv.from_payloads([forged])
        assert not _leaks(ei.value, SMS, SECRET, HOME_PATH)
    image = temporalio.api.common.v1.Payload(metadata={"encoding": b"binary/plain"}, data=IMAGE_BYTES)
    with pytest.raises(pl.PayloadRefused) as ei:
        conv.from_payloads([image])
    assert ei.value.code == pl.ENCODING_NOT_ALLOWED
    huge = temporalio.api.common.v1.Payload(
        metadata={"encoding": b"json/plain"}, data=b'"' + b"z" * (pl.MAX_PAYLOAD_BYTES + 1) + b'"'
    )
    with pytest.raises(pl.PayloadRefused) as ei:
        conv.from_payloads([huge])
    assert ei.value.code == pl.SIZE_EXCEEDED
    # decode into a typed model: a wrong shape is refused without the value
    wrong = temporalio.api.common.v1.Payload(
        metadata={"encoding": b"json/plain"},
        data=json.dumps({"case": "nlp_demo", "stage": "train", "x": "y"}).encode(),
    )
    with pytest.raises(pl.PayloadRefused):
        conv.from_payloads([wrong], [pl.StageRequest])


def test_failures_carry_a_code_and_a_short_scrubbed_text_only() -> None:
    dc = pl.guarded_data_converter()
    conv, fconv = dc.payload_converter, dc.failure_converter

    def convert(exc: BaseException) -> temporalio.api.failure.v1.Failure:
        f = temporalio.api.failure.v1.Failure()
        fconv.to_failure(exc, conv, f)
        return f

    # a foreign exception with row content, a path and a token: only the class name survives
    try:
        try:
            raise KeyError(SMS)
        except KeyError as inner:
            raise ValueError(f"cannot parse {SMS} in {HOME_PATH} using {SECRET}") from inner
    except ValueError as exc:
        f = convert(exc)
    flat = f.SerializeToString().decode("latin-1")
    assert f.stack_trace == "" and f.cause.stack_trace == ""
    for needle in (SMS[:30], "WINNER", HOME_PATH, "alice", SECRET, "09061701461", "test_j02_activities"):
        assert needle not in flat
    assert f.message == "ValueError: details withheld"
    # our own failure type keeps a short, scrubbed text
    own = convert(
        ApplicationError(f"[stage_failed] exit 2 at {HOME_PATH} token {SECRET}", type="StageFailure")
    )
    assert own.message.startswith("[stage_failed] exit_2") and len(own.message) <= 15 + pl.MAX_NOTE
    assert HOME_PATH not in own.message and SECRET not in own.message and "alice" not in own.message
    # a long message is cut
    long = convert(ApplicationError("[stage_failed] " + "word " * 500, type="StageFailure"))
    assert len(long.message) <= 15 + pl.MAX_NOTE and long.message == "[stage_failed] word_word_word"
    # details that fail the guard are not stored; the failure says so
    bad = convert(ApplicationError("[x] y", {"sms": SMS}, type="StageFailure"))
    assert SMS[:30] not in bad.SerializeToString().decode("latin-1")
    assert "payload_refused" in bad.message
    # the same on the way back in: a history that already holds raw text is scrubbed on read
    raw = temporalio.api.failure.v1.Failure(
        message=f"boom {SMS} {HOME_PATH}", stack_trace=f"File {HOME_PATH}"
    )
    raw.application_failure_info.type = "ValueError"
    back = fconv.from_failure(raw, conv)
    assert not _leaks(back, SMS[:30], HOME_PATH, "alice")


def test_scrub_text_is_short_single_line_and_removes_paths_and_secrets() -> None:
    out = pl.scrub_text(f"line1\nline2 {HOME_PATH} {SECRET} " + "w " * 100)
    assert "\n" not in out and len(out) <= 160
    assert "alice" not in out and SECRET not in out and "<path>" in out
    assert pl.scrub_text("\x00\x01") == ""


def test_payload_modules_do_not_import_torch_or_case_adapters() -> None:
    code = (
        "import sys\n"
        "import mlops_factory.orchestration.payloads, mlops_factory.orchestration.spec\n"
        "import mlops_factory.orchestration.stagecache, mlops_factory.orchestration.activities\n"
        "bad = sorted(m for m in ('torch', 'transformers', 'xgboost', 'lightgbm') if m in sys.modules)\n"
        "print(bad)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT)
    assert out.stdout.strip() == "[]"


# ----------------------------------------------------------------------------- retry and options


def test_stage_activity_is_never_retried_by_temporal() -> None:
    assert STAGE_RETRY_POLICY.maximum_attempts == 1
    for profile in ("lite", "standard", "extended"):
        opts = stage_activity_options(profile)
        assert opts["retry_policy"] is STAGE_RETRY_POLICY
        assert opts["retry_policy"].maximum_attempts == 1
        # the workflow waits for the cancellation cleanup (kill, quarantine, settlement)
        assert opts["cancellation_type"].name == "WAIT_CANCELLATION_COMPLETED"
        assert opts["heartbeat_timeout"].total_seconds() > 0
    # the window covers the profile's trial wall time (limits come from the profile)
    assert stage_activity_options("lite")["start_to_close_timeout"].total_seconds() > 10 * 60


def test_stage_child_keeps_the_hash_seed_and_the_supervisor_token(tmp_path: Path) -> None:
    argv = STAGE_OPERATION.argv({"positional": ["train"], "args": {"case": "nlp_demo"}}, "tok123", tmp_path)
    assert "-I" not in argv and argv[1:3] == ["-s", "-P"]  # -I would ignore PYTHONHASHSEED
    assert argv[3:7] == ["-m", "mlops_factory.pipelines.stage", "train", "--case"]
    assert argv[-2:] == ["--job-token", "tok123"] and "--workdir" in argv
    with pytest.raises(ValueError):  # the closed registry still refuses other arguments
        STAGE_OPERATION.argv({"positional": ["train"], "args": {"shell": "x"}}, "t", tmp_path)


# ----------------------------------------------------------------------------- spec and DVC equivalence


@pytest.mark.parametrize("case", CASES)
def test_spec_matches_the_dvc_render_for_every_case(case: str) -> None:
    spec = spec_for_case(case)
    assert spec.order() == ["validate", "split", "features", "train", "predict_dev"]
    assert dependency_differences(spec, dvc_render_view(case)) == []


@pytest.mark.parametrize("case", CASES)
def test_spec_matches_the_retired_dvc_yaml_of_the_six_cases(case: str) -> None:
    """The `dvc.yaml` files committed before J04 retired DVC (frozen in RETIRED_DVC_YAML, not rebuilt from any
    table): the spec declares everything they declared, and every addition is a documented extra. Also, the
    committed `pipeline.yaml` is the spec these tests judge."""
    doc = yaml.safe_load(RETIRED_DVC_YAML[case])
    assert_equivalent_to_dvc(spec_for_case(case), doc)
    assert load_pipeline_yaml(ROOT, case) == spec_for_case(case)


def test_the_table_baseline_is_what_the_retired_dvc_yaml_files_declared() -> None:
    """`dvc_table_doc` (used below as the baseline for mutations) agrees with the frozen files, so the
    mutation tests judge against the real old DAG and not against a table that drifted."""
    for case in CASES:
        frozen = dvc_dependency_view(yaml.safe_load(RETIRED_DVC_YAML[case]))
        assert dvc_render_view(case) == frozen, case


def test_the_equivalence_check_detects_a_dropped_dependency_param_output_or_edge() -> None:
    spec = spec_for_case("nlp_demo")
    view = dvc_render_view("nlp_demo")
    assert dependency_differences(spec, view) == []

    def mutated(stage: str, **changes: Any) -> PipelineSpec:
        doc = spec.model_dump()
        for st in doc["stages"]:
            if st["name"] == stage:
                st.update(changes)
        return PipelineSpec.model_validate(doc)

    train = spec.stage("train")
    assert dependency_differences(
        mutated("train", code_deps=train.code_deps[:-1]), view
    )  # a code dep dropped
    assert dependency_differences(mutated("train", params=["train"]), view)  # a param key dropped
    assert dependency_differences(mutated("train", inputs=[]), view)  # the features input dropped
    with pytest.raises(ValidationError):  # C03 itself refuses a stage that reads an output without depending
        mutated("predict_dev", depends_on=[])
    # an edge that DVC would derive is missing: remove features' dependency on split (and its input)
    f = spec.stage("features")
    cut = mutated(
        "features",
        depends_on=[],
        inputs=[i for i in f.inputs if not i.rstrip("/").endswith(("split.json", "/split"))],
    )
    diffs = dependency_differences(cut, view)
    assert any(d.startswith("features.deps") for d in diffs) and any(
        d.startswith("features.upstream") for d in diffs
    )
    # an extra dependency is reported too
    extra = mutated(
        "validate", code_deps=[*spec.stage("validate").code_deps, "src/mlops_factory/canonical.py"]
    )
    assert any("undocumented extra" in d for d in dependency_differences(extra, view))
    with pytest.raises(PipelineSpecError):
        assert_equivalent_to_dvc(extra, yaml.safe_load(_dvc_text("nlp_demo")))


def _dvc_text(case: str) -> str:
    return yaml.safe_dump(dvc_table_doc(case))


def test_dvc_view_derives_edges_through_output_directories() -> None:
    doc = {
        "stages": {
            "a": {"deps": ["code.py"], "outs": ["work/out"]},
            "b": {
                "deps": ["code.py", "work/out/file.json"],
                "outs": ["work/b"],
                "params": [{"p.yaml": ["k"]}],
            },
        }
    }
    view = dvc_dependency_view(doc)
    assert view["b"].upstream == frozenset({"a"}) and view["a"].upstream == frozenset()
    assert view["b"].params == frozenset({("p.yaml", "k")})
    assert isinstance(view["a"], DependencyView)


def test_load_spec_prefers_pipeline_yaml_and_validates_it(tmp_path: Path) -> None:
    derived = load_spec(tmp_path, "nlp_demo")  # no pipeline.yaml: derived from the DVC tables
    assert derived == spec_for_case("nlp_demo")
    path = tmp_path / "pipelines/nlp_demo/pipeline.yaml"
    path.parent.mkdir(parents=True)
    doc = derived.model_dump()
    doc["stages"] = [s for s in doc["stages"] if s["name"] != "predict_dev"]
    path.write_text(yaml.safe_dump(doc))
    loaded = load_spec(tmp_path, "nlp_demo")
    assert [s.name for s in loaded.stages] == ["validate", "split", "features", "train"]
    # another case's file, and an invalid one, are refused (and the refusal does not echo the file)
    doc["case"] = "fraud_demo"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(PipelineSpecError):
        load_spec(tmp_path, "nlp_demo")
    doc["case"] = "nlp_demo"
    doc["stages"][0]["note"] = SECRET  # an unknown field
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(PipelineSpecError) as ei:
        load_spec(tmp_path, "nlp_demo")
    assert SECRET not in str(ei.value)


# ----------------------------------------------------------------------------- J02-S1: cache matrix


def _materialise(root: Path, spec: PipelineSpec) -> None:
    """Every code dep and path input of the spec as a small file (stage outputs come from the run)."""
    outs = {o for st in spec.stages for o in st.outputs}
    paths = {p for st in spec.stages for p in (*spec.code_paths(st.name), *st.inputs)}
    for rel in sorted(paths):
        if rel.startswith("sha256:") or any(rel == o or rel.startswith(o + "/") for o in outs):
            continue
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"original {rel}\n")


def _run(
    root: Path, spec: PipelineSpec, params: dict[str, Any], *, skip_unchanged_output: bool = True
) -> dict[str, str]:
    """A stand-in for running every stage: a stage whose lookup misses 'runs' and writes outputs whose
    content is its key. Returns {stage: 'hit' | 'ran'}."""
    cache = sc.StageCache(root, spec.case)
    result: dict[str, str] = {}
    for name in spec.order():
        key = cache.key(spec, name, params)
        if _look(cache, spec, name, key).hit:
            result[name] = "hit"
            continue
        for out in spec.stage(name).outputs:
            target = root / out
            if out.endswith(".json"):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(key)
            else:
                target.mkdir(parents=True, exist_ok=True)
                (target / "data").write_text(key)
        cache.record(name, key, spec.stage(name).outputs)
        result[name] = "ran"
    return result


def _downstream_closure(view: dict[str, DependencyView], seeds: set[str]) -> set[str]:
    out = set(seeds)
    changed = True
    while changed:
        changed = False
        for name, v in view.items():
            if name not in out and v.upstream & out:
                out.add(name)
                changed = True
    return out


def _oracle(
    view: dict[str, DependencyView], *, path: str | None = None, param: tuple[str, str] | None = None
) -> set[str]:
    """The stages the old DVC DAG re-runs: those that list the changed file or param, and everything
    downstream of them (their outputs change)."""
    seeds = {
        n
        for n, v in view.items()
        if (path is not None and path in v.deps) or (param is not None and param in v.params)
    }
    return _downstream_closure(view, seeds)


def _mutate_params(params: dict[str, Any], key: str) -> dict[str, Any]:
    new = copy.deepcopy(params)
    if key not in new:  # an optional key the params file does not have
        new[key] = ["extra-entry"]
        return new
    value = new[key]
    if isinstance(value, list):
        new[key] = [*value, "extra-entry"]
    elif isinstance(value, dict):
        value["j02_changed"] = 1
    elif isinstance(value, str):
        new[key] = value + "-changed"
    else:
        new[key] = value + 1
    return new


@pytest.mark.parametrize("case", ["nlp_demo", "anomaly_demo"])
def test_each_dependency_change_invalidates_the_stages_dvc_would_rerun_and_the_documented_extras(
    case: str, tmp_path: Path
) -> None:
    spec = spec_for_case(case)
    mine = spec_dependency_view(spec)
    dvc = dvc_render_view(case)
    outs = {o for st in spec.stages for o in st.outputs}
    deps = sorted(
        {d for v in mine.values() for d in v.deps if not any(d == o or d.startswith(o + "/") for o in outs)}
    )
    params_keys = sorted({k for v in mine.values() for _f, k in v.params})
    assert len(deps) >= 8 and {"assets", "features", "train", "device", "lagged_inputs"} <= set(params_keys)
    params0 = default_params(case)
    pfile = f"pipelines/{case}/params.yaml"

    for n, dep in enumerate(deps):
        root = tmp_path / f"dep{n}"
        _materialise(root, spec)
        assert set(_run(root, spec, params0).values()) == {"ran"}
        assert set(_run(root, spec, params0).values()) == {"hit"}  # nothing changed: all hits
        with (root / dep).open("a") as fh:
            fh.write("changed\n")
        again = _run(root, spec, params0)
        got = {s for s, k in again.items() if k == "ran"}
        assert got == _oracle(mine, path=dep), f"{dep}: reran {sorted(got)}"
        assert got, dep  # no dependency is ignored by the key
        assert _oracle(dvc, path=dep) <= got  # never fewer stages than the old DVC DAG

    for key in params_keys:
        root = tmp_path / f"param-{key}"
        _materialise(root, spec)
        _run(root, spec, params0)
        again = _run(root, spec, _mutate_params(params0, key))
        got = {s for s, k in again.items() if k == "ran"}
        assert got == _oracle(mine, param=(pfile, key)), f"{key}: reran {sorted(got)}"
        assert got, key
        assert _oracle(dvc, param=(pfile, key)) <= got


def test_the_named_examples_of_the_acceptance_scenario(tmp_path: Path) -> None:
    spec = spec_for_case("nlp_demo")
    params = default_params("nlp_demo")
    _materialise(tmp_path, spec)
    _run(tmp_path, spec, params)
    # a train-stage code dependency: train and predict_dev miss, validate/split/features hit
    train_code = next(p for p in spec.stage("train").code_deps if "/cases/nlp_demo/" in p)
    with (tmp_path / train_code).open("a") as fh:
        fh.write("# changed\n")
    ran = _run(tmp_path, spec, params)
    assert ran == {"validate": "hit", "split": "hit", "features": "hit", "train": "ran", "predict_dev": "ran"}
    # a params key under features: features, train and predict_dev miss
    ran = _run(tmp_path, spec, _mutate_params(params, "features"))
    assert ran == {"validate": "hit", "split": "hit", "features": "ran", "train": "ran", "predict_dev": "ran"}
    # reverting the param is a key change again (the record holds one key per stage)
    ran = _run(tmp_path, spec, params)
    assert ran["validate"] == "hit" and ran["features"] == "ran"


def test_identical_upstream_bytes_keep_downstream_stages_cached(tmp_path: Path) -> None:
    """Content-addressed reuse, as in DVC: a stage that re-runs but writes the same bytes does not
    invalidate the stage that reads only its output."""
    spec = spec_for_case("nlp_demo")
    params = default_params("nlp_demo")
    _materialise(tmp_path, spec)
    _run(tmp_path, spec, params)
    cache = sc.StageCache(tmp_path, "nlp_demo")
    key_before = json.loads(cache.record_path("split").read_text())["key"]
    # `validate` re-runs (its code changed) but writes exactly the bytes it wrote before
    with (tmp_path / "src/mlops_factory/data/validate.py").open("a") as fh:
        fh.write("# comment\n")
    out = spec.stage("validate").outputs[0]
    old = (tmp_path / out).read_text()
    key = cache.key(spec, "validate", params)
    assert not _look(cache, spec, "validate", key).hit
    cache.record("validate", key, spec.stage("validate").outputs)  # same bytes, new key
    assert (tmp_path / out).read_text() == old and _look(cache, spec, "validate", key).hit
    # `split` also lists validate.py (a common code dep), so it misses on its own code; the input side
    # is what matters here: its input digest is unchanged
    assert key_before != cache.key(spec, "split", params)
    assert spec.stage("split").inputs[0] == out and (tmp_path / out).read_text() == old


# ----------------------------------------------------------------------------- the cache itself


@pytest.fixture
def cached(tmp_path: Path) -> tuple[Path, PipelineSpec, dict[str, Any], sc.StageCache]:
    spec = spec_for_case("nlp_demo")
    params = default_params("nlp_demo")
    _materialise(tmp_path, spec)
    _run(tmp_path, spec, params)
    return tmp_path, spec, params, sc.StageCache(tmp_path, "nlp_demo")


def test_hit_requires_the_key_and_every_output(
    cached: tuple[Path, PipelineSpec, dict[str, Any], sc.StageCache],
) -> None:
    root, spec, params, cache = cached
    key = cache.key(spec, "features", params)
    hit = _look(cache, spec, "features", key)
    assert hit.hit and hit.kind is sc.RunKind.HIT and hit.reason == "cache_hit"
    assert set(hit.record.digests()) == set(spec.stage("features").outputs)  # type: ignore[union-attr]
    # another key
    miss = _look(cache, spec, "features", "sha256:" + "0" * 64)
    assert not miss.hit and miss.kind is None and miss.reason == sc.KEY_CHANGED
    # a stage never recorded
    assert _look(cache, spec, "train", key).reason == sc.KEY_CHANGED  # recorded, other key
    fresh = sc.StageCache(root, "fraud_demo")
    assert _look(fresh, spec, "train", key).reason == sc.NO_RECORD
    # a deleted output is a miss (file output, then directory output)
    (root / ".factory/work/nlp_demo/features.json").unlink()
    assert _look(cache, spec, "features", key).reason == sc.OUTPUT_MISSING
    # a modified output (a file inside a recorded directory) is a miss
    (root / ".factory/work/nlp_demo/features.json").write_text("rewritten")
    (root / ".factory/work/nlp_demo/features/data").write_text("tampered")
    changed = _look(cache, spec, "features", key)
    assert changed.reason == sc.OUTPUT_CHANGED and changed.detail
    # restoring the exact bytes makes it a hit again
    k = cache.key(spec, "features", params)
    (root / ".factory/work/nlp_demo/features.json").write_text(k)
    (root / ".factory/work/nlp_demo/features/data").write_text(k)
    assert _look(cache, spec, "features", key).hit


def test_a_removed_directory_output_and_a_symlinked_output_are_misses(
    cached: tuple[Path, PipelineSpec, dict[str, Any], sc.StageCache],
) -> None:
    import shutil

    root, spec, params, cache = cached
    key = cache.key(spec, "split", params)
    shutil.rmtree(root / ".factory/work/nlp_demo/split")
    assert _look(cache, spec, "split", key).reason == sc.OUTPUT_MISSING
    outside = root / "elsewhere"
    outside.mkdir()
    (root / ".factory/work/nlp_demo/split").symlink_to(outside)
    assert _look(cache, spec, "split", key).reason == sc.OUTPUT_CHANGED  # a symlink is never hashed through


def test_record_format_permissions_and_atomicity(
    cached: tuple[Path, PipelineSpec, dict[str, Any], sc.StageCache],
) -> None:
    root, spec, params, cache = cached
    path = root / ".factory/work/nlp_demo/.stage-cache/train.json"
    assert path == cache.record_path("train") and path.is_file()
    doc = json.loads(path.read_text())
    assert set(doc) == {"schema", "stage", "key", "outputs", "created_at"}
    assert doc["stage"] == "train" and doc["key"] == cache.key(spec, "train", params)
    assert doc["outputs"] == [{"path": ".factory/work/nlp_demo/model", "digest": doc["outputs"][0]["digest"]}]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize(
    "garbage",
    [
        "not json",
        "[]",
        json.dumps({"schema": "x", "stage": "train", "key": "k", "outputs": [], "created_at": ""}),
        json.dumps(
            {
                "schema": sc.CACHE_SCHEMA,
                "stage": "train",
                "key": "sha256:" + "1" * 64,
                "outputs": [{"path": "../outside", "digest": "sha256:" + "2" * 64}],
                "created_at": "t",
            }
        ),
        json.dumps(
            {
                "schema": sc.CACHE_SCHEMA,
                "stage": "predict_dev",
                "key": "sha256:" + "1" * 64,
                "outputs": [],
                "created_at": "t",
            }
        ),
    ],
)
def test_an_unreadable_or_hostile_record_is_a_miss_not_a_crash(
    cached: tuple[Path, PipelineSpec, dict[str, Any], sc.StageCache], garbage: str
) -> None:
    _root, spec, params, cache = cached
    cache.record_path("train").write_text(garbage)
    got = _look(cache, spec, "train", cache.key(spec, "train", params))
    assert not got.hit and got.reason == sc.RECORD_UNREADABLE


def test_stage_and_case_names_cannot_escape_the_cache_directory(tmp_path: Path) -> None:
    cache = sc.StageCache(tmp_path, "nlp_demo")
    for bad in ("../x", "a/b", "", "A", ".hidden"):
        with pytest.raises(sc.StageCacheError):
            cache.record_path(bad)
    with pytest.raises(sc.StageCacheError):
        sc.StageCache(tmp_path, "../nlp")


def test_in_progress_marker_is_exclusive_and_survives_until_ended(tmp_path: Path) -> None:
    cache = sc.StageCache(tmp_path, "nlp_demo")
    key = "sha256:" + "3" * 64
    assert cache.begin("train", key, 1) is True
    assert cache.begin("train", key, 1) is False  # a second delivery cannot take it
    assert cache.begin("split", key, 1) is True  # other stages are independent
    assert cache.marker("train")["key"] == key  # type: ignore[index]
    cache.set_marker_job("train", "job-0123456789abcdef")
    assert cache.marker("train")["job_id"] == "job-0123456789abcdef"  # type: ignore[index]
    assert stat.S_IMODE(cache.marker_path("train").stat().st_mode) == 0o600
    cache.end("train")
    assert cache.marker("train") is None and cache.begin("train", key, 2) is True
    cache.marker_path("train").write_text("{broken")
    assert cache.marker("train") == {"unreadable": True}


def test_record_refuses_an_empty_or_missing_output(tmp_path: Path) -> None:
    cache = sc.StageCache(tmp_path, "nlp_demo")
    with pytest.raises(sc.StageCacheError):
        cache.record("train", "sha256:" + "4" * 64, [])
    with pytest.raises(PipelineSpecError):
        cache.record("train", "sha256:" + "4" * 64, [".factory/work/nlp_demo/model"])


def test_cache_key_ignores_nothing_it_declares(tmp_path: Path) -> None:
    """Mutation guard: dropping a code dep, a param key or an input from the key function would make one
    of these equal. Each single change moves the key of the stage that declares it."""
    spec = spec_for_case("nlp_demo")
    params = default_params("nlp_demo")
    _materialise(tmp_path, spec)
    _run(tmp_path, spec, params)  # the upstream outputs exist
    cache = sc.StageCache(tmp_path, "nlp_demo")
    base = cache.key(spec, "train", params)
    st = spec.stage("train")
    for dep in st.code_deps:
        p = tmp_path / dep
        old = p.read_text()
        p.write_text(old + "x")
        assert cache.key(spec, "train", params) != base, dep
        p.write_text(old)
    for ref in st.inputs:
        p = tmp_path / ref
        if p.is_dir():  # an upstream output directory: a new file in it moves the key
            (p / "extra.bin").write_text("x")
            assert cache.key(spec, "train", params) != base, ref
            (p / "extra.bin").unlink()
            continue
        old = p.read_text()
        p.write_text(old + "x")
        assert cache.key(spec, "train", params) != base, ref
        p.write_text(old)
    for k in st.params:
        assert cache.key(spec, "train", {**params, k: _mutate_params(params, k)[k]}) != base, k
    # a param the stage does not declare does not move it
    assert cache.key(spec, "train", {**params, "assets": ["other"]}) == base
    # missing input: refused, never silently ignored
    (tmp_path / ".factory/work/nlp_demo/features.json").unlink()
    with pytest.raises(PipelineSpecError):
        cache.key(spec, "train", params)
    assert os.path.exists(tmp_path / st.code_deps[0])


# ============================================================================= review follow-up (2026-11-21)
# Each test below fails without the fix it names.


def test_the_declared_output_set_is_part_of_the_key_and_of_the_lookup(
    cached: tuple[Path, PipelineSpec, dict[str, Any], sc.StageCache],
) -> None:
    """PoC A and B: adding an output to a stage changes its key; a record whose path set is not exactly
    the declared outputs (empty, partial, foreign, duplicated) is never a hit."""
    _root, spec, params, cache = cached
    key = cache.key(spec, "features", params)
    doc = spec.model_dump()
    for st in doc["stages"]:
        if st["name"] == "features":
            st["outputs"].append(".factory/work/nlp_demo/features-extra")
    wider = PipelineSpec.model_validate(doc)
    assert cache.key(wider, "features", params) != key  # A
    assert not cache.lookup(
        "features", cache.key(wider, "features", params), wider.stage("features").outputs
    ).hit
    rp = cache.record_path("features")
    good = json.loads(rp.read_text())
    assert _look(cache, spec, "features", key).hit
    foreign = {"path": "pyproject.toml", "digest": "sha256:" + "5" * 64}
    for outs in ([], [good["outputs"][0]], [*good["outputs"], foreign], [good["outputs"][0]] * 2):
        rp.write_text(json.dumps({**good, "outputs": outs}))
        got = _look(cache, spec, "features", key)
        assert not got.hit and got.reason == sc.OUTPUTS_MISMATCH, outs  # B
    # the declared set is what is compared, not the record's own list
    rp.write_text(json.dumps(good))
    assert not cache.lookup("features", key, [*spec.stage("features").outputs, "extra"]).hit
    assert not cache.lookup("features", key, spec.stage("features").outputs[:1]).hit


def test_key_binds_python_the_python_version_file_and_the_thread_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = spec_for_case("nlp_demo")
    params = default_params("nlp_demo")
    _materialise(tmp_path, spec)
    _run(tmp_path, spec, params)
    cache = sc.StageCache(tmp_path, "nlp_demo")
    base = cache.key(spec, "train", params)
    two = cache.key(spec, "train", params, threads={"OMP_NUM_THREADS": "2"})
    four = cache.key(spec, "train", params, threads={"OMP_NUM_THREADS": "4"})
    assert len({base, two, four}) == 3  # numerics differ with the thread count
    (tmp_path / ".python-version").write_text("3.12.9\n")
    pv1 = cache.key(spec, "train", params)
    (tmp_path / ".python-version").write_text("3.12.8\n")
    pv2 = cache.key(spec, "train", params)
    assert len({base, pv1, pv2}) == 3
    monkeypatch.setattr(platform, "python_version", lambda: "3.99.0")
    assert cache.key(spec, "train", params) not in {base, pv1, pv2}
    # uv.lock is a code dependency of every stage and already moves every key
    assert "uv.lock" in spec.stage("train").code_deps and "uv.lock" in spec.stage("validate").code_deps


@pytest.mark.parametrize("case", CASES)
def test_spec_is_a_documented_superset_of_the_dvc_deps(case: str) -> None:
    spec = spec_for_case(case)
    view = dvc_render_view(case)
    assert missing_vs_dvc(spec, view) == []  # everything DVC declared is still declared
    assert undocumented_extras(spec, view) == []  # and every addition has a reason
    extra = extra_vs_dvc(spec, view)
    assert extra and extra <= documented_extras(case)
    assert all(len(why) >= 20 for *_rest, why in DOCUMENTED_EXTRAS)  # a reason each, in the code
    # the audit's findings are in: the stages' real reads
    assert ("features", "params", "lagged_inputs") in extra and (
        "features",
        "params",
        "contract_case",
    ) in extra
    assert ("predict_dev", "deps", f".factory/work/{case}/features") in documented_extras(case)


def test_a_dropped_or_an_unlisted_dependency_is_reported() -> None:
    spec = spec_for_case("nlp_demo")
    view = dvc_render_view("nlp_demo")

    def with_stage(stage: str, **changes: Any) -> PipelineSpec:
        doc = spec.model_dump()
        for st in doc["stages"]:
            if st["name"] == stage:
                st.update(changes)
        return PipelineSpec.model_validate(doc)

    # DVC's dep dropped: a missing_vs_dvc finding
    code = spec.stage("train").code_deps
    assert missing_vs_dvc(with_stage("train", code_deps=code[:-1]), view)
    # an extra that is documented may not be removed
    params = [p for p in spec.stage("features").params if p != "lagged_inputs"]
    assert any("documented" in d for d in undocumented_extras(with_stage("features", params=params), view))
    # an extra without a row is refused
    unlisted = with_stage("train", params=[*spec.stage("train").params, "assets"])
    assert any("undocumented extra 'assets'" in d for d in undocumented_extras(unlisted, view))


def _read_param_keys(tree: ast.AST) -> set[str]:
    """Keys read as `params["k"]` or `params.get("k", ...)` (Load context only)."""
    keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id == "params"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            keys.add(node.slice.value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "params"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            keys.add(node.args[0].value)
    return keys


def _stage_functions() -> dict[str, ast.FunctionDef]:
    tree = ast.parse((ROOT / "src/mlops_factory/pipelines/stage.py").read_text())
    return {
        n.name.removeprefix("stage_"): n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("stage_")
    }


def test_every_params_key_a_stage_reads_is_declared() -> None:
    """New reads cannot be forgotten: `pipelines/stage.py` is parsed and its `params[...]`/`.get(...)`
    reads are compared with the stage's declared params."""
    fns = _stage_functions()
    assert set(fns) == {"validate", "split", "features", "train", "predict_dev"}
    spec = spec_for_case("nlp_demo")
    reads = {name: _read_param_keys(fn) for name, fn in fns.items()}
    for name, got in reads.items():
        assert got <= set(spec.stage(name).params), (
            f"{name} reads undeclared params {sorted(got - set(spec.stage(name).params))}"
        )
    # the helper really sees the reads the audit found (guards the guard)
    assert {"features", "lagged_inputs", "contract_case"} <= reads["features"]
    assert {"assets"} <= reads["validate"] and {"train", "device"} <= reads["train"]
    assert reads["predict_dev"] == set()  # it hands `params` to the adapter, whose reads the next test audits


@pytest.mark.parametrize("case", CASES)
def test_params_the_case_adapters_read_are_declared(case: str) -> None:
    tree = ast.parse((ROOT / f"src/mlops_factory/cases/{case}/pipeline.py").read_text())
    read = _read_param_keys(tree)
    spec = spec_for_case(case)
    declared = set(spec.stage("train").params) | set(spec.stage("predict_dev").params)
    assert read <= declared, f"{case} adapter reads undeclared params {sorted(read - declared)}"
    assert read, case  # the adapter reads params at all


def _work_names(fn: ast.FunctionDef) -> set[str]:
    """First path component after `work /` in the function (`work / "split" / "train.parquet"` -> split)."""
    names: set[str] = set()
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and isinstance(node.left, ast.Name)
            and node.left.id == "work"
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, str)
        ):
            names.add(node.right.value)
    return names


def test_every_work_file_a_stage_touches_is_a_declared_input_or_its_own_output() -> None:
    spec = spec_for_case("nlp_demo")
    prefix = ".factory/work/nlp_demo/"
    for name, fn in _stage_functions().items():
        st = spec.stage(name)
        allowed = {p.removeprefix(prefix) for p in (*st.inputs, *st.outputs) if p.startswith(prefix)}
        touched = _work_names(fn)
        assert touched <= allowed, f"{name} touches undeclared {sorted(touched - allowed)}"
    assert "features" in _work_names(_stage_functions()["predict_dev"])  # reads features/dev.parquet
    assert "features" in spec.stage("predict_dev").inputs[-1] or any(
        i.endswith("/features") for i in spec.stage("predict_dev").inputs
    )


def test_optional_params_are_part_of_the_key_with_an_explicit_absent_marker(tmp_path: Path) -> None:
    spec = spec_for_case("nlp_demo")
    params = default_params("nlp_demo")
    assert "lagged_inputs" not in params and "contract_case" not in params
    _materialise(tmp_path, spec)
    _run(tmp_path, spec, params)
    cache = sc.StageCache(tmp_path, "nlp_demo")
    absent = cache.key(spec, "features", params)  # does not raise although the file lacks the keys
    assert cache.key(spec, "features", {**params, "lagged_inputs": ["weathersit"]}) != absent
    assert cache.key(spec, "features", {**params, "contract_case": "fraud_demo"}) != absent
    assert cache.key(spec, "validate", {**params, "lagged_inputs": ["x"]}) == cache.key(
        spec, "validate", params
    )


# ----------------------------------------------------------------------------- markers


def test_marker_owner_states_audited_clear_and_resolution(tmp_path: Path) -> None:
    cache = sc.StageCache(tmp_path, "nlp_demo")
    key = "sha256:" + "6" * 64
    assert cache.marker_status("train").state == "none" and not cache.marker_status("train").blocks
    assert cache.begin("train", key, 1)
    doc = cache.marker("train")
    assert doc is not None and doc["owner"]["pid"] == os.getpid() and doc["state"] == "running"
    assert cache.marker_status("train").state == sc.LIVE
    with pytest.raises(sc.MarkerOwnerAlive):  # a live owner cannot be cleared away
        cache.clear_marker("train", "controller_cleared")
    assert cache.marker("train") is not None
    for bad in ("", "Bad Reason!", "x" * 41):
        with pytest.raises(sc.StageCacheError):
            cache.clear_marker("train", bad)
    # the owner dies: classified, still blocking, never auto-retried
    doc["owner"]["create_time"] = 1.0
    cache.marker_path("train").write_text(json.dumps(doc))
    assert cache.marker_status("train").state == sc.OWNER_DEAD and cache.marker_status("train").blocks
    # ... but a process that carries the job token is a live owner of the work
    token = "tok-j02-" + os.urandom(6).hex()
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], env={**os.environ, sc.TOKEN_ENV: token}
    )
    try:
        cache.set_marker_token("train", token)
        deadline = time.monotonic() + 10
        while not sc.processes_with_token(token) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert [p.pid for p in sc.processes_with_token(token)] == [sleeper.pid]
        with pytest.raises(sc.MarkerOwnerAlive):
            cache.clear_marker("train", "controller_cleared")
    finally:
        sleeper.kill()
        sleeper.wait()
    assert cache.clear_marker("train", "controller_cleared") is True
    assert cache.clear_marker("train", "controller_cleared") is False  # nothing left to clear
    assert cache.marker("train") is None
    # an exception path resolves the marker to a terminal state instead of leaving `running`
    assert cache.begin("train", key, 2)
    cache.resolve("train", "internal_error")
    st = cache.marker_status("train")
    assert st.state == sc.FAILED_UNRECORDED and st.doc is not None and st.doc["reason"] == "internal_error"
    assert not cache.begin("train", key, 3)  # still blocks a new start
    lines = [json.loads(x) for x in cache.audit_path.read_text().splitlines()]
    assert [(e["action"], e["reason"]) for e in lines] == [
        ("clear_marker", "controller_cleared"),
        ("resolve", "internal_error"),
    ]
    assert stat.S_IMODE(cache.audit_path.stat().st_mode) == 0o600


# ----------------------------------------------------------------------------- payload bypasses


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("sms as a list of words", NOTE_SMS.split()),
        ("eight lowercase words", ["free", "entry", "in", "a", "wkly", "comp", "to", "win"]),
        ("underscored text, 132 chars", {"x": "_".join(NOTE_SMS.lower().split())[:132]}),
        ("underscored text, 110 chars", {"x": "_".join(NOTE_SMS.lower().split())[:110]}),
        ("hyphenated text value", {"x": "free-entry-in-a-wkly-comp-to-win"}),
        ("text as a key", {"_".join(NOTE_SMS.split())[:100]: 1}),
        ("smsbody", {"smsbody": "ok"}),
        ("rawtext", {"rawtext": "ok"}),
        ("SmsBody", {"SmsBody": "ok"}),
        ("raw-text", {"raw-text": 1}),
        ("Raw_Text", {"Raw_Text": 1}),
        ("customerHistory", {"customerHistory": 1}),
        ("hex chunks in a list", [NOTE_SMS.encode().hex()[i : i + 31] for i in range(0, 200, 31)]),
        ("hex chunk as a value", {"a": NOTE_SMS.encode().hex()[:31]}),
        (
            "base64 chunks in a list",
            [base64.b64encode(NOTE_SMS[i : i + 16].encode()).decode() for i in range(0, 64, 16)],
        ),
        ("base64 chunk as a value", {"a": base64.b64encode(NOTE_SMS.encode()).decode().lower()[:30]}),
        ("a 12-word note", {"note": " ".join(NOTE_SMS.split()[:12])}),
        ("numpy float", {"a": np.float64(1.5)}),
        ("numpy int", {"a": np.int64(1)}),
        ("numpy bool", {"a": np.bool_(True)}),
        ("numpy array", {"a": np.arange(3)}),
        ("float in a list", [1.5]),
        ("bool in a list", [True]),
        ("tuple key", {("a", 1): 1}),
    ],
)
def test_guard_bypasses_found_in_review_are_refused(label: str, value: Any) -> None:
    with pytest.raises(pl.PayloadRefused) as ei:
        pl.ensure_value_safe(value)
    assert not _leaks(ei.value, "wkly", "FA Cup", "87121"), label


def test_guard_refuses_str_subclasses_and_enums_that_lie_about_themselves() -> None:
    class Code(enum.StrEnum):
        A = NOTE_SMS

    class Liar(str):
        __slots__ = ()

        def __len__(self) -> int:
            return 1

        def split(self, *a: Any, **k: Any) -> list[str]:
            return []

        def startswith(self, *a: Any, **k: Any) -> bool:
            return False

    for bad in ({"a": Code.A}, {"a": Liar(NOTE_SMS * 2)}, [Liar("ran")]):
        with pytest.raises(pl.PayloadRefused) as ei:
            pl.ensure_value_safe(bad)
        assert ei.value.code in (pl.TYPE_NOT_ALLOWED, pl.LIST_ITEM)
    # exact JSON types only, also for ints and strings that are fine as plain values
    pl.ensure_value_safe({"a": 3, "b": "ran", "c": 1.5, "d": None, "e": True})


def test_identifier_fields_have_a_strict_pattern_a_length_cap_and_no_word_structure() -> None:
    ok = {"case": "nlp_demo", "stage": "predict_dev"}
    pl.safe_validate(pl.StageRequest, {**ok, "workflow_id": "case-pipeline-nlp-0123456789abcdef"})
    pl.safe_validate(pl.StageRequest, {**ok, "request_id": "req-1", "budget_scopes": ["profile:lite"]})
    long_text = "_".join(NOTE_SMS.lower().split())[:132]
    for field, bad in (
        ("workflow_id", long_text),
        ("workflow_id", "-".join(NOTE_SMS.lower().split())[:64]),  # hyphenated text within 64 chars
        ("workflow_id", "free-entry-in-comp-win-tkts"),  # more than three word-like tokens
        ("workflow_id", "a" * 65),
        ("workflow_id", "a" * 64 + "-b"),
        ("request_id", "Req-1"),
        ("request_id", "req_1"),
        ("case", "free-entry-in-comp-win"),
        ("case", long_text),
        ("stage", "a_b_c_d_e"),
        ("stage", "x" * 33),
        ("stage", long_text),
        ("budget_scopes", [long_text]),
        ("budget_scopes", ["profile:" + "-".join(["wordy"] * 5)]),
        ("budget_scopes", ["lite"]),
    ):
        with pytest.raises(pl.PayloadRefused) as ei:
            pl.safe_validate(pl.StageRequest, {**ok, field: bad})
        assert not _leaks(ei.value, "wkly", "free-entry")
    assert [x for x in pl.word_tokens("case-pipeline-nlp-0123456789abcdef")] == ["case", "pipeline", "nlp"]


def test_note_and_reason_are_codes_not_prose() -> None:
    base = {"case": "nlp_demo", "stage": "train", "status": "failed"}
    pl.safe_validate(pl.StageResult, {**base, "reason": "stage_failed", "note": "exit_2"})
    for bad in (
        {"reason": "stage_failed", "note": " ".join(NOTE_SMS.split()[:12])},
        {"reason": "stage_failed", "note": "Exit 2"},
        {"reason": "stage_failed", "note": "x" * 41},
        {"reason": "stage_failed", "note": "a/b"},
        {"reason": NOTE_SMS[:40]},
        {"reason": "free_entry_in_a_wkly_comp"},
    ):
        with pytest.raises(pl.PayloadRefused):
            pl.safe_validate(pl.StageResult, {**base, **bad})
    assert pl.code_note(f"exit 2 at {HOME_PATH} token {SECRET}") == "exit_2_at_path_token"
    assert (
        pl.code_note(NOTE_SMS) == "free_entry_in_a_wkly"[: len(pl.code_note(NOTE_SMS))]
        or len(pl.code_note(NOTE_SMS)) <= 40
    )
    assert len(pl.code_note("w" * 500)) <= 40 and re.fullmatch(
        r"[a-z0-9_.:\-]*", pl.code_note("É\x00 weird text")
    )


def test_every_reason_code_the_activity_can_return_is_in_the_closed_vocabulary() -> None:
    codes = {
        v
        for n, v in vars(act_mod).items()
        if n.isupper() and isinstance(v, str) and re.fullmatch(r"[a-z_]+", v)
    }
    assert {"executed", "cache_hit", "owner_dead", "failed_unrecorded", "inputs_changed"} <= codes
    assert codes <= set(get_args(pl.Reason)), sorted(codes - set(get_args(pl.Reason)))
    for code in codes:
        pl.StageResult(case="nlp_demo", stage="split", status="failed", reason=code)  # type: ignore[arg-type]


@pytest.mark.parametrize("case", CASES)
def test_results_of_every_case_pass_the_guard_and_round_trip(case: str) -> None:
    digest = "sha256:" + "a" * 64
    conv = pl.guarded_data_converter().payload_converter
    for st in spec_for_case(case).stages:
        res = pl.StageResult(
            case=case,
            stage=st.name,
            status="ran",
            reason="executed",
            trained=st.name == "train",
            cache="recorded",
            cache_key=digest,
            output_digests=dict.fromkeys(st.outputs, digest),
            job_id="job-0123456789abcdef",
            quarantined=".factory/quarantine/job-0123456789abcdef",
            note="exit_0",
        )
        [payload] = conv.to_payloads([res])
        assert conv.from_payloads([payload], [pl.StageResult]) == [res]
    beat = pl.StageHeartbeat(stage="train", elapsed_seconds=3)
    assert conv.from_payloads(conv.to_payloads([beat]), [pl.StageHeartbeat]) == [beat]


def test_failure_conversion_withholds_foreign_class_names_and_free_messages() -> None:
    dc = pl.guarded_data_converter()
    conv, fconv = dc.payload_converter, dc.failure_converter

    def convert(exc: BaseException) -> temporalio.api.failure.v1.Failure:
        f = temporalio.api.failure.v1.Failure()
        fconv.to_failure(exc, conv, f)
        return f

    class Free_entry_in_2_a_wkly_comp_to_win(Exception):
        pass

    f = convert(Free_entry_in_2_a_wkly_comp_to_win("m"))
    assert f.application_failure_info.type == "Error" and f.message == "Error: details withheld"
    # a StageFailure whose text is not `[known_code] ...` is withheld, and so is an unknown code
    for msg in (NOTE_SMS, f"[{NOTE_SMS[:20]}] x", "[nonsense_code] free text here"):
        out = convert(ApplicationError(msg, type="StageFailure"))
        assert out.message == "StageFailure: details withheld", msg
    ok = convert(ApplicationError("[stage_failed] exit 2", type="StageFailure"))
    assert ok.message == "[stage_failed] exit_2"
    # details with a forbidden field, a list of words or a numpy scalar are never stored
    for details in ({"smsbody": "x"}, NOTE_SMS.split()[:5], {"a": np.float64(1)}):
        out = convert(ApplicationError("[stage_failed] x", details, type="StageFailure"))  # type: ignore[arg-type]
        assert not out.application_failure_info.HasField("details")
    # a Temporal-generated failure that is not short is withheld
    cancelled = convert(temporalio.exceptions.CancelledError(NOTE_SMS))
    assert cancelled.message == "details withheld"
    assert convert(temporalio.exceptions.CancelledError("Activity cancelled")).message == "Activity cancelled"


# ----------------------------------------------------------------------------- retry policy attachment

_ACTIVITY_CALLS = frozenset(
    {
        "execute_activity",
        "start_activity",
        "execute_activity_method",
        "start_activity_method",
        "execute_local_activity",
        "start_local_activity",
        "execute_local_activity_method",
        "start_local_activity_method",
    }
)


KNOWN_RETRY_CONSTANTS = frozenset(
    {"STAGE_RETRY_POLICY"}
)  # defined once, in activities.py, as maximum_attempts=1
KNOWN_OPTION_HELPERS = frozenset({"stage_activity_options"})  # imported helper, linted where it is defined


def _bounded_model_field(tree: ast.Module, fn: ast.FunctionDef, value: ast.expr) -> bool:
    """`param.field` where `param` is annotated with a class of this module whose `field` is declared with
    `Field(ge=<int >= 1>)`: the attempts are validated by the request model, not a literal."""
    if not (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)):
        return False
    arg = next((a for a in fn.args.args if a.arg == value.value.id), None)
    if arg is None or not isinstance(arg.annotation, ast.Name):
        return False
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name == arg.annotation.id:
            for stmt in cls.body:
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == value.attr
                ):
                    return any(
                        kw.arg == "ge"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, int)
                        and kw.value.value >= 1
                        for call in ast.walk(stmt.annotation)
                        if isinstance(call, ast.Call)
                        for kw in call.keywords
                    )
    return False


def _policy_is_explicit(tree: ast.Module, value: ast.expr, fn: ast.FunctionDef | None = None) -> bool:
    """True for `RetryPolicy(maximum_attempts=<int literal >= 1>)` (or a validated model field, see above),
    a known constant, or a module-level constant assigned such a policy. `RetryPolicy()` (unlimited),
    `maximum_attempts=0` (unlimited), `None` and any other expression are not explicit."""
    if isinstance(value, ast.Name):
        if value.id in KNOWN_RETRY_CONSTANTS:
            return True
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == value.id for t in stmt.targets)
                and isinstance(stmt.value, ast.Call)
            ):
                return _policy_is_explicit(tree, stmt.value)
        return False
    if not (
        isinstance(value, ast.Call)
        and getattr(value.func, "id", getattr(value.func, "attr", "")) == "RetryPolicy"
    ):
        return False
    attempts = next((kw.value for kw in value.keywords if kw.arg == "maximum_attempts"), None)
    if attempts is None:
        return False
    if isinstance(attempts, ast.Constant):
        return (
            isinstance(attempts.value, int) and not isinstance(attempts.value, bool) and attempts.value >= 1
        )
    return fn is not None and _bounded_model_field(tree, fn, attempts)


def activity_calls_without_a_retry_policy(source: str) -> list[int]:
    """Line numbers of `workflow.execute_activity`-style calls without an EXPLICIT bounded retry policy: a
    `retry_policy=` that is `RetryPolicy(maximum_attempts=<int >= 1>)` or a known/module constant of one
    (never `None`, `RetryPolicy()` or `maximum_attempts=0`, which Temporal reads as unlimited), or a spread
    of a helper that RETURNS a dict with such a `retry_policy` (or the imported `stage_activity_options`).
    Temporal's default is unlimited retries; a training activity must not inherit it."""
    tree = ast.parse(source)
    helpers: set[str] = set()
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        for ret in ast.walk(fn):
            if isinstance(ret, ast.Return) and isinstance(ret.value, ast.Dict):
                for k, v in zip(ret.value.keys, ret.value.values, strict=True):
                    if (
                        isinstance(k, ast.Constant)
                        and k.value == "retry_policy"
                        and _policy_is_explicit(tree, v, fn)
                    ):
                        helpers.add(fn.name)
    bad: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn_ = node.func
        name = fn_.attr if isinstance(fn_, ast.Attribute) else getattr(fn_, "id", "")
        if name not in _ACTIVITY_CALLS:
            continue
        ok = False
        for kw in node.keywords:
            if kw.arg == "retry_policy" and _policy_is_explicit(tree, kw.value):
                ok = True
            if kw.arg is None and isinstance(kw.value, ast.Call):
                called = getattr(kw.value.func, "id", "")
                if called in KNOWN_OPTION_HELPERS or called in helpers:
                    ok = True
        if not ok:
            bad.append(node.lineno)
    return bad


def test_every_activity_call_in_the_orchestration_package_passes_a_retry_policy() -> None:
    """For J03: `workflow.execute_activity(..., retry_policy=STAGE_RETRY_POLICY)` or
    `**stage_activity_options(profile)`. Parsed from the sources, so a forgotten policy fails here."""
    offenders = {}
    for path in sorted((ROOT / "src/mlops_factory/orchestration").rglob("*.py")):
        bad = activity_calls_without_a_retry_policy(path.read_text())
        if bad:
            offenders[path.name] = bad
    assert offenders == {}


def test_the_retry_policy_lint_accepts_only_explicit_bounded_policies() -> None:
    """The checker itself (guards the guard)."""

    def wf(call: str) -> str:
        return f"async def f():\n    await workflow.{call}\n"

    flagged = [
        wf("execute_activity(run_stage, req, start_to_close_timeout=t)"),
        wf("start_activity('x', req, retry_policy=None)"),
        wf("execute_activity_method(A.run, req, schedule_to_close_timeout=t)"),
        wf("execute_local_activity(run_stage, req)"),
        wf("execute_activity(a, r, retry_policy=RetryPolicy())"),  # unlimited
        wf("execute_activity(a, r, retry_policy=RetryPolicy(maximum_attempts=0))"),  # 0 is unlimited
        wf("execute_activity(a, r, retry_policy=RetryPolicy(initial_interval=t))"),  # no attempts bound
        wf("execute_activity(a, r, retry_policy=maybe_none)"),  # an unknown name
        wf("execute_activity(a, r, retry_policy=RetryPolicy(maximum_attempts=n))"),  # not a literal
        wf("execute_activity(a, r, retry_policy=RetryPolicy(maximum_attempts=True))"),
    ]
    fine = [
        wf("execute_activity(run_stage, req, retry_policy=STAGE_RETRY_POLICY)"),
        wf("execute_activity(run_stage, req, **stage_activity_options('lite'))"),
        wf("start_activity(a, r, retry_policy=RetryPolicy(maximum_attempts=1))"),
        wf("start_activity(a, r, retry_policy=RetryPolicy(maximum_attempts=3, initial_interval=t))"),
        "def g():\n    return foo.execute_other(1)\n",
    ]
    assert all(activity_calls_without_a_retry_policy(src) == [2] for src in flagged), flagged
    assert all(activity_calls_without_a_retry_policy(src) == [] for src in fine)

    # a module constant counts only when it is assigned an explicit bounded policy
    const = "{name} = {value}\n"
    use = "async def f():\n    await workflow.execute_activity(a, r, retry_policy=POLICY)\n"
    ok = const.format(name="POLICY", value="RetryPolicy(maximum_attempts=3)") + use
    assert activity_calls_without_a_retry_policy(ok) == []
    assert activity_calls_without_a_retry_policy(
        const.format(name="POLICY", value="RetryPolicy()") + use
    ) == [3]
    assert activity_calls_without_a_retry_policy(const.format(name="POLICY", value="make()") + use) == [3]

    # a spread of a local helper counts only when the helper RETURNS a dict with such a policy
    call = "async def f():\n    await workflow.execute_activity(a, r, **opts())\n"
    good = "def opts():\n    return {{'retry_policy': {policy}}}\n"
    assert (
        activity_calls_without_a_retry_policy(good.format(policy="RetryPolicy(maximum_attempts=1)") + call)
        == []
    )
    for policy in ("None", "RetryPolicy()", "RetryPolicy(maximum_attempts=0)", "maybe_none"):
        assert activity_calls_without_a_retry_policy(good.format(policy=policy) + call) == [4], policy
    assert activity_calls_without_a_retry_policy("def opts():\n    return {'timeout': 1}\n" + call) == [4]
    # a retry_policy key in a dict that is not what the helper returns does not count
    unrelated = (
        "def opts():\n    other = {'retry_policy': RetryPolicy(maximum_attempts=1)}\n"
        "    return {'timeout': 1}\n"
    )
    assert activity_calls_without_a_retry_policy(unrelated + call) == [5]
    # attempts from a request model count only when the model field is bounded below by Field(ge=<int >= 1>)
    model = (
        "class Req:\n    attempts: Annotated[int, Field(ge={ge})] = 4\n\n\n"
        "def opts(req: Req):\n    return {{'retry_policy': RetryPolicy(maximum_attempts=req.attempts)}}\n"
    )
    call2 = "async def f(req):\n    await workflow.execute_activity(a, r, **opts(req))\n"
    assert activity_calls_without_a_retry_policy(model.format(ge=1) + call2) == []
    assert activity_calls_without_a_retry_policy(model.format(ge=0) + call2) == [8]


# ------------------------------------------------------------------ executor environment and cleanup


def test_executor_child_env_is_exactly_the_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mlops_factory.control.executor import ENV_ALLOW, Executor
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.profiles import get_profile

    forbidden = (
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONINSPECT",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "AWS_SECRET_ACCESS_KEY",
        "SSH_AUTH_SOCK",
    )
    for name in forbidden:
        monkeypatch.setenv(name, "x")
    assert not [k for k in ENV_ALLOW if k.startswith(("PYTHON", "LD_", "DYLD_"))]
    paths = FactoryPaths_(tmp_path)
    profile = get_profile("lite")
    with Ledger(paths.control_db) as led:
        env = Executor(led, paths, {}, profile=profile).child_env(tmp_path / "job", "tok")
    assert not [k for k in forbidden if k in env]
    fixed = {
        "HOME",
        "FACTORY_JOB_TOKEN",
        "FACTORY_JOB_DIR",
        "PYTHONHASHSEED",
        "MLFLOW_DISABLE_TELEMETRY",
        "DO_NOT_TRACK",
        "PYTHONDONTWRITEBYTECODE",
        "MLFLOW_DISABLE_AGENT_HINT",
        "HF_HUB_OFFLINE",
        "FACTORY_PROJECT_ROOT",
    }
    assert set(env) == {k for k in ENV_ALLOW if k in os.environ} | set(profile.thread_env) | fixed
    assert env["FACTORY_JOB_TOKEN"] == "tok" and env["PYTHONHASHSEED"] == "0"


def FactoryPaths_(root: Path) -> Any:
    from mlops_factory.paths import FactoryPaths

    return FactoryPaths(root).ensure()


def test_cleanup_timeout_is_computed_from_the_grace_constants_not_guessed() -> None:
    from mlops_factory.control.executor import Executor, Limits

    base = Limits(grace_seconds=5.0, poll_seconds=0.2)
    t5 = worst_case_cleanup_seconds(base)
    t10 = worst_case_cleanup_seconds(Limits(grace_seconds=10.0, poll_seconds=0.2))
    assert t5 >= (5 + 0.5 + 5 + 30) + (5 + 5) + 0.2  # the executor's sequence, then our sweep
    assert t10 - t5 == pytest.approx(4 * 5.0)  # four grace periods in the worst case
    assert worst_case_cleanup_seconds(Limits(grace_seconds=0.0, poll_seconds=0.0)) >= 30.5
    # the constants mirrored from control/executor.py are still the ones it uses
    src = inspect.getsource(Executor.terminate)
    assert "proc.wait(timeout=30)" in src and "else 0.5" in src
    assert act_mod.EXECUTOR_FINAL_REAP_SECONDS == 30.0 and act_mod.EXECUTOR_DESCENDANT_WAIT_SECONDS == 0.5
    assert act_mod.StageActivities(Path("."), limits=base).cleanup_timeout is None  # computed per request
    assert stage_activity_options("lite")["start_to_close_timeout"].total_seconds() >= 10 * 60 + t5 - 1
