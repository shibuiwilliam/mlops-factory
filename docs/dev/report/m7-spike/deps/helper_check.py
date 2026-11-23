"""Z01 fix: does the project's skops helper defuse the torch-before-booster crash? usage: helper_check.py STEP[,STEP...]"""
import sys

import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(20000, 30)).astype("float32")
y = (X[:, 0] > 0).astype(int)
for s in sys.argv[1].split(","):
    if s == "plain_skops":
        import skops.io  # noqa: F401
    elif s == "helper":
        from mlops_factory.skops_io import skops_io

        skops_io()
    elif s == "torch":
        import torch

        torch.ones(100, 100) @ torch.ones(100, 100)
    elif s == "torch_import_only":
        import torch  # noqa: F401
    elif s == "torch_threads1":
        import torch

        torch.set_num_threads(1)
        torch.ones(100, 100) @ torch.ones(100, 100)
    elif s == "sklearn_fit":
        from sklearn.linear_model import LogisticRegression

        LogisticRegression(max_iter=50).fit(X, y)
    elif s == "xgbfit":
        import xgboost as xgb

        xgb.XGBClassifier(n_estimators=30, n_jobs=2, tree_method="hist").fit(X, y)
    elif s == "lgbfit":
        import lightgbm as lgb

        lgb.LGBMClassifier(n_estimators=30, n_jobs=2, verbose=-1).fit(X, y)
    print("ok", s, "torch_loaded=", "torch" in sys.modules, flush=True)
