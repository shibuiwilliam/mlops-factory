import sys, numpy as np
order = sys.argv[1].split(",")
rng = np.random.default_rng(0); X = rng.normal(size=(20000, 30)).astype("float32"); y = (X[:, 0] > 0).astype(int)
for s in order:
    if s == "torch":
        import torch; torch.ones(100, 100) @ torch.ones(100, 100)
    elif s == "xgbfit":
        import xgboost as xgb; xgb.XGBClassifier(n_estimators=30, n_jobs=2, tree_method="hist").fit(X, y)
    elif s == "xgbimp": import xgboost
    elif s == "lgbfit":
        import lightgbm as lgb; lgb.LGBMClassifier(n_estimators=30, n_jobs=2, verbose=-1).fit(X, y)
    elif s == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier as H; H(max_iter=30).fit(X, y)
    print("ok", s, flush=True)
