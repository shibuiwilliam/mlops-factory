import sys, numpy as np
order = sys.argv[1]
rng = np.random.default_rng(0)
X = rng.normal(size=(20000, 30)).astype("float32"); y = (X[:, 0] + X[:, 1] > 0).astype(int)
def sk():
    from sklearn.ensemble import HistGradientBoostingClassifier
    HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(X, y); print("sklearn hgb ok", flush=True)
def xg():
    import xgboost as xgb
    xgb.XGBClassifier(n_estimators=50, n_jobs=2, tree_method="hist").fit(X, y); print("xgboost ok", flush=True)
def lg():
    import lightgbm as lgb
    lgb.LGBMClassifier(n_estimators=50, n_jobs=2, verbose=-1).fit(X, y); print("lightgbm ok", flush=True)
{"s": sk, "x": xg, "l": lg}.__getitem__
for c in order: {"s": sk, "x": xg, "l": lg}[c]()
print("done", order)
