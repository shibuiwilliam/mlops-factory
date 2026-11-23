import sys, numpy as np
steps = sys.argv[1].split(",")
rng = np.random.default_rng(0)
X = rng.normal(size=(20000, 30)).astype("float32"); y = (X[:, 0] + X[:, 1] > 0).astype(int)
for s in steps:
    if s == "skl2onnx": import skl2onnx
    elif s == "onnx": import onnx
    elif s == "ort": import onnxruntime
    elif s == "skops": import skops.io
    elif s == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier; HistGradientBoostingClassifier(max_iter=30).fit(X, y)
    elif s == "iso":
        from sklearn.ensemble import IsolationForest; IsolationForest(n_estimators=100, n_jobs=1).fit(X)
    elif s == "lr":
        from sklearn.linear_model import LogisticRegression; LogisticRegression(max_iter=100).fit(X, y)
    elif s == "xgb":
        import xgboost as xgb; xgb.XGBClassifier(n_estimators=30, n_jobs=2, tree_method="hist").fit(X, y)
    print("ok", s, flush=True)
