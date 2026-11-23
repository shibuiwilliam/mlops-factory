"""Z01 S4 prep: train/save/convert one artifact set per family (scratch only). Native formats + ONNX only; no pickle/joblib."""
import json, os, sys, traceback
import numpy as np
ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "art")
os.makedirs(ART, exist_ok=True)
NT = 2
rng = np.random.default_rng(0)
N, D = 20000, 30
X = rng.normal(size=(N + 1000, D)).astype("float32")
logit = X[:, 0] + X[:, 1] * X[:, 2] + np.sin(X[:, 3]) + 0.5 * rng.normal(size=N + 1000)
y = (logit > 0).astype(int)
Xtr, ytr, Xte = X[:N], y[:N], X[N:]
np.save(f"{ART}/Xte.npy", Xte)
status = {}
PART = sys.argv[1]
def note(name, **kw): status.setdefault(name, {}).update(kw); print(name, kw, flush=True)


if PART == "sk":
    import skops.io as sio
    from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from skl2onnx import to_onnx
    from onnxmltools.convert.common.data_types import FloatTensorType
    import sklearn

    def sk_onnx(name, est, **opts):
        try:
            onx = to_onnx(est, Xtr[:1], options=opts or None, target_opset={'': 15, 'ai.onnx.ml': 3})
            open(f"{ART}/{name}.onnx", "wb").write(onx.SerializeToString())
            note(name, onnx="ok", onnx_bytes=os.path.getsize(f"{ART}/{name}.onnx"))
        except Exception as e:
            note(name, onnx="failed", onnx_error=f"{type(e).__name__}: {str(e)[:150]}")

    hgb = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(Xtr, ytr)
    sio.dump(hgb, f"{ART}/hgb.skops"); np.save(f"{ART}/hgb.native.npy", hgb.predict_proba(Xte)[:, 1].astype("float64"))
    sk_onnx("hgb", hgb, zipmap=False)
    lr = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=300))]).fit(Xtr, ytr)
    sio.dump(lr, f"{ART}/logreg.skops"); np.save(f"{ART}/logreg.native.npy", lr.predict_proba(Xte)[:, 1].astype("float64"))
    sk_onnx("logreg", lr, zipmap=False)
    iso = IsolationForest(n_estimators=100, random_state=0, n_jobs=1).fit(Xtr)
    sio.dump(iso, f"{ART}/iforest.skops"); np.save(f"{ART}/iforest.native.npy", iso.decision_function(Xte).astype("float64"))
    np.save(f"{ART}/iforest.native_score_samples.npy", iso.score_samples(Xte).astype("float64"))
    sk_onnx("iforest", iso)

if PART == "gb":
    import xgboost as xgb, lightgbm as lgb
    from onnxmltools.convert.common.data_types import FloatTensorType
    xm = xgb.XGBClassifier(n_estimators=100, max_depth=6, n_jobs=NT, random_state=0, tree_method="hist").fit(Xtr, ytr)
    xm.get_booster().save_model(f"{ART}/xgb.ubj"); np.save(f"{ART}/xgb.native.npy", xm.predict_proba(Xte)[:, 1].astype("float64"))
    try:
        from onnxmltools import convert_xgboost
        onx = convert_xgboost(xm, initial_types=[("X", FloatTensorType([None, D]))], target_opset=15)
        open(f"{ART}/xgb.onnx", "wb").write(onx.SerializeToString()); note("xgb", onnx="ok", onnx_bytes=os.path.getsize(f"{ART}/xgb.onnx"))
    except Exception as e:
        note("xgb", onnx="failed", onnx_error=f"{type(e).__name__}: {str(e)[:200]}")
    lm = lgb.LGBMClassifier(n_estimators=100, num_leaves=63, n_jobs=NT, random_state=0, verbose=-1).fit(Xtr, ytr)
    lm.booster_.save_model(f"{ART}/lgbm.txt"); np.save(f"{ART}/lgbm.native.npy", lm.predict_proba(Xte)[:, 1].astype("float64"))
    try:
        from onnxmltools import convert_lightgbm
        onx = convert_lightgbm(lm, initial_types=[("X", FloatTensorType([None, D]))], target_opset=15, zipmap=False)
        open(f"{ART}/lgbm.onnx", "wb").write(onx.SerializeToString()); note("lgbm", onnx="ok", onnx_bytes=os.path.getsize(f"{ART}/lgbm.onnx"))
    except Exception as e:
        note("lgbm", onnx="failed", onnx_error=f"{type(e).__name__}: {str(e)[:200]}")
json.dump({"sklearn": __import__("sklearn").__version__ if PART == "sk" else None, **status}, open(f"{ART}/prep_status_{PART}.json", "w"), indent=1)
