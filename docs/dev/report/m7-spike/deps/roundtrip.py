import hashlib, json, os, sys, tempfile
import numpy as np
import xgboost as xgb, lightgbm as lgb
rng = np.random.default_rng(1)
X = rng.normal(size=(5000, 20)); y = (X[:, 0] + X[:, 1] ** 2 + rng.normal(size=5000) > 1).astype(int)
out = {}
d = tempfile.mkdtemp(prefix="rt_", dir=sys.argv[1])
def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
# XGBoost
for ext in ("ubj", "json"):
    m = xgb.XGBClassifier(n_estimators=50, max_depth=4, n_jobs=1, random_state=0, tree_method="hist").fit(X, y)
    p0 = m.predict_proba(X)
    path = os.path.join(d, f"m.{ext}"); m.save_model(path)
    m2 = xgb.XGBClassifier(); m2.load_model(path)
    head = open(path, "rb").read(4)
    out[f"xgb_{ext}"] = {"identical": bool(np.array_equal(p0, m2.predict_proba(X))), "bytes": os.path.getsize(path), "head": head.hex(), "pickle_magic": head[:1] == b"\x80"}
    # booster-level
    b = xgb.Booster(); b.load_model(path)
    out[f"xgb_{ext}"]["booster_identical"] = bool(np.array_equal(b.predict(xgb.DMatrix(X)), p0[:, 1].astype("float32")))
# LightGBM
m = lgb.LGBMClassifier(n_estimators=50, num_leaves=15, n_jobs=1, random_state=0, verbose=-1, deterministic=True, force_row_wise=True).fit(X, y)
p0 = m.predict_proba(X)
path = os.path.join(d, "m.txt"); m.booster_.save_model(path)
b = lgb.Booster(model_file=path)
raw = open(path, "rb").read()
out["lgbm_txt"] = {"identical_vs_booster_predict": bool(np.array_equal(b.predict(X), p0[:, 1])), "max_abs_diff": float(np.abs(b.predict(X) - p0[:, 1]).max()), "bytes": len(raw), "starts": raw[:12].decode(), "pickle_magic": raw[:1] == b"\x80"}
# same-seed determinism of training (separate fits)
def fit_xgb(): return xgb.XGBClassifier(n_estimators=50, max_depth=4, n_jobs=1, random_state=7, subsample=0.8, colsample_bytree=0.8, tree_method="hist").fit(X, y).predict_proba(X)
def fit_xgb4(): return xgb.XGBClassifier(n_estimators=50, max_depth=4, n_jobs=4, random_state=7, subsample=0.8, colsample_bytree=0.8, tree_method="hist").fit(X, y).predict_proba(X)
def fit_lgb(nj): return lgb.LGBMClassifier(n_estimators=50, num_leaves=15, n_jobs=nj, random_state=7, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, deterministic=True, force_row_wise=True).fit(X, y).predict_proba(X)
out["determinism_inprocess"] = {"xgb_n1_twice": bool(np.array_equal(fit_xgb(), fit_xgb())), "xgb_n4_twice": bool(np.array_equal(fit_xgb4(), fit_xgb4())), "xgb_n1_vs_n4": bool(np.array_equal(fit_xgb(), fit_xgb4())),
    "lgb_n1_twice": bool(np.array_equal(fit_lgb(1), fit_lgb(1))), "lgb_n4_twice": bool(np.array_equal(fit_lgb(4), fit_lgb(4))), "lgb_n1_vs_n4": bool(np.array_equal(fit_lgb(1), fit_lgb(4)))}
out["digests"] = {"xgb_n1": sha(fit_xgb()), "lgb_n1": sha(fit_lgb(1))}
print(json.dumps(out, indent=1))
print("files:", sorted(os.listdir(d)))
