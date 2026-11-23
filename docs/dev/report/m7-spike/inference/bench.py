"""Z01 S4 bench: one (family, backend) per fresh process (scratch only)."""
import json, os, sys, time
import numpy as np, psutil
fam, backend = sys.argv[1], sys.argv[2]
ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "art")
NT = 2
proc = psutil.Process()
def rss(): return proc.memory_info().rss / 2**20
Xte = np.load(f"{ART}/Xte.npy")
native = np.load(f"{ART}/{fam}.native.npy")
t0 = time.perf_counter()
if backend == "onnx":
    import onnxruntime as ort
    base = rss()
    so = ort.SessionOptions(); so.intra_op_num_threads = NT; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(f"{ART}/{fam}.onnx", so, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    def pick(outs):
        d = dict(zip(names, outs))
        if fam in ("hgb", "logreg", "xgb", "lgbm"):
            p = d["probabilities"]; return np.asarray(p)[:, 1].astype("float64")
        return np.asarray(d["scores"]).reshape(-1).astype("float64")
    def predict(x): return pick(sess.run(None, {sess.get_inputs()[0].name: x}))
elif fam in ("hgb", "logreg", "iforest"):
    if os.environ.get("SKOPS_IMPORT", "helper") == "plain":
        import skops.io as sio
    else:  # the project's helper: imports skops.io without pulling in torch (src/mlops_factory/skops_io.py)
        from mlops_factory.skops_io import skops_io

        sio = skops_io()
    base = rss()
    path = f"{ART}/{fam}.skops"
    m = sio.load(path, trusted=sio.get_untrusted_types(file=path))
    if fam == "iforest":
        def predict(x): return m.decision_function(x).astype("float64")
    else:
        def predict(x): return m.predict_proba(x)[:, 1].astype("float64")
elif fam == "xgb":
    import xgboost as xgb
    base = rss()
    b = xgb.Booster(); b.load_model(f"{ART}/xgb.ubj"); b.set_param({"nthread": NT})
    if backend == "native_inplace":
        def predict(x): return b.inplace_predict(x).astype("float64")
    else:
        def predict(x): return b.predict(xgb.DMatrix(x, nthread=NT)).astype("float64")
elif fam == "lgbm":
    import lightgbm as lgb
    base = rss()
    b = lgb.Booster(model_file=f"{ART}/lgbm.txt")
    def predict(x): return b.predict(x, num_threads=NT).astype("float64")
load_s = time.perf_counter() - t0
for _ in range(30): predict(Xte[:1])
lat = []
for i in range(300):
    x = Xte[i:i + 1]
    t = time.perf_counter(); predict(x); lat.append((time.perf_counter() - t) * 1000)
lat = np.array(lat)
tb = []
for _ in range(30):
    t = time.perf_counter(); out = predict(Xte); tb.append(time.perf_counter() - t)
diff = float(np.abs(out - native).max())
res = {"family": fam, "backend": backend, "p50_ms": round(float(np.percentile(lat, 50)), 3), "p95_ms": round(float(np.percentile(lat, 95)), 3),
       "rows_per_s_b1000": round(1000 / float(np.median(tb))), "rss_mib_after_load": round(rss()), "rss_mib_after_imports": round(base),
       "load_s": round(load_s, 2), "max_abs_diff": diff, "single_vs_batch_max_diff": float(np.abs(np.array([predict(Xte[i:i+1])[0] for i in range(50)]) - out[:50]).max())}
print(json.dumps(res))
