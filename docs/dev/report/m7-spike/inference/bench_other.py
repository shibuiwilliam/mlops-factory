"""Z01 S4 bench for reco/cnn/minilm; one (family, backend) per fresh process (scratch only)."""
import json, os, sys, time
import numpy as np, psutil
fam, backend = sys.argv[1], sys.argv[2]
ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "art"); NT = 2
proc = psutil.Process()
def rss(): return proc.memory_info().rss / 2**20
os.environ["HF_HUB_OFFLINE"] = "1"
def onnx_session(name):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = NT; so.inter_op_num_threads = 1
    return ort.InferenceSession(f"{ART}/{name}.onnx", so, providers=["CPUExecutionProvider"])
t0 = time.perf_counter()
if fam == "reco":
    U = np.load(f"{ART}/reco_U.npy"); V = np.load(f"{ART}/reco_V.npy"); K = 10
    ids = np.arange(1000)
    base = rss()
    if backend == "onnx":
        s = onnx_session("reco")
        def predict(idx):
            v, i = s.run(None, {"u": U[idx]}); return v, i
    else:
        def predict(idx):
            sc = U[idx] @ V.T
            part = np.argpartition(-sc, K, axis=1)[:, :K]
            pv = np.take_along_axis(sc, part, 1); o = np.argsort(-pv, axis=1)
            return np.take_along_axis(pv, o, 1), np.take_along_axis(part, o, 1)
    one = lambda i: predict(np.array([i])); big = lambda: predict(ids)
    ref = None
elif fam == "cnn":
    x = np.load(f"{ART}/cnn_x.npy"); native = np.load(f"{ART}/cnn.native.npy")
    if backend == "onnx":
        base = rss(); s = onnx_session("cnn")
        predict = lambda a: s.run(None, {"x": a})[0]
    else:
        import torch, torch.nn as nn
        from safetensors.torch import load_file
        torch.set_num_threads(NT)
        base = rss()
        net = nn.Sequential(nn.Conv2d(1, 16, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 5 * 5, 64), nn.ReLU(), nn.Linear(64, 10))
        net.load_state_dict(load_file(f"{ART}/cnn.safetensors")); net.eval()
        def predict(a):
            with torch.inference_mode(): return net(torch.from_numpy(a)).numpy()
    one = lambda i: predict(x[i:i + 1]); big = lambda: predict(x)
elif fam == "minilm":
    texts = json.load(open(f"{ART}/minilm_texts.json")); native = np.load(f"{ART}/minilm.native.npy")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(os.path.dirname(os.path.abspath(__file__)), "minilm_copy"), local_files_only=True)
    enc_all = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="np")
    base = rss()
    if backend == "onnx":
        s = onnx_session("minilm")
        def predict(ids, mask): return s.run(None, {"ids": ids.astype("int64"), "mask": mask.astype("int64")})[0]
    else:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(NT)
        st = SentenceTransformer(os.path.join(os.path.dirname(os.path.abspath(__file__)), "minilm_copy"), device="cpu")
        mdl = st[0].auto_model.eval()
        def predict(ids, mask):
            with torch.inference_mode():
                h = mdl(input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask)).last_hidden_state
                mk = torch.from_numpy(mask).unsqueeze(-1).to(h.dtype); e = (h * mk).sum(1) / mk.sum(1).clamp(min=1e-9)
                return torch.nn.functional.normalize(e, dim=1).numpy()
    # batch-1 rows use per-text tokenisation (padding to its own length); tokenisation excluded from timing
    singles = [tok(t, truncation=True, max_length=128, return_tensors="np") for t in texts]
    one = lambda i: predict(singles[i % len(singles)]["input_ids"], singles[i % len(singles)]["attention_mask"])
    big = lambda: predict(enc_all["input_ids"][:32], enc_all["attention_mask"][:32])
load_s = time.perf_counter() - t0
for i in range(10 if fam == "minilm" else 30): one(i)
n1 = 200 if fam == "minilm" else 300
lat = []
for i in range(n1):
    t = time.perf_counter(); one(i); lat.append((time.perf_counter() - t) * 1000)
lat = np.array(lat); tb = []
reps = 5 if fam == "minilm" else (10 if fam == "cnn" else 10)
for _ in range(reps):
    t = time.perf_counter(); out = big(); tb.append(time.perf_counter() - t)
rss_final = round(rss())
rows = 32 if fam == "minilm" else 1000
if fam == "reco":
    v, i = out
    # agreement vs numpy reference computed here in float64
    sc = (U[ids].astype("float64") @ V.astype("float64").T); ri = np.argsort(-sc, axis=1)[:, :K]; rv = np.take_along_axis(sc, ri, 1)
    diff = float(np.abs(v - rv).max()); extra = {"topk_index_exact_match_rate": float((i == ri).all(axis=1).mean())}
elif fam == "cnn":
    diff = float(np.abs(out - native).max()); extra = {"argmax_agreement": float((out.argmax(1) == native.argmax(1)).mean())}
else:
    diff = float(np.abs(out.astype("float64") - native[:32]).max()); extra = {}
print(json.dumps({"family": fam, "backend": backend, "batch1_p50_ms": round(float(np.percentile(lat, 50)), 3), "batch1_p95_ms": round(float(np.percentile(lat, 95)), 3),
    "rows_per_s_big_batch": round(rows / float(np.median(tb))), "big_batch_rows": rows, "rss_mib_after_load_and_runs": rss_final, "rss_mib_after_imports": round(base),
    "load_s": round(load_s, 2), "max_abs_diff": diff, **extra}))
