"""One fresh-process measurement: model x backend. usage: m_bench.py ROOT ART MODEL(cnn|mobilenet|minilm) BACKEND(torch|onnx)
Prints one JSON line: batch-1 p50/p95 (ms) over 300 calls, batch-32 items/s, RSS after load+warmup and at the end."""
import json, os, sys, time
from pathlib import Path
import numpy as np, psutil

root, art, model, backend = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
os.environ["FACTORY_PROFILE"] = "lite"
proc = psutil.Process()
rss = lambda: round(proc.memory_info().rss / 2**20, 1)
rss0 = rss()
bundles = json.loads((art / "bundles.json").read_text())
threads = 1 if model == "minilm" else 2
x = np.load(art / {"cnn": "cnn_x.npy", "mobilenet": "mobilenet_x.npy", "minilm": "minilm_tokens.npy"}[model])
t0 = time.perf_counter()
if backend == "torch":
    from mlops_factory.backends import torch_backend as tb
    b = tb.TorchBackend()
    bundle = art / "mobilenet_bundle" if model == "mobilenet" else Path(bundles["small-cnn" if model == "cnn" else "minilm-logreg"])
    b.load(bundle, threads=threads)
else:
    from mlops_factory.backends import onnx_backend as ob
    b = ob.OnnxBackend()
    b.load_bytes((art / {"cnn": "cnn.onnx", "mobilenet": "mobilenet.onnx", "minilm": "minilm.onnx"}[model]).read_bytes(), threads=threads)
b.warmup()
load_s = time.perf_counter() - t0
rss_load = rss()
if model == "minilm":
    # a typical short text: the 20th row trimmed to its own length (batch-1 = one text); batch-32 = 32 texts
    one = x[20:21]
    n_one = int(one[0, 1].sum()); one = np.ascontiguousarray(one[:, :, :n_one])
    batch = x[:32]
else:
    one, batch = x[:1], x[:32]
for _ in range(30): b.predict(one)
lat = []
for _ in range(300):
    t = time.perf_counter(); b.predict(one); lat.append((time.perf_counter() - t) * 1000)
lat = np.sort(np.asarray(lat))
for _ in range(2): b.predict(batch)
reps = 5 if model != "mobilenet" else 3
t = time.perf_counter()
for _ in range(reps): b.predict(batch)
thr = 32 * reps / (time.perf_counter() - t)
print(json.dumps({"model": model, "backend": backend, "threads": threads, "calls": 300,
                  "p50_ms": round(float(np.percentile(lat, 50)), 3), "p95_ms": round(float(np.percentile(lat, 95)), 3),
                  "batch32_items_per_s": round(thr, 1), "rss_baseline_mib": rss0, "rss_after_load_mib": rss_load,
                  "rss_end_mib": rss(), "load_seconds": round(load_s, 2),
                  "torch_imported": "torch" in sys.modules, "ort_version": __import__("onnxruntime").__version__ if backend == "onnx" else None}))
