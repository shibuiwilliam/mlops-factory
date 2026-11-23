"""Build-time measurement prep (torch process): ONNX files from the REAL weights + agreement numbers.
Real weights: the frozen M5 small-cnn and minilm bundles (read-only), the trained mobilenet head from the work
dir + the fetched backbone (read-only). Inputs are synthetic (random images / neutral words). Outputs: numbers
and digests only. usage: m_prep.py ROOT ART_DIR OUT.json (needs the `onnx` package on PYTHONPATH for MobileNet/MiniLM)"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

root, art, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
os.environ["FACTORY_PROFILE"] = "lite"
from mlops_factory.backends import torch_backend as tb
from mlops_factory.backends import onnx_backend as ob
from mlops_factory.backends.registry import assert_parity
from mlops_factory.canonical import digest_bytes
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.lineage.freeze import bundle_object_digest
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.cases.vision.preprocess import mobilenet_tensor, check_spec
paths = FactoryPaths(root)
docdir = root / ".factory/lineage/docs/candidate-v1"
bundles = {}
for p in docdir.glob("*.json"):
    d = json.loads(p.read_text())
    if d["case"] in ("vision", "nlp"):
        m = CandidateManifest.model_validate(d)
        bundles[m.model_id] = object_dir(paths.objects, bundle_object_digest(m))
(art / "bundles.json").write_text(json.dumps({k: str(v) for k, v in bundles.items()}))
res = {}
rng = np.random.default_rng(20261121)
imgs = rng.integers(0, 256, size=(256, 28, 28), dtype=np.uint8)

# ---- small-cnn (real frozen weights)
from mlops_factory.cases.vision.predictor import pixels_input
b = tb.TorchBackend(); b.load(bundles["small-cnn"], threads=2)
spec = json.loads((bundles["small-cnn"] / "artifacts/transform/preprocess.json").read_text())
x = pixels_input(imgs, spec)
np.save(art / "cnn_x.npy", x)
data, rep = tb.convert_small_cnn(b.module, x, threads=2)
(art / "cnn.onnx").write_bytes(data)
res["small-cnn"] = {"max_abs_diff": rep.max_abs_diff, "atol": rep.atol, "label_agreement": rep.label_agreement,
                    "n": rep.n, "onnx_bytes": rep.onnx_bytes, "onnx_digest": digest_bytes(data)}

# ---- mobilenet (real backbone + trained head from the work dir; head meta needs the backbone digest)
work = root / ".factory/work/vision/model/mobilenet"
bb = (work / "backbone.safetensors").read_bytes(); hd = (work / "head.safetensors").read_bytes()
net = tb.build_mobilenet(bb, hd)
mspec = check_spec(json.loads((work / "preprocess.json").read_text()))
mx = mobilenet_tensor(imgs[:64], mspec).numpy()
np.save(art / "mobilenet_x.npy", mx)
t0 = time.perf_counter()
mdata = tb.convert_mobilenet(net)
conv_s = time.perf_counter() - t0
(art / "mobilenet.onnx").write_bytes(mdata)
# scratch bundle for the torch backend (the real backend path)
bdir = art / "mobilenet_bundle"; (bdir / "artifacts/model").mkdir(parents=True, exist_ok=True)
(bdir / "artifacts/model/backbone.safetensors").write_bytes(bb); (bdir / "artifacts/model/head.safetensors").write_bytes(hd)
(bdir / "candidate.json").write_text(json.dumps({"model_id": "mobilenetv3-transfer", "artifacts": [
    {"path": "model/backbone.safetensors", "digest": digest_bytes(bb)}, {"path": "model/head.safetensors", "digest": digest_bytes(hd)}]}))
tm = tb.TorchBackend(); tm.load(bdir, threads=2)
ref = lambda a: tm.predict(a)
orep = tb.check_conversion("cnn", mdata, ref, mx, atol=tb.PARITY_ATOL["cnn"], threads=2)
res["mobilenetv3-transfer"] = {"max_abs_diff": orep.max_abs_diff, "atol": orep.atol, "label_agreement": orep.label_agreement,
                               "n": orep.n, "onnx_bytes": orep.onnx_bytes, "convert_seconds": round(conv_s, 2), "onnx_digest": digest_bytes(mdata)}

# ---- minilm (real frozen encoder weights)
mb = bundles["minilm-logreg"]
tm2 = tb.TorchBackend(); tm2.load(mb, threads=1)
edoc = json.loads((mb / "artifacts/transform/encoder.json").read_text())
from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(mb / "artifacts/model/encoder/tokenizer.json")); tok.no_padding(); tok.enable_truncation(max_length=edoc["max_seq_length"])
words = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel","india","juliet","kilo","lima"]
texts = [" ".join(words[int(j)] for j in rng.integers(0, 12, size=int(n))) for n in rng.integers(3, 60, size=64)]
encs = [tok.encode(t) for t in texts]
T = max(len(e.ids) for e in encs)
tokens = np.zeros((len(encs), 3, T), dtype=np.int64)
for i, e in enumerate(encs):
    n = len(e.ids); tokens[i, 0, :n], tokens[i, 1, :n], tokens[i, 2, :n] = e.ids, e.attention_mask, e.type_ids
np.save(art / "minilm_tokens.npy", tokens)
t0 = time.perf_counter()
edata = tb.convert_minilm(tm2.module)
conv_s = time.perf_counter() - t0
(art / "minilm.onnx").write_bytes(edata)
erep = tb.check_conversion("minilm_embedding", edata, lambda a: tm2.predict(a), tokens, atol=tb.PARITY_ATOL["minilm_embedding"], threads=1)
# downstream: the real head + frozen threshold -> spam labels
from mlops_factory.cases.nlp import minilm as mm
head = mm.load(mb / "artifacts/model/model.skops", dim=384)
thr = json.loads((mb / "artifacts/config/threshold.json").read_text())["threshold"]
ob_ = ob.OnnxBackend(); ob_.load_bytes(edata, threads=1)
e_t, e_o = tm2.predict(tokens), ob_.predict(tokens)
s_t, s_o = mm.score(head, e_t), mm.score(head, e_o)
res["minilm-logreg"] = {"max_abs_diff": erep.max_abs_diff, "atol": erep.atol, "n": erep.n, "onnx_bytes": erep.onnx_bytes,
                        "convert_seconds": round(conv_s, 2), "max_abs_score_diff": float(np.abs(s_t - s_o).max()),
                        "label_agreement": float(np.mean((s_t >= thr) == (s_o >= thr))), "tokens_T": int(T), "onnx_digest": digest_bytes(edata)}
out.write_text(json.dumps(res, indent=1, sort_keys=True)); print(json.dumps(res, indent=1, sort_keys=True))
