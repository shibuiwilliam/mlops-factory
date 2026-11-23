"""Z01 S4 prep for reco matrix, CNN, MiniLM (scratch only): torch/ONNX export. Synthetic data only."""
import json, os, sys
import numpy as np
ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "art")
os.makedirs(ART, exist_ok=True)
which = sys.argv[1]
status = {}
if which == "reco":
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(0)
    U = rng.normal(size=(5000, 64)).astype("float32"); V = rng.normal(size=(20000, 64)).astype("float32")
    np.save(f"{ART}/reco_U.npy", U); np.save(f"{ART}/reco_V.npy", V)
    K = 10
    g = helper.make_graph(
        [helper.make_node("MatMul", ["u", "Vt"], ["scores"]), helper.make_node("TopK", ["scores", "k"], ["top_values", "top_idx"], axis=1, largest=1, sorted=1)],
        "reco", [helper.make_tensor_value_info("u", TensorProto.FLOAT, [None, 64])],
        [helper.make_tensor_value_info("top_values", TensorProto.FLOAT, [None, K]), helper.make_tensor_value_info("top_idx", TensorProto.INT64, [None, K])],
        initializer=[numpy_helper.from_array(np.ascontiguousarray(V.T), "Vt"), numpy_helper.from_array(np.array([K], dtype=np.int64), "k")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 9
    onnx.checker.check_model(m); open(f"{ART}/reco.onnx", "wb").write(m.SerializeToString()); print("reco onnx ok", os.path.getsize(f"{ART}/reco.onnx"))
elif which == "cnn":
    import torch, torch.nn as nn
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 16, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 5 * 5, 64), nn.ReLU(), nn.Linear(64, 10)).eval()
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, f"{ART}/cnn.safetensors")
    x = torch.from_numpy(np.random.default_rng(1).normal(size=(1000, 1, 28, 28)).astype("float32"))
    np.save(f"{ART}/cnn_x.npy", x.numpy())
    with torch.inference_mode(): np.save(f"{ART}/cnn.native.npy", net(x).numpy())
    try:
        torch.onnx.export(net, x[:1], f"{ART}/cnn.onnx", input_names=["x"], output_names=["logits"], dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
        print("cnn onnx ok", os.path.getsize(f"{ART}/cnn.onnx"))
    except Exception as e:
        print("cnn onnx FAILED", type(e).__name__, str(e)[:300])
elif which == "minilm":
    import torch
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "minilm_copy")
    st = SentenceTransformer(p, device="cpu")
    texts = [f"synthetic sample sentence number {i} about topic {i % 7} and a few more filler words to vary length" + " word" * (i % 20) for i in range(64)]
    with torch.inference_mode(): ref = st.encode(texts, batch_size=32, convert_to_numpy=True)
    np.save(f"{ART}/minilm.native.npy", ref.astype("float64"))
    tok = st.tokenizer; enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    class W(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, ids, mask):
            h = self.m(input_ids=ids, attention_mask=mask).last_hidden_state
            mk = mask.unsqueeze(-1).to(h.dtype); e = (h * mk).sum(1) / mk.sum(1).clamp(min=1e-9)
            return torch.nn.functional.normalize(e, dim=1)
    w = W(st[0].auto_model).eval()
    try:
        torch.onnx.export(w, (enc["input_ids"], enc["attention_mask"]), f"{ART}/minilm.onnx", input_names=["ids", "mask"], output_names=["emb"], dynamic_axes={"ids": {0: "n", 1: "t"}, "mask": {0: "n", 1: "t"}, "emb": {0: "n"}}, opset_version=17, dynamo=False)
        print("minilm onnx ok", os.path.getsize(f"{ART}/minilm.onnx"))
    except Exception as e:
        print("minilm onnx FAILED", type(e).__name__, str(e)[:300])
    json.dump(texts, open(f"{ART}/minilm_texts.json", "w"))
