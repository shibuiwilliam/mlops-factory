import sys, numpy as np
order = sys.argv[1].split(",")
ART = "art"
for s in order:
    if s == "torch":
        import torch; torch.ones(200, 200) @ torch.ones(200, 200)
    elif s == "ort":
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        se = ort.InferenceSession(f"{ART}/xgb.onnx", so, providers=["CPUExecutionProvider"]); se.run(None, {"X": np.load(f"{ART}/Xte.npy")})
        sl = ort.InferenceSession(f"{ART}/lgbm.onnx", so, providers=["CPUExecutionProvider"]); sl.run(None, {"X": np.load(f"{ART}/Xte.npy")})
    print("ok", s, flush=True)
