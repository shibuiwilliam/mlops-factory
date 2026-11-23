import importlib.metadata as m
for p in ("temporalio", "optuna", "xgboost", "lightgbm", "onnxruntime", "skl2onnx", "onnxmltools", "onnx"):
    d = m.metadata(p)
    lic = d.get("License-Expression") or d.get("License") or ""
    cls = [c.split(" :: ")[-1] for c in (d.get_all("Classifier") or []) if c.startswith("License")]
    print(p, m.version(p), "license:", (lic.strip().splitlines() or [""])[0][:40], cls)
