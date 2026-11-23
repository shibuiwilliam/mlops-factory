import json, sys, urllib.request
for p in ("onnxruntime", "xgboost", "lightgbm", "optuna", "temporalio", "skl2onnx", "onnxmltools"):
    d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{p}/json", timeout=30))
    v = d["info"]["version"]
    fs = [f["filename"] for f in d["urls"] if "cp312" in f["filename"] or "abi3" in f["filename"] or f["filename"].endswith("none-any.whl") or "py3-none" in f["filename"]]
    mac = [f.split("-", 2)[2] for f in fs if "macosx" in f or f.endswith("none-any.whl")]
    print(p, v, "license_expr=", d["info"].get("license_expression"), "classifiers=", [c for c in d["info"]["classifiers"] if "License" in c], "mac_or_pure_wheels=", mac)
