import sys, tomllib
for lock in sys.argv[1:]:
    d = tomllib.load(open(lock, "rb"))
    print("LOCK", lock, "envs:", d.get("manifest", {}).get("supported-markers", d.get("supported-markers", "?")), "packages:", len(d["package"]))
    for p in d["package"]:
        if p["name"] in ("xgboost", "lightgbm", "onnxruntime", "optuna", "temporalio", "onnx", "skl2onnx", "onnxmltools", "torch", "numpy", "scikit-learn", "protobuf", "sentence-transformers", "transformers"):
            tags = sorted({w["url"].rsplit("/", 1)[-1].split("-", 2)[2].replace(".whl", "") for w in p.get("wheels", []) if "macosx" in w["url"] or "none-any" in w["url"]})
            print("  ", p["name"], p["version"], tags)
