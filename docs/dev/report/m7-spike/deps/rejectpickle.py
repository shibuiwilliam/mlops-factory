import os, sys
d = sys.argv[1]
p = os.path.join(d, "fake.pkl")
open(p, "wb").write(b"\x80\x04N.")  # a fixed pickle-protocol-4 byte string (None); never loaded with pickle
import xgboost as xgb, lightgbm as lgb
for name, fn in (("xgb.Booster.load_model", lambda: xgb.Booster().load_model(p)), ("lgb.Booster(model_file)", lambda: lgb.Booster(model_file=p))):
    try:
        fn(); print(name, "ACCEPTED")
    except Exception as e:
        print(name, "rejected:", type(e).__name__, str(e)[:90].replace("\n", " "))
