import json, os, sqlite3, sys
import numpy as np
import optuna
from optuna.samplers import TPESampler
optuna.logging.set_verbosity(optuna.logging.WARNING)
db = sys.argv[1]
rng = np.random.default_rng(3)
X = rng.normal(size=(3000, 10)); y = (X[:, 0] + X[:, 1] + rng.normal(size=3000) > 0).astype(int)
import xgboost as xgb
Xtr, Xva, ytr, yva = X[:2000], X[2000:], y[:2000], y[2000:]
def obj(params):
    m = xgb.XGBClassifier(n_estimators=40, max_depth=params["max_depth"], learning_rate=params["lr"], n_jobs=1, random_state=0, tree_method="hist").fit(Xtr, ytr)
    p = m.predict_proba(Xva)[:, 1]
    return float(((p > 0.5) == yva).mean())
if os.path.exists(db): os.remove(db)
storage = optuna.storages.RDBStorage(f"sqlite:///{db}")
study = optuna.create_study(study_name="z01", storage=storage, direction="maximize", sampler=TPESampler(seed=11, n_startup_trials=5))
seq = []
for _ in range(15):
    t = study.ask()
    params = {"max_depth": t.suggest_int("max_depth", 2, 8), "lr": t.suggest_float("lr", 1e-3, 0.5, log=True)}
    v = obj(params); study.tell(t, v)
    seq.append([t.number, params["max_depth"], round(params["lr"], 12), v])
print(json.dumps(seq))
# storage content: tables + any binary/pickle-like column
con = sqlite3.connect(db)
tables = [r[0] for r in con.execute("select name from sqlite_master where type='table'")]
print("TABLES", ",".join(tables))
blob_cols = []
for t in tables:
    for cid, name, typ, *_ in con.execute(f"pragma table_info({t})"):
        if "BLOB" in typ.upper() or "BINARY" in typ.upper(): blob_cols.append(f"{t}.{name}:{typ}")
print("BLOBCOLS", blob_cols)
# scan every text/blob value for pickle protocol header (0x80 0x04/0x05)
hits = 0
for t in tables:
    for row in con.execute(f"select * from {t}"):
        for v in row:
            b = v if isinstance(v, bytes) else (v.encode("utf-8", "ignore") if isinstance(v, str) else b"")
            if b[:2] in (b"\x80\x04", b"\x80\x05", b"\x80\x03", b"\x80\x02"): hits += 1
print("PICKLE_HEADER_HITS", hits)
print("USER_ATTRS", [r for r in con.execute("select count(*) from trial_user_attributes")][0], "SYSATTRS", [r for r in con.execute("select count(*) from trial_system_attributes")][0])
print("STUDY_SYS", list(con.execute("select key, value_json from study_system_attributes")))
print("SIZE", os.path.getsize(db))
