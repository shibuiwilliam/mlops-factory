import os, sys, time, resource
import numpy as np
which, nt = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(0)
X = rng.normal(size=(200000, 30)).astype("float32"); y = (X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(size=200000) > 0).astype(int)
import psutil
p = psutil.Process()
peak = [0]
import threading
stop = False
def mon():
    while not stop:
        peak[0] = max(peak[0], p.num_threads()); time.sleep(0.02)
th = threading.Thread(target=mon); th.start()
t = time.time(); c0 = resource.getrusage(resource.RUSAGE_SELF); c0 = c0.ru_utime + c0.ru_stime
if which == "xgb":
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=150, max_depth=6, tree_method="hist", n_jobs=nt, random_state=0).fit(X, y)
elif which == "lgbm":
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=150, num_leaves=63, n_jobs=nt, random_state=0, verbose=-1).fit(X, y)
elif which == "hgb":
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(X, y)
dt = time.time() - t
c1 = resource.getrusage(resource.RUSAGE_SELF); cpu = c1.ru_utime + c1.ru_stime - c0
stop = True; th.join()
print(f"{which} n_jobs={nt} OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} train_s={dt:.2f} cpu_over_wall={cpu/dt:.1f} peak_threads={peak[0]} maxrss_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.0f}")
