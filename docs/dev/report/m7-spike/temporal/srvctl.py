"""Start temporal dev server, measure time to ready (scratch only). usage: srvctl.py PORT UIPORT DB [extra...]"""
import subprocess, sys, time, os, json
port, ui, db = sys.argv[1:4]
extra = sys.argv[4:]
cli = os.environ.get("TEMPORAL_BIN", "temporal")
logf = open(os.path.join(os.path.dirname(db), "server.log"), "ab")
t0 = time.time()
p = subprocess.Popen([cli, "server", "start-dev", "--ip", "127.0.0.1", "--port", port, "--ui-port", ui,
                      "--db-filename", db, *extra], stdout=logf, stderr=logf, start_new_session=True)
ready = None
while time.time() - t0 < 120:
    r = subprocess.run([cli, "operator", "cluster", "health", "--address", f"127.0.0.1:{port}"],
                       capture_output=True, text=True)
    if r.returncode == 0 and "SERVING" in r.stdout:
        ready = time.time() - t0
        break
    time.sleep(0.1)
print(json.dumps({"pid": p.pid, "ready_s": None if ready is None else round(ready, 2)}))
open(os.path.join(os.path.dirname(db), "server.pid"), "w").write(str(p.pid))
