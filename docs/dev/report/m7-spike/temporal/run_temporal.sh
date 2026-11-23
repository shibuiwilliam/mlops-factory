#!/bin/bash
# The Temporal sequence of S1 (start, loopback, load, persistence, kill -9, sandbox import).
# Needs: `temporal` on PATH; PY = a Python with temporalio, psutil and the factory source importable;
#        WORK = an empty scratch directory. Uses 127.0.0.1:17233 (gRPC) and :17234 (UI); stops if they are taken.
set -u
: "${WORK:?}" "${PY:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
R="$HERE/../rec.sh"
export WORK T_ADDR=127.0.0.1:17233
mkdir -p "$WORK/run" && cd "$HERE"
$R t_start python3 srvctl.py 17233 17234 "$WORK/run/t.db"
PID=$(cat "$WORK/run/server.pid")
$R t_lsof_tcp lsof -nP -a -p "$PID" -iTCP -sTCP:LISTEN
sleep 5; $R t_rss_idle ./rss.sh "$PID"
$R t_load "$PY" drive.py load 200
sleep 2; $R t_rss_after_load ./rss.sh "$PID"
for n in 1000000 3000000 5000000; do $R "t_blob_$n" "$PY" drive.py blob $n; done
$R t_long "$PY" drive.py long
kill -INT "$PID"; while kill -0 "$PID" 2>/dev/null; do sleep 0.1; done
$R t_restart python3 srvctl.py 17233 17234 "$WORK/run/t.db"; PID=$(cat "$WORK/run/server.pid")
$R t_check_after_restart "$PY" drive.py check
$R t_signal "$PY" drive.py signal
"$PY" kill9.py > "$WORK/log/kill9.out" 2>&1 & W=$!
sleep 2.5; kill -9 "$PID"; echo "t_kill9 exit=$?" >> "$WORK/log/exits.txt"; sleep 1; kill $W 2>/dev/null; wait $W 2>/dev/null
$R t_restart_after_kill9 python3 srvctl.py 17233 17234 "$WORK/run/t.db"; PID=$(cat "$WORK/run/server.pid")
$R t_check_after_kill9 "$PY" check2.py
DRAIN_S=20 $R t_drain "$PY" drain.py
$R t_check_after_drain "$PY" check2.py
export PYTHONDONTWRITEBYTECODE=1
$R t_sandbox "$PY" drive.py sandbox
$R t_sandbox_nopass "$PY" drive.py sandbox_nopass
kill -INT "$PID"; while kill -0 "$PID" 2>/dev/null; do sleep 0.2; done
cat "$WORK/log/exits.txt"
