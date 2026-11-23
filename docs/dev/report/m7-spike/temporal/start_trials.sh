#!/bin/bash
# Five fresh starts of the dev server (ready time and idle RSS). Needs `temporal` on PATH and WORK (scratch dir).
: "${WORK:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
for i in 1 2 3 4 5; do
  rm -rf "$WORK/trial" && mkdir -p "$WORK/trial"
  python3 srvctl.py 17233 17234 "$WORK/trial/t.db" || exit 1
  PID=$(cat "$WORK/trial/server.pid")
  sleep 3; ./rss.sh "$PID"
  kill -INT "$PID"; while kill -0 "$PID" 2>/dev/null; do sleep 0.1; done
done
