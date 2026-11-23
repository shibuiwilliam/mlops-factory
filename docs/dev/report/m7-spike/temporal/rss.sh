#!/bin/bash
# usage: rss.sh PID  -> RSS (MiB) of PID and its descendants
python3 - "$1" <<'PY'
import subprocess,sys
root=int(sys.argv[1])
out=subprocess.run(["ps","-axo","pid=,ppid=,rss=,comm="],capture_output=True,text=True).stdout.splitlines()
rows=[l.split(None,3) for l in out]
kids={}
for pid,ppid,rss,comm in rows: kids.setdefault(int(ppid),[]).append((int(pid),int(rss),comm))
tot=0;n=0;stack=[root]
rs={int(p):(int(r),c) for p,pp,r,c in rows}
while stack:
    x=stack.pop()
    if x in rs: tot+=rs[x][0];n+=1
    stack+= [k[0] for k in kids.get(x,[])]
print(f"procs={n} rss_mib={tot/1024:.1f}")
PY
