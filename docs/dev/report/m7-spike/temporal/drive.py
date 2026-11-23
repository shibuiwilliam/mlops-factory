"""Z01 S1 driver. Subcommands: load, long, check, signal, blob, sandbox, sandbox_nopass."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import psutil
from temporalio.client import Client
from temporalio.worker import Worker

sys.path.insert(0, os.path.dirname(__file__))
import wf  # noqa: E402

ADDR = os.environ["T_ADDR"]
TQ = "z01"


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


async def main(cmd: str) -> None:
    client = await Client.connect(ADDR)
    if cmd == "load":
        n = int(sys.argv[2])
        r0 = rss_mb()
        async with Worker(client, task_queue=TQ, workflows=[wf.Small], activities=[wf.small]):
            r1 = rss_mb()
            t = time.time()
            hs = [
                await client.start_workflow(wf.Small.run, i, id=f"load-{os.environ.get('RUN','a')}-{i}", task_queue=TQ)
                for i in range(n)
            ]
            res = await asyncio.gather(*[h.result() for h in hs])
            dt = time.time() - t
            ok = res == [i + 1 for i in range(n)]
            hist = await hs[0].fetch_history()
            print(json.dumps({"n": n, "seconds": round(dt, 2), "all_correct": ok,
                              "events_per_workflow": len(hist.events),
                              "worker_rss_mb_before_run": round(r1, 1), "worker_rss_mb_after_run": round(rss_mb(), 1),
                              "client_rss_before_mb": round(r0, 1)}))
    elif cmd == "long":
        async with Worker(client, task_queue=TQ, workflows=[wf.Small, wf.Waiter], activities=[wf.small]):
            h = await client.start_workflow(wf.Waiter.run, id="waiter-1", task_queue=TQ)
            d = await client.start_workflow(wf.Small.run, 41, id="done-1", task_queue=TQ)
            print("done-1 result", await d.result(), "waiter run_id", h.result_run_id)
    elif cmd == "check":
        out = {}
        for wid in ("waiter-1", "done-1"):
            d = await client.get_workflow_handle(wid).describe()
            out[wid] = d.status.name
        n = 0
        async for _ in client.list_workflows("WorkflowId STARTS_WITH 'load-'"):
            n += 1
        out["load_listed"] = n
        print(json.dumps(out))
    elif cmd == "signal":
        h = client.get_workflow_handle("waiter-1")
        async with Worker(client, task_queue=TQ, workflows=[wf.Small, wf.Waiter], activities=[wf.small]):
            await h.signal(wf.Waiter.release)
            print("waiter result", await asyncio.wait_for(h.result(), 30))
    elif cmd == "blob":
        size = int(sys.argv[2])
        async with Worker(client, task_queue=TQ, workflows=[wf.Blob], activities=[wf.blob]):
            try:
                h = await client.start_workflow(wf.Blob.run, b"x" * size, id=f"blob-{size}-{time.time_ns()}", task_queue=TQ,
                                                execution_timeout=__import__("datetime").timedelta(seconds=40))
                print("blob", size, "result", await asyncio.wait_for(h.result(), 45))
            except Exception as e:  # noqa: BLE001
                print("blob", size, "error", type(e).__name__, str(e)[:200].replace("\n", " "))
    elif cmd in ("sandbox", "sandbox_nopass"):
        mod = "wf_import" if cmd == "sandbox" else "wf_import_noppass"
        t0 = time.time()
        m = __import__(mod)
        cls = m.Importer if cmd == "sandbox" else m.ImporterNoPass
        t_import = time.time() - t0
        t1 = time.time()
        async with Worker(client, task_queue=TQ + cmd, workflows=[cls]):
            t_worker = time.time() - t1
            t2 = time.time()
            res = await client.execute_workflow(cls.run, id=f"{cmd}-{time.time_ns()}", task_queue=TQ + cmd)
            t_run = time.time() - t2
            t3 = time.time()
            res2 = await client.execute_workflow(cls.run, id=f"{cmd}2-{time.time_ns()}", task_queue=TQ + cmd)
            t_run2 = time.time() - t3
        print(json.dumps({"mode": cmd, "module_import_s": round(t_import, 2), "worker_init_s": round(t_worker, 2),
                          "first_run_s": round(t_run, 2), "second_run_s": round(t_run2, 2), "result": res, "rss_mb": round(rss_mb(), 1)}))


asyncio.run(main(sys.argv[1]))
