import asyncio, os, json
from temporalio.client import Client
async def main():
    c = await Client.connect(os.environ["T_ADDR"])
    out = {}
    for wid in ("waiter-1", "done-1", "waiter-2"):
        out[wid] = (await c.get_workflow_handle(wid).describe()).status.name
    from collections import Counter
    cnt = Counter()
    async for w in c.list_workflows("WorkflowId STARTS_WITH 'k9-'"):
        cnt[w.status.name] += 1
    out["k9"] = dict(cnt)
    n = 0
    async for _ in c.list_workflows("WorkflowId STARTS_WITH 'load-'"):
        n += 1
    out["load_listed"] = n
    print(json.dumps(out))
asyncio.run(main())
