import asyncio, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import wf
from temporalio.client import Client
from temporalio.worker import Worker
async def main():
    c = await Client.connect(os.environ["T_ADDR"])
    async with Worker(c, task_queue="z01", workflows=[wf.Small, wf.Waiter], activities=[wf.small]):
        h = await c.start_workflow(wf.Waiter.run, id="waiter-2", task_queue="z01")
        print("started waiter-2", flush=True)
        # many short workflows in flight when the kill happens
        hs = [await c.start_workflow(wf.Small.run, i, id=f"k9-{i}", task_queue="z01") for i in range(150)]
        print("started 150", flush=True)
        await asyncio.sleep(600)
asyncio.run(main())
