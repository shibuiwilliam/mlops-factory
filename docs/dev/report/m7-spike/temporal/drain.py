import asyncio, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import wf
from temporalio.client import Client
from temporalio.worker import Worker
async def main():
    c = await Client.connect(os.environ["T_ADDR"])
    async with Worker(c, task_queue="z01", workflows=[wf.Small, wf.Waiter], activities=[wf.small]):
        await asyncio.sleep(float(os.environ.get("DRAIN_S", "4")))
asyncio.run(main())
