"""Z01 S1 probe workflows (scratch only)."""
from __future__ import annotations

from datetime import timedelta

from temporalio import activity, workflow


@activity.defn
async def small(n: int) -> int:
    return n + 1


@activity.defn
async def blob(data: bytes) -> int:
    return len(data)


@workflow.defn
class Small:
    @workflow.run
    async def run(self, n: int) -> int:
        return await workflow.execute_activity(small, n, start_to_close_timeout=timedelta(seconds=30))


@workflow.defn
class Waiter:
    def __init__(self) -> None:
        self.done = False

    @workflow.run
    async def run(self) -> str:
        await workflow.wait_condition(lambda: self.done)
        return "released"

    @workflow.signal
    def release(self) -> None:
        self.done = True


@workflow.defn
class Blob:
    @workflow.run
    async def run(self, data: bytes) -> int:
        return await workflow.execute_activity(blob, data, start_to_close_timeout=timedelta(seconds=60))


with workflow.unsafe.imports_passed_through():
    pass
