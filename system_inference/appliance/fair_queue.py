"""Bounded worker admission rotates callers within scheduling classes."""
import asyncio
from collections import OrderedDict,deque
from contextlib import asynccontextmanager


class FairQueue:
    def __init__(self,background_paused=lambda:False):
        self.queues={'interactive':OrderedDict(),'background':OrderedDict()}
        self.busy=False;self.background_paused=background_paused

    def wake(self):
        if self.busy:return
        for service_class in ('interactive','background'):
            if service_class=='background' and self.background_paused():continue
            queue=self.queues[service_class]
            while queue:
                uid,pending=queue.popitem(last=False)
                while pending and pending[0].cancelled():pending.popleft()
                if not pending:continue
                future=pending.popleft()
                if pending:queue[uid]=pending
                self.busy=True;future.set_result(True);return

    @asynccontextmanager
    async def slot(self,uid,service_class):
        future=asyncio.get_running_loop().create_future()
        pending=self.queues[service_class].setdefault(uid,deque());pending.append(future)
        self.wake();admitted=False
        try:
            await future;admitted=True;yield
        finally:
            # Cancellation immediately after set_result still owns admission.
            owned=admitted or future.done() and not future.cancelled()
            if owned:self.busy=False
            else:
                future.cancel()
                if future in pending:pending.remove(future)
            self.wake()
