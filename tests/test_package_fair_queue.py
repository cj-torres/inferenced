import asyncio
from system_inference.appliance.fair_queue import FairQueue


def test_rotation_cancellation_and_background_pressure():
 async def run():
  paused=True;q=FairQueue(lambda:paused);entered=[];gate=asyncio.Event()
  async def request(uid,label,service='interactive'):
   async with q.slot(uid,service):
    entered.append(label)
    if label=='first':await gate.wait()
  first=asyncio.create_task(request(1,'first'));await asyncio.sleep(0)
  a=asyncio.create_task(request(1,'a'));b=asyncio.create_task(request(1,'b'));c=asyncio.create_task(request(2,'c'));cancel=asyncio.create_task(request(3,'cancel'));background=asyncio.create_task(request(4,'background','background'))
  await asyncio.sleep(0);cancel.cancel();await asyncio.gather(cancel,return_exceptions=True)
  gate.set();await asyncio.gather(first,a,b,c)
  assert entered==['first','a','c','b'] and not background.done()
  paused=False;q.wake();await background
  assert entered[-1]=='background' and not q.busy
 asyncio.run(run())
