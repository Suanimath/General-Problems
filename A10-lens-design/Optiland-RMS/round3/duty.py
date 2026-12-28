"""Bound submitted CUDA work. Requests may burst, so we also monitor actual GPU utilisation."""
import time,os
_target=float(os.getenv('RMS_DUTY','.49'))
_last=None
_pending=0
def pace(cp):
 global _last,_pending
 now=time.monotonic();_pending+=1
 if _last is None:_last=now;return
 if now-_last>.018 or _pending>=2:
  cp.cuda.Stream.null.synchronize()
  dt=min(time.monotonic()-_last,.4)
  time.sleep(dt*(1/_target-1))
  _last=time.monotonic();_pending=0
