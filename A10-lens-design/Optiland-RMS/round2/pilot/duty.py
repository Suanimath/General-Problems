import time,os
_target=float(os.getenv('RMS_DUTY','.64'))
_last=None
def pace(cp):
 global _last
 now=time.monotonic()
 if _last is None:_last=now;return
 if now-_last>.055:
  cp.cuda.Stream.null.synchronize()
  dt=min(time.monotonic()-_last,.2)
  time.sleep(dt*(1/_target-1))
  _last=time.monotonic()
