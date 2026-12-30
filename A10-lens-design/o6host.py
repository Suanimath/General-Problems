"""Pacing for scheduled CUDA launches. Handles only resource telemetry and I/O.
No optical arithmetic, ranking or optimization is carried out here.
"""
import os,time,fcntl,signal
if os.getenv('DEVICE_RMS')!='gpu' or not all(os.getenv(k) for k in ("GPUQ_CPUS","GPUQ_JOB_ID","GPUQ_VRAM_MIB")):
    raise RuntimeError("Requires GPUQ CUDA dispatch")
# Even when an older preflight holds a reservation while waiting, only one
# W6/R6/D6 worker can enter any optical code. Lifetime is the whole worker.
_lease=open('/tmp/optiland-o6-worker-'+str(os.getuid())+'.lock','a')
fcntl.flock(_lease,fcntl.LOCK_EX)
import cupy as cp
if cp.cuda.runtime.getDeviceCount()<1: raise RuntimeError('no CUDA device')
# Leave room for the context, runtime and any library-specific workspace.
cp.get_default_memory_pool().set_limit(size=int(os.environ["GPUQ_VRAM_MIB"])*524288)
def ident():
    p=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    return dict(gpu=p['name'].decode(),cuda=cp.cuda.runtime.runtimeGetVersion(),
                cupy=cp.__version__,sm=p['multiProcessorCount'],
                lease={k:os.environ.get(k) for k in ('GPUQ_JOB_ID','GPUQ_CPUS','GPUQ_RAM_MIB','GPUQ_VRAM_MIB','CUDA_MPS_ACTIVE_THREAD_PERCENTAGE')})
_t=time.monotonic()
_start=None
_dt=float(os.environ.get('RMS_DUTY','.28'))
if not .01 <= _dt <= .49:raise ValueError('invalid duty')
_events=0
def _resumed(*args):
    # A thermal interlock may have suspended us between event records.
    # The intervening wall time was not a GPU workload.
    global _start,_t
    _start=None
    _t=time.monotonic()
signal.signal(signal.SIGCONT,_resumed)
def pulse(force=False):
    global _start,_t,_events
    stream=cp.cuda.get_current_stream()
    end=cp.cuda.Event(block=True)
    end.record(stream)
    end.synchronize()
    now=time.monotonic()
    begin=_start
    if begin is None:
        delay=min(.24,max(0.,now-_t))
    else:
        delay=min(now-_t,cp.cuda.get_elapsed_time(begin,end)*.001)
    _events+=1
    if delay>0:
        time.sleep(delay*(1./_dt-1.))
    if force:
        print('GPU pacing',_events, 'used_bytes',cp.get_default_memory_pool().used_bytes(),flush=True)
    _start=cp.cuda.Event()
    _start.record(stream)
    _t=time.monotonic()
