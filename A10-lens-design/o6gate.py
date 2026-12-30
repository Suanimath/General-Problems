"""Inside gpuq only. Reuse the established temperature and resource cutoffs."""
from pathlib import Path
import os,sys
if os.environ.get('DEVICE_RMS')!='gpu' or not os.environ.get('GPUQ_CPUS'):
    raise RuntimeError("gpuq GPU job required")
if not os.environ.get('RMS_CORE'):
    os.environ['RMS_CORE']=str(next(iter(os.sched_getaffinity(0))))
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'Optiland-Doublet'))
import guard
if __name__=='__main__':
    print('guard',sys.argv[1:], 'affinity',os.sched_getaffinity(0),flush=True)
    small = int(os.environ['GPUQ_RAM_MIB'])<=1024
    if small:
        # The shared execution lock is acquired in o6host, immediately
        # before CUDA. This second lock serialises only the small preflights.
        profile='slice' if os.getenv('O6_SLICED')=='1' else 'preflight'
        os.environ['OPTILAND_GPU_LOCK']='/tmp/optiland-o6-'+profile+'-'+str(os.getuid())+'.lock'
    if os.getenv('O6_STAGE')=='optics_ram':
        if not small:raise RuntimeError('use only with a small GPUQ lease')
        from optics_lab.stage import stage
        stage(guard)
    elif os.getenv('O6_STAGE')=='memory':
        if not small:raise RuntimeError('use only with a small GPUQ lease')
        from o6spool import stage
        stage(guard)
    else:
        guard.supervise(small_lease=small,worker_read_limit=4*1024**3 if small else None)
