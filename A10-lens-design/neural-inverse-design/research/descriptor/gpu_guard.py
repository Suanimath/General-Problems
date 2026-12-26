"""One foreground GPU job and one NVML watchdog. Only signal our own child group."""
import json, os, sys, psutil, time, subprocess, signal, fcntl
from pathlib import Path
from common import cpu_temp, save
from gpu_runtime import nv, nvinit, processes, device_info
from base_dg import require,ROOT

def storage_source(dest):
    """Validate the optional separate scratch volume before starting a job."""
    if 'DG_SOURCE_ROOT' not in os.environ:return None
    original=Path(os.environ['DG_SOURCE_ROOT']).resolve(strict=True)
    require((original/'gpu_guard.py').read_bytes()==(ROOT/'gpu_guard.py').read_bytes(),'guard identity')
    dev=dest.stat().st_dev
    require(original.stat().st_dev!=dev and ROOT.stat().st_dev==dev and (ROOT/'data').stat().st_dev==dev,
            'separate writable storage')
    for k in ('JAX_COMPILATION_CACHE_DIR','CUPY_CACHE_DIR','TMPDIR','CUDA_CACHE_PATH','MPLCONFIGDIR'):
        require(Path(os.environ[k]).resolve(strict=True).stat().st_dev==dev,'wrong storage for '+k)
    require(psutil.disk_usage(original).free>=3.25*2**30 and psutil.disk_usage(dest).free>=7*2**30,
            'startup free space for separate drive')
    return original

def affinity_temperatures():
    allowed=set()
    for c in os.sched_getaffinity(0):
        f=Path(f'/sys/devices/system/cpu/cpu{c}/topology/core_id')
        if f.exists():allowed.add('Core '+f.read_text().strip())
    tt=psutil.sensors_temperatures().get('coretemp',[])
    return max((t.current for t in tt if t.label in allowed),default=None)

def pressure(row):
    """Extra headroom before a new job or during a transient memory spike."""
    return row['ram_GiB']<4.75 or row['free_MiB']<4608 or row['gpu_C']>=79

def recovered(row):
    return ((row['CPU_C']or 0.)<=80 and (row['pinned_C']or row['CPU_C']or 0.)<=76
        and row['gpu_W']<185 and row['gpu_C']<76 and not row['thermal']
        and row['ram_GiB']>5.5 and row['free_MiB']>=5120)

def snapshot(h,pid,t0,storage):
    memory=nv.nvmlDeviceGetMemoryInfo(h)
    util=nv.nvmlDeviceGetUtilizationRates(h)
    flags=nv.nvmlDeviceGetCurrentClocksEventReasons(h)
    procs=processes(h)
    pids={pid}
    rss=cpu=0.
    if pid:
        try:
            p=psutil.Process(pid)
            for q in [p,*p.children(recursive=True)]:
                pids.add(q.pid)
                rss+=q.memory_info().rss/2**20
                tt=q.cpu_times()
                cpu+=tt.user+tt.system
        except psutil.NoSuchProcess:pass
    try:sm_pct=next((int(s.smUtil) for s in reversed(nv.nvmlDeviceGetProcessUtilization(h,int((time.time()-2.5)*1e6))) if s.pid==pid),None)
    except nv.NVMLError:sm_pct=None
    return dict(utc=time.time(),elapsed=time.monotonic()-t0,
        gpu_C=nv.nvmlDeviceGetTemperature(h,0),gpu_W=nv.nvmlDeviceGetPowerUsage(h)/1000,
        gpu_busy=util.gpu,mem_busy=util.memory,sm_MHz=nv.nvmlDeviceGetClockInfo(h,1),
        free_MiB=memory.free//2**20,used_MiB=memory.used//2**20,
        own_MiB=sum(v for k,v in procs.items() if k in pids),other=len(set(procs)-pids),
        thermal=bool(flags & (0x20|0x40)),clocks_flags=flags,own_sm_pct=sm_pct,
        CPU_C=cpu_temp(),pinned_C=affinity_temperatures(),cpu=cpu,rss_MiB=rss,cpu_busy=psutil.cpu_percent(),load=os.getloadavg()[0],
        data_disk_GiB=psutil.disk_usage(storage).free/2**30,disk_GiB=psutil.disk_usage(ROOT).free/2**30,ram_GiB=psutil.virtual_memory().available/2**30)

def main():
    dest=Path(sys.argv[1]).resolve()
    dest.mkdir(exist_ok=True,parents=True)
    token=(Path(os.environ.get('GG',str(ROOT)))/'dg_gpu.lock').open('a')
    fcntl.flock(token,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(not (dest/'usage.json').exists(),'use a new log directory')
    original=storage_source(dest)
    stopdirs=[dest,ROOT,ROOT.parent,ROOT.parent/'cooke']
    if original:stopdirs.extend([original,original.parent,original.parent/'cooke'])
    h=nvinit()
    t0=time.monotonic()
    proc=None
    hot=high=0
    cooling=None
    cool_start=None
    periods=[]
    fail=None
    last=None
    def abort(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,abort)
    save(dest/'hardware.json',dict(**device_info(),affinity=sorted(os.sched_getaffinity(0))))
    try:
        with (dest/'telemetry.jsonl').open('x') as log:
            while True:
                last=snapshot(h,proc.pid if proc else None,t0,dest)
                if original:last.update(isolated=True,system_GiB=psutil.disk_usage(original).free/2**30)
                last.update(pressure=pressure(last))
                last["cooling"]=cooling is not None
                print(json.dumps(last),file=log,flush=True)
                temp=last['CPU_C'] or 0.
                pin=last['pinned_C'] or temp
                hot=(hot+1 if temp>=85 or pin>=82 or last['gpu_W']>195 else 0)
                high=(high+1 if last['other'] and (last['own_sm_pct'] or 0)>60 and last['gpu_busy']>96 else 0)
                if last['gpu_C']>=80 or last['thermal']:fail='GPU temperature'
                pause=temp>=90 or hot>=2 or last['pressure'] or (proc is None and last['ram_GiB']<5.5)
                if cooling is not None:
                    if last['elapsed']-cooling>900:fail='cooling timeout'
                    if not fail and recovered(last):
                        if proc:os.killpg(proc.pid,signal.SIGCONT)
                        if cool_start is not None:
                            periods.append([cool_start,time.monotonic()])
                            cool_start=None
                        cooling=None
                        hot=0
                elif pause:
                    cooling=last['elapsed']
                    if proc:
                        cool_start=time.monotonic()
                        os.killpg(proc.pid,signal.SIGSTOP)
                # A stopped process still holds its working set. Discard
                # only this child on critical memory pressure or timeout.
                if last['free_MiB']<4096 or last['ram_GiB']<3.:fail='memory'
                if min(last['disk_GiB'],last['data_disk_GiB'])<(6 if original else 5):fail='experiment storage'
                if original and last['system_GiB']<2.5:fail='system storage'
                if high>=10:fail='sustained shared high GPU load'
                if any((d/'STOP').exists() for d in stopdirs):fail='STOP'
                if fail:break
                if cooling is not None and proc is None:
                    time.sleep(2)
                    continue
                if proc is None:
                    proc=subprocess.Popen([sys.executable,'-u',*sys.argv[2:]],start_new_session=True,
                          env={**os.environ,'DG_GUARDED':'1'})
                try:
                    proc.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:pass
    finally:
        if proc and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            if cooling is not None:os.killpg(proc.pid,signal.SIGCONT)
            try:proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        import resource
        tt=resource.getrusage(resource.RUSAGE_CHILDREN)
        if cool_start is not None:periods.append([cool_start,time.monotonic()])
        save(dest/'usage.json',dict(cooling_periods=periods,cooling_s=sum(b-a for a,b in periods),
            start_monotonic=t0,status=proc.returncode if proc else None,reason=fail,
            elapsed=time.monotonic()-t0,cpu=tt.ru_utime+tt.ru_stime,maxrss_MiB=tt.ru_maxrss/1024,
            pid=proc.pid if proc else None))
    if fail:raise SystemExit(fail)
    return proc.returncode
if __name__=='__main__':sys.exit(main())

