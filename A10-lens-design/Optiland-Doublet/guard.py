"""Single worker, low priority and affinity, interlocks. No system tuning."""
import os,sys,time,signal,subprocess,shutil,ctypes as c,fcntl,collections
from pathlib import Path
def cpu():
 v=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
 return sum(v),v[3]+v[4]
sensors=[p.parent/'temp1_input' for p in Path('/sys/class/hwmon').glob('*/name') if p.read_text().strip() in ('coretemp','k10temp')]
class Mem(c.Structure):
 _fields_=[(n,c.c_ulonglong) for n in ('total','free','used')]
class Rates(c.Structure):
 _fields_=[('gpu',c.c_uint),('memory',c.c_uint)]
def nv(fn,*a):
 code=getattr(nvml,'nvml'+fn)(*a)
 if code:raise RuntimeError((fn,code))
nvml=c.CDLL("libnvidia-ml.so.1")
dev=c.c_void_p()
nv('Init_v2');nv('DeviceGetHandleByIndex_v2',0,c.byref(dev))
def gpu():
 t,p,m,u=c.c_uint(),c.c_uint(),Mem(),Rates()
 nv("DeviceGetTemperature",dev,0,c.byref(t));nv("DeviceGetPowerUsage",dev,c.byref(p))
 nv("DeviceGetMemoryInfo",dev,c.byref(m));nv("DeviceGetUtilizationRates",dev,c.byref(u))
 return t.value,p.value*.001,m.free/2**20,u.gpu
def supervise(memory_volume=None, small_lease=False, worker_read_limit=None, small_spool=None, *, ram_only=False):
 tag=sys.argv[1];worker=None;paused=False;start=time.monotonic()
 # Ordinary jobs retain their original disk limits. The small scratch
 # runner writes only to a bounded tmpfs workspace and also checks the
 # free space on the volume holding its inputs. Never relax CPU/GPU guards.
 ephemeral=memory_volume is not None
 staged=small_spool is not None
 if ram_only and not staged:raise ValueError('RAM-only requires private staging')
 if staged:
  # This is a capped, private XDG tmpfs. During propagation, the volume
  # containing the optical inputs is read only. Output is copied after exit.
  if not small_lease or ephemeral:raise ValueError('small CUDA jobs only')
  runtime=Path('/run/user')/str(os.getuid())
  dst=Path.cwd().resolve()
  if runtime not in dst.parents or dst.stat().st_dev==Path(small_spool).stat().st_dev:
   raise ValueError('separate runtime filesystem required')
  if Path(os.environ['TMPDIR']).resolve()!=dst/'tmp' or os.environ.get('CUPY_CACHE_IN_MEMORY')!='1':
   raise ValueError('private temp and in-memory cache required')
  if ram_only and (dst.name!='optics-lab-'+os.environ['GPUQ_JOB_ID'] or
      os.environ.get('CUDA_CACHE_DISABLE')!='1' or os.environ.get('O6_STAGE')!='optics_ram'):
   raise ValueError('isolated optics worker required')
  import resource
  resource.setrlimit(resource.RLIMIT_FSIZE,(5*2**20,5*2**20))
 if ephemeral:
  if Path('/dev/shm') not in Path.cwd().resolve().parents or Path('.').stat().st_dev==Path(memory_volume).stat().st_dev:
   raise ValueError('separate memory filesystem required')
  if Path(os.environ['TMPDIR']).resolve()!=Path.cwd().resolve()/'tmp':raise ValueError('unsafe temporary path')
  import resource
  resource.setrlimit(resource.RLIMIT_FSIZE,(5*2**20,5*2**20))
 gpujob=os.getenv("DEVICE_RMS")=="gpu"
 # The new GPU-only workers use separate, strictly capped host cgroups
 # and no multi-GB CPU solver. Size the host reserve for their actual
 # lease. Legacy and tmpfs policies and all hard cutoffs are unchanged.
 slow_start=False;burst=False
 if small_lease:
  if not (gpujob and not ephemeral and os.environ.get('GPUQ_JOB_ID') and
          int(os.environ['GPUQ_CPUS'])==1 and 0<int(os.environ['GPUQ_RAM_MIB'])<=1024):
   raise ValueError('Requires a single-host-thread GPUQ lease <= 1 GiB')
  headroom=int(os.environ['GPUQ_RAM_MIB'])/1024
  hold_ram=3.+headroom
  ready_ram=3.75+headroom
  if staged:
   hold_ram=4.0+headroom
   ready_ram=5.0+headroom
  # A lighter dispatch mode for CUDA-only kernels: require at least
  # 36% total CPU headroom on resumption. Use more frequent checks at
  # this lower duty, with the same upper load and thermal interlocks.
  slow_start=(os.getenv('O6_SLICED')=='1' and
              float(os.environ.get('RMS_DUTY','1'))<=.12)
  # Optional, shorter GPU-only bursts. More frequent sampling and a
  # smaller hysteresis band under unrelated CPU load. Keep all pause
  # thresholds and emergency cutoffs. No adjustment to existing jobs.
  burst=(slow_start and os.getenv('O6_BURST')=='1' and
         float(os.environ['RMS_DUTY'])<=.08 and
         int(os.environ.get('GPUQ_VRAM_MIB',99999))<=2048)
 else:
  hold_ram=6.25
  ready_ram=7.5
 os.sched_setaffinity(0,{int(os.getenv('RMS_CORE',20))})
 os.nice(15)
 if gpujob:
  lock=open(os.getenv('OPTILAND_GPU_LOCK', str(Path('/tmp')/('optiland-gpu-'+str(os.getuid())+'.lock'))),'a')
  fcntl.flock(lock,fcntl.LOCK_EX)
  start=time.monotonic()
 for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
  os.environ[k]='1'
 os.environ.update(CUPY_GPU_MEMORY_LIMIT='6442450944',NVIDIA_TF32_OVERRIDE='0',PYTHONDONTWRITEBYTECODE='1')
 c0=cpu();hist=collections.deque(maxlen=10);idx=0;low=0
 worker_start=None;stopped_at=None;suspended_s=0.
 steady_start=None
 require_steady=gpujob and os.getenv('O6_STEADY')=='1'
 disk_trip,disk_hold,disk_ready=(768,896,960) if ram_only else ((2496,2560,2624) if staged else (2048,2816,2816))
 def stop(*a): raise SystemExit('terminated')
 for s in [signal.SIGINT,signal.SIGTERM,signal.SIGHUP]:signal.signal(s,stop)
 with Path('runs/'+tag+'.csv').open('a') as log:
  print('seconds,cpu_C,cpu_pct,ram_GiB,gpu_C,gpu_W,gpu_free_MiB,gpu_pct,paused,free_MiB'+(',tmpfs_MiB'if ephemeral or staged else ''),file=log)
  try:
   while worker is None or worker.poll() is None:
    time.sleep(.14 if burst else .18 if slow_start else .45)
    now=time.monotonic();t=max(float(f.read_text())*.001 for f in sensors)
    mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/1048576
    tg,pw,fg,util=gpu();hist.append(util);avg=sum(hist)/len(hist)
    c1=cpu();pc=100*(1-(c1[1]-c0[1])/max(1,c1[0]-c0[0]));c0=c1
    disk=shutil.disk_usage(memory_volume if ephemeral else small_spool if staged else ".").free/2**20
    low=low+1 if mem<3 else 0
    hard=now-start>float(os.getenv('RMS_TIMEOUT','3600')) or mem<1.5 or low>=6 or (gpujob and (tg>=76 or fg<3072)) or disk<disk_trip or (Path(os.getenv("RMS_SAFE_DIR","."))/"STOP").exists() or Path('STOP').exists() or Path('../STOP').exists()
    hold=disk<disk_hold or t>=80 or pc>68 or mem<hold_ram or (gpujob and (tg>=68 or pw>155 or fg<6144 or avg>78))
    ready=disk>=disk_ready and t<=(76 if burst else 71) and pc<(66.5 if burst else 64 if slow_start else 54) and mem>=ready_ram and (not gpujob or (tg<=60 and pw<128 and fg>=8192 and avg<=55 and (worker or util<35)))
    if staged:
     tmp=shutil.disk_usage('.').free/2**20
     hard=hard or tmp<256 or mem<3.5 or (Path(small_spool).parent/'STOP').exists()
     hold=hold or tmp<300
     ready=ready and tmp>=320
    if ephemeral:
     tmp=shutil.disk_usage('.').free/2**20
     hard=hard or tmp<1152 or mem<5 or disk<2304
     hold=disk<2432 or tmp<1344 or t>=78 or pc>57 or mem<9 or (gpujob and (tg>=65 or pw>140 or fg<8192 or avg>73))
     ready=disk>=2560 and tmp>=1536 and t<=70 and pc<46 and mem>=10 and (not gpujob or (tg<=60 and pw<120 and fg>=10240 and avg<=50 and (worker or util<35)))
    if require_steady and worker is None:
     # Wait through brief handovers between unrelated compute jobs. Keep
     # all original temperature, memory and duty interlocks in force.
     if mem<5.75 or tg>60 or pw>=115 or avg>35 or util>=60:
      steady_start=None
     elif steady_start is None:
      steady_start=now
     ready=ready and steady_start is not None and now-steady_start>=8.
    if not paused or idx%12==0 or (hold and not paused) or hard:
     print(f'{now-start:.2f},{t:.1f},{pc:.1f},{mem:.2f},{tg},{pw:.2f},{fg:.0f},{util},{int(paused)},{disk:.0f}'+(f',{tmp:.0f}'if ephemeral or staged else ''),file=log,flush=True)
    idx+=1
    if hard:raise SystemExit('resource or time guard')
    if worker is not None and worker.poll() is not None:break
    if worker_read_limit is not None and worker is not None and idx%4==0:
     # CUDA JIT can repeatedly fault when the cgroup is under reclaim.
     # Stop the small, file-light job long before device wear becomes high.
     try:
      io=Path('/proc')/str(worker.pid)/'io'
      lines=io.read_text().splitlines()
      touched=int(next(x.split()[1] for x in lines if x.startswith('read_bytes:')))
      if touched>worker_read_limit:
       raise SystemExit('worker physical read guard: '+str(touched))
      if staged:
       written=int(next(x.split()[1] for x in lines if x.startswith('write_bytes:')))
       if written>8*2**20:raise SystemExit('worker physical write guard: '+str(written))
     except (FileNotFoundError,ProcessLookupError,PermissionError):
      # Linux can deny /proc/PID/io after task exit, before waitpid reports
      # its status. Trust only an actual exit, never run on without telemetry.
      try:worker.wait(timeout=.15)
      except subprocess.TimeoutExpired:
       raise SystemExit('live worker I/O telemetry unavailable')
      break
    if hold:
     if worker and not paused:
      os.killpg(worker.pid,signal.SIGSTOP);paused=True;stopped_at=now
    elif ready:
     if worker is None:
      worker=subprocess.Popen([sys.executable,'-u',*sys.argv[2:]],start_new_session=True)
      worker_start=now
     elif paused:
      os.killpg(worker.pid,signal.SIGCONT);paused=False;suspended_s+=now-stopped_at;stopped_at=None
   sys.exit(worker.returncode)
  finally:
   if small_lease:
    end=time.monotonic()
    if stopped_at is not None:suspended_s+=end-stopped_at
    print('guard seconds',dict(preflight=(worker_start or end)-start,
      suspended=suspended_s,worker_wall_including_io_and_pacing=end-(worker_start or end)-suspended_s),flush=True)
   if worker and worker.poll() is None:
    os.killpg(worker.pid,signal.SIGTERM);os.killpg(worker.pid,signal.SIGCONT)
    try:worker.wait(timeout=3)
    except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
if __name__=='__main__':supervise()
