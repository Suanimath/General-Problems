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
def supervise(memory_volume=None):
 tag=sys.argv[1];worker=None;paused=False;start=time.monotonic()
 # Ordinary jobs retain their original disk limits. The small scratch
 # runner writes only to a bounded tmpfs workspace and also checks the
 # free space on the volume holding its inputs. Never relax CPU/GPU guards.
 ephemeral=memory_volume is not None
 if ephemeral:
  if Path('/dev/shm') not in Path.cwd().resolve().parents or Path('.').stat().st_dev==Path(memory_volume).stat().st_dev:
   raise ValueError('separate memory filesystem required')
  if Path(os.environ['TMPDIR']).resolve()!=Path.cwd().resolve()/'tmp':raise ValueError('unsafe temporary path')
  import resource
  resource.setrlimit(resource.RLIMIT_FSIZE,(5*2**20,5*2**20))
 gpujob=os.getenv("DEVICE_RMS")=="gpu"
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
 def stop(*a): raise SystemExit('terminated')
 for s in [signal.SIGINT,signal.SIGTERM,signal.SIGHUP]:signal.signal(s,stop)
 with Path('runs/'+tag+'.csv').open('a') as log:
  print('seconds,cpu_C,cpu_pct,ram_GiB,gpu_C,gpu_W,gpu_free_MiB,gpu_pct,paused,free_MiB'+(',tmpfs_MiB'if ephemeral else ''),file=log)
  try:
   while worker is None or worker.poll() is None:
    time.sleep(.45)
    now=time.monotonic();t=max(float(f.read_text())*.001 for f in sensors)
    mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/1048576
    tg,pw,fg,util=gpu();hist.append(util);avg=sum(hist)/len(hist)
    c1=cpu();pc=100*(1-(c1[1]-c0[1])/max(1,c1[0]-c0[0]));c0=c1
    disk=shutil.disk_usage(memory_volume if ephemeral else ".").free/2**20
    low=low+1 if mem<3 else 0
    hard=now-start>float(os.getenv('RMS_TIMEOUT','3600')) or mem<1.5 or low>=6 or (gpujob and (tg>=76 or fg<3072)) or disk<2048 or (Path(os.getenv("RMS_SAFE_DIR","."))/"STOP").exists() or Path('STOP').exists() or Path('../STOP').exists()
    hold=disk<2816 or t>=80 or pc>68 or mem<6.25 or (gpujob and (tg>=68 or pw>155 or fg<6144 or avg>78))
    ready=disk>=2816 and t<=71 and pc<54 and mem>=7.5 and (not gpujob or (tg<=60 and pw<128 and fg>=8192 and avg<=55 and (worker or util<35)))
    if ephemeral:
     tmp=shutil.disk_usage('.').free/2**20
     hard=hard or tmp<1152 or mem<5 or disk<2304
     hold=disk<2432 or tmp<1344 or t>=78 or pc>57 or mem<9 or (gpujob and (tg>=65 or pw>140 or fg<8192 or avg>73))
     ready=disk>=2560 and tmp>=1536 and t<=70 and pc<46 and mem>=10 and (not gpujob or (tg<=60 and pw<120 and fg>=10240 and avg<=50 and (worker or util<35)))
    if not paused or idx%12==0 or (hold and not paused) or hard:
     print(f'{now-start:.2f},{t:.1f},{pc:.1f},{mem:.2f},{tg},{pw:.2f},{fg:.0f},{util},{int(paused)},{disk:.0f}'+(f',{tmp:.0f}'if ephemeral else ''),file=log,flush=True)
    idx+=1
    if hard:raise SystemExit('resource or time guard')
    if worker is not None and worker.poll() is not None:break
    if hold:
     if worker and not paused:os.killpg(worker.pid,signal.SIGSTOP);paused=True
    elif ready:
     if worker is None:worker=subprocess.Popen([sys.executable,'-u',*sys.argv[2:]],start_new_session=True)
     elif paused:os.killpg(worker.pid,signal.SIGCONT);paused=False
   sys.exit(worker.returncode)
  finally:
   if worker and worker.poll() is None:
    os.killpg(worker.pid,signal.SIGTERM);os.killpg(worker.pid,signal.SIGCONT)
    try:worker.wait(timeout=3)
    except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
if __name__=='__main__':supervise()
