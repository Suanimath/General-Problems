"""Shared CPU-only resource guard, JSON and reproducible record helpers."""
import json,os,time,psutil,platform,sys,subprocess
from pathlib import Path
import numpy as np,scipy
BASE=Path(__file__).resolve().parent
def encode(v):
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,np.generic): return v.item()
    raise TypeError(type(v))
def save(p,obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,default=encode,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(p)
def read(p): return json.loads(Path(p).read_text())
def cpu_temp():
    ts=psutil.sensors_temperatures().get('coretemp',[])
    return max((t.current for t in ts),default=None)
class Guard:
    def __init__(self,folder):
        self.folder=Path(folder)
        self.folder.mkdir(exist_ok=True,parents=True)
        self.start=time.perf_counter()
        self.last=-1e6
        self.proc=psutil.Process()
        self.proc.cpu_percent()
        self.hot=0
        self.metadata=dict(python=sys.version.split()[0],platform=platform.machine(),numpy=np.__version__,
                           scipy=scipy.__version__,cpu_only=True)
        self.tick(0,1)
    def tick(self,i,total,force=False):
        t=time.perf_counter()-self.start
        if t-self.last<3 and not force and i<total: return
        temp=cpu_temp()
        self.hot=self.hot+1 if temp is not None and temp>=82 else 0
        free=psutil.virtual_memory().available/2**30
        disk=psutil.disk_usage(self.folder).free/2**30
        row=dict(elapsed_s=t,complete=i,total=total,eta_s=(total-i)*t/i if i else None,
                 rss_MiB=self.proc.memory_info().rss/2**20,cpu_percent=self.proc.cpu_percent(),
                 cpu_C=temp,ram_free_GiB=free,disk_free_GiB=disk)
        with (self.folder/'cpu.jsonl').open('a') as f: print(json.dumps(row),file=f)
        self.last=t
        if self.hot>=2 or (temp is not None and temp>=90) or free<4 or disk<5 or (BASE/'STOP').exists():
            raise SystemExit('paused: CPU, memory, disk or STOP')
