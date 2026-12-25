import json,os,subprocess,time,psutil
from pathlib import Path

def sample():
    fields='temperature.gpu,power.draw,utilization.gpu,memory.used,memory.free,clocks_event_reasons.hw_thermal_slowdown'
    s=subprocess.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True).splitlines()[0]
    t,w,u,m,f,hot=s.split(', ')
    return dict(temp=int(t),watts=float(w),gpu_pct=int(u),vram_MiB=int(m),free_MiB=int(f),
                thermal=hot,cpu_pct=psutil.cpu_percent(),rss_MiB=psutil.Process().memory_info().rss/2**20,
                ram_free_GiB=psutil.virtual_memory().available/2**30)

def check(folder,step,total,elapsed,gpu=False):
    d=sample()
    d.update(step=step,elapsed=elapsed,eta=elapsed*(total-step)/step if step else None)
    with (folder/'resources.jsonl').open('a') as f:
        print(json.dumps(d),file=f)
    if gpu:
        pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
        if any(int(p)!=os.getpid() for p in pids.split()) or d['temp']>=80 or d['watts']>195 or d['free_MiB']<4096 or d['thermal']=='Active':
            raise SystemExit('GPU busy or resource threshold')
    if d['ram_free_GiB']<5 or (folder/'STOP').exists():
        raise SystemExit('paused')
