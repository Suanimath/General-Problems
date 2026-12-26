"""Foreground supervisor for unmodified LDG-EA. Usage: python exec_ldg.py ROOT COMMAND ..."""
from base_dg import *
import sys,signal,subprocess,psutil,json
from common import cpu_temp
def supervise(folder,cmd):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    guard=Guard(folder)
    t=perf_counter();paused=False;maximum=0.
    with (folder/'telemetry.jsonl').open('a') as log:
        p=subprocess.Popen(cmd,start_new_session=True)
        try:
            reason=None;hot=0
            while p.poll() is None:
                temp=cpu_temp() or 0.;hot=(hot+1 if temp>=82 else 0)
                free=psutil.virtual_memory().available/2**30
                disk=psutil.disk_usage(folder).free/2**30
                rss=0.;user=0.
                try:tree=[psutil.Process(p.pid),*psutil.Process(p.pid).children(recursive=True)]
                except psutil.Error:tree=[]
                for c in tree:
                    try:
                        rss+=c.memory_info().rss/2**20
                        q=c.cpu_times();user+=q.user+q.system+q.children_user+q.children_system
                    except psutil.Error:pass
                maximum=max(maximum,rss)
                if any((k/'STOP').exists() for k in (folder,ROOT,ROOT.parent/'cooke')):reason='STOP'
                if not paused and (hot>=2 or temp>=90. or free<4. or disk<5. or reason):
                    os.killpg(p.pid,signal.SIGSTOP);paused=True
                elif paused and temp<=76. and free>5. and disk>6. and not reason:
                    os.killpg(p.pid,signal.SIGCONT);paused=False;hot=0
                print(json.dumps(dict(elapsed=perf_counter()-t,temperature=temp,load=os.getloadavg(),free_GiB=free,
                         disk_GiB=disk,rss_MiB=rss,cpu=user,nproc=len(tree),paused=paused,stop=reason)),
                      file=log,flush=True)
                if reason:raise KeyboardInterrupt(reason)
                try:p.wait(timeout=2.)
                except subprocess.TimeoutExpired:pass
        finally:
            if p.poll() is None:
                try:
                    os.killpg(p.pid,signal.SIGTERM);os.killpg(p.pid,signal.SIGCONT);p.wait(timeout=8.)
                except (ProcessLookupError,subprocess.TimeoutExpired):
                    if p.poll() is None:os.killpg(p.pid,signal.SIGKILL)
            u=os.times()
            save(folder/'usage.json',dict(status=p.poll(),elapsed=perf_counter()-t,peak_sampled_mib=maximum,
                  cpu=u.children_user+u.children_system,reason=reason))
    return p.returncode
if __name__=='__main__':sys.exit(supervise(sys.argv[1],sys.argv[2:]))
