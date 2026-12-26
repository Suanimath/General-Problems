"""Recover observation of the same live LDG process if only its supervisor exits.

Only a stopped, orphaned leader of this particular guarded command is eligible.
No spawning, optical calls, process replacement or replay. The entire missing
telemetry interval is conservatively excluded from the challenger's time cap.
"""
from gpu_guard import *
from gpu_runtime import digest
from base_dg import read
from gpu_ldg import hashfile
from argparse import ArgumentParser
import select

def same_process(pid,p,root):
    cmd=p.cmdline()
    require(p.uids().real==os.getuid() and p.ppid()==1 and os.getpgid(pid)==pid and
        Path(p.cwd()).resolve()==ROOT and Path(cmd[0]).resolve()==Path(sys.executable).resolve() and
        cmd[1:3]==['-u','gpu_ldg.py'] and Path(cmd[3]).resolve()==root and p.status()==psutil.STATUS_STOPPED,
        'need our stopped and orphaned LDG process, on the original work directory')
    require(p.environ().get('DG_GUARDED')=='1' and p.environ().get('GG')==os.environ.get('GG'),'original guard')
    saved=read(root/'launch.json')
    require(all(digest(ROOT/name)==sha for name,sha in saved['driver'].items()),'training sources')
    require(saved['affinity']==p.cpu_affinity()==sorted(os.sched_getaffinity(0)),'affinity')
    rc=read(root/'gpu.json')
    hw=read(root/'hardware.json')
    require(saved['dispatch']=='cohort' and rc['pid']==pid and pid in processes(nvinit())
        and all(rc[k]==hw[k]==saved['device'][k]==v for k,v in device_info().items()),'original device')
    return hashfile(saved)

def isolated_check(p,dest):
    """Same in-memory job. Only its small pre-opened console may be off the data drive."""
    env=p.environ()
    device=dest.stat().st_dev
    require(device!=ROOT.stat().st_dev and env['PYTHONDONTWRITEBYTECODE']=='1','separate writable drive')
    require(all(Path(env[k]).resolve(strict=True).stat().st_dev==device for k in
            ('JAX_COMPILATION_CACHE_DIR','CUPY_CACHE_DIR')),'cache placement')
    console=(Path(env['GG'])/(dest.name+'.log')).resolve(strict=True)
    extras=[f for f in p.open_files() if f.mode!='r' and os.stat('/proc/%s/fd/%s'%(p.pid,f.fd)).st_dev!=device]
    require(sorted(f.fd for f in extras)==[1,2] and all(Path(f.path)==console for f in extras),'open writers')
    require(console.stat().st_size<2**20,'console budget')
    return console

def one(base,pid,isolated=False):
    dest=base.resolve()
    require(dest.is_dir() and not (dest/'usage.json').exists()and not (dest/'finished.json').exists(),'live job')
    token=(Path(os.environ['GG'])/'dg_gpu.lock').open('a')
    fcntl.flock(token,fcntl.LOCK_EX|fcntl.LOCK_NB)
    h=nvinit()
    p=psutil.Process(pid)
    fd=os.pidfd_open(pid)
    poll=select.poll()
    poll.register(fd,select.POLLIN)
    ident=same_process(pid,p,dest)
    if isolated:
        console=isolated_check(p,dest)
        require(psutil.disk_usage(ROOT).free>=3.25*2**30 and psutil.disk_usage(dest).free>=7*2**30,
                'startup on separate drive')
    def send(sig):signal.pidfd_send_signal(fd,sig)
    def abort(sig,frame):raise KeyboardInterrupt()
    for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):signal.signal(sig,abort)
    tl=dest/'telemetry.jsonl'
    data=[json.loads(z)for z in tl.read_text().splitlines()]
    record=dest/'supervision.json'
    if record.exists():log=read(record)
    else:
        origin=time.monotonic()-(time.time()-data[0]['utc']+data[0]['elapsed'])
        # Round outward by one neighbouring sample on each side for the
        # early thermal stops whose supervisor timings were not recovered.
        early=[]
        for k,row in enumerate(data):
            if row['cooling']:
                a=origin+data[max(0,k-1)]['elapsed']-.1
                b=origin+data[min(k+1,len(data)-1)]['elapsed']+.1
                if early and a<=early[-1][1]:early[-1][1]=b
                else:early.append([a,b])
        log=dict(origin=origin,pid=pid,created=p.create_time(),id=ident,gaps=[],early_cooling_bounds=early,
                 previous_samples=len(data),previous_sha=digest(tl),exclusions=early.copy())
    require(log['pid']==pid and log['created']==p.create_time() and log['id']==ident,'process identity')
    t0=log['origin']
    now=time.monotonic()
    require(t0+data[-1]['elapsed']<=now and abs(p.create_time()-data[0]['utc'])<10.,'clock identity')
    # If a recheck failed before a continuation, include that entire interval
    # on the next recheck instead of giving the challenger idle time.
    index=len(data)
    if 'pending' in log:index=log['pending']['after']
    start=t0+data[index-1]['elapsed']-.2
    reattach=dict(after=index,last=data[index-1]['utc'],recheck=time.time(),at=now,observer=digest(__file__),
                  isolated=isolated,initial_sample=len(data))
    log['pending']=reattach
    cooling=now
    intervals=log['exclusions']
    hot=high=0;reason=None
    peak=max(x['rss_MiB'] for x in data)
    last_cpu=sum(p.cpu_times()[:4])
    print('verified same live worker, seconds after last observation',round(now-start,2),flush=True)
    try:
        with tl.open('a') as stream:
            while not poll.poll(0):
                row=snapshot(h,pid,t0,dest)
                row.update(cooling=cooling is not None,reattached=True)
                if isolated:
                    row.update(isolated=True,console_bytes=console.stat().st_size)
                    if row['console_bytes']>=2**20:reason='console write budget'
                if row['own_MiB']==0 and poll.poll(0):break
                try:last_cpu=max(last_cpu,sum(p.cpu_times()[:4]))
                except psutil.NoSuchProcess:pass
                peak=max(peak,row['rss_MiB'])
                print(json.dumps(row),file=stream,flush=True)
                t=row['CPU_C']or 0.;pin=row['pinned_C']or t
                hot=hot+1 if t>=85 or pin>=82 or row['gpu_W']>195 else 0
                high=high+1 if row['other'] and (row['own_sm_pct'] or 0)>60 and row['gpu_busy']>96 else 0
                if row['gpu_C']>=80 or row['thermal']:reason='GPU temperature'
                if row['free_MiB']<4096 or row['ram_GiB']<4:reason='memory'
                if row['data_disk_GiB']<(6 if isolated else 5) or row['disk_GiB']<(2.5 if isolated else 5):reason='disk'
                if high>=10:reason='sustained shared high GPU load'
                if any((d/'STOP').exists()for d in (dest,ROOT,ROOT.parent,ROOT.parent/'cooke')):reason='STOP'
                if cooling is not None and time.monotonic()-cooling>900:reason='cooling timeout'
                if reason:
                    send(signal.SIGSTOP)
                    print('worker paused',reason,flush=True)
                    save(dest/'observer_stop.json',dict(utc=time.time(),reason=reason))
                    raise SystemExit(reason)
                if cooling is not None:
                    if t<=80 and pin<=76 and row['gpu_W']<185 and row['gpu_C']<76 and row['ram_GiB']>5:
                        end=time.monotonic()+.2
                        intervals.append([start,end])
                        if 'resumed_at' not in reattach:
                            reattach.update(resumed_at=time.time(),deducted=[start,end])
                            log['gaps'].append(log.pop('pending'))
                        save(record,log)
                        send(signal.SIGCONT)
                        print('continued, deducted',round(end-start,2),flush=True)
                        cooling=None;hot=0
                elif t>=90 or hot>=2:
                    start=cooling=time.monotonic()
                    send(signal.SIGSTOP)
                if poll.poll(2000):break
    finally:
        if not poll.poll(0):
            try:send(signal.SIGSTOP)
            except ProcessLookupError:pass
            save(record,log)
    finished=dest/'finished.json'
    ok=finished.exists()and read(finished)==dict(id=ident,complete=True)and read(dest/'gpu.json')['pid']==pid
    save(dest/'usage.json',dict(cooling_periods=intervals,cooling_s=sum(b-a for a,b in intervals),
        reconstructed=True,method='pidfd exit plus worker completion file, no exit code; last sampled CPU with children',
        cpu_kind='sampled',exclusion_kind='conservative_including_observation_gap',supervision_sha=digest(record),
        start_monotonic=t0,status='completed_by_worker' if ok else 'incomplete',reason=None if ok else 'missing completion file',
        elapsed=time.monotonic()-t0,cpu=last_cpu,maxrss_MiB=peak,pid=pid))
    require(ok,'process exited without the expected completion receipt')
    print('worker receipt complete, counters pending full verification')

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('pid',type=int)
    parser.add_argument('--isolated',action='store_true',help='verify that the experiment writes to a separate drive')
    a=parser.parse_args()
    one(a.folder,a.pid,a.isolated)

