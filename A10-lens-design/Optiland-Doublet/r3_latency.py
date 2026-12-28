"""Paired warm latency measurements, including the same dense optical readout.
The originally verified designs must be recovered, including the selected rank.
Hard pauses from the guard remain in elapsed time. Only the explicit duty-cycle
sleeps are separately timed. No ranking, trial count or result depends on a timer.
"""
from r3_parallel import *
from types import FunctionType
from duty import _target
from statistics import median
from hashlib import sha256

ARMS=['finite','tangent','order4']
BUDGETS=[0,1,4]


class Meter:
    def __init__(self):
        cp.cuda.Stream.null.synchronize()
        self.start=self.t=time.perf_counter()
        self.idle=0.
        self.slices=[]
    def checkpoint(self,cp):
        cp.cuda.Stream.null.synchronize()
        now=time.perf_counter()
        dt=now-self.t
        self.slices.append((dt*1.e3))
        time.sleep(min(dt,.4)*(1./_target-1.))
        self.t=time.perf_counter()
        self.idle+=self.t-now
    def done(self):
        cp.cuda.Stream.null.synchronize()
        now=time.perf_counter()
        dt=now-self.t
        self.slices.append(dt*1.e3)
        elapsed=(now-self.start)*1.e3
        time.sleep(min(dt,.4)*(1./_target-1.))
        alltime=(time.perf_counter()-self.start)*1.e3
        assert abs(sum(self.slices)+1.e3*self.idle-elapsed)<2.e-5
        return dict(active_ms=sum(self.slices),wall_ms=elapsed,including_final_cooling_ms=alltime,parts=self.slices)


def instrument(fn,timer):
    return FunctionType(fn.__code__,dict(fn.__globals__,pace=timer.checkpoint),fn.__name__,fn.__defaults__)


def single(bench,key,label,k,score_fn=final_check):
    meter=Meter()
    corrector=instrument(optimize,meter)
    readout=instrument(score_fn,meter)
    x,p,m=bench.get(key,label)
    slots=np.full(len(p),10,dtype=np.int32)
    if k:x=corrector(x,p,slots,[(2,.8,k)],eps=MARGIN)
    z,r,v=readout(x,p,slots)
    ok=np.flatnonzero(v<=0.)
    j=ok[np.argmin(r[ok])]
    times=meter.done()
    return times,z,p,r,v,j


def run(tag='r3xfer6',n=5,fast=False):
    if fast: from r3_dense import parallel_check
    score_fn=parallel_check if fast else final_check
    index=Path('runs/'+tag+'_official.json')
    trials=json.loads(index.read_text())
    anchors=list(dict.fromkeys(e['anchor'] for e in trials))
    config={(e['anchor'],e['method'],e['steps']):e for e in trials}
    truth=np.load('models/'+tag+'.npz')
    I=truth['i'];Z=truth['z'];R=truth['rms']
    probes=truth['probes'].tolist()
    bench=Matched()
    for label in ARMS:single(bench,anchors[0],label,4,score_fn)
    jobs=[(key,arm,k) for key in anchors for arm in ARMS for k in BUDGETS]
    rng=np.random.default_rng(91264);out=[]
    for i in range(n):
        for a in rng.permutation(len(jobs)):
            key,label,nk=jobs[a]
            sample,z,p,r,v,j=single(bench,key,label,nk,score_fn)
            t=config[key,label,nk]
            assert t['ok'] and t['slot']==int(j)+1
            iy=probes.index(nk)
            sl=slice(t['index']-j,t['index']-j+COUNT)
            assert np.array_equal(p,I[sl]) and np.max(abs(z-Z[iy,sl]))<2.e-8
            assert abs(t['gpu_rms']-r[j])<1.e-8
            out.append(dict(rep=i,key=key,method=label,steps=nk,score=t['score'],index=int(j),**sample))
        print(i,'median active ms',*[round(median(q['active_ms']for q in out if q['rep']==i and
               q['method']==arm and q['steps']==k),3)for arm in ARMS for k in BUDGETS])
    summary=[]
    for a in ARMS:
        for k in BUDGETS:
            group=[q for q in out if q['method']==a and q['steps']==k]
            score=[float(config[key,a,k]['score']) for key in anchors]
            ref=[min(float(config[key,l,24]['score'])for l in ARMS)for key in anchors]
            gap=np.array(score)/ref-1.
            extract=lambda key:np.quantile([r[key]for r in group],[.1,.5,.9]).tolist()
            summary.append(dict(method=a,steps=k,n=len(group),active_ms=extract('active_ms'),
                           wall_ms=extract('wall_ms'),charged_ms=extract('including_final_cooling_ms'),
                           losses=score,rel_gap=gap.tolist(),near=int(sum(gap<2.e-5)),
                           below_430065=int(sum(s<.00430065 for s in score))))
    res=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),repetitions=n,
          dense_readout=fast,duty=_target,seed=91264,anchors=anchors,quantiles=[.1,.5,.9],summary=summary,samples=out,
          source_sha256=sha256(index.read_bytes()).hexdigest())
    Path('runs/'+tag+('_fast' if fast else '')+'_latency.json').write_text(json.dumps(res,indent=2)+'\n')


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['dense']:run(n=9,fast=True)
    else:run()
