"""Anytime comparison at fixed active time and duty-adjusted elapsed budgets.

The measured function returns a monotonically improving incumbent (the
already-evaluated source counts as the fallback). Each completed prefix
includes the search over the catalogue, GPU feasibility, uniform refocus
coordinate convention, dense readout of eight candidates and host selection.
An unfinished checkpoint cannot affect the result. The CPU file audit is
performed afterwards. It cannot be used to switch candidates.
"""
from r3_latency import *
from duty import _target
from r3_dense import parallel_check
import inspect

LIMITS=[6,10,16,24,32,48]
STEPS=7
SEED=608491


def prefixes():
    # Replay exactly the existing GPU solver, retaining Lambda across steps.
    # Replace its pacing call with a GPU sync and a duty break AFTER readout.
    src=inspect.getsource(optimize)
    assert src.count('pace(cp)')==1 and src.count('   lam=cp.clip')==1
    src=src.replace('   pace(cp)','   pass').replace('  if verbose:', '   yield z.get()\n  if verbose:')
    ns=optimize.__globals__.copy()
    exec(src,ns)
    return ns['optimize']


def trial(bench,key,method,n,correct,read,baseline):
    meter=Meter()
    x,p,q=bench.get(key,method)
    slots=np.full(len(p),10,dtype=np.int32)
    it=correct(x,p,slots,[(2,.8,n)],eps=MARGIN)
    values=[]
    active=[];charged=[];history=[]
    best=baseline
    for k in range(n+1):
        if k:x=next(it)
        z,r,v=read(x,p,slots)
        ok=np.flatnonzero(v<=0.)
        j=ok[np.argmin(r[ok])]if len(ok)else -1
        if j>=0 and r[j]<best:best=r[j]
        values.append((z,r,v))
        history.append((int(j),float(best)))
        meter.checkpoint(cp)
        total=sum(meter.slices)
        active.append(total)
        charged.append((meter.t-meter.start)*1.e3)
    return np.stack([e[0]for e in values]),p,np.stack([e[1]for e in values]),np.stack([e[2]for e in values]),q,dict(
           active_ms=active,charged_ms=charged,choice=history)


def run(tag='r3deadline',n=13,steps=STEPS):
    data=json.loads(Path('runs/r3xfer6.json').read_text())
    keys=list(dict.fromkeys(q['source']for q in data['rows']))
    assert len(keys)==6
    baseline={key:json.loads(Path('models/'+key+'.report.json').read_text())['score'] for key in keys}
    rms0={k:20.*a**.5 for k,a in baseline.items()}
    bench=Matched();correct=prefixes()
    read=instrument(parallel_check,type('Free',(),dict(checkpoint=staticmethod(lambda cp:None))))
    for label in ARMS:trial(bench,keys[0],label,2,correct,read,rms0[keys[0]])
    rng=np.random.default_rng(SEED)
    jobs=[(key,label)for key in keys for label in ARMS]
    refs={};samples=[]
    for rep in range(n):
        for ix in rng.permutation(len(jobs)):
            key,label=jobs[ix]
            z,p,r,v,q,ts=trial(bench,key,label,steps,correct,read,rms0[key])
            if not rep:refs[key,label]=z,p,r,v,q,ts
            else:
                x,i,g,u,_,a=refs[key,label]
                assert np.array_equal(i,p) and np.array_equal(v<=0.,u<=0.)
                assert np.max(abs(x-z))<2.e-8 and np.max(abs(g-r))<1.e-8
                assert [t[0]for t in a['choice']]==[t[0]for t in ts['choice']]
            samples.append(dict(key=key,method=label,rep=rep,**ts))
        print(rep,'median ms',*[round(median(s['active_ms'][-1] for s in samples
                                    if s['method']==a and s['rep']==rep),3)for a in ARMS])
    rows=[];results=[]
    Z,I,R,V=[np.concatenate([refs[j][h] for j in jobs],axis=axis) for h,axis in enumerate([1,0,1,1])]
    S=np.full(len(I),10,dtype=np.int32)
    for j in jobs:
        z,p,r,v,q,ts=refs[j]
        rows.append(dict(source=j[0],method=j[1],labels=q['labels'],reverse=q.get('reverse',0),
               input_ids=[[names[t]for t in u]for u in p],positions=q['pick'],damping=float(q['damping'])))
    for k in range(steps+1):
        scheduled=COUNT*9*((k+1)*len(grid(5)[0])+11*k*len(grid(2)[0]))
        summary=[]
        for j,row in enumerate(rows):
            sl=np.arange(COUNT*j,COUNT*(j+1));ok=sl[V[k,sl]<=0.]
            if not len(ok):
                summary.append(dict(eligible_native=0,final_labels=scheduled,index=None));continue
            m=ok[np.argmin(R[k,ok])]
            assert refs[jobs[j]][5]['choice'][k][0]==int(m%COUNT)
            summary.append(dict(eligible_native=len(ok),final_labels=scheduled,index=int(m),slot=int(m%COUNT+1),
                gpu_rms=float(R[k,m]),pair=[names[h]for h in I[m]]))
        results.append(dict(steps=k,stats=summary))
    np.savez_compressed('models/'+tag+'.npz',start=Z[0],i=I,s=S,z=Z,v=V,rms=R,probes=np.arange(steps+1))
    doc=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),repetitions=n,
          duty=_target,seed=SEED,anchors=keys,baseline=baseline,active_limits=LIMITS,
          charged_limits=[6*k for k in LIMITS],samples=samples,count=COUNT,efl=FIXED_F,
          rows=rows,per_run=results,solver_sha256=sha256(inspect.getsource(optimize).encode()).hexdigest())
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()

