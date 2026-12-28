"""Search every pair physically before any rank-based elimination.

A seed is transferred at the d line, optionally replaced by an algebraic
on-axis inversion. Each identity remains in the pool through all iterations,
including the dense check. No exposure to a record identity during search.
"""
from r3_sweep import *
from r3_dense import evaluate as full
from r3_rearfit import opt
from base import names
import time


SCHEDULE=(
    (18,(3,3),.75,.45,2.2),
    (19,(5,4),2.,.035,2.2),
    (13,(5,4),9.,.002,1.3))
FAST=((14,(3,3),.75,.45,2.2),(11,(5,4),5.,.03,2.2))
BATCH=8192


def launch(key,P,choice=0):
    z,g=transfer_d(key,P)
    Z=cp.asarray(z);Q=cp.asarray(g);flags=cp.zeros(len(P),dtype=cp.int32)
    if choice==1:
        from r3_incidence import run_part,package
        v,c,_=run_part(P,package(key)[0],2)
        flags=cp.where(c[:,1,1]>0,2,cp.where(c[:,0,1]>0,1,0)).astype(cp.int32)
        Z=cp.where(flags[:,None]>0,v[cp.arange(len(P)),cp.maximum(0,flags-1),7:16],Z)
        Z[:,8]=.999997
    return Z,Q,flags


def full_gpu(x,p):
    # Compute the common best physical refocus on the dense grid. Re-run
    # all zero-weight chief/rim checks after the change, including BFD.
    pace(cp)
    y=full(x,p)
    a,b,c=y[:,17:].T;D=np.where((a<.1)&(c>1.e-10),np.clip(-b/np.maximum(c,1.e-10),-3.,3.),0.)
    # At the last stage active BFD constraints require a feasible focus.
    z=x.get() if isinstance(x,cp.ndarray)else x.copy()
    n,m=G[p,1].T;A=np.ones(len(p));r=np.zeros(len(p))
    for j,(a0,b0)in enumerate(((1.,n),(n,1.),(1.,m))):
        r-=.01*z[:,j]*(b0-a0)*A
        A+=10.*z[:,j+3]*r/b0
    margin=A*(100.+z[:,8])+.1*z[:,6]-60.000005
    use=np.maximum(D,np.minimum(.5,-margin))
    z[:,6]+=10.*np.where(margin>-.50,use,D)
    pace(cp)
    y2=full(z,p)
    keep=(y2[:,17]<.1)&(y2[:,19]>1.e-10)&np.isfinite(y2).all(axis=1)
    value=y2[:,17]*(1.e6/3./400.)
    viol=y2[:,:17].max(1)
    assert np.all(np.isfinite(z))
    return z,np.where(keep,value,1.e20),np.where(keep,viol,1.),keep


def chunk(key,P,rule=0,schedule=SCHEDULE):
    start=time.monotonic()
    z,g,flags=launch(key,P,rule)
    assert z.flags.c_contiguous
    stages=[]
    for num,grid,w,lam,cap in schedule:
        h=steps(z,g,num,grid,w,lam,cap)
        row=h[:,[9,46,47,48,51]].get()
        assert np.all(np.isfinite(row)) and np.all(row[:,4]<=num)
        stages.append(row)
    native=z.get()
    z,a,b,c=full_gpu(z,P)
    return dict(z=z,slot=np.full(len(P),10,dtype=np.int8),shift=native[:,6],score=a,violation=b,valid=c,
          tracking=np.stack(stages,axis=1),lift=flags.get()),time.monotonic()-start


def checks(A):
    s=A['score'];v=A['violation'];c=A['valid']
    good=(v<=0.)&c
    live=good&(s<=.00430065)
    blocked=c&(v>0.)&(s<=.00430065)
    return dict(n=len(s),traced=int(c.sum()),feasible=int(good.sum()),near=int(live.sum()),
             infeasible_low=int(blocked.sum()),best=float(s[good].min())if good.any()else None,
             unconstrained=float(s[c].min())if c.any()else None,
             fractions=[int((good&(s<t)).sum())for t in (.0045,.005,.006,.008,.01)],
             accepted=A['tracking'][:,:,-1].sum(0).astype(int).tolist(),
             rule_histogram=np.bincount(A['lift'],minlength=3).tolist())


def stream(tag,key,rule=0,stride=64,first=0,end=1,method=0,batch=BATCH):
    schedule=[SCHEDULE,FAST][method]
    t=time.monotonic()
    P=pairs(base_order(key))
    pairhash=digest(P)
    phash=sha256(source().encode()).hexdigest()
    assert 0<=first<end<=stride and rule in [0,1]
    for j in range(first,end):
        idx=np.arange(j,len(P),stride,dtype=np.int32)
        stem='runs/'+tag+'_%03d'%j
        doc=dict(tag=tag,key=key,pairs=pairhash,rule=rule,stride=stride,offset=j,kernel=phash,
                 schedule=schedule,batch=batch,efl=100.999997,count=len(P),
                 device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                 grid_evaluations=sum(n+1 for n,*a in schedule),
                 weighted_rays=sum(9*(n+1)*a[0]*a[1]for n,a,*r in schedule),
                 terminal_ray_slots=2*9*515)
        if Path(stem+'.json').exists():
            prev=read(stem+'.json')
            assert all(prev[k]==v for k,v in json.loads(json.dumps(doc)).items())
            assert prev['hash']==sha256(Path(stem+'.npz').read_bytes()).hexdigest()
            print(tag,j,'reuse');continue
        pieces=[];durations=[]
        for k in range(0,len(idx),batch):
            rows,elapsed=chunk(key,P[idx[k:k+batch]],rule,schedule)
            pieces.append(rows);durations.append(elapsed)
        A={k:np.concatenate([p[k]for p in pieces])for k in pieces[0]}
        A.update(index=idx,pair=P[idx])
        title=checks(A)
        np.savez_compressed(stem+'.npz',**A)
        doc.update(**title,hash=sha256(Path(stem+'.npz').read_bytes()).hexdigest(),duration=durations)
        Path(stem+'.json').write_text(json.dumps(doc,indent=2)+'\n')
        print(tag,j,title['n'],title['traced'],title['feasible'],title['near'],title['infeasible_low'],
                 title['best'],title['unconstrained'],title['fractions'],round(sum(durations),2),round(time.monotonic()-t,2))


def pool(tag,start,end,take=4096):
    arrays=[];tally=[]
    for j in range(start,end):
        stem='runs/'+tag+'_%03d'%j
        doc=read(stem+'.json')
        path=Path(stem+'.npz')
        assert doc['hash']==sha256(path.read_bytes()).hexdigest()
        if j==start:
            key=doc['key'];P=pairs(base_order(key));stride=doc['stride']
        assert key==doc['key']and stride==doc['stride']and doc['pairs']==digest(P)
        assert doc['kernel']==sha256(source().encode()).hexdigest()
        with np.load(path)as a:
            q={k:a[k] for k in a.files}
        assert np.array_equal(q['index'],np.arange(j,len(P),stride))
        assert np.array_equal(q['pair'],P[q['index']])
        chk=checks(q);assert all(doc[k]==v for k,v in chk.items())
        tally.append(chk)
        good=q['valid']
        cost=q['score']+np.maximum(q['violation'],0.)**2*1.e4
        pos=np.flatnonzero(good)
        keep=pos[np.argsort(cost[pos])[:take]]
        arrays.append((q['z'][keep],q['pair'][keep],cost[keep],q['index'][keep]))
    z,i,s,idx=[np.concatenate(u)for u in zip(*arrays)]
    rank=np.argsort(s,kind='stable')[:take]
    assert len(np.unique(idx[rank]))==len(rank)
    return [a[rank] for a in (z,i,s,idx)],tally


def polish(tag,out,start,end,take=4096):
    (z,p,r,idx),tally=pool(tag,start,end,take)
    assert len(p)>=8
    s=np.full(len(p),10,np.int32)
    stages=[(8,.75,12),(2,4.,16),(3,20.,15),(4,500.,10),(5,4000.,6)]
    # Keep the input snapshot as well, including any low-score infeasible
    # designs whose exact geometric feasibility still needs examination.
    raw=dict(z0=z,i0=p,c0=r,id0=idx)
    history=[]
    for j,(window,batch,budget)in enumerate([(stages[:2],768,256),(stages[2:4],160,48),(stages[4:],32,16)]):
        result=[]
        for k in range(0,len(z),batch):
            sl=slice(k,k+batch)
            result.append(opt(z[sl],p[sl],s[sl],list(range(7)),window,eps=3.e-6))
        y,u,v=[np.concatenate(q)for q in zip(*result)]
        assert np.max(abs(y[:,8]-.999997))<2.e-10
        good=v<=0.
        merit=u+np.maximum(v,0.)*(3.e3,1.e5,2.e7)[j]
        keep=np.argsort(merit,kind='stable')[:budget]
        best=int(keep[0])
        print(out,j,len(z),int(good.sum()),(u[best]/20.)**2,v[best],[names[w]for w in p[best]])
        for k,q in dict(z=y,i=p,rms=u,v=v,id=idx).items():raw[k+str(j+1)]=q
        history.append(dict(checked=len(z),passed=int(good.sum()),cost=window,best=float((u[best]/20.)**2)))
        z,p,s,idx=[q[keep]for q in (y,p,s,idx)]
    raw.update(z=z,i=p,s=s,id=idx)
    path=Path('runs/'+out+'.npz')
    np.savez_compressed(path,**raw)
    doc=dict(tag=tag,out=out,start=start,end=end,take=take,tallies=tally,history=history,
               hash=sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='polish':polish(*sys.argv[2:4],*map(int,sys.argv[4:]))
    else:stream(*sys.argv[1:3],*map(int,sys.argv[3:]))

