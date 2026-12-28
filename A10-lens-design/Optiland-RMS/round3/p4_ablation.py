"""Compare fixed and switching Schur predictions with matched ray budgets.
The paired replay uses exactly the same catalogue IDs, grids, maximum steps
and stopping policy. Every ray pass and early termination is counted.
"""
import os
os.environ['SLOT']='11'
from p4_pool import *
from q4_tune import CPU,chain,unpack_fixed,pack,coord,measure,lens
import json
from contextlib import redirect_stdout
from io import StringIO
S=np.array(S,float)
def rank(p,bank,arm,width):
    a,I=bank['a'],bank['I']
    rank=a[:,arm]
    ids=np.flatnonzero(np.isfinite(rank))
    slots=np.sum((I!=p['I'])*(2**np.arange(6)),axis=1)
    idx=[]
    for k in sorted(set(slots)):
        u=ids[slots[ids]==k]
        order=u[np.argsort(rank[u],kind='stable')]
        bits=a[order,6].astype(np.int32)
        top=list(order[:width])
        for j in (1,2,4):
            top.extend(order[(bits&j)>0][:max(1,width//3)])
        ## Deduplicate and fill to fixed quota.
        size=width+3*max(1,width//3)
        ix=list(dict.fromkeys([*top,*order[:size]]))[:size]
        assert len(ix)==size
        idx.extend(ix)
    return np.array(idx)

class Counter:
    def __init__(self,d,k):
        self.fun=CPU(d,k)
        self.full=0;self.value=0;self.failed=0
    def __call__(self,x,r,it):
        self.full+=int(r>1);self.value+=int(r==1)
        res=self.fun(x,r,it)
        self.failed+=int(res is None)
        return res
    def counts(self):return (self.full,self.value,self.failed,self.fun.N)

def build(d,method='paired'):
    path=[(4,1.8,28),(7,13.,32),(13,85.,26)]
    if method=='long':path=[(4,1.8,50),(7,12.,55),(13,100.,46),(14,480.,24)]
    if method=='early':path=[(4,1.6,21),(7,8.,22)]
    return [(Counter(d,k),w,n)for k,w,n in path]
def start(p,ids,dz,norm=1.15,power=False):
    z=np.asarray(p['cfg']['z'])
    d=np.zeros_like(z)
    d[1:23]=dz[:22]*S[:22];d[24]=dz[22]*S[22]
    h0=G[p['I']];h1=G[ids]
    step=max(abs(dz))
    if step<=norm and not power:
        v=pack(z+d,h1)
    else:
        # Finite retraction preserving the derivative of surface power
        # and reduced thickness in all glass spaces; clip a remote step.
        r0=h0[:,1];dr=h1[:,1]-r0
        d[:12]+=z[:12]*np.repeat(dr/(r0-1.),2)
        d[12:23:2]-=z[12:23:2]*dr/r0
        v=pack(z+d*min(1.,norm/max(1.e-10,step)),h0)
        v[25:]=coord(h1).ravel()
    return np.ascontiguousarray(v,float)

def replay(source,out,width='9',mode='paired'):
    bank=dict(np.load('models/'+source+'.npz'))
    p=get(str(bank['source']))
    d=p['cfg'];rec=bank['I'];a=bank['a']
    want=np.stack([rank(p,bank,k,int(width)) for k in (0,1)])
    valid=np.isfinite(a[:,1])
    pool=np.unique(want[:,valid[want].all(0)]).tolist()
    pool=np.union1d(want[0],want[1])
    invalid=pool[~valid[pool]];pool=pool[valid[pool]]
    # Ranking comparison uses both original quotas even if some fixed
    # predictions cannot be paired. The latter receive no switch trial.
    jobs=[(j,b) for j in pool for b in (0,1)]+[(j,0)for j in invalid]
    stages=build(d,mode)
    nrows=len(stages)
    X=np.empty((len(jobs),43))
    logs=np.full((len(jobs),nrows),np.inf)
    counters=np.zeros((len(jobs),nrows,4),int)
    v=diff(p,rec)
    t0=time.monotonic();best=[1.,1.]
    print('per policy',want.shape[1],'paired',len(pool),'fixed alone',len(invalid),'total',len(jobs),flush=True)
    for j,(idx,arm) in enumerate(jobs):
        dz=bank['dz'][idx] if arm else bank['Z']@v[idx]
        base=start(p,rec[idx],dz)
        before=np.array([m.counts()for m,_,_ in stages])
        try:
            x,c=chain(base,stages)
        except (ArithmeticError,ValueError,np.linalg.LinAlgError,RuntimeError):
            x=base;c=[1.e10]*nrows
        after=np.array([m.counts()for m,_,_ in stages])
        ctr=after-before;ctr[:,3]=after[:,3]
        counters[j]=ctr
        X[j]=x;logs[j]=c
        if c[-1]<best[arm]:
            best[arm]=c[-1]
            print('best',arm,idx,c[-1],desc(rec[idx]),flush=True)
        if (j+1)%200==0:print('row',j+1,'seconds',time.monotonic()-t0,flush=True)
    np.savez('models/'+out+'.npz',jobs=jobs,x=X,stages=logs,counts=counters,selection=want,source=source,paired=pool)
    report(source,out,p,bank,mode,nrows,time.monotonic()-t0)


def report(source,out,p,bank,mode,nrows,seconds):
    data=np.load('models/'+out+'.npz')
    i,arm=data['jobs'].T;scores=data['stages'][:,-1];chosen=data['selection'];both=data['paired']
    job=(i[None,:]==np.arange(0,1)[:,None])
    rows=[];brief=[]
    for b in (0,1):
        selected=(arm==b)&np.isin(i,chosen[b])
        ids=np.flatnonzero(selected)
        count=data['counts'][selected]
        pc=ids[np.argmin(scores[ids])]
        ranking=ids[np.argsort(scores[ids])]
        calls=count[:,:,:2].sum(0)
        cost=(count[:,:,:2]*count[:,:,3:4]*15).sum((0,1))
        item=dict(arm=b,trials=int(len(ids)),best_proxy=float(scores[pc]),index=int(i[pc]),materials=desc(bank['I'][i[pc]]),
            calls_per_grid=calls.tolist(),ray_nodes_by_type=cost.tolist(),nray_failure=int(count[:,:,2].sum()),
            below_018=int((scores[ids]<.18).sum()),below_017=int((scores[ids]<.17).sum()))
        print('rank',item,flush=True)
        rows.append(item)
        u=np.flatnonzero((arm==b)&np.isin(i,both))
        assert np.array_equal(i[u],both)
        brief.append(scores[u])
    w=np.stack(brief);tol=1.e-8
    ab=dict(source=source,mode=mode,paired_count=len(both),policy=rows,
         paired_fixed_better=int((w[0]+tol<w[1]).sum()),paired_switch_better=int((w[1]+tol<w[0]).sum()),
         paired_tie=int((abs(w[0]-w[1])<=tol).sum()),tol_um=tol,seconds=seconds,
         score='RMS proxy, micrometres. Includes negative-slack penalties. Lower is better. Exact scores require independent verification.',
         budget='Identical grid ladder and per-trial maximum iterations. Counts include attempted calls. Early exits vary.')
    save('runs/'+out+'.json',ab)
if __name__=='__main__':replay(*sys.argv[1:])

