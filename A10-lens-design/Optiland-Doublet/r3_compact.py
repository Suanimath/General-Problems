"""A small-budget two-arm experiment using a single GPU and FP64.
Contrast the old spectral Schur proposal against an analytic material Hessian
and just three orders of directional continuation for eight discrete pairs.
"""
from r3_metric import *
from r3_profbase import propose
from gpu import cp,grids,optimize,merit
from r3_implicit import FIXED_F
from base import NC

KEYS=['r2flint00','r2flint01','r2finite','r3split0','r3split1']
PROBES=[0,1,2,4,8,13,24]
COUNT=8
EPS=3.e-6


def compact(key,h=.1,n=10,degree=4):
    q,b,H=metric(key,cp,3)
    base,p,order,prior=propose(key,COUNT,alternative=([q['energy']],b,H,0.,q['labels']))
    z,i,s=load(key)
    d0=spectral(i);N0=G[i,1]
    D=spectral(p)-d0
    T=(D/SM)@np.array(prior['response']).T
    V=[np.tile(z[:7],(COUNT,1)),T*SG]
    a=Adjoint(cp,3)
    assert n%2==0 and prior['damping']==0.
    ph=np.exp(2j*np.pi*np.arange(n//2+1)/n)
    tau=h*ph
    sg=cp.asarray(SG)
    u=cp.asarray((d0+D[:,None,:]*tau[None,:,None]).reshape(-1,6))
    f=100.+z[8]
    records=[]
    g0=cp.asarray(b[:7])
    for k in range(2,degree+1):
        w=sum(tau[None,:,None]**j*v[:,None,:]for j,v in enumerate(V))
        g=material(u,cp)
        x,sc=move(cp.asarray(w.reshape(-1,7)),g,N0,cp)
        pace(cp)
        cost,grad=a.evaluate(x,g,f)
        grad=(.5*grad*sc*sg).reshape(COUNT,len(tau),7)-g0
        fac=ph**(-k)*(2./n/h**k)
        fac[[0,-1]]*=.5
        rhs=cp.sum(grad*cp.asarray(fac)[None,:,None],axis=1).real.get()
        u_k=np.linalg.solve(H[:7,:7],-rhs.T).T*SG
        assert np.isfinite(u_k).all()
        records.append(np.max(abs(u_k),axis=1).tolist())
        V.append(u_k)
    zz,d=move(sum(V),G[p],N0,np)
    base[:,:7]=zz
    return base,p,dict(labels=q['labels']+a.rays,reverse=q['labels']+a.rays,terms=records,
        gradient_check=q['max_scaled_error'],hessian_symmetry=q['symmetry'],radius=h,spokes=n)


def final_check(x,I,S):
    # One sensor plane, no per-wavelength or per-field focus. Fixed EFL.
    x=x.copy();x[:,8]=FIXED_F-100.
    pace(cp)
    f=grids(cp.asarray(x),cp.asarray(G[I]),cp.asarray(S),5,0.)[:,0]
    rms=cp.sqrt(cp.sum(f[:,:-NC]**2,axis=1))*1.e3
    violated=f[:,-NC:].max(axis=1)
    return x,rms.get(),violated.get()


def run(keys=KEYS,tag='r3compact'):
    t0=time.monotonic()
    # Warm compilation, excluded from both run times. No prescription from
    # warm-up is stored in or read by the experiment.
    def old(key):
        z,p,_,q=propose(key,COUNT)
        return z,p,dict(labels=q['labels'],reverse=0)
    warm=[fn(keys[0])for fn in (old,compact)]
    del warm
    cp.cuda.Stream.null.synchronize()
    t1=time.monotonic()
    inputs=[];rows=[]
    for k,key in enumerate(keys):
        rec=[None,None];data=[None,None]
        for j in (range(2)if k%2==0 else range(1,-1,-1)):
            t=time.monotonic()
            z,p,report=(old,compact)[j](key)
            cp.cuda.Stream.null.synchronize()
            dt=time.monotonic()-t
            rec[j]=dict(source=key,method=('Schur','direction')[j],elapsed=dt,
              input_ids=[[names[t]for t in u]for u in p],**report)
            data[j]=(z,p)
        print('seeds',key,'paired in order',int((data[0][1]==data[1][1]).all(axis=1).sum()),
             'labels',*[v['labels']for v in rec])
        inputs.extend(data);rows.extend(rec)
    Z,I=map(np.concatenate,zip(*inputs));S=np.full(len(Z),10,dtype=np.int32)
    X=[];V=[];F=[];results=[]
    for k in PROBES:
        if k==0:z=Z
        else:
            steps=[(2,.8,min(13,k))]+([(3,4.,k-13)]if k>13 else [])
            z=optimize(Z,I,S,steps,eps=EPS)
        # Separate probes replay the prefix. Counts describe one independent
        # run at that length, not total hardware work over all diagnostics.
        x,r,v=final_check(z,I,S)
        X.append(x);V.append(v);F.append(r)
        per=COUNT*9*(len(grid(5)[0])+11*(min(13,k)*len(grid(2)[0])+max(k-13,0)*len(grid(3)[0])))
        summary=[]
        for j,row in enumerate(rows):
            sl=np.arange(COUNT*j,COUNT*(j+1));ok=sl[v[sl]<=0.]
            if not len(ok):
                summary.append(dict(eligible_native=0,final_labels=per,index=None));continue
            m=ok[np.argmin(r[ok])]
            summary.append(dict(eligible_native=len(ok),final_labels=per,index=int(m),slot=int(m%COUNT+1),
                gpu_rms=float(r[m]),pair=[names[h]for h in I[m]]))
        results.append(dict(steps=k,stats=summary))
        print('probe',k,'final labels',per,np.round([x.get('gpu_rms',np.nan)for x in summary],7))
    p=Path('models/'+tag+'.npz')
    np.savez_compressed(p,start=Z,i=I,s=S,z=np.stack(X),v=np.stack(V),rms=np.stack(F),probes=PROBES)
    d=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),seconds=time.monotonic()-t1,
        warmed=t1-t0,rows=rows,per_run=results,count=COUNT,efl=FIXED_F)
    Path('runs/'+tag+'.json').write_text(json.dumps(d,indent=2)+'\n')


if __name__=='__main__':run()
