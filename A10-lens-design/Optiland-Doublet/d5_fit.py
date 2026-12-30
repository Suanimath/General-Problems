"""Multi-stage continuation of genuine spectral pairs.
No search costs or relaxed glass targets are used as challenge scores.
"""
import numpy as np,sys,json,os,time,hashlib
from pathlib import Path
import d4_opt as ref
from d4_native import trace,load,G,V,names,unique
from d5_map import encode,forward
host=os.getenv('DEVICE_RMS')!='gpu'
if not host:import d4_gpu as gpu

fast=[(2,3,24,1.,.028,14),(3,5,35,2.3,.018,6),(5,8,28,13.,.006,2),(8,11,21,220.,.002,1)]
full=[(3,4,42,1.4,.023,60),(5,6,28,8.,.009,12),(7,9,25,88.,.003,4),(10,16,22,500.,.001,2)]
wide=[(2,3,14,.75,.04,70),(3,4,32,1.6,.02,16),(5,8,36,9.,.006,4),(8,14,26,320.,.0015,2)]
paired=[(3,4,42,1.4,.023,None),(5,6,28,8.,.009,None),(7,9,25,88.,.003,None)]
def selector(r,valid,group,quota):
    ok=(r<1.e8)&valid&np.isfinite(r)
    if not quota:return np.flatnonzero(ok)
    keep=[]
    for k in np.unique(group):
        j=np.flatnonzero((group==k)&ok)
        keep.extend(j[np.argsort(r[j],kind='stable')[:quota]])
    return np.array(keep,int)

def batch(X,I,S,n,m,steps,mu,damp,eps=1.e-5,amin=.4,limit=.84):
    if host:return ref.batch(X,I,S,n,m,steps,eps,amin,mu,damp,limit,mode=5)
    rr=[];meta=[]
    for start in range(0,len(X),2048):
        sel=slice(start,start+2048)
        q,w=gpu.solve(X[sel],I[sel],S[sel],n,m,steps,eps,amin,mu,damp,limit,freeF=1)
        rr.append(q);meta.append(w)
    return np.concatenate(rr),np.concatenate(meta)

def assess(X,I,S,ix,count=40):
    results=[]
    for pos in ix[:count]:
        j=int(pos)
        try:
            a,g,b=trace(X[j],I[j],S[j],16,32)
            e,v,f=trace(X[j],I[j],S[j],10,16,fixed=True)
        except ArithmeticError:continue
        results.append(dict(row=j,physical=[names[z]for z in I[j]],slot=int(S[j]),
                   score=float(a@a),slack=float(g.min()),active=int(g.argmin()),fixed10=float(e@e),slack10=float(v.min()),
                   stop=float(b[8]),A=float(b[16]),fc=float(b[10]),F=float(b[9]),sagittal_cos=float(b[18])))
    return results

def run(src,tag,mode='fast',fraction='1',policy='group',cap='0'):
    t0=time.monotonic()
    plan=globals()[mode]
    assert tag.startswith('d5') and not Path('models/'+tag+'.npz').exists()
    u=np.load('models/'+src+'.npz')
    X=u['z'].copy();I=u['I'];S=u['s'].astype(np.int32)
    assert np.all(np.isin(S,[0,1,2,3,4,10,11]))
    labels=u['H'][:,10].astype(int) if 'H'in u else np.zeros(len(I),int)
    order=(V[I[:,0]]>V[I[:,1]]).astype(int)
    if policy=='group':groups=labels*100+order*20+S
    elif policy=='order':groups=order*20+S
    elif policy=='custom':groups=u['group']
    else:groups=np.zeros(len(X),int)
    idx=np.arange(len(X))
    if int(cap)>0:
        sl=selector(u['R'][:,0],np.ones(len(X),bool),groups,int(cap))
        X,I,S,groups,idx=[v[sl]for v in (X,I,S,groups,idx)]
    info=dict(src=src,digest=hashlib.sha256(Path('models/'+src+'.npz').read_bytes()).hexdigest(),tag=tag,policy=policy,cap=int(cap),
        mode=mode,device='CPU'if host else gpu.cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),precision='FP64',
        duty=None if host else os.environ['RMS_DUTY'],stages=[])
    ledger={}
    scale=float(fraction)
    for j,(n,m,steps,mu,d,q) in enumerate(plan):
        count=len(X)
        if not count:raise ValueError('no finite designs')
        eps=max(2.e-7,1.e-5*10**(-max(0,j-1)))
        R,st=batch(X,I,S,n,m,steps,mu,d,eps)
        ix=np.argsort(R,kind='stable')
        a=ix[0];fix=st[:,27]>=-2.e-10
        rec=dict(n=n,m=m,steps=steps,count=count,penalty=mu,damping=d,eps=eps,
            calls=int(st[:,30].sum()),best=float(R[a]),slack=float(st[a,27]),min_feasible=float(np.min(R[fix],initial=1.e20)),
            below_005=int((R<.005).sum()),time_elapsed=time.monotonic()-t0,
            winner=[names[b]for b in I[a]],slot=int(S[a]),group=int(groups[a]))
        info['stages'].append(rec)
        print(tag,j,rec,flush=True)
        ledger['level'+str(j)]=np.column_stack([idx,groups,R,st[:,26:31]])
        # Final checkpoint has source indices and coordinates in common D4 conventions.
        if j+1==len(plan):
            np.savez('models/'+tag+'.npz',z=X[ix],I=I[ix],s=S[ix],idx=idx[ix],group=groups[ix],cost=R[ix],meta=st[ix])
            rows=assess(X[ix],I[ix],S[ix],np.arange(len(X)))
            info['checks']=rows
            info['groups']=[]
            for t in np.unique(groups):
                u=ix[groups[ix]==t]
                best=int(u[0]);k=int(np.flatnonzero(ix==best)[0])
                info['groups'].append(dict(group=int(t),n=len(u),best=float(R[best]),slack=float(st[best,27]),
                    row=k,epoch=int(labels[idx[best]]),pair=[names[a]for a in I[best]],slot=int(S[best])))
        else:
            sl=selector(R,np.ones(len(R),bool),groups,max(1,int(q*scale)) if q else None)
            X,I,S,groups,idx=[v[sl]for v in (X,I,S,groups,idx)]
            ck=Path('runs/'+tag+'_state.npz')
            tmp=ck.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,z=X,I=I,s=S,group=groups,idx=idx,next=j+1)
            tmp.replace(ck)
        np.savez_compressed('runs/'+tag+'_ledger.npz',**ledger)
        Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
