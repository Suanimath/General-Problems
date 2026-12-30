"""GPUQ-only, matched FP64 glass-to-geometry replay and CPU finish.
Resumable at block boundaries. Every input, including an invalid one,
consumes the same nominal quota. Only unmodified CLI scores are official.
"""
import os, sys, hashlib, json, time
from pathlib import Path
from q4_tune import CPU,tune,merit
import q4_core as qc
import numpy as np
def digest(a):return hashlib.sha256(a).hexdigest()
def data(key):
    f=Path('models/'+key+'.npz')
    a=dict(np.load(f))
    return a,digest(f.read_bytes())
def atomic(path,**m):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**m)
    tmp.replace(path)
def check_input(a):
    I=a['I'];X=a['x']
    assert X.shape==(len(I),43)and I.shape==(len(I),6)
    assert np.isin(I,qc.catalogue).all()and X.dtype==np.float64
    assert np.max(abs(X[:,25:]-qc.h[I].reshape(len(I),-1)))<2.e-10
    assert np.isfinite(X).all()
def agree(panel,key):
    import p4_fast as g
    cp=g.cp
    cfg=qc.read('models/'+key+'.json')
    ix=np.linspace(0,len(panel['x'])-1,14).astype(int)
    X=np.ascontiguousarray(np.vstack([qc.baseline('f4n1')[0],qc.baseline('f4c')[0],panel['x'][ix]]))
    stats=[]
    for k in (5,7,13):
        oracle=CPU(cfg,k)
        Y,G,flag=[a.get()for a in g.raw4(cp.asarray(X),k,True,4,key)]
        assert Y.dtype==G.dtype==np.float64
        err=[];omitted=0;diff=0
        for j,x in enumerate(X):
            v=oracle(x,26,4)
            if v is None or flag[j]:
                diff+=int((v is None)!=bool(flag[j]));omitted+=1;assert j>=2
                continue
            y,b=v
            q=[np.max(abs(Y[j,0]-y[0])),np.max(abs(G[j,0]-b[0])),
             np.linalg.norm(Y[j,1:]-y[1:])/np.linalg.norm(y[1:]),np.max(abs(G[j,1:]-b[1:]))]
            err.append(q)
        r=np.asarray(err)
        assert r[:2,:2].max()<1.e-8 and r[:2,2:].max()<1.e-4
        if diff or r[:,:2].max()>1.e-6 or r[:,2:].max()>.001:
            print('agreement warning',k,diff,r.max(0),flush=True)
        stats.append(dict(level=k,compared=len(err),unavailable=omitted,disagree=diff,
                    errors=r.max(0).tolist(),baseline=r[:2].max(0).tolist()))
        g.pace(cp)
    return stats
def run(src,tag,left='116',right='34',warm='joint',key='f4c',profile='standard'):
    assert os.environ.get('DEVICE_RMS')=='gpu'
    assert tag.startswith('r5_') and not Path('runs/'+tag+'.json').exists()
    import p4_fast as g
    cp=g.cp
    cp.get_default_memory_pool().set_limit(size=880*1024**2)
    a,ref=data(src);check_input(a)
    group=a['arm'];I=a['I'];labels=a['names'].tolist()
    assert np.array_equal(np.unique(group),np.arange(len(labels)))
    m=np.bincount(group);assert np.all(m==m[0]) and 2*int(left)<=min(m) and int(right)<=int(left)
    # Read one index from each arm in turn, so timing is interleaved.
    seq=np.stack([np.flatnonzero(group==j)for j in range(len(m))],1).ravel()
    X=a['x'].copy()
    if warm=='inherited':X[:,:25]=a['prior'][:,:25]
    elif warm=='half':X[:,:25]=.5*(X[:,:25]+a['prior'][:,:25])
    else:assert warm=='joint'
    X=X[seq]
    plan=[(5,1.1,34,.00035,15,2*int(left)),(7,5.,32,.00011,17,int(left)),
           (7,24.,37,.00004,23,int(right)),(13,80.,24,.000011,35,min(int(right),16))]
    if profile=='deep':plan=[(5,1.1,55,.0005,20,2*int(left)),(7,5.,53,.00008,26,int(left)),
          (7,24.,46,.000024,31,int(right)),(13,105.,35,.000008,41,min(int(right),18))]
    t0=time.monotonic()
    desc=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    meta=dict(source=src,hash=ref,device=desc,hardware='gpu',precision='FP64',key=key,
       quota=plan,strategy=warm,arms=labels,settings=profile,duty=os.environ['RMS_DUTY'],initial=m.tolist(),
       kernel=digest(g.source().encode()),program=digest(Path(__file__).read_bytes()+Path('p4_fast.py').read_bytes()))
    signature=digest(json.dumps(meta).encode())
    stats=agree(a,key)
    print(tag,desc,'agreement',stats,flush=True)
    folder=Path('runs/'+tag+'_blocks');folder.mkdir(exist_ok=True)
    history=[];peak=0;profile_rows={}
    for stage,(k,w,it,reg,dual,keep) in enumerate(plan):
        batch={5:172,7:119,13:59}[k]
        status=[];used=0
        for i in range(0,len(seq),batch):
            sl=slice(i,i+batch);u=folder/('%d_%06d.npz'%(stage,i))
            h=digest(signature.encode()+seq[sl].tobytes()+X[sl].tobytes())
            if u.exists():
                with np.load(u)as part:
                    assert str(part['input'])==h
                    y=part['x'];v=part['status']
            else:
                y,v=g.optimize(X[sl],k,it,w,reg,key=key,cycles=dual,aim=4)
                peak=max(peak,cp.get_default_memory_pool().total_bytes())
                assert np.array_equal(y[:,25:],X[sl,25:],equal_nan=True)
                atomic(u,x=y,status=v,input=h)
                used+=1
            X[sl]=y;status.append(v)
        val=np.concatenate(status)
        profile_rows['phase'+str(stage)]=np.column_stack([seq,val])
        valid=(val[:,-1]==0)&np.isfinite(val).all(1)&np.isfinite(X).all(1)
        score=np.where(valid,val[:,0],np.inf)
        info=[];selected=[];cpu=CPU(qc.read('models/'+key+'.json'),k)
        for j,name in enumerate(labels):
            mask=np.flatnonzero(group[seq]==j)
            v=mask[np.argsort(score[mask],kind='stable')]
            count=int(sum(valid[v]));assert count>=keep,(stage,name,count,keep)
            selected.append(v[:keep]);b=v[0];q=seq[b];x=X[b]
            yy,ss=cpu(x,1,4)
            host=merit(yy[0],ss[0],w)**.5
            assert abs(host-score[b])<1.e-6
            info.append(dict(arm=name,rows=len(mask),usable=count,retained=keep,best=float(score[b]),index=int(q),
                 glasses=qc.desc(I[q]),slack=float(val[b,2]),raw=float(val[b,1]),median=float(np.median(score[v[:count]])),
                 under=int(sum(score[v]<.16271161)),near=int(sum(score[v]<.17)),cross=float(host)))
        sz=np.stack(selected,1).ravel()
        trace=dict(stage=stage,level=k,weight=w,niter=it,fresh=used,summaries=info,elapsed=time.monotonic()-t0)
        history.append(trace)
        print('stage',stage,len(seq),[(r['arm'],round(r['best'],9),r['near'])for r in info],trace['elapsed'],flush=True)
        seq=seq[sz];X=X[sz]
        atomic(Path('runs/'+tag+'_history.npz'),**profile_rows)
        atomic(Path('models/'+tag+'.npz'),x=X,I=I[seq],cost=val[sz],idx=seq,arm=group[seq],src=src)
        cp.get_default_memory_pool().free_all_blocks()
    qc.save('runs/'+tag+'.json',dict(**meta,pool_peak=peak,agreement=stats,history=history,elapsed=time.monotonic()-t0))
    print('complete',tag,'best',float(val[sz,0].min()),'peak',peak,flush=True)


def refine(src,tag,count='0',key='f4n1',style='full'):
    assert tag.startswith('r5_') and not Path('runs/'+tag+'.json').exists()
    a,ref=data(src);check_input(a)
    X,I=a['x'],a['I'];arm=a['arm']if 'arm'in a else np.zeros(len(X),int)
    seq=np.arange(len(X))
    if int(count)>0:
        seq=np.stack([np.flatnonzero(arm==j)[:int(count)]for j in np.unique(arm)],1).ravel()
    cfg=qc.read('models/'+key+'.json')
    plan=[(7,8.,44,.00011),(13,45.,42,.000012),(14,760.,35,.000002)]
    if style=='short':plan=[(5,1.1,36,.00035),(7,8.,34,.0001),(13,80.,26,.000014)]
    if style=='deep':plan=[(7,4.,86,.00021),(7,32.,85,.000011),(13,225.,58,.000006),(14,2300.,55,.0000006)]
    table=[CPU(cfg,k)for k,w,it,d in plan]
    meta=dict(src=src,archive=ref,plan=plan,key=key,style=style,count=count,program=digest(Path(__file__).read_bytes()+Path('q4_tune.py').read_bytes()))
    signature=digest(json.dumps(meta).encode())
    folder=Path('runs/'+tag+'_blocks');folder.mkdir(exist_ok=True)
    Y=[];cost=[];valid=0;t=time.monotonic()
    for step,j in enumerate(seq):
        z=X[j].copy();q=[];u=folder/('%07d.npz'%j)
        if u.exists():
            with np.load(u)as d:
                assert str(d['key'])==signature
                z=d['x'];q=d['cost'].tolist()
        else:
            for (lev,w,it,reg),fn in zip(plan,table):
                try:z,score=tune(z,fn,w,it,reg,5)
                except (np.linalg.LinAlgError,ValueError,FloatingPointError):score=1.e10
                check=fn(z,1,5)
                if check is None or not np.isfinite(score):
                    q.append([1.e10,1.e10,-1.e10]);continue
                r,s=check[0][0],check[1][0]
                q.append([float(np.sqrt(merit(r,s,w))),float(np.linalg.norm(r)),float(min(s))])
            atomic(u,x=z,cost=q,key=signature)
        Y.append(z);cost.append(q)
        if (step%35==0)or q[-1][0]<=min(v[-1][0]for v in cost):
            print(tag,step,len(seq),q[-1],qc.desc(I[j]),time.monotonic()-t,flush=True)
    V=np.array(cost);rank=np.argsort(V[:,-1,0])
    final=seq[rank];out=[]
    for k in np.unique(arm[final]):
        sel=np.flatnonzero(arm[final]==k);r=rank[sel[0]]
        out.append(dict(arm=int(k),size=len(sel),best=cost[r][-1],median=float(np.median(V[rank[sel],-1,0])),
           index=int(seq[r]),glasses=qc.desc(I[seq[r]]),row=int(sel[0])))
    atomic(Path('models/'+tag+'.npz'),x=np.array(Y)[rank],I=I[final],idx=final,arm=arm[final],cost=V[rank],src=src)
    qc.save('runs/'+tag+'.json',dict(**meta,results=out,elapsed=time.monotonic()-t))
    print('ready',tag,float(V[rank[0],-1,0]),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
