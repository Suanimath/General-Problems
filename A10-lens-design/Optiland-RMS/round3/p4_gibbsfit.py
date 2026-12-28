"""Replay real-catalogue sweeps on the nonlinear aimed merit."""
from p4_lock import *
from q4_tune import tune
def emit(panel,tag,per='6',cap='2100'):
    dest=[];orig=None;t0=time.monotonic()
    for file in panel.split(','):
        a=dict(np.load('models/'+file+'.npz'))
        if orig is None:orig=str(a['src'])
        assert orig==str(a['src'])
        density={}
        for i,(k,j,v) in enumerate(zip(a['anchor'],a['I'],a['rank'])):
            if density.get(k,0)>=int(per):continue
            density[k]=density.get(k,0)+1
            dest.append((v,int(k),tuple(j),file))
    pool=dict(np.load('models/'+orig+'.npz'))
    num=int(cap);rows=[]
    counts={};m={}
    for rank,k,gl,file in sorted(dest):
        root=pool['meta'][k,0]
        if counts.get(gl,0)>=2 or (root,gl) in m:continue
        d=np.r_[V[list(gl)].ravel()-pool['v'][k,25:],1.]
        z=pool['x'][k].copy();u=pool['N'][k]@d
        t=np.linalg.norm(u*qc.metric[qc.geoid])
        z[qc.geoid]+=u*min(1.,1.8/max(t,1.e-10))
        z[25:]=qc.h[list(gl)].ravel()
        m[(root,gl)]=1;counts[gl]=counts.get(gl,0)+1
        rows.append((rank,k,file,gl,z,t))
        if len(rows)>=num:break
    r,K,F,I,Y,T=map(np.asarray,zip(*rows))
    np.savez_compressed('models/'+tag+'.npz',src=orig,x=Y,I=I,rank=r,anchor=K,panel=F,travel=T)
    best=qc.baseline('f4n1')[1]
    print(tag,len(dest),len(Y),len(counts),'low model',np.sqrt(min(r)),'unchanged',np.sum((I==best).all(1)),'time',time.monotonic()-t0)


def replay(src,dst,limit='2500',beam='94'):
    t0=time.monotonic()
    data=dict(np.load('models/'+src+'.npz'))
    X,I=data['x'][:int(limit)],data['I'][:int(limit)]
    roots=dict(np.load('models/'+str(data['src'])+'.npz'))
    ids=np.arange(len(I));history=[]
    for stage,plan in enumerate([[(5,1.1,26),(7,4.,27)],[(7,20.,42),(13,110.,39)],[(14,750.,26),(16,3500.,13)]]):
        costs=[];pending=[];calls=0
        for j,(x,i) in enumerate(zip(X,I)):
            t=refine(x,exact(i),plan,reg=[.0004,.00004,.00001][stage])
            if t is None and stage==0:
                y=x.copy();y[:25]=roots['x'][data['anchor'][ids[j]],:25]
                t=refine(y,exact(i),plan,reg=.0004)
            if t is None:costs.append(1.e5);pending.append(x);continue
            pending.append(t[0]);costs.append(float(t[1]))
            if j==0 or costs[-1]<min(costs[:-1]) or j%200==0:
                print('R',stage,j,len(X),min(costs),desc(i)if min(costs)==costs[-1]else '-',time.monotonic()-t0,flush=True)
        R=np.array(costs);Y=np.stack(pending)
        take=np.argsort(R)
        H=take[:[int(beam),36,28][stage]]
        history.append(np.column_stack([ids,R]))
        X=Y[H];I=I[H];ids=ids[H]
        np.savez_compressed('models/'+dst+'.npz',src=src,x=X,I=I,cost=R[H],idx=ids,stage=stage)
        np.savez_compressed('runs/'+dst+'_stages.npz',*history)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

