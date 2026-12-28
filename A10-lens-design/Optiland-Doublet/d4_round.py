"""Matched-budget nonlinear tests of actual pair supports from joint continuation.

Each arm gets the same number of pair seeds, fields, wavelengths, derivative
columns and trial steps. Rejected inputs consume the same nominal allocation.
A second cross-replay uses the exact union of both material pools.
"""
from d4_gpu import *
from d4_colour import unpack,fixed

def compress(src):
    a=np.load('models/'+src+'.npz')
    key=str(a['src'])
    p=json.loads(P.joinpath(src+'_mixture.json').read_text())['records']
    z,i,s=load(key)
    slots={}
    for j,u in enumerate(a['I']):
        t=int(a['stage'][j])
        nominal=p[t]
        h=np.array(nominal['h'])
        delta=G[u]@C.T-h.reshape(2,3)
        # Prefer a supporting vertex with large mass and small spectral jump.
        cost=float(np.linalg.norm(delta))-.08*np.sqrt(a['weight'][j])
        L=h.reshape(2,3)@inv.T
        k=tuple(u)
        if k in slots and slots[k][0]<=cost:continue
        x=a['z'][j].copy()
        H,U,A,t0,b,d,f=unpack(x,L)
        # Restore all d-line marginal heights and the air momentum. A
        # distinct arm restarts from the original physical geometry.
        call=fixed(H,U,A,t0,b,d,f,G[u])
        call[7]=x[7]
        if not np.all(np.isfinite(call)):continue
        slots[k]=(cost,call,x)
    slots[tuple(i)]=(-1.,z,z)
    choices=sorted(slots,key=lambda k:slots[k][0])
    return slots,choices,(key,z,i,s,float(a['amin']))

def check(src,dst,mode='matched',limit='48'):
    trials=[];history=[]
    n=int(limit)
    for k in src:
        U,A,(key,x,i,s,low)=compress('d4p'+k+'J')
        V,B,_=compress('d4p'+k+'S')
        if mode=='matched':
            count=min(len(A),len(B),n)
            configs=[(U,A[:count],'joint'),(V,B[:count],'split')]
        else:
            common={h:min([w[h]for w in [U,V]if h in w],key=lambda p:p[0])for h in set(A+B)}
            chosen=sorted(common,key=lambda h:common[h][0])[:n]
            configs=[(common,chosen,name)for name in ('geometry','pupil','raw')]
        for pool,ks,name in configs:
            X=[x if name=='geometry'else pool[v][2 if name=='raw'else 1] for v in ks]
            trials.append((np.stack(X),np.array(ks),np.full(len(ks),s)))

            history.append(dict(case=key,arm=name,base=list(map(int,i)),count=len(ks),amin=low))
    return replay(trials,history,mode,dst)

def replay(trials,history,mode,dst):
    assert len(set(row['amin'] for row in history))==1
    low=history[0]['amin']
    X,I,S=map(np.concatenate,zip(*trials))
    t0=time.monotonic()
    totals=np.zeros(len(X),np.int64)
    ledger=[]
    for a,b,it,scale,lm in [(3,4,42,1.4,.023),(5,6,28,8.,.009),(7,9,25,88.,.003)]:
        R,M=solve(X,I,S,a,b,it,1.e-5,float(low),scale,lm,.78,freeF=1)
        assert np.all(M[:,30]==M[0,30])
        totals+=M[:,30].astype(int)
        ledger.append(dict(pupil=[a,b],steps=it,nominal_evals=int(M[0,30]),elapsed=time.monotonic()-t0))
        print('stage',a,b,np.min(R),len(X),int(M[0,30]),round(time.monotonic()-t0,1),flush=True)
    idx=np.argsort(R,kind='stable')
    np.savez('models/'+dst+'.npz',z=X[idx],I=I[idx],s=S[idx],idx=idx,cost=R[idx],meta=M[idx])
    p=0
    for t in history:
        sl=np.arange(p,p+t['count'])
        alt=sl[np.any(I[sl]!=t['base'],axis=1)]
        t.update(start=p,stop=p+t['count'],budget=int(totals[sl].sum()),best=float(R[sl].min()),
                 baseline=float(R[sl[np.all(I[sl]==t['base'],axis=1)]].min()),ok=int((R[sl]<.005).sum()))
        if len(alt):
            j=alt[R[alt].argmin()]
            t.update(alternate=float(R[j]),choice=[names[v]for v in I[j]],row=int(np.argwhere(idx==j)[0,0]))
        print(t['case'],t['arm'],t['count'],t['baseline'],t.get('alternate'),t.get('choice'),flush=True)
        p+=t['count']

    P.joinpath(dst+'_replay.json').write_text(json.dumps(dict(mode=mode,rows=history,stages=ledger),indent=2)+'\n')
def tree(src,dst,mode='amr',limit='160',policy='transfer'):
    trials=[];history=[]
    for k in src:
        arms=[]
        for m in mode:
            f='d4Tree'+k+m
            t=dict(np.load('models/'+f+'.npz'))
            anchor=str(t['src'])
            x,i,s=load(anchor)
            ids=np.flatnonzero(np.any(t['I']!=i,axis=1))
            arms.append((m,t,ids))
        count=min([int(limit)-1]+[len(j) for _,_,j in arms])
        for m,t,ids in arms:
            j=ids[:count]
            X=t['raw'][j] if policy=='raw' else t['z'][j]
            if policy=='geometry':X[:]=x
            trials.append((np.vstack((x,X)),np.vstack((i,t['I'][j])),np.full(count+1,s)))
            history.append(dict(case=anchor,arm=m,base=i.tolist(),count=count+1,amin=float(t['amin'])))
    return replay(trials,history,policy,dst)

if __name__=='__main__':
    if sys.argv[1]=='tree':tree(*sys.argv[2:])
    else:check(*sys.argv[1:])

