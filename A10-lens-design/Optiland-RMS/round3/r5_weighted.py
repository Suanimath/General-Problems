"""Matched candidate budgets for finite-ray spectral projections.
Double QR retains the same geometric-response map as unconstrained
least-squares whitening at a fixed set of contacts.
"""
from r5_adaptive import *
def emit(tag='r5_aware',src='r5_models',n='340',cap='3500',plan='static',cold='1'):
    n=int(n);a=sample(src);k=len(a['meta'])
    p=Path('runs/'+tag+'_parts');p.mkdir(exist_ok=True)
    meta=dict(src=src,n=n,cap=cap,plan=plan,cold=cold,digest=filehash(src),
        program=hashlib.sha256(Path(__file__).read_bytes()+Path('r5_decode.py').read_bytes()+Path('r5_adaptive.py').read_bytes()).hexdigest())
    views=['base','fc','direction','balanced'];cases=[];records=[];tt=time.monotonic()
    for j in range(k):
        path=p/('%05d.npz'%j)
        key,mode=a['meta'][j]
        if not path.exists():
            Q,X=terms(a,j)
            if plan=='adaptive':
                ix,energy,info=adaptive(Q,X,beam=int(cap),leaves=36,top=144,policy='order',fanout=12)
            else:
                order=None if plan=='static'else [1,5,4,2,3,0]
                ix,energy,info=decode(Q,X,cap=int(cap),top=144,amount=.92,order=order)
            v=a['library'][ix]
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,I=v,rank=energy,config=json.dumps(meta),report=json.dumps(info))
            tmp.replace(path)
        with np.load(path)as r:
            assert json.loads(str(r['config']))==meta
            q=r['rank'];I=r['I']
            cases.append(np.column_stack([np.full(len(I),j),np.full(len(I),views.index(mode)),q,I]))
            records.append(json.loads(str(r['report'])))
        if j%12==0:print('weighted',j,key,mode,float(np.sqrt(q[0])),time.monotonic()-tt,flush=True)
    P=np.vstack(cases)
    batch=dict(anchor=P[:,0].astype(int),mode=P[:,1].astype(int),rank=P[:,2],I=P[:,3:].astype(int))
    rm=oldsets() if int(cold) else set()
    for base in ('f4c','f4n1','f4gAlt'):
        rm.add(tuple(qc.baseline(base)[1]))
    out=[];numbers=[];A=[]
    for j,kind in enumerate(views):
        jx=rank_select(a,batch,batch['mode']==j,n,rm)
        numbers.append(len(jx));A.append(jx)
    budget=min(numbers);assert budget>0
    for j,b in enumerate(A):
        v=b[:budget];I=batch['I'][v];ix=batch['anchor'][v]
        X,t,D=warm(a,ix,I,1.8)
        out.append(dict(x=X,prior=a['x'][ix],I=I,anchor=ix,rank=batch['rank'][v],travel=t,diff=D))
    y={k:np.concatenate([o[k]for o in out])for k in out[0]}
    arm=np.repeat(np.arange(len(views)),budget)
    np.savez_compressed('models/'+tag+'.npz',**y,arm=arm,names=views,src=src)
    qc.save('runs/'+tag+'.json',dict(**meta,budget=budget,views=views,kept=numbers,unique=len(np.unique(y['I'],axis=0)),report=records))
    print('ready',tag,budget,numbers,len(np.unique(y['I'],axis=0)),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
