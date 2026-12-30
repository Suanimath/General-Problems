"""Is there a different geometry at the *same* chromatic response,
pre-rear transfer, and Petzval curvature or rear height?  Enumerate
other real roots at a batch of glass/shape combinations before refining.
"""
from d5_quint import *
from d5_fit import batch,host
from d5_stationary import ranks
from d5_match import bases
def pairs(order):
    a=np.asarray(unique)[np.argsort(V[unique])]
    m,k=np.triu_indices(len(a),1)
    out=np.stack((a[m],a[k]),1)
    assert len(out)==1125750 and np.all(V[out[:,0]]<V[out[:,1]])
    return out if order==1 else out[:,::-1].copy()
def assess0(x,i,s,nn=2,mm=4):
    if not len(x):return np.empty((0,3))
    if host:
        pen,info=batch(x.copy(order='C'),i,s,nn,mm,0,.55,.04,eps=0.)
        ans=np.column_stack([pen,info[:,26:28]])
        ans[(pen>=1.e8)|(~np.all(np.isfinite(ans),1))]=[1.e20,1.e20,-1.e20]
        return ans
    from d5_sweep import probe,cp
    s0=probe(cp.asarray(x,order='C'),cp.asarray(i,dtype=cp.int32),cp.asarray(s,dtype=cp.int32),nn,mm).get()
    s0[(s0[:,-1]!=1)|(s0[:,0]>=1.e8)|(~np.all(np.isfinite(s0),1)),:3]=[1.e20,1.e20,-1.e20]
    return s0[:,:3]
def keep(a,cap=80):
    x,i,s,h,R,meta=a
    if not len(i):return a
    ok=np.flatnonzero((R[:,0]<1.e8)&np.isfinite(R).all(axis=1))
    if len(ok)>cap:
        # Do not collapse all physically different branches to one row.
        ordered=ranks(np.column_stack([i[ok,:],s[ok]]),R[ok,0],1)
        shape=np.round(x[ok,:6]/[.17,.3,.3,.55,.15,.2]).astype(int)
        div=ranks(shape,R[ok,0],1)
        fine=ranks(shape,R[ok,1]+.0002*abs(R[ok,2]),1)
        main=ordered[:max(1,cap*2//3)]
        sel=np.unique(np.r_[main,div[:cap//6],fine[:cap//6]])
        if len(sel)<cap:
            left=np.setdiff1d(ordered,sel)
            sel=np.r_[sel,left[np.argsort(R[ok[left],0])[:cap-len(sel)]]]
        ok=ok[sel]
    return tuple(q[ok]for q in a)
def merge(old,a,cap):
    if old is None:return keep(a,cap)
    return keep(tuple(np.concatenate([u,v]) for u,v in zip(old,a)),cap)
def inverse(x,T,i,mode,device=False,other=False):
    f=x[:,8]+100.
    P=params(T,i,min(mode,1))
    if mode==2:P[:,9]=x[:,4]*10./f
    r,y,num=roots(P,mode,device=device,gap=True)
    count=len(y)
    ok=viable(y,i[r],f[r])
    y,r=y[ok],r[ok]
    out=recover(y,i[r],f[r])
    diff=np.max(abs(out[:,:6]-x[r,:6])/(1.+abs(x[r,:6])),1)
    take=np.flatnonzero(diff>1.e-5 if other else diff>=0.)
    return r[take],out[take],y[take],num,count
def pocket(x,I,T,group,idx,mode,other,slot=None,number=80):
    r,X,Y,count,n=inverse(x,T,I,mode,not host,other)
    i=I[r]
    if slot is None:s=np.where(X[:,0]>0.,10,0).astype(np.int32)
    else:s=np.full(len(i),slot,np.int32)
    R=assess0(X,i,s)
    valid=(R[:,0]<1.e8)
    info=np.array([len(x),n,len(r),sum(valid),sum(valid&(R[:,2]>=-2.e-8)),sum(valid&(R[:,0]<.005)),sum(count>=2)],int)
    meta=np.column_stack([idx[r],count[r],np.full(len(r),mode),Y[:,[3,4,9]]])
    return keep((X,i,s,np.full(len(r),group),R,meta),number),info
def commit(tag,report,groups):
    x,i,s,lab,R,meta=(np.concatenate(w)for w in zip(*groups))
    if not len(i):return
    a=np.argsort(R[:,0],kind='stable')
    out=Path('models/'+tag+'.npz');tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,z=x[a],I=i[a],s=s[a],group=lab[a],R=R[a],meta=meta[a])
    tmp.replace(out)
    report['best']=float(R[a[0],0])
    report['retained']=int(len(i))
    report['materials']=int(len(np.unique(i,axis=0)))
    report['elapsed']=time.monotonic()-report['start']
    report['digest']=hashlib.sha256(out.read_bytes()).hexdigest()
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
def jump(tag='d5_jump',cap='500'):
    assert not Path('models/'+tag+'.npz').exists()
    report=dict(start=time.monotonic(),device='CPU' if host else 'GPU',runs=[])
    x,i,orig,keys=pools()
    c,t,n,L,d=optical(x,i)
    good=(abs(d[:,2,0])>.04)&(np.min(t[:,0:3],1)>=0.)&(t[:,1]<1200.)&(np.max(abs(d),axis=(1,2))<10000.)
    root=np.flatnonzero(good)
    x=x[root];i=i[root]
    T=target(x,i)
    groups=[]
    for mode in [0,1]:
        a,info=pocket(x,i,T,mode,root,mode,True,number=int(cap))
        if not len(a[0]):continue
        groups.append(a)
        b=target(a[0],a[1])
        sel=[0,1,2,3,4,5,6+mode]
        err=abs(b[:,sel]-T[np.searchsorted(root,a[-1][:,0])][:,sel])
        assert err.max()<1.e-6
        rec=dict(mode=mode,counts=info.tolist(),residual=err.max(axis=0).tolist(),retained=len(a[0]),best=min(a[4][:,0]))
        print(rec,flush=True);report['runs'].append(rec)
        commit(tag,report,groups)
def sweep(tag='d5_quests',charts='4',size='24000',cap='80',seed='38127',modes='012',slots='front',offset='0'):
    assert not Path('models/'+tag+'.npz').exists()
    nslot=int(cap)
    report=dict(start=time.monotonic(),device='CPU' if host else 'GPU',seed=int(seed),
         number=int(size),modes=modes,runs=[],slot=slots,offset=int(offset))
    seed=int(seed);rng=np.random.default_rng(seed)
    groups=[];pa=pairs(1)
    for j,(key,x,i)in enumerate(bases(rng,int(offset)+int(charts))):
        if j<int(offset):continue
        c,t,n,L,d=optical(x,i)
        order=1 if V[i[0]]<V[i[1]]else -1
        T=target(x,i)[0]
        if abs(T[0])<.03 or d[0,3,0]<.3:continue
        if int(size)<len(pa):
            ix=np.random.default_rng(seed+j).choice(len(pa),int(size),replace=False)
        else:ix=np.arange(len(pa))
        slot=None if slots=='front' else int(slots)
        for mode in map(int,modes):
            count=np.zeros(7,np.int64);a=None
            for l in range(0,len(ix),49152):
                sub=ix[l:l+49152]
                b=pa[sub,::order]
                xx=np.broadcast_to(x,(len(b),9))
                u=np.broadcast_to(T,(len(b),8))
                new,dd=pocket(xx,b,u,j*5+mode,sub,mode,False,slot,nslot*2)
                count+=dd
                if len(new[0]):a=merge(a,new,nslot*4)
            if a is not None:a=keep(a,nslot);groups.append(a)
            rec=dict(mode=mode,counts=count.tolist(),frame=j,key=key,order=order,T=T.tolist(),
                retained=0 if a is None else len(a[0]),best=None if a is None else float(min(a[4][:,0])))
            print(j,key,mode,rec['counts'],rec['retained'],rec['best'],flush=True)
            report['runs'].append(rec)
            if groups:commit(tag,report,groups)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
