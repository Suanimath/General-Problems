"""Pupil-aware physical branches for BPH5 + D-ZPK1A-25 only."""
from d5gc_stop import *
from d5gc_equal import run as equal
def origin(order,source='d5gc_orderFit'):
    t=context(order)
    if source=='-':return t
    src=np.load('models/'+source+'.npz')
    j=np.flatnonzero((src['s']==10)&(src['I']==t['i']).all(1))[0]
    z=src['z'][j].copy();kt=G[t['i']][None]
    K,X,Y,M,P=existing(z,kt)
    f=100.+z[8];A=M[0][0]
    t.update(key=source+'_'+str(j),x=z,f=f,g=z[4]*10./f,frame=np.array(K).ravel(),M=np.array(M).ravel(),
             X=float(X[0]),Y=float(Y[0]),P=np.array(P).ravel(),Z=A+z[6]*.1/f)
    n,m=t['L'][:,1]
    t['rows']=np.array([focus(frame(t['frame'],t['X'],t['Y'],n,m,*t['L'][:,k]),A)for k in (0,1,2)])
    return t
def area(t,params,slot,mode,seed):
    h,q,A,D=params;K=pivot(*params);L=np.broadcast_to(t['L'],(len(h),2,3))
    rng=np.random.default_rng(seed)
    p,q,b,u,a,v,e,k=K
    # Gap stop chart. Let the pivot translation follow the front principal
    # plane through the switched arms, with an independent variation in tau.
    x0=(1./t['frame'][2]-t['frame'][0]*t['X']-a)/p
    s0=rng.uniform(0.,1.,len(h));scale=np.array([.001,.01,.08,.28])[np.arange(len(h))%4]
    tau=-x0+t['g']*s0+scale*rng.normal(size=len(h))
    wave=0 if mode[0]=='F'else 2
    d=t['rows'][wave]-t['rows'][1]
    if mode[1:]=='ideal':d*=0.
    if mode[1:]=='GC':
        change=t['transfer'][1.]['change']
        d+=np.array(change)[[wave//2,2+wave//2]]
    if mode[1:]=='boost':d*=2.
    az=d[0];lat=1.+d[1]
    slot=int(slot)
    F,Q=stop_polys(K,L,A,slot,wave,az,lat,tau)
    with np.errstate(all='ignore'):
        i,j,x,y,angle=solve_pair(F,Q,slot);count=len(i)
        filt=(A[i]>.45)&(A[i]<3.5)&(x+y>0.)&(e[i]-b[i]*x>0.)&(k[i]-u[i]*y>0.)
        if slot==4:filt&=(x+tau[i]>=0.)&(y-tau[i]>=0.)
        i=i[filt];x=x[filt];y=y[filt];j=j[filt];angle=angle[filt]
        R=tuple(c[i]for c in K)
        z,c4,Md,fc,rows=physical_rows(R,x,y,L[i],100.99999,A[i])
        zz,uu,hd,hl=coordinates(R,x,y,L[i],A[i],slot,wave,tau[i])
        # Cameras are never accepted at this intermediate paraxial plane.
        err=np.maximum(abs(zz-az),abs(uu-lat))
        fidelity=np.max(abs(np.array(Md)-np.array([A[i],1.-A[i]*D[i],0.*A[i]-1.,D[i]])),axis=0)
        if slot==4:z[:,7]=(x+tau[i])/(x+y)
        ok=(err<1.e-7)&(fidelity<1.e-7)&np.all(np.isfinite(z),1)&np.isfinite(angle)&(abs(fc)<3.)
        ok&=(np.max(abs(z[:,:3]),1)<20.)&(abs(c4)<22.)&(np.min(z[:,[3,5]],1)>=.2)
        ok&=(np.max(z[:,3:6],1)<50.)&(hd>.03)&(hl>.03)
        if slot==10:ok&=(z[:,0]>=0.)
        if slot==11:ok&=(c4<=0.)
        k=np.flatnonzero(ok)
        meta=np.column_stack([i,j,x,y,A[i],D[i],p[i],q[i],b[i],u[i],fc,c4,angle,err,fidelity,
                              tau[i],hd,hl,zz,uu])
        idx=np.sort(np.unique(np.round(np.column_stack([i[k],x[k],y[k]]),8),axis=0,return_index=True)[1])
        v=k[idx]
    return z[v],meta[v],[len(p),count,len(i),len(k),len(v),int(sum(abs(fc[v])<.1))]
def stoprank(t,z,m,slot,seed,cap=16,pilot=96):
    idx=np.arange(len(z));rng=np.random.default_rng(seed)
    # Mix close axial colours with randomly ordered off-axis alternatives.
    rng.shuffle(idx)
    good=idx[np.argsort(abs(m[idx,10]),kind='stable')[:pilot//2]]
    idx=np.concatenate([good,idx[~np.isin(idx,good)]])[:pilot]
    y=z[idx].copy(order='C');mt=m[idx].copy()
    I=np.repeat(t['i'][None],len(y),axis=0);s=np.full(len(y),slot,np.int32)
    w=assess0(y,I,s,2,4)
    ok=np.flatnonzero(np.isfinite(w).all(1)&(w[:,0]<1.e8))
    keep=ok[np.argsort(w[ok,0],kind='stable')[:cap]]
    stats=[len(y),len(ok),int(sum(w[ok,2]>=-1.e-10)),int(sum(w[ok,0]<.005))]
    return tuple(q[keep]for q in (y,I,s,w,mt)),stats
def sweep(tag='d5gc_aimA',size='8192',seed='94312',pilot='120',cap='16',
         strategies='regular:F,regular:C,fold:F',slots='10,0,1,4,2,3,11',source='d5gc_orderFit'):
    assert host and tag.startswith('d5gc_')
    post=[];hist=[];digest=hashlib.sha256(Path(__file__).read_bytes()+Path('d5gc_stop.py').read_bytes()).hexdigest()
    cfg=dict(seed=int(seed),size=int(size),pilot=int(pilot),cap=int(cap),spec=strategies,slots=slots,
             source_digest=digest,source=source,metadata_extra=['tau','hd','hl','az','lat'])
    part=Path('runs/'+tag+'_parts');part.mkdir(exist_ok=True)
    for order in (0,1):
        t=origin(order,source)
        for item in strategies.split(','):
            zone,mode=item.split(':');t0=time.process_time()
            x=catalogue(t,int(size),int(seed),zone)
            for slot in map(int,slots.split(',')):
                z=len(post);store0=part/('arm%03d.npz'%z)
                if store0.exists():
                    with np.load(store0)as a:
                        assert json.loads(str(a['cfg']))==cfg
                        sub=tuple(a[s]for s in ('z','I','s','R','meta'))
                        counts=a['counts'].tolist()
                else:
                    a,m,c=area(t,x,slot,mode,int(seed))
                    sub,q=stoprank(t,a,m,slot,int(seed),int(cap),int(pilot));counts=c+q
                    tmp=store0.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,z=sub[0],I=sub[1],s=sub[2],R=sub[3],meta=sub[4],cfg=json.dumps(cfg),counts=counts)
                    tmp.replace(store0)
                n=len(sub[0])
                record=dict(group=z,mode=item,key=KEY,anchor=t['key'],order=order,slot=slot,kept=n,counts=counts,
                    best=float(sub[3][0,0])if n else None,err=float(np.max(sub[4][:,13]))if n else None)
                hist.append(record);post.append((*sub,np.full(n,z,int)))
            print(tag,order,item,[(r['slot'],r['counts'][4],r['kept'],r['best'])for r in hist if r['mode']==item and r['order']==order],
                round(time.process_time()-t0,2),flush=True)
    store(tag,hist,post,cfg)
def work():
    if not Path('runs/d5gc_stop.json').exists():verify()
    if not Path('runs/d5gc_aimA.json').exists():sweep()
    if not Path('runs/d5gc_aimFit.json').exists():equal('d5gc_aimA','d5gc_aimFit','4')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
