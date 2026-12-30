"""Ablation of the spectral inverse for a physical rear ray path.
The raw inverse, filtering and screening cost is recorded per method.
A separate balanced fit does a fixed number of steps on equal counts."""
from d5_chroma import *
def rays_rear(x,gl,side=0,stage=1.):
    a,_=dec(gl)
    U=describe(x,gl,side,stage)[0]
    t,aa,b=spectral_matrices(x,gl,side,stage)
    u,z,B,k,A=t[0]
    T=goals(x,gl,side,stage)[0]
    assert np.max(abs(t[0,[0,1,4]]-T[:3]))<1.e-7
    Y=np.array([u,z,B,k,A])
    r=U[6]
    h=10.*x[3]/(gl[0,1]*(x[8]+100.))
    g=(B-1.-h*r)/u
    return dict(Y=Y,T=T,source=np.array([h,g,k,z,A,r]),aa=aa[0])
def rawdata(obj,kind,I):
    n=len(I)
    if kind in ('first','cubic','recip','direct'):
        d=obj['T'].copy()
        if kind=='first':d[2:4]=obj['Y'][2:4]
        return params3(np.tile(d,(n,1)),I)
    mapping=dict(exact=(0,FC,FC),ax=(1,FC,SC),lat=(2,FC,SC),
          residual=(0,SC,FC),secondary=(0,FC,SC),red=(0,(0.,1.,-1.),(0.,1.,-1.)),
          blue=(0,(1.,-1.,0.),(1.,-1.,0.)),zero=(0,FC,FC))
    mode,w,q=mapping[kind]
    # Two distinct functionals can also be imposed on a single column.
    c=obj['aa'];d=[c[:,int(mode==2)]@w,c[:,int(mode!=1)]@q]
    if kind=='zero':d=[0.,0.]
    return raw_fc(np.tile(np.r_[obj['Y'],d,w,q],(n,1)),I)
def invert(obj,kind,I,f,dev):
    data=rawdata(obj,kind,I)
    if kind=='direct':
        h,g,k,z,A,x=obj['source']
        u,z,B,k,A=obj['Y'];v=(1.+h*u)/(1.+h*x)
        n,m=G[I,1].T
        w=np.broadcast_to(np.r_[h,g,k,z,A],(len(I),5))
        return np.arange(len(I)),np.column_stack([w,-x/(n-1.),(x*v-u)/(1.-n),(u-z)/((m-1.)*B),
             (1.+z)/((1.-m)*A),np.zeros(len(I))]),np.ones(len(I),np.int32)
    if kind in ('first','cubic','recip'):
        mode={'first':1,'cubic':-1,'recip':0}[kind]
        return rs(data,mode,128.,dev)
    return inverse_fc(data,{'ax':1,'lat':2}.get(kind,0),128.,dev)
def screen_one(obj,kind,x,I,row,idx,cap,slot,restrict=True):
    f=100.+x[8]
    r,w,c=invert(obj,kind,I,f,not host)
    tol=len(w)
    ok=viable(w,I[r],f)
    w=w[ok];r=r[ok]
    nphys=len(w)
    X=recover(w,I[r],f)
    d=np.linalg.norm((X[:,:6]-x[:6])/(1.+abs(x[:6])),axis=1)
    if restrict and nphys:
        take=ranks(r[:,None],d,1)
        r=r[take];w=w[take];X=X[take];d=d[take]
    s=np.where(X[:,0]>=0.,10,0).astype(np.int32)if slot<0 else np.full(len(X),slot,np.int32)
    R=assess0(X,I[r],s)
    good=R[:,0]<1.e8
    rec=np.array([len(I),tol,nphys,len(X),sum(good),sum(good&(R[:,2]>-2.e-7)),sum(R[:,0]<.005),
                  sum(good&(R[:,1]<.00430)),sum(c>=2)],int)
    detail=np.column_stack([row[r],c[r],w[:,:5],w[:,-1],d])
    return keep((X,I[r],s,np.full(len(r),idx),R,detail),cap),rec
def sweep_fc(tag='d5_fcA',keys='d5_bestApex,mix2',sample='12288',cap='80',seed='9741',
            modes='direct,first,exact,ax,lat,cubic',slot='-1',change='1',single='0'):
    assert not Path('models/'+tag+'.npz').exists()
    q=int(sample);N=int(cap);fside=int(slot)
    info=dict(start=time.monotonic(),device='CPU' if host else 'CUDA',keys=keys,modes=modes,slot=int(slot),
             sample=q,cap=N,seed=int(seed),change=int(change),restrict=bool(int(single)),runs=[])
    groups=[];pa=pairs(1)
    ix0=load('d5_bestApex')[1]
    for j,k in enumerate(keys.split(',')):
        x,gl,side,stage,src=seeds(k)
        obj=rays_rear(x,gl,side,stage)
        sg=1 if obj['Y'][0]>0 else -1
        ids=np.arange(len(pa))if not q or q>=len(pa) else np.random.default_rng(int(seed)+j).choice(len(pa),q,replace=False)
        for variant in modes.split(','):
            a=None;count=np.zeros(9,int);idx=len(info['runs'])
            tic=time.monotonic()
            for start in range(0,len(ids),32768):
                rows=ids[start:start+32768];ii=pa[rows,::sg]
                if int(change):
                    ok=(ii!=ix0).any(1)&(G[ii]!=gl).any(axis=(1,2))
                    rows=rows[ok];ii=ii[ok]
                cur,n=screen_one(obj,variant,x,ii,rows,idx,N*2,fside,bool(int(single)))
                count+=n
                if len(cur[0]):a=merge(a,cur,N*4)
            best=None;err=None
            if a is not None:
                a=keep(a,N);groups.append(a)
                best=float(a[4][:,0].min())
                if variant in ('first','direct','cubic','recip'):
                    fun=goals2 if variant=='first' else goals
                    b=fun(a[0],G[a[1]])
                    if variant=='direct':
                        t=describe(a[0],G[a[1]])[:,5:]
                        err=np.ptp(t,axis=0).tolist()
                    else:
                        target=obj['T'].copy()
                        if variant=='first':target[2:4]=obj['Y'][2:4]
                        err=np.max(abs(b-target),0).tolist()
                else:
                    mode={'ax':1,'lat':2}.get(variant,0)
                    old=rawdata(obj,variant,a[1])[:,6:]
                    new=spectral_data(a[0],G[a[1]],mode,old[:,7:].reshape(-1,2,3))
                    err=np.max(abs(old[:,:7]-new[:,:7]),0).tolist()
                assert max(err)<2.e-6,(variant,err)
            row=dict(key=k,source=src,T=obj['T'].tolist(),rear=obj['Y'].tolist(),mode=variant,group=idx,order=sg,
                     counts=count.tolist(),best=best,err=err,retained=len(a[0])if a is not None else 0,
                     elapsed=time.monotonic()-tic)
            info['runs'].append(row)
            print(k,variant,count.tolist(),best,round(row['elapsed'],2),flush=True)
            if groups:commit(tag,info,groups)
if __name__=='__main__':sweep_fc(*sys.argv[1:])
