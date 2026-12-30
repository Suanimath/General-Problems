"""Fit two exact-color and surface-incidence gauges using the monotone
focus coordinate. Downstream search and score use real 3D ray tracing."""
from d5_focuslaw import *
@lru_cache(None)
def angular(dev=False):
    src=Path('d5_quartic.h').read_text()+'\n'+Path('d5_angular.h').read_text()
    if dev:
        assert os.getenv('DEVICE_RMS')=='gpu'
        import cupy as cp
        return cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')).get_function('angular_all5')
    dst=Path('runs/d5_ang_'+hashlib.sha256(src.encode()).hexdigest()[:16]+'.so')
    if not dst.exists():
        w=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off','-march=native','-shared','-x','c++','-','-o',str(w)],input=src.encode(),check=True)
        w.replace(dst)
    a=ct.CDLL(str(dst));p,j=ct.c_void_p,ct.c_int
    a.angular_all5.argtypes=[p,j,j,j,p,p];a.angular_all5.restype=None
    return a.angular_all5
def solve(raw,clamp=True,loose=False,dev=False):
    d=np.ascontiguousarray(raw,float);N=len(d)
    assert d.shape==(N,13)
    func=angular(dev)
    out=np.zeros((N,16));flag=np.zeros(N,np.int32)
    if dev:
        import cupy as cp
        from duty import pace
        x=cp.asarray(d);y=cp.zeros((N,16));f=cp.zeros(N,cp.int32)
        for start in range(0,N,24576):
            m=min(24576,N-start);pace(cp)
            func(((m+63)//64,),(64,),(x[start:],np.int32(m),np.int32(clamp),np.int32(loose),y[start:],f[start:]))
        out=y.get();flag=f.get()
    else:func(d.ctypes.data,N,int(clamp),int(loose),out.ctypes.data,flag.ctypes.data)
    sel=np.flatnonzero(flag==0)
    return sel,out[sel],flag
def incidence(x,L,side=0,stage=1.):
    # Direct ray matrix and incidence columns at the four vertices.
    x=np.atleast_2d(x)
    f=x[:,8]+100.
    V=np.broadcast_to(L,(len(x),2,3))
    M=np.ones((len(x),5))
    M[:,1::2]=V[:,:,1]
    M[:,2]+=(1.-np.asarray(stage))*(V[np.arange(len(x)),side,1]-1.)
    a=np.zeros((len(x),2))
    p=np.zeros_like(a);a[:,0]=1.;p[:,1]=1.
    q=[]
    for j in range(4):
        n,m=M[:,j],M[:,j+1]
        if j==3:
            c=(p[:,0]+1.)/((1.-n)*a[:,0])
            t=np.zeros(len(x))
        else:
            c=x[:,j]*f/100.;t=x[:,3+j]*10./f
        q.append(p+(n*c)[:,None]*a)
        p=p-((m-n)*c)[:,None]*a
        a=a+(t/m)[:,None]*p
    return np.stack(q,axis=1)
def actual(x,L,side=0,stage=1.):
    p,a,b=spectral_matrices(x,L,side,stage,0.)
    D=-a[:,:,0]/b[:,:,0]
    return p,D[:,0]-D[:,2]
def anchor(key):
    z,L,side,stage,score=seeds(key)
    p,d=actual(z,L,side,stage)
    inc=incidence(z,L,side,stage)[0]
    return dict(key=key,x=z,L=L,n=L[0,1],m=L[1,1],inc=inc,
        p=p[0],d=d[0],f=100.+z[8],score=score)
def scene_aim(a,L,what='normal',gain=1.):
    n,m=L[:,:,1].T
    n0,m0=a['n'],a['m'];P=a['p'];inc=a['inc']
    u,z,B,k,A=P
    r=(n0-1.)/n0*(inc[1,1]-1.)
    color=a['d']
    spread=np.ones_like(m)
    if what=='fixed':r=r*spread
    else:
        b=what.split('@');what=b[0]
        if len(b)>1:rnew=float(b[1])*r*spread
        else:rnew=(inc[1,1]-1.)*(n-1.)/n
        if what in ('normal','chief','cubic','kick','marginal','sine','pupil','front'):
            # Scale the two incidence quantities at both rear faces.
            if what=='cubic':scale=((1.-m0**-3)/(1.-m**-3))**(1./3.)
            elif what=='kick':scale=(1.-1./m0)/(1.-1./m)
            elif what=='sine':scale=m/m0
            else:scale=spread
            K3=inc[2,0]*scale;K4=inc[3,0]*scale
            L3=inc[2,1]*scale;L4=inc[3,1]*scale
            znew=-m-(m-1.)*K4
            unew=(znew+(m-1.)*K3)/m
            if what=='front':
                unew=u*((1.-1./n)/(1.-1./n0));K3=(m*unew-znew)/(m-1.)
            if what in ('chief','pupil'):
                unew=u*spread;znew=z*spread
                K3=(m*unew-znew)/(m-1.);K4=-(m+znew)/(m-1.)
            if what=='pupil':
                L3=L3+(B*(1.+r)-1.)/u/B*(K3-inc[2,0])
                L4=L4+((B*(1.+r)-1.)/u+k*(1.+(B*(1.+r)-1.)/u*z)/B)/A*(K4-inc[3,0])
            Bnew=(unew-K3)/(unew*L3-(1.+rnew)*K3)
            b=(Bnew*(1.+rnew)-1.)/unew
            knew=(1.+b*K4-Bnew*L4)/(znew*L4-(1.+b*znew)/Bnew*K4)
            if what=='marginal':Bnew=B*spread;knew=k*spread
            u,z,B,k=[x+gain*(y-x)for x,y in [(u,unew),(z,znew),(B,Bnew),(k,knew)]]
        elif what!='r2':raise ValueError(what)
        r=r+gain*(rnew-r)
    return np.column_stack([L.reshape(-1,6),*[spread*v for v in [u,z,B,k,r,color,a['f']]]])
def validate(tag='d5_angCheck',count='24000',seed='65801'):
    t=time.monotonic();rng=np.random.default_rng(int(seed))
    pa=pairs(1)
    I=pa[rng.choice(len(pa),int(count),replace=False)]
    L=G[I];a=anchor('d5_bestApex')
    v=[]
    for method in ['fixed','normal','cubic','kick','pupil','front']:
        d=scene_aim(a,L,method)
        r,y,s=solve(d,True,False,not host)
        x=recover(y,I[r],d[r,12]);U=L[r]
        p,d1=actual(x,U)
        D=incidence(x,U)
        E=np.max(abs(p[:,:4]-d[r,6:10]),0)
        err=float(np.max(abs(d1-y[:,15])))
        inc=np.max(abs(D-a['inc']),0)
        if method=='normal':
            assert np.max(inc[2:,:])<1.e-7 and inc[1,1]<1.e-7
        assert max(E)<2.e-7 and err<2.e-7
        row=dict(method=method,code=np.bincount(s).tolist(),goals=E.tolist(),disparity=err,
             incidence=inc.tolist(),n=len(x),clipped=int(sum(abs(y[:,15]-a['d'])>1.e-9)))
        if not host:
            rc,yc,sc=solve(d)
            row['changed']=int(sum(s!=sc))
            if np.array_equal(r,rc):row['error']=np.max(abs(y-yc),0).tolist()
        print(method,len(r),max(E),err,inc[2:,0],flush=True);v.append(row)
    out=dict(trials=v,count=int(count),seed=int(seed),device=not host,incidence=a['inc'].tolist(),elapsed=time.monotonic()-t)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
