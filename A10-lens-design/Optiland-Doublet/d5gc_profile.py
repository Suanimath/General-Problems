"""The full d transfer and both isolated powers are fixed throughout.
With positive b,u, equating total Petzval turns the two free translated
thicknesses into X=X0/t and Y=Y0/(1-t). Both true paraxial colour
and d-line Seidel terms then have a common denominator t(1-t).
"""
from d5gc_seeds import *
from functools import lru_cache
import ctypes as ct,subprocess,math
from d5_weld import coef,colors
from d5_rankback import mono
def wave(W,I,J):
    # W=w_-1/x+w_0+w_1 x and I,J=i_-1/x+i_0, j_-1/x+j_0.
    # Return W*(I²,IJ,J²) in ascending powers -3,...,+1.
    count=len(W[0]);M=np.zeros((count,3,5))
    for r,a in enumerate(W):
        for s in range(2):
            for t in range(2):
                M[:,:,r+s+t]+=a[:,None]*np.column_stack([I[s]*I[t],I[s]*J[t],J[s]*J[t]])
    return M
def laurent(K,n,m):
    # d-line aimed at a tangent front plane. No spectral derivatives
    # enter these increments. Translation X,Y is not a physical dummy.
    p,q,b,u,g0=K;z=np.zeros(len(n));o=1.+z
    inv=1./b;d=(b-1.)*inv*inv;k=p*inv
    i=d/(n-1.)
    L=wave([d/n**2,k/n**2,z],[i,k/(n-1.)],[z,o])
    t=p-k/n**2
    W=[-inv*d/n**2,inv*t+p*d/n**2,-p*t]
    L+=wave(W,[i,k/(n-1.)-n*p/(n-1.)],[z,(n*b-1.)/(n-1.)])
    # Third surface sees hbar-Y*kbar where kbar=(-p,b).
    H=inv-g0*p;J=g0*b
    a=(1.-u)/u
    h=a/(m-1.);k1=1.-h
    I=[h*H,-p*k1];D=[h*J,b*k1]
    s=1.-1./(u*m**2)
    W=[a*H*H/m**2,H*(-p)*s+p*a*H/m**2,-p*p*s]
    R=wave(W,I,D)
    I=[h*H,-p/u-m*q*H/(m-1.)];D=[h*J,b/u-m*q*J/(m-1.)]
    W=[-u*H*a*H/m**2,u*H*((-p/u)*(1./m**2-1.)+q*H),z]
    R+=wave(W,I,D)
    return L,R
def seidel(K,X,Y,n,m):
    U,V=laurent(K,n,m)
    return sum(U[:,:,j]*X[:,None]**(j-3)+V[:,:,j]*Y[:,None]**(j-3)for j in range(5))
def params(P,K,L):
    n,m=L[:,:,1].T
    p,q,b,u,g0=K
    H,a,d=petz(K,n,m)
    R=H-P
    A=a/R;B=d/R
    status=(b>0.)&(u>0.)&(g0>0.)&(R>0.)&(a>1.e-18)&(d>1.e-18)
    ok=status&(np.sqrt(A)+np.sqrt(B)<=np.sqrt(g0))
    return A,B,ok
def bounds(K,L,r,s,f=100.99999,minimum=2.00001,gap=.00001,positive_first=False):
    # p,q signs checked in seed generation independently.
    n,m=L[:,:,1].T;p,q,b,u,g0=K
    g=g0-gap/f
    v=g+r-s;root=np.sqrt(v*v-4.*r*g)
    lo=2.*r/(v+root);hi=(v+root)/(2.*g)
    lo=np.maximum(lo,1.-f*(m*u)*s/minimum)
    hi=np.minimum(hi,f*(n*b)*r/minimum)
    lo=np.maximum(lo,1.e-5);hi=np.minimum(hi,1.-1.e-5)
    if positive_first:
        # c1=(p/b+(b-1)*t/(b²r))/(n-1), allow only c1>=0.
        threshold=-p*b*r/(b-1.)
        lo=np.where(b>1.,np.maximum(lo,threshold),lo)
        hi=np.where(b<1.,np.minimum(hi,threshold),hi)
    return lo,hi
@lru_cache(None)
def monomial(j,k):
    # t^j (1-t)^k, degree <= 5.
    v=np.zeros(6)
    for i in range(k+1):v[j+i]=(-1)**i*math.comb(k,i)
    return v
def linear_waves(K,L,r,s,Z):
    """Sensor ray map times t*(1-t) at all three actual wavelengths."""
    B=np.zeros((len(L),3,2,6));n,m=L[:,:,1].T
    for w in range(3):
        P=spectral_solver(K,n,m,L[:,0,w],L[:,1,w],Z)
        for axis in range(2):
            for a,row in enumerate(P[axis]):
                for b,k in enumerate(row):
                    z=k*r**(a-1+axis)*s**(b-1)
                    B[:,w,axis]+=z[:,None]*monomial(2-a-axis,2-b)
    return B
def vector(K,L,r,s,Z,goal,target,f):
    # S, coma, astigmatism and two spectral contrasts per axis.
    n,m=L[:,:,1].T
    U,V=laurent(K,n,m)
    H=np.zeros((len(L),3,6))
    for j in range(5):
        H+=U[:,:,j,None]*(r**(j-3))[:,None,None]*monomial(4-j,1)
        H+=V[:,:,j,None]*(s**(j-3))[:,None,None]*monomial(1,4-j)
    W=linear_waves(K,L,r,s,Z)
    D=monomial(1,1)
    H-=np.broadcast_to(goal,(len(L),3))[:,:,None]*D
    W-=np.broadcast_to(target,(len(L),3,2))[:,:,:,None]*D
    R=np.zeros((len(L),8,6))
    R[:,0]=-H[:,0]/(2.*f*f)
    R[:,1]=-H[:,1]/(2.*f)
    R[:,2]=R[:,3]=-H[:,2]
    R[:,4:6]=colors@W[:,:,0]
    R[:,6:]=f*(colors@W[:,:,1])
    return R*coef[None,:,None]
def station(P):
    # E=N(t)/[t(1-t)]². The interior numerator has degree <= 11.
    N=np.zeros((len(P),11))
    for k in range(6):
        for j in range(6):N[:,k+j]+=(P[:,:,k]*P[:,:,j]).sum(1)
    q=np.zeros((len(P),12))
    q[:,:11]+=N*(np.arange(11)-2.)
    q[:,1:]+=N*(4.-np.arange(11))
    return q,N
def evaluate(P,t):
    q=np.zeros(P.shape[:-1])
    for d in range(P.shape[-1]-1,-1,-1):q=q*t[:,None]+P[:,:,d]
    return q/(t*(1.-t))[:,None]
@lru_cache(None)
def rootlib():
    source=r"""
    #include <cmath>
    #define D5 inline
    template<int N> D5 double d5val(const double *p,double x) {
        double r=p[N]; for(int i=N-1;i>=0;--i)r=x*r+p[i]; return r;
    }
    """+Path('d5_sagroots.h').read_text()+r"""
    extern "C" void roots(const double*p,const double*lo,const double*hi,int n,
                       int degree,double*r,int*count){
        for(int i=0;i<n;i++) {
            const double*x=p+i*(degree+1);
            if(degree==11)count[i]=scan5<11>(x,lo[i],hi[i],r+degree*i);
            else if(degree==8) count[i]=scan5<8>(x,lo[i],hi[i],r+degree*i);
            else if(degree==5) count[i]=scan5<5>(x,lo[i],hi[i],r+degree*i);
            else count[i]=0;
        }
    }
    """
    path=Path('runs/d5gc_roots_'+hashlib.sha256(source.encode()).hexdigest()[:12]+'.so')
    if not path.exists():
        tmp=path.with_suffix('.tmp.so')
        subprocess.run(['g++','-O3','-std=c++17','-fno-fast-math','-ffp-contract=off','-fPIC','-shared',
             '-x','c++','-','-o',str(tmp)],input=source.encode(),check=True)
        tmp.replace(path)
    lib=ct.CDLL(str(path)).roots
    ptr=ct.c_void_p;lib.argtypes=[ptr]*3+[ct.c_int]*2+[ptr,ptr];lib.restype=None
    return lib
def rootlist(p,lo,hi):
    n,k=p.shape;k-=1
    assert k in (5,8,11)
    p,lo,hi=[np.ascontiguousarray(x,float)for x in (p,lo,hi)]
    assert len(lo)==len(hi)==n
    roots=np.zeros((n,k));cnt=np.zeros(n,np.int32)
    rootlib()(p.ctypes.data,lo.ctypes.data,hi.ctypes.data,n,k,roots.ctypes.data,cnt.ctypes.data)
    i,j=np.where(np.arange(k)<cnt[:,None])
    return i,roots[i,j]
def spectral_focus(K,L,r,s,f,limit=.09999):
    M=linear_waves(K,L,r,s,0.)
    T=linear_waves(K,L,r,s,1.)
    A=M[:,:,0,:4];Q=M[:,:,0,:5]-T[:,:,0,:5]
    cross=conv(A[:,0],Q[:,2])-conv(A[:,2],Q[:,0])
    product=conv(Q[:,0],Q[:,2])
    F=limit*product;Y=f*cross
    aa=F.copy();bb=F.copy()
    aa[:,:8]+=Y;bb[:,:8]-=Y
    return aa,bb
def prep_goal(t,amount=1.):
    f=t['f']
    K=t['frame'];L=t['L'][None]
    goal=mono(t['x'][None],t['i'][None])[0,:3]
    target=t['rows'].copy()
    if amount:
        dt=np.asarray(t['transfer'][amount]['change'])
        target[[0,2],0]+=dt[:2];target[[0,2],1]+=dt[2:4]
    return goal,target


def verify(tag='d5gc_profile',count='3500'):
    from d5_sigma import archived
    tic=time.monotonic()
    v,i=archived(int(count));L=G[i]
    K,X,Y,M,P=existing(v,L);f=v[:,8]+100.
    p,q,b,u,g0=K
    valid=(np.abs(b)>.04)&(np.abs(u)>.04)&(np.abs(X)>1.e-5)&(np.abs(Y)>1.e-5)
    ix=np.flatnonzero(valid&np.all(np.isfinite(v),1))
    m=mono(v[ix],i[ix])
    n1,n2=L[ix,:,1].T
    model=seidel(tuple(k[ix]for k in K),X[ix],Y[ix],n1,n2)
    err=np.max(abs(m[:,:3]-model)/(1.+abs(m[:,:3])),1)
    stat=dict(total=len(v),finite=len(ix),laurent=np.quantile(err,[.5,.99,.999,1.]).tolist(),anchor_error=float(err[0]))
    print('Seidel',stat,flush=True)
    assert np.median(err)<1.e-9 and stat['anchor_error']<1.e-9
    # Independently reconstruct exact paraxial chromatic differences,
    # the Petzval condition and sensor separation at off-grid coordinates.
    t=target_rec(KEYS[0]);R=t['P'].sum()
    I=sample(1213,int(count),'mixed');L=G[I]
    kk=dline(t,L,'GCpower')
    with np.errstate(all='ignore'):
        x,y,ok=params(R,kk,L)
        lo,hi=bounds(kk,L,x,y)
    j=np.flatnonzero(ok&(hi>lo+1.e-6))
    X=x[j];Y=y[j];lo=lo[j];hi=hi[j]
    K=tuple(k[j]for k in kk);L=L[j];I=I[j];f=t['f'];Z=t['Z']
    rng=np.random.default_rng(35817)
    w=lo+(hi-lo)*rng.uniform(.16,.85,len(lo))
    v=X/w;h=Y/(1.-w)
    z,fc,A,c4=physical(K,v,h,L,f)
    T=mono(z,I)
    assert np.max(abs(T[:,3]-R))<1.e-7
    directR=np.zeros((len(w),3,2));n,m=L[:,:,1].T
    cv=restore(K,v,h,n,m)
    for k in range(3):
        directR[:,k]=np.column_stack(focus(direct(cv,L[:,0,k],L[:,1,k]),Z))
    S=linear_waves(K,L,X,Y,Z)
    comp=evaluate(S.reshape(len(w),6,6),w).reshape(-1,3,2)
    off=np.max(abs(directR-comp)/(1.+abs(directR)))
    g,target=prep_goal(t,1.)
    P=vector(K,L,X,Y,Z,g,target,f)
    R0=evaluate(P,w)
    u=T[:,:3]-g;D=directR-target
    R1=np.column_stack([-u[:,0]/(2*f*f),-u[:,1]/(2*f),-u[:,2],-u[:,2],
        D[:,:,0]@colors.T,f*D[:,:,1]@colors.T])*coef
    dv=np.max(abs(R0-R1)/(1.+abs(R1)))
    assert off<1.e-8 and dv<1.e-7
    pol,num=station(P)
    c=w+1.e-18j
    r=evaluate(P,c)
    diff=np.sum(r*r,1).imag*1.e18
    pred=dot(pol,w)/(w*(1-w))**3
    e=np.max(abs(pred-diff)/(1.+abs(diff)))
    a,b=spectral_focus(K,L,X,Y,f)
    within=(dot(a,w)*dot(b,w)>=0.)
    assert np.array_equal(within,abs(fc)<=.09999)
    i,r=rootlist(pol,lo,hi)
    loc=np.r_[np.arange(len(w)),np.arange(len(w)),i]
    u=np.r_[lo,hi,r]
    vals=np.sum(evaluate(P[loc],u)**2,axis=1)
    best=np.full(len(w),np.inf);np.minimum.at(best,loc,vals)
    gap=(best-np.sum(R0**2,1))/(1.+np.sum(R0**2,1))
    stat.update(seed=35817,pairs=len(x),real=len(w),spectral=float(off),amplitudes=float(dv),derivative=float(e),FC=int(sum(within)),
          roots=len(r),lost=int(sum(gap>1.e-8)),maxslip=float(np.max(gap)),elapsed=time.monotonic()-tic)
    print('profile',stat,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(stat,indent=2)+'\n')
def profile(t,L,method,force=False,mode='full',penalty=1.,first=False,ratio=1.):
    K=dline(t,L,method)
    f=min(100.99999,t['f'])
    R=t['P'].sum()*ratio
    x,y,ok=params(R,K,L)
    lo,hi=bounds(K,L,x,y,f,positive_first=first)
    idx=np.flatnonzero(ok&(hi>lo))
    x=x[idx];y=y[idx];a=L[idx];kk=tuple(k[idx]for k in K)
    lo=lo[idx];hi=hi[idx]
    goal,target=prep_goal(t,penalty)
    P=vector(kk,a,x,y,t['Z'],goal,target,f)
    if mode=='G':P[:,4:]=0.
    if mode=='C':P[:,:4]=0.
    if mode=='trade':P[:,4:]*=3.
    pol,N=station(P)
    j,r=rootlist(pol,lo,hi)
    candidates=[np.arange(len(x)),np.arange(len(x)),j,np.arange(len(x))]
    values=[lo,hi,r,np.clip(x/t['X'],lo,hi)]
    if force:
        for pm in spectral_focus(kk,a,x,y,f):
            b,s=rootlist(pm,lo,hi)
            candidates.append(b);values.append(s)
    order=np.concatenate(candidates)
    u=np.concatenate(values)
    kind=np.repeat(np.arange(len(values)),[len(q)for q in values])
    J=tuple(q[order]for q in kk)
    X=x[order]/u;Y=y[order]/(1.-u)
    Z,fc,A,c4=physical(J,X,Y,a[order],f)
    valid=np.isfinite(fc)&np.all(np.isfinite(Z),1)&(X>0.)&(Y>0.)
    if force:valid&=abs(fc)<.099991
    w=np.sum(evaluate(P[order],u)**2,1)
    valid&=np.isfinite(w)
    t0=np.flatnonzero(valid)
    t1=t0[np.argsort(w[t0],kind='stable')]
    k=t1[np.unique(order[t1],return_index=True)[1]]
    return idx[order[k]],kind[k],X[k],Y[k],tuple(z[k]for z in J)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
