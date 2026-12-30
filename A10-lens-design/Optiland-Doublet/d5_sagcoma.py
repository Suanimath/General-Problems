"""A joint physical chart for exact paraxial F/d/C and d-line Seidel terms.
Use f as the length unit and C=f*c2. The physical quantities denoted
S and Q here are -2*f**2*S_phys and -2*f*coma_phys in d5_action.
"""
from d5_homog import *
from d5_sizegrid import geometry
from d5_chord import compile5
from duty import pace
import d5_action as action
def direct(x,L):
    # Independent evaluation with surface weights and chief-ray determinant.
    x=np.atleast_2d(x);f=x[:,8]+100.
    L=np.broadcast_to(L,(len(x),2,3))
    n,m=L[:,:,1].T
    one=np.ones(len(x));zero=np.zeros(len(x))
    a,b,u,v=one,zero,zero,one
    M=[one,n,one,m,one]
    S=zero;Q=zero
    for j in range(4):
        p,q=M[j:j+2]
        c=(u+1.)/((1.-m)*a) if j==3 else f*x[:,j]*.01
        d=zero if j==3 else 10.*x[:,3+j]/f
        k=u+p*c*a;l=v+p*c*b
        ut=u-(q-p)*c*a;vt=v-(q-p)*c*b
        w=a*(u/p**2-ut/q**2)
        S=S+w*k*k;Q=Q+w*k*l
        a=a+d*ut/q;b=b+d*vt/q;u=ut;v=vt
    return np.column_stack((S,Q))
def core0(L,geom):
    rho,H,la,w=np.broadcast_to(geom,(len(L),4)).T
    n,m=L[:,:,1].T
    one=np.ones(len(L));zero=np.zeros(len(L))
    a,b,u,v=one,zero,zero,one
    M=[one,n,one,m]
    S=zero;Q=zero;D=zero;E=zero
    for j,(c,d) in enumerate([(rho,H),(one,w),(la,zero)]):
        p,q=M[j:j+2]
        k=u+p*c*a;l=v+p*c*b
        power=(q-p)*c;t=power/(p*q);j0=p*q*c*c;h=d/q**3
        u=u-power*a;v=v-power*b
        S=S+t*(2*a*a*k*k-j0*a**4)+h*u**4
        Q=Q+t*(a*b*k*k+a*a*k*l-j0*a**3*b)+h*u**3*v
        D=D+t*(a*a*l*l+b*b*k*k-j0*a*a*b*b)+h*u**2*v*v
        E=E+t*(2*a*b*k*l-j0*a*a*b*b)+h*u**2*v*v
        a=a+d*u/q;b=b+d*v/q
    return a,b,u,v,S,Q,D,E
def data(x,L):
    x=np.atleast_2d(x)
    f=x[:,8]+100.;C=f*x[:,1]*.01
    geom=normalized(x);M=core0(L,geom)
    m=L[:,1,1]
    T=(10*x[:,5]/(m*f))*C*(m+M[2]*C)
    return geom,M,C,T
def coeff(M,m,C):
    B,b,Z,v,S,Q,D,E=M;z=Z*C
    w=(m+z)*(m*m+z)/(m*m*(m-1.)**2)
    h=w*(m+z)-z**3/m**2
    g=-1.-(1.+z)*(m+z)/(m*(m-1.))
    return C**3*S+h*B,C**3*Q+h*b+C*g,w
def full(M,m,C,T):
    B,b,Z,v,S,Q,D,E=M;z=Z*C
    p,q,r=coeff(M,m,C)
    s=p+Z*r*T
    c=(q+v*r*T)/C
    k=T/(C*(m+z));A=B+k*z;d=b/C+k*v
    h=r*(m+z)-z**3/m**2
    g=-1.-(1.+z)*(m+z)/(m*(m-1.))
    halfE=E*C+(h*d*d+2.*g*d+1.)/A+k*z*z*v*v/(m*m)
    D=D*C+(h*d*d+2.*g*d+1.+(1.+z)/m)/A+k*z*z*v*v/(m*m)
    return np.column_stack([s,c,D,2.*halfE])
def cubic(M,m,goal):
    B,b,Z,v,S,Q,D,E=M
    H,J=np.broadcast_to(goal,(len(m),2)).T
    t=1./(m*(m-1.)**2)
    return np.column_stack((
      t*m**3-v*H,t*(m**3+m**2+m)*Z+Z*J,
      t*(m**2+m+1.)*Z*Z,t*Z**3+v*S-Z*Q))
def module_source():
    q=Path('d5_quartic.h').read_text()
    return q.split('struct D5Model')[0]+q[q.index('template<int N>'):q.index('D5 int d5roots')]+Path('d5_sagroots.h').read_text()
@lru_cache(None)
def root_kernel(k,device):
    src=module_source()+'\n'+r"""
#ifdef __CUDACC__
extern "C" __global__ void sg_roots(const double*eq,double*res,int*idx,int n,double lo,double hi){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
#else
extern "C" void sg_roots(const double*eq,double*res,int*idx,int n,double lo,double hi){
    for(int j=0;j<n;j++){
#endif
    int r=scan5<N5>(eq+j*(N5+1),lo,hi,res+j*N5);idx[j]=r;
#ifndef __CUDACC__
    }
#endif
}
""".replace('N5',str(int(k)))
    if device:
        import cupy as cp
        assert not host
        return cp.RawKernel(src,'sg_roots',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    f=compile5('sagroots%d'%k,src).sg_roots
    f.argtypes=[ct.c_void_p]*3+[ct.c_int,ct.c_double,ct.c_double];f.restype=None
    return f
def proots(P,lo=-25.,hi=25.,device=None):
    if device is None:device=not host
    n,k=P.shape;k-=1
    f=root_kernel(k,device);x=np.ascontiguousarray(P,float)
    if device:
        import cupy as cp
        a=cp.asarray(x);b=cp.zeros((n,k));c=cp.zeros(n,np.int32)
        for j in range(0,n,24576):
            count=min(n-j,24576);pace(cp)
            f(((count+63)//64,),(64,),(a[j:],b[j:],c[j:],np.int32(count),np.float64(lo),np.float64(hi)))
        r=b.get();count=c.get()
    else:
        r=np.zeros((n,k));count=np.zeros(n,np.int32)
        f(x.ctypes.data,r.ctypes.data,count.ctypes.data,n,lo,hi)
    row,col=np.nonzero(np.arange(k)[None,:]<count[:,None])
    return row,col,r[row,col]
def inverse(L,geom,goal,lo=-25.,hi=25.):
    M=core0(L,geom);m=L[:,1,1]
    p=cubic(M,m,goal)
    i,j,C=proots(p,lo,hi)
    W=[a[i]for a in M];s,q,w=coeff(W,m[i],C)
    B,b,Z,v=W[:4]
    H,J=np.broadcast_to(goal,(len(m),2))[i].T
    with np.errstate(all='ignore'):
        T=((H-s)*Z+(C*J-q)*v)/((Z*Z+v*v)*w)
        Y=fromct(L[i],np.broadcast_to(geom,(len(L),4))[i],B,Z,C,T)
    return i,j,Y
def check(tag='d5_sagcheck',n='24000'):
    x,I,_,_=pools();ids=np.where((abs(x[:,1])>.08)&(abs(x[:,1])<19.))[0]
    ids=np.random.default_rng(9129).choice(ids,min(len(ids),int(n)),replace=False)
    a,k,ss=load('d5_bestApex');x=np.vstack([a,x[ids]]);I=np.vstack([k,I[ids]])
    f=x[:,8]+100.;L=G[I];geom,M,C,T=data(x,L)
    true=action.moments(x,I)[0][:,:4]*(-2.)*np.column_stack([f*f,f,np.ones((len(f),2))])
    form=full(M,L[:,1,1],C,T)
    indep=direct(x,L)
    er=abs(true-form)/(1.+abs(true))
    eachop=(abs(indep-true[:,:2])/(1.+abs(indep))).max(0)
    print('reference',C[0],T[0],true[0],form[0],indep[0],flush=True)
    print('algebra',np.max(er,axis=0),'weights',eachop,flush=True)
    assert er.max()<1.e-7 and eachop.max()<1.e-7
    i,j,Y=inverse(L,geom,true[:,:2])
    z=recover(Y,I[i],f[i])
    err=np.max(abs(z[:,:6]-x[i,:6])/(1.+abs(x[i,:6])),axis=1)
    best=np.full(len(x),np.inf);np.minimum.at(best,i,err)
    q=np.quantile(best,[.5,.9,.99,.999,1.]);good=viable(Y,I[i],f[i])
    others=int(sum((err>1.e-5)&good))
    print('inverse',len(x),len(i),q,'reference',best[0],'other',others,flush=True)
    assert q[2]<1.e-6 and best[0]<1.e-9
    rec=dict(count=len(x),seed=9129,signature=hashlib.sha256(module_source().encode()).hexdigest(),algebra=er.max(0).tolist(),
         ranges=q.tolist(),independent=eachop.tolist(),roots=len(i),viable_others=others,err0=float(best[0]),
         anchor=dict(ct=[C[0],T[0]],terms=true[0].tolist(),equation=cubic(M,L[:,1,1],true[:,:2])[0].tolist(),
                     all_y=Y[i==0].tolist()))
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
