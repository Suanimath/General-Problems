"""Air space inverse chart from a Fourier-colour target and two incident
phase-space coordinates. The regular inverse is rational (one linear solve).
The forward check uses three independent small changes in the ray matrices.
"""
from d5_angular import *
from fractions import Fraction as Q
def chart_forward(x,L):
    # Compute the incidence basis at the second vertex directly, and
    # differentiate the complete transfer with respect to two indices.
    x=np.atleast_2d(x);f=x[:,8]+100.
    L=np.broadcast_to(L,(len(x),2,3));n,m=L[:,:,1].T
    c1,c2,c3=(x[:,:3]*f[:,None]*.01).T
    a=(x[:,3:6]*10./f[:,None])
    V1,V2=((L[:,:,1]-1.)/(L[:,:,0]-L[:,:,2])).T
    H=np.zeros((len(x),2),complex);P=H.copy()
    H[:,0]=1.;P[:,1]=1.
    K=incidence(x,L)[:,1,:];la=c3/c2;delta=1.+a[:,1]*c3-la
    eps=1.e-22
    pert=L[:,:,1]+(1j*eps)*(L[:,:,0]-L[:,:,2])
    for j in range(4):
        if j<3:c=[c1,c2,c3][j]
        else:
            A=H[:,0].real.copy()
            c=(1.+P[:,0].real)/((1.-m)*A)
        u=pert[:,j//2,None]
        P=P-((1.-u) if j%2 else (u-1.))*c[:,None]*H
        if j<3:H=H+a[:,j,None]*P/(1. if j%2 else u)
    G=((H+A[:,None]*P).imag)/eps
    return np.column_stack([K,la,delta,G])
def algebra(n,m,q,V2,K,L,la,de,Z,U):
    # Scalar or vector implementation. No divisions by u,z,k or by
    # curvature difference. At c2=0 and c3=0 use the product chart.
    s=n-1;t=m-1;v=(1+s*L)/n;r=v-1
    G=(de+la-1)/la
    v3=v-t*la*(r/s+G*v)
    zu=1-t*la*(G-1);zc=-t*la*K
    eta=t*la*(1+s*G)-s
    ell=r*K/n
    a=q*v3-1+zu*U*V2
    b=1+v3*Z*V2-zc*U*V2-q*ell*eta
    u=b/a
    c2=v*K-L*u;c3=la*c2;c1=K-n*u/s
    x=-s*c1;z=zu*u+zc
    g=G/c2;h=r/(s*c2);B=(K+(G-1)*u)/c2
    el=ell/c2;b3=(r/s+G*v)/c2
    yz=q*(u+x*el)-B*(1+u)-Z*V2
    yv=q*el-b3*(1+u)-U*V2
    T=(yz*z+yv*v3)/(z*z+v3*v3)
    k=T*m/(m+z);A=B+k*z
    c4=-(1+z)/(t*A)
    return (h,g,k,z,A,c1,c2,c3,c4,a),(u,T,eta,el,yz-z*T,yv-v3*T)
def inverse_chart(chart,L):
    n,m=L[:,:,1].T
    V1,V2=((L[:,:,1]-1.)/(L[:,:,0]-L[:,:,2])).T
    with np.errstate(all='ignore'):p,stats=algebra(n,m,V2/V1,V2,*chart.T)
    return np.column_stack(p),np.column_stack(stats)
def exact_forward(shape,n,m,d1,d2):
    # Pure rational two-column ABCD with two tangent columns transported
    # by the product rule. Independent of the K,L material identity.
    c1,c2,c3,t,g,tt=shape
    one=Q(1);zero=Q(0)
    a=[one,zero];p=[zero,one];aa=[zero,zero];pp=[zero,zero]
    for j in range(4):
        if j==1:K,L=[u+n*c2*v for u,v in zip(p,a)]
        N,M,delta=[(one,n,d1),(n,one,-d1),(one,m,d2),(m,one,-d2)][j]
        if j==3:
            A=a[0];c=-(1+p[0])/((m-1)*A)
        else:c=(c1,c2,c3)[j]
        pp=[v-c*((M-N)*b+delta*q)for q,b,v in zip(a,aa,pp)]
        p=[v-c*(M-N)*q for q,v in zip(a,p)]
        if j<3:
            length=[t,g,tt][j]
            aa=[x+length*(q/M-(delta if not j%2 else zero)*v/M**2)
                        for x,q,v in zip(aa,pp,p)]
            a=[x+length*v/M for x,v in zip(a,p)]
    Z,U=[x+A*v for x,v in zip(aa,pp)]
    return K,L,c3/c2,1+g*c3-c3/c2,Z,U
def exact_tests(count=2000):
    rng=np.random.default_rng(75125);deg=0;got=0
    for j in range(count):
        n,m=[1+Q(int(z),100)for z in rng.integers(39,105,2)]
        d,e=[Q(int(z),10000) for z in rng.integers(30,380,2)]
        V1=(n-1)/d;V2=(m-1)/e
        a,b,c=[Q(int(z),10)for z in rng.integers(-100,101,3)]
        if not b:b=Q(3)
        if not c:c=Q(-2)
        t,g,T=[Q(int(z),100)for z in rng.integers(1,220,3)]
        if j%3==0:g=Q(0)
        if j%5==0:c=b
        try:
            args=exact_forward([a,b,c,t,g,T],n,m,d,e)
            y,u=algebra(n,m,V2/V1,V2,*args)
        except ZeroDivisionError:deg+=1;continue
        assert list(y[:3])==[t/n,g,T/m]and list(y[5:8])==[a,b,c]
        assert u[-2]==u[-1]==0
        got+=1
    return dict(seed=75125,tests=count,regular=got,degenerate=deg)
def verify(tag='d5_airinv',num='2000'):
    t=time.monotonic();exact=exact_tests(int(num))
    print('rational',exact,flush=True)
    x,i,_,_=pools()
    # Distinct archive solutions and random excursions all use genuine
    # spectra. Ignore singular third surfaces with vanishing curvature.
    base,ix,s=load('d5_bestApex')
    j=np.flatnonzero((abs(x[:,1])>.005)&(abs(x[:,2])>.005))
    j=np.random.default_rng(227).choice(j,min(20000,len(j)),replace=False)
    x=np.vstack([base,x[j]]);i=np.vstack([ix,i[j]])
    y=chart_forward(x,G[i])
    h,z=inverse_chart(y,G[i])
    a=recover(h,i,x[:,8]+100.)
    err=np.max(abs(a[:,:6]-x[:,:6])/(1+abs(x[:,:6])),1)
    comp=target(x,i)
    error=np.abs(comp[:,4:6]-y[:,4:])
    print('anchor',y[0],h[0],err[0],error[0],flush=True)
    print('max',len(x),err.max(),error.max(0),np.min(abs(h[:,9])),flush=True)
    assert err[0]<1.e-11 and np.quantile(err,.999)<1.e-6 and error.max()<1.e-7
    result=dict(exact=exact,archive=len(x),chart=y[0].tolist(),geometry=h[0].tolist(),
           max_error=float(np.max(err)),quantile_error=np.quantile(err,[.5,.95,.999,1.]).tolist(),
           other_method_error=error.max(0).tolist(),anchor_error=float(err[0]),seed=227,
           all_above_1e8=int(sum(err>1.e-8)),wall=time.monotonic()-t)
    Path('runs/'+tag+'.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
