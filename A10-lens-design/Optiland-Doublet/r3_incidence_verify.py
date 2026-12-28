"""Verify GPU lifted roots, weighted length stationary points, real-ray centring."""
from r3_line import *
from r3_bend import small,direct as direct_image
from r3_junction import identify
from r3_pencil import para
from r3_contact import Contact
from base import measure
from hashlib import sha256


def physical(v,g):
    i=g[:,1]
    e,u,W=v[17:20];x,r,z=v[[23,3,4]];a,b,A=v[20:23]
    n,m=i
    f=100.999997
    c=np.array([x/(1.-n),(r-x)/(n-1.)/a,(r-z)/(m-1.)/b,-(z+1.)/(m-1.)/A])/f
    t=np.array([e*n,u,W*m,A])*f
    ax=[]
    for j in [0,2]:
        h=1.;p=0.
        for k,(l,w) in enumerate(zip([1.,g[0,j],1.,g[1,j]],[g[0,j],1.,g[1,j],1.])):
            p-=(w-l)*c[k]*h
            if k<3:h+=p*t[k]/w
        ax.append(-h/p)
    t[3]+=.1*v[13]
    U=Contact(c,t,g,f)
    U.panels(small());P=U.actual(*U.forward(U.q))
    # Each positive-x entry also represents its reflected ray at -x.
    # Their horizontal centroid vanishes even if the stored half does not.
    pos=P[0].copy()
    pos[...,1]=U.center(P[0])[...,1]
    rms=U.norm(pos)*f*1.e3
    return abs(v[1]-rms)/(1.+rms),abs(v[2]-(ax[0]-ax[1]))


def test(tag='r3incidence_probe'):
    record=read('runs/'+tag+'.json')
    orig=Path('runs/'+tag+'.npz')
    assert record['sha256']==sha256(orig.read_bytes()).hexdigest()
    dat=np.load(orig)
    p,y,v,c,R=[dat[k] for k in ('pairs','input','raw','counts','probe')]
    assert len(p)==record['samples']
    assert (c[:,0,0]==R[:,13]).all()
    assert np.array_equal(c[:,:,1]>0,v[:,:,0]<1.e29)
    n=G[p[:,0],1];m=G[p[:,1],1];q=V[p[:,0]]/V[p[:,1]]
    # Independent substitution at every bracketed real root.
    j,k=np.where(np.arange(6)[None,:]<R[:,13,None]);z=R[j,7+k]
    x,E,b,U,Z,S,F,C=y[j].T;a=1+x*E
    N,M,Q=n[j],m[j],q[j]
    t=Q*b-a
    r=(Z-x*x*E/N-Q*b-Q*U*z*(1.+z/M))/t
    A=b+z*U
    terms=np.array([x**3/(N*(1.-N))**2,a*(r-x/N**2)*((N*r-x)/(N-1.))**2,
         b*(z/M**2-r)*((M*r-z)/(M-1.))**2,-A*(1.+z/M**2)*((M+z)/(M-1.))**2])
    ratio=np.abs(terms.sum(0)-S)/(1.+np.abs(terms).sum(0))
    assert np.max(ratio)<5.e-7
    # Verify proposals with direct surface moments, and an independent
    # propagation/intersection route before any least-squares refinement.
    cases=[];counts=[]
    for P,T,X in [(dat['fixture_P'],dat['fixture_params'],dat['fixture_raw']),(p,y,v)]:
        made=np.argwhere(X[:,:,0]<1.e29)
        counts.append(len(made))
        if len(made)>320:made=made[np.random.default_rng(28199).choice(len(made),320,replace=False)]
        for i,mode in made:
            vals=X[i,mode];g=G[P[i]];n,m=g[:,1]
            q=V[P[i,0]]/V[P[i,1]]
            h=vals[17:20];mom=vals[[23,3,4]]
            K,F,L,D=direct(n,m,q,*mom,*h)
            err=np.max(abs(K-T[i,4:6]))
            rz,fc=physical(vals,g)
            step=0.
            if mode:
                w=1.5/(V[P[i,0]]*(6.25/100.999997)**2)**2
                loss=np.array([w,1.])@((F-T[i,6:8])**2)
                step=abs(loss-vals[5])/(1.+loss)
            cases.append([err,rz,fc,step])
    size=np.max(cases,axis=0)
    print('max',np.max(ratio),size,'sample counts',counts)
    assert np.all(size<[1.e-6,5.e-8,5.e-9,1.e-6])
    tab=dict(sha256=record['sha256'],roots=len(z),backward_error=float(np.max(ratio)),
          optical=counts,checked=len(cases),worst=size.tolist())
    Path('runs/r3incidence_check.json').write_text(json.dumps(tab,indent=2)+'\n')


if __name__=='__main__':test()

