"""Three-line algebra, exact thin separated-gap contrast and its quintic profile.

This is a paraxial check and ordering heuristic, not a bound on any thick
doublet. All inputs are the competition's own F/d/C data, in binary64.
"""
from pathlib import Path
import numpy as np, json, sys
from r2_extended import extend
extend()
from base import G,S,V,load,unique,names
from d5gc_buch import coefficients,omega
def det(a,b):return a[:,0]*b[:,1]-a[:,1]*b[:,0]
def dot(a,b):return np.sum(a*b,axis=1)
def contact(P,eta):
    x,y=eta[P].transpose(1,0,2)
    f,c=omega()[[0,2]]
    return abs(f*c*det(x,y)/((x[:,0]-y[:,0])+(f+c)*(x[:,1]-y[:,1])))
def colors(P):
    L=G[P];J=(L[:,:,[0,2]]-L[:,:,1,None])/(L[:,:,1,None]-1.)
    return J[:,0],J[:,1]
def close_axis(P):
    x,y=colors(P)
    b=(x[:,0]/y[:,0]-x[:,1]/y[:,1])/(x[:,0]-x[:,1])
    a=b*x[:,0]-x[:,0]/y[:,0]
    with np.errstate(divide='ignore',invalid='ignore'):
        p=1./(1.+a+b);g=b/(1.-p);u=1.-p*g;q=(1.-p)/u
    return p,q,g,u,b
def thin_rows(P,p,q,g,u):
    x,y=colors(P)
    p1=p[:,None]*(1.+x);q1=q[:,None]*(1.+y)
    A=1.-p1*g[:,None]
    C=-p1-A*q1
    alpha=A+u[:,None]*C
    beta=g[:,None]+u[:,None]*(1.-g[:,None]*q1)-1.
    return alpha,beta
def weights(f):
    return 6.25**2/6., f*f*np.mean(np.tan(np.deg2rad([0.,1.5,3.]))**2)
def profile(P,f,extra=False):
    """Restrict to p<=0, q>0, g>=0. b=g(1-p)>=0. p=0 is a closure point.
    For fixed b, the vector A of F,C pupil transfer at the d image is
        A = -y + p * ((1+b)*y - x + b*x*y),
        B - 1 = -b*y,
    with y the relative dispersion of the rear element. Eliminate p by a
    scalar least-squares projection. Its stationary equation in b is quintic.
    """
    from d5_sagcoma import proots
    W,H=weights(f)
    x,y=colors(P);X=y-x;Y=y*(1.+x)
    m=H*(dot(y,y)/3.-np.sum(y,axis=1)**2/9.)
    r,s=det(y,X),det(y,Y)
    c,d,e=dot(X,X),dot(X,Y),dot(Y,Y)
    q0,q1=s*c-r*d,s*d-r*e
    poly=np.column_stack([W*r*q0,W*(r*q1+s*q0)+m*c*c,W*s*q1+4.*m*c*d,
                          m*(4*d*d+2*c*e),4*m*d*e,m*e*e])
    def at(X,y,b,M):
        p=np.minimum(0.,dot(X,y)/dot(X,X))
        R=X*p[:,None]-y
        return W*dot(R,R)+M*b*b,p
    B=np.zeros(len(P))
    E,p=at(X,y,B,m)
    upper=np.sqrt(E/m)
    Q=poly*upper[:,None]**np.arange(6)
    i,j,t=proots(Q,0.,1.,False)
    b=t*upper[i]
    val,k=at(X[i]+b[:,None]*Y[i],y[i],b,m[i])
    for ell in range(5):
        keep=(j==ell)&(val<E[i]);row=i[keep]
        E[row]=val[keep];B[row]=b[keep];p[row]=k[keep]
    if not extra:return E
    g=B/(1.-p);u=1.-p*g;q=(1.-p)/u
    return E,p,q,g,u,B
def test(tag='d5gc_thin'):
    # Condition-independent discrepancy and an absolute near-collision check.
    eta=coefficients();count=0;err=0.;terr=0.;mabs=0.;eps=0.
    chosen=np.asarray(unique)[np.argsort(V[unique])]
    for j,h in enumerate(chosen[:-1]):
        y=chosen[j+1:];p=np.column_stack([np.full(len(y),h),y])
        q=contact(p,eta)
        direct=np.abs((S[h]-S[y])/(V[h]-V[y]))
        err=max(err,float(np.max(abs(q-direct))))
        terr=max(terr,float(np.max(abs(q-direct)*np.abs(V[h]-V[y]))))
        eps=max(eps,float(np.max(abs(q-direct)/np.maximum(1.e-9,direct))))
        count+=len(y)
    assert terr<1.e-10 and count==len(chosen)*(len(chosen)-1)//2
    rng=np.random.default_rng(4790637)
    I=rng.choice(chosen,(8192,2));P=I[V[I[:,0]]<V[I[:,1]]]
    f=101.
    E,p,q,g,u,b=profile(P,f,True)
    A,B=thin_rows(P,p,q,g,u)
    W,H=weights(f)
    direct=W*dot(A,A)+H*(dot(B,B)/3.-np.sum(B,axis=1)**2/9.)
    diff=float(np.max(abs(E-direct)))
    assert diff<1.e-11
    x,y=colors(P)
    # Compare against a deterministic grid in b over the only region where
    # the lateral contribution can be smaller than the contact candidate.
    M=H*(dot(y,y)/3.-np.sum(y,axis=1)**2/9.)
    z=y-x
    t=np.minimum(0.,dot(z,y)/dot(z,z))
    D=t[:,None]*z-y
    upper=np.sqrt(W*dot(D,D)/M)
    grid=np.full(len(P),np.inf)
    for beta in np.linspace(0.,1.,257):
        r=beta*upper
        z=y-x+r[:,None]*y*(1.+x)
        t=np.minimum(0.,dot(z,y)/dot(z,z))
        D=t[:,None]*z-y
        grid=np.minimum(grid,W*dot(D,D)+M*r**2)
    worst=float(np.max(E-grid))
    assert worst<1.e-15
    p,q,g,u,b=close_axis(P)
    keep=(abs(p)<100.)&(abs(q)<100.)&(abs(g)<100.)&(abs(u)<100.)
    A,B=thin_rows(P[keep],p[keep],q[keep],g[keep],u[keep])
    expected=-b[keep,None]*y[keep]
    mismatch=max(float(np.max(abs(A))),float(np.max(abs(B-expected))))
    assert mismatch<1.e-10
    out=dict(pairs=count,max_abs_secondary=err,max_abs_leverage_scaled=terr,max_rel_with_floor_1e9=eps,
      profiled=len(P),profile_identity=diff,max_above_grid=worst,axis_checked=int(sum(keep)),
      axis_or_lateral_max_abs=mismatch,examples=[])
    for key in ('r3fit90172','r3fit90103','d5_bestApex'):
        x0,i,s0=load(key);P=i[None];f=x0[8]+100.
        p,q,g,u,b=close_axis(P)
        AL,BL=thin_rows(P,p,q,g,u)
        W,H=weights(f)
        Eb=H*(dot(BL,BL)/3.-np.sum(BL,axis=1)**2/9.)
        E,p0,q0,g0,u0,b0=profile(P,f,True)
        out['examples'].append(dict(key=key,ids=[names[k]for k in i],
            perfect_axial=[float(z[0])for z in (p,q,g,u,b)],
            branch_possible=bool(p[0]<0. and q[0]>0. and g[0]>=0. and u[0]>0.),
            exact_axial_lateral_proxy=float(Eb[0]/.0004),
            optimum=[float(z[0])for z in (p0,q0,g0,u0,b0)],
            optimum_proxy=float(E[0]/.0004)))
    print('contact pairs',count,err,terr,'profile comparison',worst,flush=True)
    for t in out['examples']:print(t,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
