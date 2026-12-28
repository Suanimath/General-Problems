"""From Snell to an integrable finite-radius sine condition. Field
differentials are exact on the axial fan. The optimization of transverse
momentum with axial heights held fixed is a diagnostic relaxation.
"""
from r3_boundary import *
from numpy.polynomial import Legendre as Leg
from numpy.polynomial.legendre import legvander


def axial(c,t,g,x):
    q=6.25*np.sqrt(x[None,:]);Y=q.copy()
    p=np.zeros_like(q);w=np.ones_like(q)
    # Each vector has two columns for input translation and input momentum.
    hs,ht=np.stack((np.ones_like(q),np.zeros_like(q)),axis=-1),None
    ht=hs.copy()
    vs=hs[...,::-1].copy();vt=vs.copy()
    glass=(1.,g[0,:,None],1.,g[1,:,None],1.)
    before=0.
    for j in range(4):
        n,m=glass[j:j+2]
        I=p+c[j]*Y*w
        r=np.sqrt(n*n-I*I);d=np.sqrt(m*m-I*I)
        ci,co=(r/n)[...,None],(d/m)[...,None]
        K=d-r
        step=c[j]*Y**2/(w-c[j]*Y*p+r)
        y=Y+p*step;z=w*step
        dr=((before+z)/w)[...,None]
        hs=hs+dr*vs;ht=ht+dr*vt
        vs=vs-(c[j]*K)[...,None]*hs
        vt=ci*vt/co-(c[j]*K)[...,None]*ht/(ci*co)
        ht=ht*co/ci
        p,w=p-c[j]*K*y,w+K*(1-c[j]*z)
        before=t[j]-z
        Y=y+before*p/w
    dr=(before/w)[...,None]
    hs=hs+dr*vs;ht=(ht+dr*vt)/w[...,None];vt=vt*w[...,None]
    A,B,C,D=[np.stack((s[...,j],v[...,j]),axis=0) for s,v in [(hs,ht),(vs,vt)]for j in (0,1)]
    assert np.max(abs(A*D-B*C-1.))<1.e-12
    assert np.max(abs(A[0]*q-Y))<1.e-11 and np.max(abs(C[0]*q-p))<1.e-13
    return A,B,C,D


def independent(k,x,delta):
    lens=System(report(k))
    u=np.sqrt(x);z=u*0.
    q=np.stack((np.r_[u,z],np.r_[z,u]))
    ys=[];ps=[]
    for tag in [-2.,-1.,1.,2.]:
        ang=np.rad2deg(np.arcsin(delta*tag))
        Y=np.array([lens.trace(ang,j,q)[0]for j in range(3)])
        plane=lens.z[-1]
        lens.z[-1]+=50.
        Z=np.array([lens.trace(ang,j,q)[0]for j in range(3)])
        lens.z[-1]=plane
        slope=(Z-Y)/50.
        p=slope[:,1]/np.sqrt(1.+np.sum(slope*slope,axis=1))
        ys.append(Y[:,1]);ps.append(p)
    def diff(t):
        a=(t[0]-8*t[1]+8*t[2]-t[3])/(12.*delta)
        return np.stack(np.split(a,2,axis=-1))
    return diff(ys),diff(ps)


def proj(x,w,S,T,degree):
    # Minimize .5 integral (Y-S)^2 + (Y+2xY'-T)^2 on x in [0,1].
    V=legvander(2*x-1,degree)
    D=np.column_stack([Leg.basis(k,domain=[0.,1.]).deriv()(x) for k in range(degree+1)])
    W=V+2*x[:,None]*D
    mat=np.concatenate((V,W))
    weight=np.tile(np.sqrt(w),2)[:,None]
    rhs=np.concatenate((S,T),axis=-1).T
    coef=np.linalg.lstsq(mat*weight,rhs*weight,rcond=1.e-13)[0]
    residual=mat@coef-rhs
    assert abs((mat*weight).T@(residual*weight)).max()<1.e-9
    return [Leg(c,domain=[0.,1.]) for c in coef.T],(residual**2*weight**2).sum(axis=0)/2.


def continuum_trial():
    from numpy.polynomial import Polynomial
    r=np.random.default_rng(3015)
    x,w=np.polynomial.legendre.leggauss(32);x=(1+x)*.5;w=w*.5
    a=r.normal(size=(2,3,7))
    a[1,:,0]=a[0,:,0]
    S,T=np.polynomial.polynomial.polyval(x,a.transpose(2,0,1))
    fit,res=proj(x,w,S,T,6)
    j=np.arange(1,7)
    y=((2.*j+1)*a[1,:,1:]-a[0,:,1:])/(4*j*(j+1))
    u=np.sum(a/(2.*np.arange(1,8)),axis=(0,2))-y.sum(axis=1)
    cc=np.column_stack((u,y))
    error=max(np.max(abs(v(x)-Polynomial(c)(x)))for v,c in zip(fit,cc))
    assert error<1.e-11
    return error


def analyze(label,nodes=32,degree=10):
    c,t,g=data(label)
    x,w=np.polynomial.legendre.leggauss(nodes);x=.5*(1.+x);w=.5*w
    A,B,C,D=axial(c,t,g,x)
    second,ang=independent(label,x,2.e-5)
    eb=np.max(abs(B-second));ed=np.max(abs(D-ang))
    assert eb<1.e-7 and ed<1.e-8
    S,T=A*D-1.
    fit,res=proj(x,w,S,T,degree)
    s=A*D/C
    b=-1./C
    def power(y):return np.mean((y*y)@w)
    def centre(y):return y-(y@w).mean()
    eps=abs(s+b-B).max()
    assert eps<1.e-10
    energy=[power(centre(q)) for q in [b,s,B]]
    energy.insert(2,energy[2]-energy[0]-energy[1])
    f=System(report(label)).efl
    f0=-fit[1](0.)*f
    # A common scale fits the d-line Gaussian power (C_d(0)=-1/f).
    Y=np.array([v(x)for v in fit])
    Z=np.array([v(x)+2.*x*v.deriv()(x) for v in fit])
    assert np.max(abs(.5*((Y-S)**2+(Z-T)**2)@w-res))<1.e-12
    on=np.sqrt(np.mean((A[0]**2*x)@w))*6250.
    # This response residual is in C-weighted units, not the RMS spot score.
    orig=.5*np.sum(((C*f0-(A*D-1.))**2)@w,axis=0)
    diff=B[0]-B[1]
    s2=np.sin(np.deg2rad([0.,1.5,3.]))**2
    source=np.array(energy)*s2.mean()*1.e6
    desc=dict(key=label,degree=degree,nodes=nodes,axis_um=on,
        finite_difference_B=eb,finite_difference_D=ed,identity_error=eps,
        small_field_sine_um2=source.tolist(),f0_mm=f0,feasible_original_weighted=orig.tolist(),
        relaxed_weighted=res.tolist(),meridional_anisotropy_rms_mm=np.sqrt(np.mean((diff*diff)@w))*.5,
        coef=[y.coef.tolist() for y in fit])
    print(label,'B,D',eb,ed,'sine,defocus,cross,total',np.round(source,6),'f0',f0,'rel',res.mean()/orig.mean())
    return desc


if __name__=='__main__':
    err=continuum_trial()
    vals=[analyze(k)for k in ['r3focus','r2pair01','r3split0','r3split1','r2fit180','r3_cubic_collimated']]
    vals.extend(analyze('r3focus',q,r) for q,r in ((16,6),(48,12)))
    Path('runs/r3sine.json').write_text(json.dumps(dict(polynomial_test=err,records=vals),indent=2)+'\n')
