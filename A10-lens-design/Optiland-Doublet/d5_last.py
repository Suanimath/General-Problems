"""Exact terminal sphere via the ray's conserved moment about its centre.
No intersection points of surface 4 are used in the image prediction.
"""
from d5_skew import *
from scipy.optimize import minimize_scalar
import time

def pencil(u,f):
    a=u['B'][1];c=u['C'][1];m=u['L'][1,1]
    v=(1.-m)/(c+1./f)
    u['R']=P([a*v,c*v/m])
    u['O']=u['R']+P([0.,1.])
    return u

def shoot(u,T,B=None,details=False):
    # P, K: incident optical momentum and angular momentum / radius.
    H,Z,R=lines(u,T)
    L=np.concatenate([np.stack((H[...,1],-H[...,0]),axis=-1),Z[...,None]],axis=-1)
    mom=np.concatenate([u['t'],u['W'][...,None]],axis=-1)
    m=u['L'][1,None,:,None]
    K=L/R
    sq=np.sum(K*K,axis=-1)
    tt=np.sqrt(1.-sq);ii=np.sqrt(m*m-sq)
    coef=(1.-m*m)/(tt+ii)
    d=pr.multiply(1./(m*m),pr.multiply(sq+tt*ii,mom)+pr.multiply(coef,np.cross(K,mom)))
    W=d[...,2];t=d[...,:2]
    slope=t/W[...,None]
    intercept=(H-R*t)/W[...,None]
    # Subtract centroids, then eliminate a single sensor plane if requested.
    A,C=pr.flatten(intercept,u['w'])
    D,F=pr.flatten(slope,u['w'])
    if B is None:B=-(A@D)/(D@D)
    v=A+B*D
    if not details:return v,B
    # Orthogonal decomposition using the invariant meridional planes.
    residual=intercept+B*slope-(C+B*F)[:,None,None]
    k=np.sqrt(pr.vdot(H,H))
    hh=H/np.maximum(k[...,None],1.e-15)
    rad=pr.vdot(hh,residual)
    skew=hh[...,1]*residual[...,0]-hh[...,0]*residual[...,1]
    q=pr.multiply(B-R,np.array([0.,0.,1.]))[None,:]+np.pad(C+B*F,((0,0),(0,1)))
    q=q[:,None,None,:]
    jnorm=np.sqrt(pr.vdot(L,L))
    jo=L/np.maximum(jnorm[...,None],1.e-12)
    perp=pr.vdot(q,jo)
    tang=pr.vdot(q,np.cross(d,jo))-jnorm
    err3=pr.vdot(np.cross(q,d)-L,np.cross(q,d)-L)
    def norm2(x):return np.sum(x*x*u['w'],axis=(1,2))/.06**2
    pix=intercept+B*slope
    return dict(score=v@v,B=B,image=pix,raw=v,mu=C+B*F,radial=norm2(rad),skew=norm2(skew),
          plane=norm2(perp),within=norm2(tang),dist3=np.sum(err3*u['w'])/.06**2,
          norm_error=np.max(abs(1.-pr.vdot(d,d))),sine=float(np.max(sq)))

def focus(u,T):
    a=u['B']+T*u['C']/u['L'][1]
    c=u['C']+(u['L'][1]-1.)*a/u['R'](T)
    return -a/c

def fit_color(u,diff=.0):
    # D_F - D_C = diff where D=-A/C. Return every real candidate, not
    # necessarily with a physical thickness, finite focus or valid caps.
    A=[P([a,c/m])for a,c,m in zip(u['B'],u['C'],u['L'][1])]
    M=[c*u['R']+(m-1.)*a for a,c,m in zip(A,u['C'],u['L'][1])]
    value=(A[2]*M[0]-A[0]*M[2])*u['R']-diff*M[0]*M[2]
    if diff==0.:value=A[2]*M[0]-A[0]*M[2]
    return sorted([float(x.real)for x in value.roots() if abs(x.imag)<1.e-8])

def bins(u,limit=.1):
    # Break the ray of positive thicknesses at exact paraxial poles and
    # colour boundaries. No upper track cutoff. Floating-point root finder.
    roots=[2.,np.inf]
    for diff in [-limit,limit]:roots+=fit_color(u,diff)
    roots+=list(u['R'].roots())
    for a,c,m in zip(u['B'],u['C'],u['L'][1]):
        roots+=list((c*u['R']+(m-1.)*P([a,c/m])).roots())
    t=np.array(sorted(set(float(v)for v in roots if v>=2.)))
    intervals=[];degenerate=[]
    for lo,hi in zip(t,t[1:]):
        if hi-lo<1.e-11*max(1.,lo):
            # Near-coincident breakpoint pairs cannot be classified by doubles.
            degenerate.append([lo,hi]);continue
        y=(lo+hi)/2 if np.isfinite(hi)else lo+max(10.,lo)
        F=focus(u,y)
        if abs(F[0]-F[2])<limit:intervals.append((lo,hi))
    u["unresolved"]=degenerate
    return intervals
def scan(key,detail=True):
    x,i,s=load(key)
    u=family(x,G[i],s,16,64)
    T=x[5]*10
    f=100+x[-1]
    g=focus(u,T)
    D=g[1]+x[6]*.1
    res=shoot(u,T,D,True)
    z=np.r_[x[:6],x[-1],np.zeros(7),float(s==0)]
    a,Y,h,df,_,_=pr.residual(z,G[i],16,64,x[6]*.1,True)
    err=float(np.max(abs(res['image']-Y)))
    assert err<2.e-10 and abs(res['score']-a@a)<1.e-10 and res['norm_error']<1.e-12
    assert abs(sum(res['radial']+res['skew'])-res['score'])<1.e-11
    assert abs(sum(res['plane']+res['within'])-res['dist3'])<1.e-11
    val={k:(v.tolist() if isinstance(v,np.ndarray)else v)for k,v in res.items()if k not in ['raw','image','mu']}
    intervals=bins(u)
    d=dict(key=key,i=[names[j]for j in i],s=int(s),T=T,F=f,reconstruction=err,
          power_at_0=fit_color(u),color_unresolved=u["unresolved"],color_intervals=[[l,r if np.isfinite(r)else None]for l,r in intervals],**val)
    print(key,'maxdiff',format(err,'.3g'),'radial',round(sum(res['radial']),8),'skew',round(sum(res['skew']),8),
          'colour bands',np.round(intervals,3).tolist(),flush=True)
    return d
def main(tag='d5_last'):
    jobs=['d4plane10','d5_twins_near','d5_twins_fold','d5_twins_far','d5_twins_same_six','d4plane0','d5_bestLift','d5_bestA','d4exp2','d4sag']
    a=[scan(k)for k in jobs if Path('models/'+k+'.json').exists() and load(k)[2]in(0,10)]
    Path('runs/'+tag+'.json').write_text(json.dumps(a,indent=1)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
