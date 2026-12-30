"""Orthogonal coefficients at the actual finite aperture. Fixed centroid and
detector throughout. No per-wavelength focus or centroid is used in scoring.
"""
from d5_map import *
from d4_native import nodes
from functools import lru_cache
from r3_moments import surfaces

@lru_cache(None)
def base(n,m):
    h=nodes(n,m)
    x,y=h[None,None,:,:2].transpose(3,0,1,2)
    w=np.sqrt(h[None,None,:,2])/.06
    r=x*x+y*y
    ang=np.sin(np.deg2rad(np.array([0.,1.5,3.])))[:,None,None]
    l=np.array([1.,0.,-1.])[None,:,None]
    u=np.array([1.,-2.,1.])[None,:,None]
    c=np.ones((3,3,len(h)))
    def vec(x,y):return np.stack((x*c*w,y*c*w),-1).ravel()
    B=np.stack([vec(-x*l/2,-y*l/2),vec(.5*x*(r-2/3),.5*y*(r-2/3)),
            vec(0.,-ang*l/2),vec(x*y*ang,.5*(x*x+3*y*y-1)*ang),
            vec(x*(ang**2-np.mean(ang**2)),y*(ang**2-np.mean(ang**2))),
            vec(-x*.5*ang**2,y*.5*ang**2),
            vec(x,y),vec(-x*u/6,-y*u/6),vec(0.,-ang*u/6)])
    norms=np.linalg.norm(B,axis=1)
    O=B/norms[:,None]
    error=np.abs(O@O.T-np.eye(len(O))).max()
    assert error<2.e-12,error
    return O,norms,error

def modes(r,f,v,n,m):
    O,N,err=base(n,m)
    scale=6.25/f
    h=np.array([scale/v,scale**3,1./v,scale**2,scale,scale,scale,scale/v,1./v])*f
    t=O@r
    p=t/(N*h)
    rest=r-O.T@t
    assert abs(t@t+rest@rest-r@r)<1.e-12*(1.+r@r)
    return p,t**2,float(rest@rest),err

def eval_one(x,i,s,n=8,m=12,fixed=False):
    r,g,d=trace(x,i,s,n,m,fixed=fixed)
    vals,powers,rest,orth=modes(r,100+x[8],V[i[0]],n,m)
    return dict(coeff=vals.tolist(),component=powers.tolist(),remainder=rest,orthogonality=orth,
                score=float(r@r),slack=float(min(g)),peak_cos=float(d[18]))

def angular_stop(args,s,frac):
    n,m,q,x,y,z,E,g,U=args
    a=1+x*E;b=a+y*g;A=b+z*U
    if s in [0,10]:return 0.
    if s==1:return E/a
    if s==4:return E/a+g*frac/(a*(a+y*frac*g))
    tau=E/a+g/(a*b)
    if s==2:return tau
    if s in [3,11]:return tau+U/(b*A)
    raise ValueError(s)

def low(args,s,frac):
    T,(L,P),_,_=forward(*args)
    Z,S,M,C=T
    v=angular_stop(args,s,frac)
    L1=L-2*v*C+S*v*v
    return np.array([Z,S,M-v*Z,C-v*S,L1-P*.5,L1])

def reference_inverse(args,s,frac,t):
    # Correction relative to the present pupil shear. The resulting
    # chart is solved anew at fixed x,y. The physical shear can move.
    tau=angular_stop(args,s,frac)
    Z,S,M,C=t[:4]
    return Z,S,M+tau*Z,C+tau*S

def checks(dst='d5_modes'):
    lenses=['d4plane10','d4plane0','d4alt','d4exp2','d4contractI','r3exit0','r3exit1','d4sag','r3split1','far_family_4','r2bac_0']
    report=dict(names=['axial F-C','spherical','lateral F-C','coma','field focus','astigmatism','common focus','axial second difference','lateral second difference'],samples=[])
    for key in lenses:
        x,i,s=load(key);a=encode(x,i)
        t=low(a,s,x[7])
        r=eval_one(x,i,s,16,32,True)
        print(key,np.round(t,4),np.array(r['coeff'][:6]).round(4),'rest',round(r['remainder']/r['score'],5),flush=True)
        r['key']=key;r['low']=t.tolist();r['slot']=int(s)
        report['samples'].append(r)
    Path('runs/'+dst+'.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':checks(*sys.argv[1:])
