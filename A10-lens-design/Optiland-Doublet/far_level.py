"""Inverse power, length and air-gap slices through the finite-colour chart.

Hold the first group, both F/C ratios and both materials apart from the
overall scale. The remaining normalized power is u0 + u1/D with u1>=0.
An isolated rear-lens power target has at most two regular roots in D.
"""
from far_box import *

def coefficients(xp,g,p):
    nf,nd,nc=g[:,0].T;mf,md,mc=g[:,1].T
    d1=(nc-1.)/(nf-nc);d2=(mc-1.)/(mf-mc);q=d1/d2
    a,b,P,D,R,k=p.T
    af=a+(a-1.)/(d1*nf)
    e=(af-1.)*(a-1.)/P
    bf=af+(b-a)*(af+(af-e)/d1)/a
    scale=q/(af-q*bf-e)
    kap=mf*d2;lam=1.+d2*(1.-k);diff=R*bf-b
    B=b-kap*diff
    u0=scale*lam*(R*bf+kap*diff)/R
    u1=scale*kap*(1.+kap)*diff*diff/R
    return u0,u1,B,lam,mc

def roots(xp,h,p,w):
    u0,u1,B,lam,mc=h;b=p[:,1]
    a=-u0/mc+(w*b-1.)*lam
    c=u1*b
    l=u0*b-u1/mc-(w*b-1.)*B
    disc=l*l-4.*a*c
    q=-.5*(l+xp.copysign(xp.sqrt(xp.maximum(0.,disc)),l))
    return q/a,c/q,disc

def slice_box(xp,g,s,mode):
    kind=mode-10
    if kind not in range(7):raise ValueError(mode)
    base=[2,0,7,4,1,5,6][kind]
    # Use the preceding coordinates only to choose a,b,P,R,k. The
    # free coordinate formerly used for D now sets the physical level.
    p=map_box(xp,g,s,base)[4]
    a,b,P,_,R,k=p.T
    h=coefficients(xp,g,p);u0,u1,B,lam,mc=h
    r=s[:,3]
    if kind==0:u=.12+.75*r
    if kind==1:u=P/(2.5*xp.exp(2.7*r))
    if kind==2:u=(b-a)/(.10*xp.exp(2.7*r))
    if kind==5:u=P/(.95+.84*r)
    if kind in (3,4,6):
        w=(.001+.86*r*r) if kind!=4 else (1.95+2.0*r)
        D1,D2,disc=roots(xp,h,p,w)
        good=lambda D:(B-lam*D>.579)&(D>.017)&(u0+u1/D>0.)&(disc>=0.)
        D=xp.where(good(D1),D1,D2)
        used=good(D)
    else:
        D=u1/(u-u0)
        used=(u>u0)&(u1>1.e-14)&(D>.017)
    p=xp.stack((a,b,P,D,R,k),1)
    z,slot,ex,mask=inverse(xp,g,p)
    return z,slot,ex,mask&used,p

def labels(mode):return menu([4,0,7,4,1,5,6][mode-10])

def check_positive(xp,g,p):
    orig,aux=invert(g[:,0].T,g[:,1].T,*p.T)
    u0,u1,B,lam,mc=coefficients(xp,g,p)
    c0,c1,c2,c3,T,G,D=orig[:7]
    u=aux[6];A=aux[3]
    w=(mc-1.)*(c2-c3+(mc-1.)*D*c2*c3/mc)
    need=(1+u*(p[:,1]-D/mc)/A)/p[:,1]
    D1,D2,disc=roots(xp,(u0,u1,B,lam,mc),p,w)
    diff=xp.minimum(abs(D1-D),abs(D2-D))/(1.+D)
    return xp.stack((abs(u-u0-u1/D)/(1.+u),abs(A-B+lam*D),abs(w-need)/(1.+w),diff),1)

def validate_slices(n):
    records=[];rng=np.random.default_rng(87148)
    for mode in range(10,17):
        P=labels(mode);i=P[rng.integers(len(P),size=n)];r=rng.random((n,6))
        with np.errstate(all='ignore'):
            z,s,ex,keep,v=slice_box(np,G[i],r,mode)
            if not keep.any():
                print('mode',mode,'no seeds',flush=True)
                records.append(dict(mode=mode,count=n,kept=0))
                continue
            err=check_positive(np,G[i[keep]],v[keep])
        print('mode',mode,'count',len(err),'max',err.max(axis=0),flush=True)
        assert err.max()<1.e-7
        records.append(dict(mode=mode,count=n,kept=len(err),err=err.max(axis=0).tolist()))
    Path('runs/far_levels_check.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    if sys.argv[1]=='check':validate_slices(int(sys.argv[2]))
    else:
        import far_grid
        far_grid.map_box=slice_box;far_grid.menu=labels
        far_grid.run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
